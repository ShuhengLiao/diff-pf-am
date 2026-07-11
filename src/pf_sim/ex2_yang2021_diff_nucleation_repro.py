"""Yang et al. (2021)-style stochastic and differentiable nucleation reproduction.

This is deliberately self-contained: the existing nucleation implementations are
left untouched.  The phase-field and thermal operators are reused from Example 2,
while the candidate, episode, random-event, and single-cell write logic live here.

The reproduction has two forward modes:

``paper_hard``
    A fresh Bernoulli draw at every candidate cell and time step.
``paper_diff``
    An equivalent exponential clock in the hard forward, paired with a compact
    smooth hazard activation in the backward pass through an event-level ST map.

The model still uses the repository's multi-orientation Allen--Cahn state instead
of Yang et al.'s separate liquid/solid order parameter.  Consequently ``q =
sum(eta**2)`` is used as the observable liquid/interface/solid proxy.
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as np
import numpy as onp

from src.checkpoint import remat_scan
from src.pf_sim import ex2_forward as ex2
from src.pf_sim.nucleation import BOLTZMANN, GAS_CONST, PLANCK


DEFAULT_OUT_DIR = Path("data/local_results/yang2021_diff_nucleation_repro")


class Yang2021Config(NamedTuple):
    candidate_mode: str = "adapted"
    interface_eps: float = 1e-3
    liquid_q_max: float = 1e-3
    solid_q_min: float = 1.0 - 1e-3
    tau_q: float = 2e-2
    tau_temperature: float = 2.0
    hazard_activation: str = "compact"
    hazard_width: float = 0.02
    tau_phys: float = 1.0
    tau_log_cap: float = 1.0
    max_log_events: float = 80.0
    eps_temperature: float = 1e-6
    rate_scale: float = 1.0


DEFAULT_CONFIG = Yang2021Config()


class Yang2021Carry(NamedTuple):
    eta: jax.Array
    T_prev: jax.Array
    rng_key: jax.Array
    episode_ready: jax.Array
    liquid_prev: jax.Array
    current_threshold: jax.Array
    current_orientation: jax.Array
    hazard_hard: jax.Array
    hazard_soft: jax.Array
    activation_soft_prev: jax.Array
    event_count: jax.Array
    first_event_step: jax.Array
    second_event_step: jax.Array
    first_event_temperature: jax.Array
    second_event_temperature: jax.Array
    last_remelt_step: jax.Array
    second_event_after_remelt: jax.Array
    q_last: jax.Array
    liquid_last: jax.Array
    interface_hard_last: jax.Array
    candidate_hard_last: jax.Array
    candidate_soft_last: jax.Array
    event_hard_last: jax.Array
    event_soft_last: jax.Array


class Yang2021Diagnostics(NamedTuple):
    q: jax.Array
    liquid: jax.Array
    interface_hard: jax.Array
    interface_soft: jax.Array
    strict_candidate_hard: jax.Array
    adapted_candidate_hard: jax.Array
    candidate_hard: jax.Array
    candidate_soft: jax.Array
    intensity_hard: jax.Array
    intensity_soft: jax.Array
    hazard_hard: jax.Array
    hazard_soft: jax.Array
    event_hard: jax.Array
    event_soft: jax.Array
    event_st: jax.Array
    seed_orientation: jax.Array
    new_episode: jax.Array


def validate_config(config):
    if config.candidate_mode not in ("adapted", "strict"):
        raise ValueError("candidate_mode must be 'adapted' or 'strict'")
    if config.hazard_activation not in ("compact", "sigmoid"):
        raise ValueError("hazard_activation must be 'compact' or 'sigmoid'")
    for name in (
        "interface_eps", "liquid_q_max", "tau_q", "tau_temperature",
        "hazard_width", "tau_phys", "tau_log_cap",
        "eps_temperature", "rate_scale",
    ):
        if float(getattr(config, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if not float(config.liquid_q_max) < float(config.solid_q_min):
        raise ValueError("liquid_q_max must be below solid_q_min")
    return config


def compact_smoothstep(z):
    z_clip = np.clip(z, -1.0, 1.0)
    return 0.5 + 0.75 * z_clip - 0.25 * z_clip**3


def hazard_activation(margin, config=DEFAULT_CONFIG):
    z = margin / config.hazard_width
    if config.hazard_activation == "sigmoid":
        return jax.nn.sigmoid(z)
    return compact_smoothstep(z)


def _smooth_min(values, upper, tau):
    return upper - tau * jax.nn.softplus((upper - values) / tau)


def _smooth_max(values, lower, tau):
    return lower + tau * jax.nn.softplus((values - lower) / tau)


def _yang2021_log_rate(T_eff, undercooling, nc_args):
    theta = np.deg2rad(nc_args["theta"])
    f_theta = 0.25 * (2.0 + np.cos(theta)) * (1.0 - np.cos(theta))**2
    barrier_scale = (
        16.0 * np.pi * nc_args["sigma_p"]**3 * nc_args["Tl"]**2 * f_theta
        / (3.0 * nc_args["Lm"]**2 * BOLTZMANN)
    )
    log_prefactor = (
        np.log(BOLTZMANN) + np.log(T_eff) + np.log(nc_args["N_atom"])
        - np.log(PLANCK) - nc_args["Qd"] / (GAS_CONST * T_eff)
    )
    return log_prefactor - barrier_scale / (T_eff * undercooling**2)


def yang2021_nucleation_intensity(T, nc_args, config=DEFAULT_CONFIG, rate_scale=None):
    """Return hard/soft ``J(T) * dt * dx**3`` without a 37 K cutoff."""
    rate_scale = config.rate_scale if rate_scale is None else rate_scale
    T = np.asarray(T)
    T_hard = np.clip(T, 1.0, 2000.0)
    undercooling_hard = np.maximum(nc_args["Tl"] - T_hard, 1e-12)
    log_j_hard = _yang2021_log_rate(T_hard, undercooling_hard, nc_args)

    T_soft = _smooth_min(_smooth_max(T, 1.0, config.tau_phys), 2000.0, config.tau_phys)
    undercooling_soft = config.eps_temperature + config.tau_phys * jax.nn.softplus(
        (nc_args["Tl"] - T_soft) / config.tau_phys
    )
    log_j_soft = _yang2021_log_rate(T_soft, undercooling_soft, nc_args)
    log_measure = np.log(nc_args["dt"]) + 3.0 * np.log(nc_args["dx"])
    log_scale = np.log(np.asarray(rate_scale))
    hard_log_events = np.minimum(log_j_hard + log_measure + log_scale, config.max_log_events)
    soft_log_events = _smooth_min(
        log_j_soft + log_measure + log_scale,
        config.max_log_events,
        config.tau_log_cap,
    )
    return np.exp(hard_log_events), np.exp(soft_log_events)


def yang2021_nucleation_probability(T, nc_args, config=DEFAULT_CONFIG, rate_scale=None):
    intensity_hard, intensity_soft = yang2021_nucleation_intensity(
        T, nc_args, config, rate_scale
    )
    return -np.expm1(-intensity_hard), -np.expm1(-intensity_soft)


def interface_gates(q, episode_ready, T, Tl, config=DEFAULT_CONFIG):
    """Return strict/adapted hard candidates and the selected continuous gate."""
    strict_interface = (q > 0.0) & (q < 1.0)
    adapted_interface = (q > config.interface_eps) & (q < 1.0 - config.interface_eps)
    below_liquidus = T < Tl
    strict_candidate = strict_interface & below_liquidus
    adapted_candidate = adapted_interface & below_liquidus & episode_ready

    eps = 0.0 if config.candidate_mode == "strict" else config.interface_eps
    interface_soft = (
        jax.nn.sigmoid((q - eps) / config.tau_q)
        * jax.nn.sigmoid((1.0 - eps - q) / config.tau_q)
    )
    candidate_soft = interface_soft * jax.nn.sigmoid(
        (Tl - T) / config.tau_temperature
    )
    if config.candidate_mode == "adapted":
        candidate_hard = adapted_candidate
        candidate_soft = candidate_soft * episode_ready.astype(q.dtype)
        interface_hard = adapted_interface
    else:
        candidate_hard = strict_candidate
        interface_hard = strict_interface
    return (
        interface_hard,
        interface_soft,
        strict_candidate,
        adapted_candidate,
        candidate_hard,
        candidate_soft,
    )


def initial_yang2021_carry(y0, T_init, seed=0, num_oris=None):
    cells = y0.shape[0]
    num_oris = y0.shape[1] if num_oris is None else int(num_oris)
    if num_oris < 2:
        raise ValueError("at least two orientations are required")
    dtype = y0.dtype
    T0 = np.reshape(T_init, (-1,))
    if T0.shape[0] != cells:
        raise ValueError("T_init and y0 must have the same number of cells")
    q0 = np.sum(y0**2, axis=1)
    zeros = np.zeros((cells,), dtype=dtype)
    false = np.zeros((cells,), dtype=bool)
    minus_one = -np.ones((cells,), dtype=np.int32)
    nan = np.full((cells,), np.nan, dtype=dtype)
    key_threshold, key_orientation, key_next = jax.random.split(
        jax.random.PRNGKey(seed), 3
    )
    current_threshold = jax.random.exponential(
        key_threshold, (cells,), dtype=dtype
    )
    current_orientation = jax.random.randint(
        key_orientation, (cells,), 0, num_oris, dtype=np.int32
    )
    return Yang2021Carry(
        eta=y0,
        T_prev=T0,
        rng_key=key_next,
        episode_ready=false,
        liquid_prev=false,
        current_threshold=current_threshold,
        current_orientation=current_orientation,
        hazard_hard=zeros,
        hazard_soft=zeros,
        activation_soft_prev=zeros,
        event_count=np.zeros((cells,), dtype=np.int32),
        first_event_step=minus_one,
        second_event_step=minus_one,
        first_event_temperature=nan,
        second_event_temperature=nan,
        last_remelt_step=minus_one,
        second_event_after_remelt=false,
        q_last=q0,
        liquid_last=q0 <= 0.0,
        interface_hard_last=false,
        candidate_hard_last=false,
        candidate_soft_last=zeros,
        event_hard_last=false,
        event_soft_last=zeros,
    )


def _adjacent_event_pairs(event, grid_shape):
    grid = np.reshape(event, grid_shape)
    return (
        np.sum(grid[1:] & grid[:-1])
        + np.sum(grid[:, 1:] & grid[:, :-1])
        + np.sum(grid[:, :, 1:] & grid[:, :, :-1])
    )


def apply_yang2021_nucleation(
    eta_ac,
    T_crt,
    carry,
    nc_args,
    num_oris,
    grid_shape,
    step,
    mode="paper_diff",
    config=DEFAULT_CONFIG,
    rate_scale=None,
):
    """Apply one Yang-style single-cell nucleation update."""
    if mode not in ("paper_hard", "paper_diff"):
        raise ValueError("mode must be 'paper_hard' or 'paper_diff'")
    T_crt = np.reshape(T_crt, (-1,))
    q = np.sum(eta_ac**2, axis=1)
    liquid = q <= config.liquid_q_max
    new_episode = liquid & (~carry.liquid_prev)
    key_threshold, key_orientation, key_bernoulli, key_next = jax.random.split(
        carry.rng_key, 4
    )
    threshold_draw = jax.random.exponential(
        key_threshold, q.shape, dtype=eta_ac.dtype
    )
    orientation_draw = jax.random.randint(
        key_orientation, q.shape, 0, int(num_oris), dtype=np.int32
    )
    current_threshold = np.where(
        new_episode, threshold_draw, carry.current_threshold
    )
    current_orientation = np.where(
        new_episode, orientation_draw, carry.current_orientation
    )
    episode_ready = np.where(new_episode, True, carry.episode_ready)

    hazard_hard_prev = np.where(new_episode, 0.0, carry.hazard_hard)
    hazard_soft_prev = np.where(new_episode, 0.0, carry.hazard_soft)
    activation_soft_prev = np.where(
        new_episode,
        hazard_activation(-current_threshold, config),
        carry.activation_soft_prev,
    )

    (
        interface_hard,
        interface_soft,
        strict_candidate_hard,
        adapted_candidate_hard,
        candidate_hard,
        candidate_soft,
    ) = interface_gates(q, episode_ready, T_crt, nc_args["Tl"], config)
    intensity_hard, intensity_soft = yang2021_nucleation_intensity(
        T_crt, nc_args, config, rate_scale
    )
    intensity_hard = jax.lax.stop_gradient(intensity_hard)

    if mode == "paper_hard":
        probability_hard = -np.expm1(-intensity_hard)
        uniforms = jax.random.uniform(key_bernoulli, T_crt.shape, dtype=eta_ac.dtype)
        event_hard = candidate_hard & (uniforms < probability_hard)
        hazard_hard = hazard_hard_prev
        hazard_soft = hazard_soft_prev
        event_soft = np.zeros_like(intensity_soft)
        activation_soft = activation_soft_prev
        event_st = event_hard.astype(eta_ac.dtype)
    else:
        hazard_hard = jax.lax.stop_gradient(
            hazard_hard_prev + candidate_hard.astype(eta_ac.dtype) * intensity_hard
        )
        event_hard = (
            candidate_hard
            & (hazard_hard_prev < current_threshold)
            & (hazard_hard >= current_threshold)
        )
        hazard_soft = hazard_soft_prev + candidate_soft * intensity_soft
        activation_soft_raw = hazard_activation(
            hazard_soft - current_threshold, config
        )
        soft_episode_active = (
            episode_ready
            if config.candidate_mode == "adapted"
            else np.ones_like(episode_ready)
        )
        activation_soft = np.where(
            soft_episode_active,
            activation_soft_raw,
            activation_soft_prev,
        )
        event_soft = np.maximum(activation_soft - activation_soft_prev, 0.0)
        event_st = event_soft + jax.lax.stop_gradient(
            event_hard.astype(eta_ac.dtype) - event_soft
        )

    orientation_onehot = jax.nn.one_hot(
        current_orientation, int(num_oris), dtype=eta_ac.dtype
    )
    eta_next = (1.0 - event_st[:, None]) * eta_ac + event_st[:, None] * orientation_onehot

    event_number = carry.event_count + event_hard.astype(np.int32)
    first = event_hard & (carry.event_count == 0)
    second = event_hard & (carry.event_count == 1)
    first_event_step = np.where(first, step, carry.first_event_step)
    second_event_step = np.where(second, step, carry.second_event_step)
    first_event_temperature = np.where(first, T_crt, carry.first_event_temperature)
    second_event_temperature = np.where(second, T_crt, carry.second_event_temperature)
    last_remelt_step = np.where(new_episode, step, carry.last_remelt_step)
    second_event_after_remelt = carry.second_event_after_remelt | (
        second & (step > last_remelt_step)
    )
    solidified = q >= config.solid_q_min
    episode_ready_next = episode_ready & (~event_hard) & (~solidified)

    carry_next = Yang2021Carry(
        eta=eta_next,
        T_prev=T_crt,
        rng_key=key_next,
        episode_ready=episode_ready_next,
        liquid_prev=liquid,
        current_threshold=current_threshold,
        current_orientation=current_orientation,
        hazard_hard=hazard_hard,
        hazard_soft=hazard_soft,
        activation_soft_prev=activation_soft,
        event_count=event_number,
        first_event_step=first_event_step,
        second_event_step=second_event_step,
        first_event_temperature=first_event_temperature,
        second_event_temperature=second_event_temperature,
        last_remelt_step=last_remelt_step,
        second_event_after_remelt=second_event_after_remelt,
        q_last=q,
        liquid_last=liquid,
        interface_hard_last=interface_hard,
        candidate_hard_last=candidate_hard,
        candidate_soft_last=candidate_soft,
        event_hard_last=event_hard,
        event_soft_last=event_soft,
    )
    diagnostics = Yang2021Diagnostics(
        q=q,
        liquid=liquid,
        interface_hard=interface_hard,
        interface_soft=interface_soft,
        strict_candidate_hard=strict_candidate_hard,
        adapted_candidate_hard=adapted_candidate_hard,
        candidate_hard=candidate_hard,
        candidate_soft=candidate_soft,
        intensity_hard=intensity_hard,
        intensity_soft=intensity_soft,
        hazard_hard=hazard_hard,
        hazard_soft=hazard_soft,
        event_hard=event_hard,
        event_soft=event_soft,
        event_st=event_st,
        seed_orientation=current_orientation,
        new_episode=new_episode,
    )
    return carry_next, diagnostics


def make_yang2021_advance(
    get_T_step,
    rhs_with_T,
    inputs,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    mode="paper_diff",
    config=DEFAULT_CONFIG,
    rate_scale=None,
):
    def advance(carry, step_id):
        T_crt = get_T_step(step_id + 1, inputs)
        eta_ac = carry.eta + dt * rhs_with_T(carry.eta, carry.T_prev[:, None], inputs)
        return apply_yang2021_nucleation(
            eta_ac,
            T_crt,
            carry,
            nc_args,
            num_oris,
            grid_shape,
            step_id + 1,
            mode,
            config,
            rate_scale,
        )

    return advance


def make_yang2021_forward(
    y0,
    get_T_step,
    rhs_with_T,
    n_steps,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    mode="paper_diff",
    chunk=None,
    config=DEFAULT_CONFIG,
    seed=0,
):
    """Build a checkpointed ``simulate(inputs, rate_scale) -> eta_final``."""
    validate_config(config)
    n_steps = int(n_steps)
    if chunk is None:
        chunk = next((c for c in range(int(n_steps**0.5), 0, -1) if n_steps % c == 0), 1)

    def simulate(inputs, rate_scale=config.rate_scale):
        carry0 = initial_yang2021_carry(
            y0, get_T_step(0, inputs), seed=seed, num_oris=num_oris
        )
        advance = make_yang2021_advance(
            get_T_step, rhs_with_T, inputs, dt, nc_args, num_oris,
            grid_shape, mode, config, rate_scale,
        )

        def step(carry, step_id):
            return advance(carry, step_id)[0]

        return remat_scan(step, carry0, n_steps, int(chunk)).eta

    return simulate


def _build_ex2(scale, n_steps):
    poly, centroids, y0, rhs = ex2.build(scale)
    get_T_step = ex2.make_thermal(centroids, total_time=int(n_steps) * ex2.DT)

    def rhs_with_T(eta, T, _inputs):
        return rhs(eta, T)

    nc_args = ex2.make_nucleation_args()
    return poly, centroids, y0, get_T_step, rhs_with_T, nc_args, (ex2.Nz, ex2.Ny, ex2.Nx)


def _step_statistics(diagnostics, grid_shape):
    strict_false = diagnostics.strict_candidate_hard & (~diagnostics.adapted_candidate_hard)
    return np.asarray([
        np.sum(diagnostics.strict_candidate_hard),
        np.sum(diagnostics.adapted_candidate_hard),
        np.sum(diagnostics.candidate_hard),
        np.sum(diagnostics.candidate_soft),
        np.sum(diagnostics.event_hard),
        np.sum(diagnostics.event_soft),
        _adjacent_event_pairs(diagnostics.event_hard, grid_shape),
        np.sum(diagnostics.new_episode),
        np.sum(strict_false),
    ], dtype=np.float32)


def simulate_ex2(mode, scale, n_steps, seed, config):
    _, _, y0, get_T_step, rhs_with_T, nc_args, grid_shape = _build_ex2(scale, n_steps)
    power = ex2.P_ground_truth(np.arange(int(n_steps) + 1) * ex2.DT)
    carry0 = initial_yang2021_carry(
        y0, get_T_step(0, power), seed=seed, num_oris=y0.shape[1]
    )
    advance = make_yang2021_advance(
        get_T_step, rhs_with_T, power, ex2.DT, nc_args, y0.shape[1],
        grid_shape, mode, config,
    )

    def step(carry, step_id):
        carry_next, diagnostics = advance(carry, step_id)
        return carry_next, _step_statistics(diagnostics, grid_shape)

    @jax.jit
    def run():
        return jax.lax.scan(step, carry0, np.arange(int(n_steps), dtype=np.int32))

    start = time.time()
    carry, stats = run()
    carry.eta.block_until_ready()
    elapsed = time.time() - start
    return carry, onp.asarray(stats), power, grid_shape, elapsed


def _finite_summary(values):
    values = onp.asarray(values)
    values = values[onp.isfinite(values)]
    if values.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }


def summarize_run(mode, scale, n_steps, seed, config, carry, stats, grid_shape, elapsed):
    event_count = onp.asarray(carry.event_count)
    first_temperature = onp.asarray(carry.first_event_temperature)
    second_temperature = onp.asarray(carry.second_event_temperature)
    temperatures = onp.concatenate((first_temperature, second_temperature))
    temperatures = temperatures[onp.isfinite(temperatures)]
    cycles_started = int(stats[:, 7].sum())
    hard_seed_total = int(stats[:, 4].sum())
    return {
        "model": "Yang 2021 nucleation algorithm on the repository Allen-Cahn model",
        "mode": mode,
        "candidate_mode": config.candidate_mode,
        "scale": scale,
        "grid_shape_zyx": list(grid_shape),
        "n_steps": int(n_steps),
        "dt_seconds": float(ex2.DT),
        "seed": int(seed),
        "device": str(jax.devices()[0]),
        "elapsed_seconds": float(elapsed),
        "config": config._asdict(),
        "hard_seed_total": hard_seed_total,
        "cells_with_nucleation": int((event_count > 0).sum()),
        "secondary_nucleation_cells": int((event_count > 1).sum()),
        "maximum_events_per_cell": int(event_count.max(initial=0)),
        "solidification_cycles_started": cycles_started,
        "cycle_success_fraction": (
            float(hard_seed_total / cycles_started) if cycles_started else None
        ),
        "adjacent_simultaneous_seed_pairs": int(stats[:, 6].sum()),
        "strict_false_candidate_cell_steps": int(stats[:, 8].sum()),
        "candidate_hard_cell_steps": int(stats[:, 2].sum()),
        "candidate_soft_mass_steps": float(stats[:, 3].sum()),
        "soft_event_mass": float(stats[:, 5].sum()),
        "nucleation_temperature_K": _finite_summary(temperatures),
        "undercooling_K": _finite_summary(ex2.T_MELT - temperatures),
        "first_event_step": _finite_summary(
            onp.where(onp.asarray(carry.first_event_step) >= 0, carry.first_event_step, onp.nan)
        ),
        "second_event_step": _finite_summary(
            onp.where(onp.asarray(carry.second_event_step) >= 0, carry.second_event_step, onp.nan)
        ),
        "second_event_after_remelt_all": bool(
            onp.all(onp.asarray(carry.second_event_after_remelt)[event_count > 1])
        ),
    }


def _reserve_output(out_dir, tag, overwrite):
    report_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    report_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{tag}.json"
    numpy_path = numpy_dir / f"{tag}.npz"
    if not overwrite:
        existing = [str(path) for path in (report_path, numpy_path) if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))
    return report_path, numpy_path


def save_run(out_dir, tag, overwrite, report, carry, stats):
    report_path, numpy_path = _reserve_output(out_dir, tag, overwrite)
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(
        numpy_path,
        final_orientation=onp.asarray(np.argmax(carry.eta, axis=1), dtype=onp.int16),
        q=onp.asarray(carry.q_last, dtype=onp.float32),
        liquid=onp.asarray(carry.liquid_last, dtype=onp.uint8),
        interface_hard=onp.asarray(carry.interface_hard_last, dtype=onp.uint8),
        episode_ready=onp.asarray(carry.episode_ready, dtype=onp.uint8),
        current_threshold=onp.asarray(carry.current_threshold, dtype=onp.float32),
        current_orientation=onp.asarray(carry.current_orientation, dtype=onp.int32),
        candidate_hard=onp.asarray(carry.candidate_hard_last, dtype=onp.uint8),
        candidate_soft=onp.asarray(carry.candidate_soft_last, dtype=onp.float32),
        hazard_hard=onp.asarray(carry.hazard_hard, dtype=onp.float32),
        hazard_soft=onp.asarray(carry.hazard_soft, dtype=onp.float32),
        event_hard=onp.asarray(carry.event_hard_last, dtype=onp.uint8),
        event_soft=onp.asarray(carry.event_soft_last, dtype=onp.float32),
        seed_orientation=onp.asarray(carry.current_orientation, dtype=onp.int32),
        nucleation_count=onp.asarray(carry.event_count, dtype=onp.int16),
        first_nucleation_step=onp.asarray(carry.first_event_step, dtype=onp.int32),
        second_nucleation_step=onp.asarray(carry.second_event_step, dtype=onp.int32),
        first_nucleation_temperature=onp.asarray(carry.first_event_temperature, dtype=onp.float32),
        second_nucleation_temperature=onp.asarray(carry.second_event_temperature, dtype=onp.float32),
        last_remelt_step=onp.asarray(carry.last_remelt_step, dtype=onp.int32),
        second_event_after_remelt=onp.asarray(carry.second_event_after_remelt, dtype=onp.uint8),
        step_statistics=stats,
    )
    print(f"saved {report_path}")
    print(f"saved {numpy_path}")
    return report_path, numpy_path


def _preflight_case():
    """Exercise the plan's invariants without Neper data or a long phase-field run."""
    config = Yang2021Config(rate_scale=1e12, hazard_width=0.1)
    nc_args = {
        "Tl": 1723.0,
        "dt": 2e-7,
        "dx": 2e-6,
        "sigma_p": 0.385,
        "Qd": 140e3,
        "theta": 4.0,
        "Lm": 1.7e9,
        "N_atom": 1.25e12,
    }
    q = np.asarray([0.0, 1.0, 0.5, 0.5])
    ready = np.asarray([True, True, True, False])
    T = np.full((4,), nc_args["Tl"] - 20.0)
    gates = interface_gates(q, ready, T, nc_args["Tl"], config)
    interface, _, strict, adapted, _, _ = [onp.asarray(value) for value in gates]
    assert not interface[0] and not interface[1]
    assert adapted[2]
    assert strict[3] and not adapted[3]

    probability, _ = yang2021_nucleation_probability(T, nc_args, config)
    intensity, _ = yang2021_nucleation_intensity(T, nc_args, config)
    onp.testing.assert_allclose(
        onp.asarray(probability), -onp.expm1(-onp.asarray(intensity)), rtol=1e-6, atol=0.0
    )

    shape = (1, 1, 4)
    num_oris = 3
    y0 = jax.nn.one_hot(np.zeros((4,), dtype=np.int32), num_oris, dtype=np.float32)
    carry = initial_yang2021_carry(
        y0, np.full((4,), nc_args["Tl"] + 10.0), seed=11, num_oris=num_oris
    )

    melted_eta = np.zeros_like(y0)
    rng_before_melt = carry.rng_key
    carry, melt_diag = apply_yang2021_nucleation(
        melted_eta, np.full((4,), nc_args["Tl"] + 10.0), carry,
        nc_args, num_oris, shape, np.asarray(1), "paper_diff", config,
    )
    assert onp.all(onp.asarray(carry.episode_ready))
    assert not onp.any(onp.asarray(melt_diag.event_hard))
    expected_threshold_key, expected_orientation_key, _, _ = jax.random.split(
        rng_before_melt, 4
    )
    onp.testing.assert_array_equal(
        onp.asarray(carry.current_threshold),
        onp.asarray(jax.random.exponential(expected_threshold_key, (4,), dtype=y0.dtype)),
    )
    onp.testing.assert_array_equal(
        onp.asarray(carry.current_orientation),
        onp.asarray(
            jax.random.randint(expected_orientation_key, (4,), 0, num_oris, dtype=np.int32)
        ),
    )
    replay = initial_yang2021_carry(
        y0, np.full((4,), nc_args["Tl"] + 10.0), seed=11, num_oris=num_oris
    )
    replay, _ = apply_yang2021_nucleation(
        melted_eta, np.full((4,), nc_args["Tl"] + 10.0), replay,
        nc_args, num_oris, shape, np.asarray(1), "paper_diff", config,
    )
    onp.testing.assert_array_equal(
        onp.asarray(replay.current_threshold), onp.asarray(carry.current_threshold)
    )
    onp.testing.assert_array_equal(
        onp.asarray(replay.current_orientation), onp.asarray(carry.current_orientation)
    )
    carry = carry._replace(current_threshold=np.full((4,), 1e-12, dtype=np.float32))

    interface_eta = np.zeros_like(y0).at[:, 0].set(np.sqrt(0.5))
    eta_before = onp.asarray(interface_eta)
    carry, event_diag = apply_yang2021_nucleation(
        interface_eta, T, carry, nc_args, num_oris, shape,
        np.asarray(2), "paper_diff", config,
    )
    hard_event = onp.asarray(event_diag.event_hard)
    assert onp.all(hard_event)
    assert int(_adjacent_event_pairs(event_diag.event_hard, shape)) == 3
    changed = onp.any(onp.asarray(carry.eta) != eta_before, axis=1)
    onp.testing.assert_array_equal(changed, hard_event)
    onp.testing.assert_array_equal(onp.asarray(event_diag.event_st), hard_event.astype(onp.float32))

    carry_no_repeat, repeat_diag = apply_yang2021_nucleation(
        interface_eta, T, carry, nc_args, num_oris, shape,
        np.asarray(3), "paper_diff", config,
    )
    assert not onp.any(onp.asarray(repeat_diag.event_hard))
    onp.testing.assert_array_equal(onp.asarray(carry_no_repeat.event_count), 1)

    carry = carry_no_repeat
    second_diag = None
    for cycle in range(1, 7):
        melt_step = 2 * cycle + 2
        rng_before_remelt = carry.rng_key
        carry, _ = apply_yang2021_nucleation(
            melted_eta, np.full((4,), nc_args["Tl"] + 10.0), carry,
            nc_args, num_oris, shape, np.asarray(melt_step), "paper_diff", config,
        )
        threshold_key, orientation_key, _, _ = jax.random.split(rng_before_remelt, 4)
        onp.testing.assert_array_equal(
            onp.asarray(carry.current_threshold),
            onp.asarray(jax.random.exponential(threshold_key, (4,), dtype=y0.dtype)),
        )
        onp.testing.assert_array_equal(
            onp.asarray(carry.current_orientation),
            onp.asarray(
                jax.random.randint(orientation_key, (4,), 0, num_oris, dtype=np.int32)
            ),
        )
        carry = carry._replace(
            current_threshold=np.full((4,), 1e-12, dtype=np.float32)
        )
        carry, second_diag = apply_yang2021_nucleation(
            interface_eta, T, carry, nc_args, num_oris, shape,
            np.asarray(melt_step + 1), "paper_diff", config,
        )
        assert onp.all(onp.asarray(second_diag.event_hard))
    onp.testing.assert_array_equal(onp.asarray(carry.event_count), 7)
    assert onp.all(onp.asarray(carry.second_event_after_remelt))

    rng = onp.random.default_rng(17)
    trials = 200_000
    increments = onp.asarray([0.03, 0.08, 0.12, 0.2])
    thresholds_mc = rng.exponential(size=trials)
    clocks = onp.argmax(onp.cumsum(increments)[None, :] >= thresholds_mc[:, None], axis=1)
    clock_hit = thresholds_mc <= increments.sum()
    uniforms_mc = rng.random((trials, increments.size))
    bernoulli_hit_matrix = uniforms_mc < (-onp.expm1(-increments))[None, :]
    bernoulli_hit = bernoulli_hit_matrix.any(axis=1)
    bernoulli_steps = onp.argmax(bernoulli_hit_matrix, axis=1)
    clock_probs = onp.asarray([
        onp.mean(clock_hit & (clocks == i)) for i in range(increments.size)
    ])
    bernoulli_probs = onp.asarray([
        onp.mean(bernoulli_hit & (bernoulli_steps == i)) for i in range(increments.size)
    ])
    assert onp.max(onp.abs(clock_probs - bernoulli_probs)) < 3e-3

    grad_config = config._replace(hazard_width=1.0, rate_scale=1.0)
    intensity_at_t = float(yang2021_nucleation_intensity(T[:1], nc_args, grad_config)[1][0])
    grad_y0 = y0[:1]
    grad_carry = initial_yang2021_carry(
        grad_y0, np.asarray([nc_args["Tl"] + 10.0]), seed=23, num_oris=num_oris
    )
    grad_carry, _ = apply_yang2021_nucleation(
        np.zeros_like(grad_y0), np.asarray([nc_args["Tl"] + 10.0]), grad_carry,
        nc_args, num_oris, (1, 1, 1), np.asarray(1),
        "paper_diff", grad_config,
    )
    grad_carry = grad_carry._replace(
        current_threshold=np.asarray([intensity_at_t], dtype=np.float32),
        current_orientation=np.ones((1,), dtype=np.int32),
        activation_soft_prev=hazard_activation(
            np.asarray([-intensity_at_t], dtype=np.float32), grad_config
        ),
    )

    def st_and_soft_loss(shift):
        eta_mid = np.zeros_like(grad_y0).at[0, 0].set(np.sqrt(0.5))
        next_carry, diagnostics = apply_yang2021_nucleation(
            eta_mid, np.asarray([nc_args["Tl"] - 20.0 + shift]), grad_carry,
            nc_args, num_oris, (1, 1, 1), np.asarray(2),
            "paper_diff", grad_config,
        )
        return next_carry.eta[0, 1], diagnostics.event_soft[0], diagnostics.event_st[0], diagnostics.event_hard[0]

    st_value, soft_value, event_st, event_hard = st_and_soft_loss(np.asarray(0.0))
    assert float(event_st) == float(event_hard)
    st_gradient = float(jax.grad(lambda shift: st_and_soft_loss(shift)[0])(np.asarray(0.0)))
    soft_gradient = float(jax.grad(lambda shift: st_and_soft_loss(shift)[1])(np.asarray(0.0)))
    epsilon = 0.1
    finite_difference = float(
        (st_and_soft_loss(np.asarray(epsilon))[1] - st_and_soft_loss(np.asarray(-epsilon))[1])
        / (2.0 * epsilon)
    )
    assert onp.isfinite(st_gradient) and onp.isfinite(soft_gradient)
    assert st_gradient != 0.0 and soft_gradient * finite_difference > 0.0
    assert onp.isfinite(float(st_value)) and onp.isfinite(float(soft_value))

    return {
        "device": str(jax.devices()[0]),
        "checks": 16,
        "adjacent_seed_pairs_retained": 3,
        "clock_vs_bernoulli_max_probability_error": float(
            onp.max(onp.abs(clock_probs - bernoulli_probs))
        ),
        "st_gradient": st_gradient,
        "soft_gradient": soft_gradient,
        "soft_finite_difference": finite_difference,
    }


def run_preflight(out_dir, overwrite=False, tag="preflight"):
    result = _preflight_case()
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{tag}.json"
    if report_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite: {report_path}")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
    print(f"saved {report_path}")
    return result


def run_mode(ns, mode):
    config = DEFAULT_CONFIG._replace(
        candidate_mode=ns.candidate_mode,
        hazard_width=ns.hazard_width,
        rate_scale=ns.rate_scale,
    )
    carry, stats, _, grid_shape, elapsed = simulate_ex2(
        mode, ns.scale, ns.n_steps, ns.seed, config
    )
    report = summarize_run(
        mode, ns.scale, ns.n_steps, ns.seed, config, carry, stats, grid_shape, elapsed
    )
    tag = f"{mode}_{ns.scale}_steps{ns.n_steps}_seed{ns.seed}"
    save_run(ns.out_dir, tag, ns.overwrite, report, carry, stats)
    print(json.dumps(report, indent=2))
    return carry, report


def run_compare(ns):
    hard_carry, hard_report = run_mode(ns, "paper_hard")
    diff_carry, diff_report = run_mode(ns, "paper_diff")
    hard_first = onp.asarray(hard_carry.first_event_step)
    diff_first = onp.asarray(diff_carry.first_event_step)
    both = (hard_first >= 0) & (diff_first >= 0)
    hard_orientation = onp.asarray(np.argmax(hard_carry.eta, axis=1))
    diff_orientation = onp.asarray(np.argmax(diff_carry.eta, axis=1))
    report = {
        "model": "paper_hard versus paper_diff comparison",
        "hard": hard_report,
        "diff": diff_report,
        "cells_nucleated_in_both": int(both.sum()),
        "first_event_step_mean_absolute_difference": (
            float(onp.mean(onp.abs(hard_first[both] - diff_first[both]))) if both.any() else None
        ),
        "final_orientation_difference_cells": int((hard_orientation != diff_orientation).sum()),
    }
    report_dir = ns.out_dir / "reports"
    report_path = report_dir / f"compare_{ns.scale}_steps{ns.n_steps}_seed{ns.seed}.json"
    if report_path.exists() and not ns.overwrite:
        raise FileExistsError(f"refusing to overwrite: {report_path}")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    print(f"saved {report_path}")


def _capture_ipf_stage(carry, interval_seed, step):
    orientation_ids, event_count, interval_seed = jax.device_get((
        np.argmax(carry.eta, axis=1).astype(np.int32),
        carry.event_count,
        interval_seed,
    ))
    event_count = onp.asarray(event_count)
    seed_any = event_count > 0
    return {
        "step": int(step),
        "orientation_ids": onp.asarray(orientation_ids),
        "seed_any": seed_any,
        "nucleus_any": seed_any,
        "interval_seed": onp.asarray(interval_seed),
        "seed_count": int(seed_any.sum()),
        "total_seed_events": int(event_count.sum()),
        "nucleus_count": int(seed_any.sum()),
        "interval_seed_count": int(onp.asarray(interval_seed).sum()),
        "secondary_nucleation_cells": int((event_count > 1).sum()),
    }


def run_yang2021_hard_ipf(stage_steps, seed, config):
    """Run the full paper-hard forward and retain the four requested IPF stages."""
    stage_steps = tuple(int(step) for step in stage_steps)
    n_steps = stage_steps[-1]
    if len(stage_steps) != 4 or sorted(stage_steps) != list(stage_steps):
        raise ValueError("--stage-steps must contain four increasing steps")

    poly, _, y0, get_T_step, rhs_with_T, nc_args, grid_shape = _build_ex2("full", n_steps)
    power = ex2.P_ground_truth(np.arange(n_steps + 1) * ex2.DT)
    carry = initial_yang2021_carry(
        y0, get_T_step(0, power), seed=seed, num_oris=y0.shape[1]
    )
    advance = make_yang2021_advance(
        get_T_step,
        rhs_with_T,
        power,
        ex2.DT,
        nc_args,
        y0.shape[1],
        grid_shape,
        mode="paper_hard",
        config=config,
    )

    @jax.jit
    def step(carry_state, step_id):
        carry_next, diagnostics = advance(carry_state, step_id)
        return carry_next, diagnostics.event_hard

    interval_seed = np.zeros((y0.shape[0],), dtype=bool)
    records = []
    start = time.time()
    for step_id in range(n_steps):
        carry, seed_step = step(carry, np.asarray(step_id, dtype=np.int32))
        interval_seed = interval_seed | seed_step
        step_number = step_id + 1
        if step_number in stage_steps:
            carry.eta.block_until_ready()
            record = _capture_ipf_stage(carry, interval_seed, step_number)
            records.append(record)
            print(
                f"stage step={step_number} t_us={step_number * ex2.DT * 1e6:.1f} "
                f"seed_cells={record['seed_count']} total_events={record['total_seed_events']} "
                f"interval_seed_cells={record['interval_seed_count']} "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )
            interval_seed = np.zeros_like(interval_seed)

    return poly, y0, grid_shape, records, time.time() - start


def render_yang2021_hard_ipf(
    poly, y0, grid_shape, records, elapsed, seed, config, out_dir, overwrite
):
    """Render the same four IPF layouts as the existing nucleation comparison."""
    from src.pf_sim.ex2_diff_nucleation_ipf import _plot_interval_panel, _plot_stage_panel

    figure_dir = out_dir / "figures"
    report_dir = out_dir / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "xmid_interval": figure_dir / "pf_sim_ex2_yang2021_hard_ipf_xmid_interval_seed_yz_panel.png",
        "xmid_stage": figure_dir / "pf_sim_ex2_yang2021_hard_ipf_xmid_yz_stage_panel.png",
        "y47_interval": figure_dir / "pf_sim_ex2_yang2021_hard_ipf_y47_interval_seed_crop_panel.png",
        "y47_stage": figure_dir / "pf_sim_ex2_yang2021_hard_ipf_y47_stage_panel.png",
    }
    report_path = report_dir / "pf_sim_ex2_yang2021_hard_ipf_report.json"
    if not overwrite:
        existing = [str(path) for path in (*paths.values(), report_path) if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))

    colors = onp.clip(onp.asarray(poly.unique_oris_rgb[2]), 0.0, 1.0)
    initial_ids = onp.asarray(np.argmax(y0, axis=1))
    title = "Yang2021 paper_hard single-cell nucleation"
    _plot_interval_panel(
        records, initial_ids, colors, grid_shape, "xmid", str(paths["xmid_interval"]), title
    )
    _plot_stage_panel(
        records, initial_ids, colors, grid_shape, "xmid", str(paths["xmid_stage"]), title
    )
    _plot_interval_panel(
        records, initial_ids, colors, grid_shape, "y47", str(paths["y47_interval"]), title
    )
    _plot_stage_panel(
        records, initial_ids, colors, grid_shape, "y47", str(paths["y47_stage"]), title
    )

    report = {
        "model": "Yang 2021 paper_hard single-cell nucleation",
        "scale": "full",
        "grid_shape": list(grid_shape),
        "n_steps": int(records[-1]["step"]),
        "seed": int(seed),
        "elapsed_seconds": float(elapsed),
        "config": config._asdict(),
        "stages": [
            {key: value for key, value in record.items() if not isinstance(value, onp.ndarray)}
            for record in records
        ],
        "figures": {key: str(path) for key, path in paths.items()},
    }
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"saved four Yang2021 paper_hard IPF panels in {figure_dir}", flush=True)
    print(f"saved report {report_path}", flush=True)
    return paths, report_path


def run_ipf(ns):
    config = DEFAULT_CONFIG._replace(
        candidate_mode="adapted",
        hazard_width=ns.hazard_width,
        rate_scale=ns.rate_scale,
    )
    poly, y0, grid_shape, records, elapsed = run_yang2021_hard_ipf(
        ns.stage_steps, ns.seed, config
    )
    return render_yang2021_hard_ipf(
        poly, y0, grid_shape, records, elapsed, ns.seed, config, ns.out_dir, ns.overwrite
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preflight", "hard", "diff", "compare", "diagnose", "ipf")
    )
    parser.add_argument("--scale", choices=tuple(ex2.SCALES), default="reduced")
    parser.add_argument("--n-steps", type=int, default=ex2.N_STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-mode", choices=("adapted", "strict"), default="adapted")
    parser.add_argument("--hazard-width", type=float, default=0.02)
    parser.add_argument("--rate-scale", type=float, default=1.0)
    parser.add_argument(
        "--stage-steps", type=int, nargs=4, default=(500, 1500, 3000, ex2.N_STEPS)
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    ns = parser.parse_args()
    if ns.n_steps < 1:
        parser.error("--n-steps must be positive")
    return ns


def main():
    ns = parse_args()
    if ns.mode == "preflight":
        run_preflight(ns.out_dir, ns.overwrite)
    elif ns.mode == "diagnose":
        run_preflight(ns.out_dir, ns.overwrite, tag="diagnose")
    elif ns.mode == "hard":
        run_mode(ns, "paper_hard")
    elif ns.mode == "diff":
        run_mode(ns, "paper_diff")
    elif ns.mode == "ipf":
        run_ipf(ns)
    else:
        run_compare(ns)


if __name__ == "__main__":
    main()
