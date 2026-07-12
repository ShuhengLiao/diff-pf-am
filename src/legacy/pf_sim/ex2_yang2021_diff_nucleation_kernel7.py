"""Yang2021-style differentiable nucleation with a finite 7-cell nucleus.

The forward pass uses discrete exponential-clock events, deterministic-priority
conflict suppression, and the repository's center-plus-six-neighbour hard
nucleus.  The backward pass uses the paired smooth event and nucleus fields via
a straight-through projection.  There are no algorithm modes: every run is
hard-forward and soft-backward.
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
from src.legacy.pf_sim import ex2_forward as ex2
from src.legacy.pf_sim.diff_nucleation import (
    DEFAULT_DIFF_NUCLEATION_CONFIG,
    smooth_or,
)
from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_repro import (
    DEFAULT_CONFIG,
    _build_ex2,
    hazard_activation,
    interface_gates,
    yang2021_nucleation_intensity,
)
from src.legacy.pf_sim.nucleation import CONFLICT_OFFSETS, KERNEL_OFFSETS


DEFAULT_OUT_DIR = Path("data/local_results/yang2021_diff_nucleation_kernel7")
DEFAULT_STAGE_STEPS = (500, 1500, 3000, ex2.N_STEPS)


class Yang2021Kernel7Carry(NamedTuple):
    eta: jax.Array
    T_prev: jax.Array
    rng_key: jax.Array
    episode_ready: jax.Array
    liquid_prev: jax.Array
    current_threshold: jax.Array
    current_raw_orientation: jax.Array
    current_priority: jax.Array
    hazard_hard: jax.Array
    hazard_soft: jax.Array
    activation_soft_prev: jax.Array
    melted_any_hard: jax.Array
    melted_occupancy_soft: jax.Array
    seed_any_hard: jax.Array
    nucleus_any_hard: jax.Array
    truncated_seed_any_hard: jax.Array
    nucleus_occupancy_soft: jax.Array
    event_count: jax.Array
    first_event_step: jax.Array
    first_event_orientation: jax.Array
    q_last: jax.Array
    candidate_hard_last: jax.Array
    candidate_soft_last: jax.Array
    proposed_seed_hard_last: jax.Array
    seed_hard_last: jax.Array
    seed_soft_last: jax.Array
    nucleus_hard_last: jax.Array
    nucleus_soft_last: jax.Array


class Yang2021Kernel7Diagnostics(NamedTuple):
    q: jax.Array
    liquid_hard: jax.Array
    liquid_soft: jax.Array
    candidate_hard: jax.Array
    candidate_soft: jax.Array
    intensity_hard: jax.Array
    intensity_soft: jax.Array
    proposed_seed_hard: jax.Array
    seed_hard: jax.Array
    seed_soft: jax.Array
    nucleus_hard: jax.Array
    nucleus_soft: jax.Array
    truncated_seed_hard: jax.Array
    seed_orientation: jax.Array
    eta_hard: jax.Array
    eta_soft: jax.Array
    new_episode: jax.Array


def _soft_liquid(q, config=DEFAULT_CONFIG):
    return jax.nn.sigmoid((config.liquid_q_max - q) / config.tau_q)


def _shift_no_wrap(values, offset, fill_value):
    dz, dy, dx = offset
    nz, ny, nx = values.shape[:3]
    padding = ((2, 2), (2, 2), (2, 2)) + ((0, 0),) * (values.ndim - 3)
    padded = np.pad(values, padding, constant_values=fill_value)
    trailing = (slice(None),) * (values.ndim - 3)
    return padded[
        (slice(2 - dz, 2 - dz + nz),
         slice(2 - dy, 2 - dy + ny),
         slice(2 - dx, 2 - dx + nx)) + trailing
    ]


def suppress_overlapping_seeds_with_offsets(
    proposed_seed_mark, priority, grid_shape, conflict_offsets
):
    proposed = np.reshape(proposed_seed_mark, grid_shape)
    priority = np.reshape(priority, grid_shape)
    linear_index = np.reshape(np.arange(proposed.size, dtype=np.int32), grid_shape)
    active_priority = np.where(proposed, priority, -np.inf)
    active_index = np.where(proposed, linear_index, -np.ones_like(linear_index))
    survives = proposed
    for offset in conflict_offsets:
        other_priority = _shift_no_wrap(active_priority, offset, -np.inf)
        other_index = _shift_no_wrap(active_index, offset, -1)
        wins_tie = (priority == other_priority) & (linear_index >= other_index)
        survives = survives & ((priority > other_priority) | wins_tie)
    return np.reshape(survives, (-1,))


def expand_seed_kernel_offsets(
    eta, seed_mark, seed_oris, melted_any, nucleus_any, grid_shape, kernel_offsets
):
    seed_grid = np.reshape(seed_mark, grid_shape)
    ori_grid = np.reshape(seed_oris, grid_shape)
    eligible_grid = np.reshape(melted_any & (~nucleus_any), grid_shape)
    current_ori_grid = np.reshape(np.argmax(eta, axis=1), grid_shape)
    kernel_grid = np.zeros(grid_shape, dtype=bool)
    assigned_ori_grid = current_ori_grid
    kernel_size_at_seed = np.zeros(grid_shape, dtype=np.int32)
    for offset in kernel_offsets:
        shifted_seed = _shift_no_wrap(seed_grid, offset, False)
        shifted_ori = _shift_no_wrap(ori_grid, offset, 0)
        assigned_here = shifted_seed & eligible_grid
        kernel_grid = kernel_grid | assigned_here
        assigned_ori_grid = np.where(assigned_here, shifted_ori, assigned_ori_grid)
        kernel_size_at_seed = kernel_size_at_seed + _shift_no_wrap(
            assigned_here.astype(np.int32),
            tuple(-component for component in offset),
            0,
        )
    truncated_seed = seed_grid & (kernel_size_at_seed < len(kernel_offsets))
    kernel_mark = np.reshape(kernel_grid, (-1,))
    eta_kernel = jax.nn.one_hot(
        np.reshape(assigned_ori_grid, (-1)), eta.shape[1], dtype=eta.dtype
    )
    eta_next = np.where(kernel_mark[:, None], eta_kernel, eta)
    return eta_next, kernel_mark, np.reshape(truncated_seed, (-1,))


def suppress_soft_seeds_with_offsets(
    seed_event_soft, priority, grid_shape, conflict_offsets, kernel_config
):
    event_grid = np.reshape(seed_event_soft, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    score_grid = event_grid * np.exp(priority_grid / kernel_config.tau_priority)
    score_sum = np.zeros(grid_shape, dtype=score_grid.dtype)
    for offset in conflict_offsets:
        score_sum = score_sum + _shift_no_wrap(score_grid, offset, 0.0)
    keep_weight = score_grid / (score_sum + kernel_config.eps_probability)
    return np.reshape(event_grid * keep_weight, (-1,))


def expand_soft_nucleus_offsets(
    seed_soft,
    orientation_onehot,
    melted_soft,
    nucleus_occupancy_soft,
    grid_shape,
    kernel_offsets,
    kernel_config,
):
    num_oris = orientation_onehot.shape[1]
    seed_oriented = np.reshape(
        seed_soft[:, None] * orientation_onehot,
        tuple(grid_shape) + (num_oris,),
    )
    contribution = np.zeros_like(seed_oriented)
    for offset in kernel_offsets:
        contribution = contribution + _shift_no_wrap(seed_oriented, offset, 0.0)
    eligible = np.reshape(
        melted_soft * (1.0 - nucleus_occupancy_soft), tuple(grid_shape)
    )
    contribution = np.reshape(
        contribution * eligible[..., None], (-1, num_oris)
    )
    contribution_sum = np.sum(contribution, axis=1)
    nucleus_soft = -np.expm1(-kernel_config.nucleus_strength * contribution_sum)
    orientation_soft = contribution / (
        contribution_sum[:, None] + kernel_config.eps_orientation
    )
    return nucleus_soft, orientation_soft


def initial_yang2021_kernel7_carry(
    y0,
    T_init,
    seed=0,
    num_oris=None,
    config=DEFAULT_CONFIG,
):
    cells = y0.shape[0]
    num_oris = y0.shape[1] if num_oris is None else int(num_oris)
    if num_oris != y0.shape[1] or num_oris < 2:
        raise ValueError("num_oris must equal y0.shape[1] and be at least two")
    T0 = np.reshape(T_init, (-1,))
    if T0.shape[0] != cells:
        raise ValueError("T_init and y0 must have the same number of cells")

    dtype = y0.dtype
    q0 = np.sum(y0**2, axis=1)
    liquid0 = q0 <= config.liquid_q_max
    liquid_soft0 = _soft_liquid(q0, config)
    zeros = np.zeros((cells,), dtype=dtype)
    false = np.zeros((cells,), dtype=bool)
    minus_one = -np.ones((cells,), dtype=np.int32)
    key_threshold, key_orientation, key_priority, key_next = jax.random.split(
        jax.random.PRNGKey(seed), 4
    )
    threshold = jax.random.exponential(key_threshold, (cells,), dtype=dtype)
    raw_orientation = jax.random.randint(
        key_orientation, (cells,), 0, num_oris - 1, dtype=np.int32
    )
    priority = jax.random.uniform(key_priority, (cells,), dtype=dtype)
    return Yang2021Kernel7Carry(
        eta=y0,
        T_prev=T0,
        rng_key=key_next,
        episode_ready=false,
        liquid_prev=liquid0,
        current_threshold=threshold,
        current_raw_orientation=raw_orientation,
        current_priority=priority,
        hazard_hard=zeros,
        hazard_soft=zeros,
        activation_soft_prev=hazard_activation(-threshold, config),
        melted_any_hard=liquid0,
        melted_occupancy_soft=liquid_soft0,
        seed_any_hard=false,
        nucleus_any_hard=false,
        truncated_seed_any_hard=false,
        nucleus_occupancy_soft=zeros,
        event_count=np.zeros((cells,), dtype=np.int32),
        first_event_step=minus_one,
        first_event_orientation=minus_one,
        q_last=q0,
        candidate_hard_last=false,
        candidate_soft_last=zeros,
        proposed_seed_hard_last=false,
        seed_hard_last=false,
        seed_soft_last=zeros,
        nucleus_hard_last=false,
        nucleus_soft_last=zeros,
    )


def apply_yang2021_kernel7_nucleation(
    eta_ac,
    T_crt,
    carry,
    nc_args,
    num_oris,
    grid_shape,
    step,
    config=DEFAULT_CONFIG,
    kernel_config=DEFAULT_DIFF_NUCLEATION_CONFIG,
    rate_scale=None,
    kernel_offsets=KERNEL_OFFSETS,
    conflict_offsets=CONFLICT_OFFSETS,
):
    """Apply one hard-forward, soft-backward Yang2021 7-cell update."""
    T_crt = np.reshape(T_crt, (-1,))
    q = np.sum(eta_ac**2, axis=1)
    liquid_hard = q <= config.liquid_q_max
    liquid_soft = _soft_liquid(q, config)
    new_episode = liquid_hard & (~carry.liquid_prev)

    key_threshold, key_orientation, key_priority, key_next = jax.random.split(
        carry.rng_key, 4
    )
    threshold_draw = jax.random.exponential(
        key_threshold, q.shape, dtype=eta_ac.dtype
    )
    raw_orientation_draw = jax.random.randint(
        key_orientation, q.shape, 0, int(num_oris) - 1, dtype=np.int32
    )
    priority_draw = jax.random.uniform(key_priority, q.shape, dtype=eta_ac.dtype)
    current_threshold = np.where(
        new_episode, threshold_draw, carry.current_threshold
    )
    current_raw_orientation = np.where(
        new_episode, raw_orientation_draw, carry.current_raw_orientation
    )
    current_priority = np.where(
        new_episode, priority_draw, carry.current_priority
    )
    episode_ready = np.where(new_episode, True, carry.episode_ready)

    local_orientation = np.argmax(eta_ac, axis=1).astype(np.int32)
    seed_orientation = current_raw_orientation + (
        current_raw_orientation >= local_orientation
    ).astype(np.int32)
    orientation_onehot = jax.nn.one_hot(
        seed_orientation, int(num_oris), dtype=eta_ac.dtype
    )

    melted_any_hard = carry.melted_any_hard | liquid_hard
    melted_occupancy_soft = smooth_or(
        carry.melted_occupancy_soft, liquid_soft
    )
    hazard_hard_prev = np.where(new_episode, 0.0, carry.hazard_hard)
    hazard_soft_prev = np.where(new_episode, 0.0, carry.hazard_soft)
    activation_soft_prev = np.where(
        new_episode,
        hazard_activation(-current_threshold, config),
        carry.activation_soft_prev,
    )

    (
        _,
        _,
        _,
        _,
        candidate_hard,
        candidate_soft,
    ) = interface_gates(q, episode_ready, T_crt, nc_args["Tl"], config)
    candidate_hard = candidate_hard & (~carry.nucleus_any_hard)
    candidate_soft = candidate_soft * (1.0 - carry.nucleus_occupancy_soft)
    intensity_hard, intensity_soft = yang2021_nucleation_intensity(
        T_crt, nc_args, config, rate_scale
    )
    intensity_hard = jax.lax.stop_gradient(intensity_hard)

    hazard_hard = jax.lax.stop_gradient(
        hazard_hard_prev + candidate_hard.astype(eta_ac.dtype) * intensity_hard
    )
    proposed_seed_hard = (
        candidate_hard
        & (hazard_hard_prev < current_threshold)
        & (hazard_hard >= current_threshold)
    )
    seed_hard = suppress_overlapping_seeds_with_offsets(
        proposed_seed_hard, current_priority, grid_shape, conflict_offsets
    )

    hazard_soft = hazard_soft_prev + candidate_soft * intensity_soft
    activation_soft_raw = hazard_activation(
        hazard_soft - current_threshold, config
    )
    activation_soft = np.where(
        episode_ready, activation_soft_raw, activation_soft_prev
    )
    seed_event_soft = np.maximum(activation_soft - activation_soft_prev, 0.0)
    seed_soft = suppress_soft_seeds_with_offsets(
        seed_event_soft,
        current_priority,
        grid_shape,
        conflict_offsets,
        kernel_config,
    )

    eta_hard, nucleus_hard, truncated_seed_hard = expand_seed_kernel_offsets(
        eta_ac,
        seed_hard,
        seed_orientation,
        melted_any_hard,
        carry.nucleus_any_hard,
        grid_shape,
        kernel_offsets,
    )
    eta_hard = jax.lax.stop_gradient(eta_hard)
    nucleus_any_hard = carry.nucleus_any_hard | nucleus_hard
    seed_any_hard = carry.seed_any_hard | seed_hard
    truncated_seed_any_hard = (
        carry.truncated_seed_any_hard | truncated_seed_hard
    )

    nucleus_soft, orientation_soft = expand_soft_nucleus_offsets(
        seed_soft,
        orientation_onehot,
        melted_occupancy_soft,
        carry.nucleus_occupancy_soft,
        grid_shape,
        kernel_offsets,
        kernel_config,
    )
    eta_soft = (
        (1.0 - nucleus_soft[:, None]) * eta_ac
        + nucleus_soft[:, None] * orientation_soft
    )
    eta_next = eta_soft + jax.lax.stop_gradient(eta_hard - eta_soft)
    nucleus_occupancy_soft = smooth_or(
        carry.nucleus_occupancy_soft, nucleus_soft
    )

    event_count = carry.event_count + seed_hard.astype(np.int32)
    first = seed_hard & (carry.event_count == 0)
    first_event_step = np.where(first, step, carry.first_event_step)
    first_event_orientation = np.where(
        first, seed_orientation, carry.first_event_orientation
    )
    solidified = q >= config.solid_q_min
    episode_ready_next = (
        episode_ready & (~proposed_seed_hard) & (~solidified)
    )

    carry_next = Yang2021Kernel7Carry(
        eta=eta_next,
        T_prev=T_crt,
        rng_key=key_next,
        episode_ready=episode_ready_next,
        liquid_prev=liquid_hard,
        current_threshold=current_threshold,
        current_raw_orientation=current_raw_orientation,
        current_priority=current_priority,
        hazard_hard=hazard_hard,
        hazard_soft=hazard_soft,
        activation_soft_prev=activation_soft,
        melted_any_hard=melted_any_hard,
        melted_occupancy_soft=melted_occupancy_soft,
        seed_any_hard=seed_any_hard,
        nucleus_any_hard=nucleus_any_hard,
        truncated_seed_any_hard=truncated_seed_any_hard,
        nucleus_occupancy_soft=nucleus_occupancy_soft,
        event_count=event_count,
        first_event_step=first_event_step,
        first_event_orientation=first_event_orientation,
        q_last=q,
        candidate_hard_last=candidate_hard,
        candidate_soft_last=candidate_soft,
        proposed_seed_hard_last=proposed_seed_hard,
        seed_hard_last=seed_hard,
        seed_soft_last=seed_soft,
        nucleus_hard_last=nucleus_hard,
        nucleus_soft_last=nucleus_soft,
    )
    diagnostics = Yang2021Kernel7Diagnostics(
        q=q,
        liquid_hard=liquid_hard,
        liquid_soft=liquid_soft,
        candidate_hard=candidate_hard,
        candidate_soft=candidate_soft,
        intensity_hard=intensity_hard,
        intensity_soft=intensity_soft,
        proposed_seed_hard=proposed_seed_hard,
        seed_hard=seed_hard,
        seed_soft=seed_soft,
        nucleus_hard=nucleus_hard,
        nucleus_soft=nucleus_soft,
        truncated_seed_hard=truncated_seed_hard,
        seed_orientation=seed_orientation,
        eta_hard=eta_hard,
        eta_soft=eta_soft,
        new_episode=new_episode,
    )
    return carry_next, diagnostics


def make_yang2021_kernel7_advance(
    get_T_step,
    rhs_with_T,
    inputs,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    config=DEFAULT_CONFIG,
    kernel_config=DEFAULT_DIFF_NUCLEATION_CONFIG,
    rate_scale=None,
    kernel_offsets=KERNEL_OFFSETS,
    conflict_offsets=CONFLICT_OFFSETS,
):
    def advance(carry, step_id):
        T_crt = get_T_step(step_id + 1, inputs)
        eta_ac = carry.eta + dt * rhs_with_T(
            carry.eta, carry.T_prev[:, None], inputs
        )
        return apply_yang2021_kernel7_nucleation(
            eta_ac,
            T_crt,
            carry,
            nc_args,
            num_oris,
            grid_shape,
            step_id + 1,
            config,
            kernel_config,
            rate_scale,
            kernel_offsets,
            conflict_offsets,
        )

    return advance


def _sqrt_chunk(n_steps):
    return next(
        (value for value in range(int(n_steps**0.5), 0, -1)
         if n_steps % value == 0),
        1,
    )


def make_yang2021_kernel7_forward(
    y0,
    get_T_step,
    rhs_with_T,
    n_steps,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    chunk=None,
    config=DEFAULT_CONFIG,
    kernel_config=DEFAULT_DIFF_NUCLEATION_CONFIG,
    seed=0,
    kernel_offsets=KERNEL_OFFSETS,
    conflict_offsets=CONFLICT_OFFSETS,
):
    """Build ``simulate(inputs) -> eta_final`` with hard values and soft gradients."""
    n_steps = int(n_steps)
    chunk = _sqrt_chunk(n_steps) if chunk is None else int(chunk)

    def simulate(inputs):
        carry0 = initial_yang2021_kernel7_carry(
            y0,
            get_T_step(0, inputs),
            seed=seed,
            num_oris=num_oris,
            config=config,
        )
        advance = make_yang2021_kernel7_advance(
            get_T_step,
            rhs_with_T,
            inputs,
            dt,
            nc_args,
            num_oris,
            grid_shape,
            config,
            kernel_config,
            config.rate_scale,
            kernel_offsets,
            conflict_offsets,
        )

        def step(carry, step_id):
            return advance(carry, step_id)[0]

        return remat_scan(step, carry0, n_steps, chunk).eta

    return simulate


def _step_statistics(diagnostics):
    return np.asarray(
        [
            np.sum(diagnostics.candidate_hard),
            np.sum(diagnostics.proposed_seed_hard),
            np.sum(diagnostics.seed_hard),
            np.sum(diagnostics.proposed_seed_hard)
            - np.sum(diagnostics.seed_hard),
            np.sum(diagnostics.truncated_seed_hard),
            np.sum(diagnostics.nucleus_hard),
            np.sum(diagnostics.candidate_soft),
            np.sum(diagnostics.seed_soft),
            np.sum(diagnostics.nucleus_soft),
            np.sum(diagnostics.new_episode),
        ],
        dtype=np.float32,
    )


def _capture_stage(carry, interval_seed, interval_nucleus, step):
    (
        orientation_ids,
        seed_any,
        nucleus_any,
        truncated_any,
        melted_any,
        interval_seed,
        interval_nucleus,
    ) = jax.device_get(
        (
            np.argmax(carry.eta, axis=1).astype(np.int32),
            carry.seed_any_hard,
            carry.nucleus_any_hard,
            carry.truncated_seed_any_hard,
            carry.melted_any_hard,
            interval_seed,
            interval_nucleus,
        )
    )
    return {
        "step": int(step),
        "orientation_ids": onp.asarray(orientation_ids),
        "seed_any": onp.asarray(seed_any),
        "nucleus_any": onp.asarray(nucleus_any),
        "truncated_seed_any": onp.asarray(truncated_any),
        "melted_any": onp.asarray(melted_any),
        "interval_seed": onp.asarray(interval_seed),
        "interval_nucleus": onp.asarray(interval_nucleus),
        "seed_count": int(onp.asarray(seed_any).sum()),
        "nucleus_count": int(onp.asarray(nucleus_any).sum()),
        "truncated_seed_count": int(onp.asarray(truncated_any).sum()),
        "interval_seed_count": int(onp.asarray(interval_seed).sum()),
        "interval_nucleus_count": int(onp.asarray(interval_nucleus).sum()),
        "melted_count": int(onp.asarray(melted_any).sum()),
    }


def _scatter_projection(ax, mask, horizontal_size, vertical_size, **kwargs):
    vertical, horizontal = onp.nonzero(mask)
    if horizontal.size == 0:
        return
    ax.scatter(
        (horizontal + 0.5) * horizontal_size / mask.shape[1],
        (vertical + 0.5) * vertical_size / mask.shape[0],
        **kwargs,
    )


def _render_yang2021_kernel7_sites(
    records, grid_shape, out_path, kernel_name="7-cell cross"
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    selected = (records[0], records[1], records[-1])
    cyan = "#35e6ef"
    magenta = "#d400ff"
    fig, axes = plt.subplots(
        2, 3, figsize=(16.5, 8.2), constrained_layout=True
    )
    for column, record in enumerate(selected):
        melted = record["melted_any"].reshape(nz, ny, nx)
        nucleus = record["nucleus_any"].reshape(nz, ny, nx)
        seeds = record["seed_any"].reshape(nz, ny, nx)

        top_melted = melted.any(axis=0)
        top_nucleus = nucleus.any(axis=0)
        top_seeds = seeds.any(axis=0)
        ax = axes[0, column]
        ax.imshow(
            top_melted,
            origin="lower",
            extent=(0.0, ex2.L, 0.0, ex2.W),
            cmap=matplotlib.colors.ListedColormap(["white", cyan]),
            interpolation="nearest",
            aspect="equal",
            vmin=0,
            vmax=1,
        )
        ax.imshow(
            onp.ma.masked_where(~top_nucleus, top_nucleus),
            origin="lower",
            extent=(0.0, ex2.L, 0.0, ex2.W),
            cmap=matplotlib.colors.ListedColormap([magenta]),
            interpolation="nearest",
            aspect="equal",
            vmin=0,
            vmax=1,
            alpha=0.8,
        )
        _scatter_projection(
            ax, top_seeds, ex2.L, ex2.W,
            s=5.0, c="black", marker="o", linewidths=0,
        )
        ax.set_title(
            f"step {record['step']}\nseeds={record['seed_count']}, "
            f"assigned nucleus cells={record['nucleus_count']}",
            fontsize=9,
        )
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")

        side_melted = melted.any(axis=1)
        side_nucleus = nucleus.any(axis=1)
        side_seeds = seeds.any(axis=1)
        ax = axes[1, column]
        ax.imshow(
            side_melted,
            origin="lower",
            extent=(0.0, ex2.L, 0.0, ex2.H),
            cmap=matplotlib.colors.ListedColormap(["white", cyan]),
            interpolation="nearest",
            aspect="auto",
            vmin=0,
            vmax=1,
        )
        ax.imshow(
            onp.ma.masked_where(~side_nucleus, side_nucleus),
            origin="lower",
            extent=(0.0, ex2.L, 0.0, ex2.H),
            cmap=matplotlib.colors.ListedColormap([magenta]),
            interpolation="nearest",
            aspect="auto",
            vmin=0,
            vmax=1,
            alpha=0.8,
        )
        _scatter_projection(
            ax, side_seeds, ex2.L, ex2.H,
            s=5.0, c="black", marker="o", linewidths=0,
        )
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("z (mm)")

    fig.suptitle(
        f"Yang2021 {kernel_name} nucleation: cyan=ever liquid, "
        "magenta=assigned nucleus cells, black=seed centers",
        fontsize=14,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _render_final_ipf(record, colors, grid_shape, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nz, ny, nx = grid_shape
    ids = onp.asarray(record["orientation_ids"]).reshape(nz, ny, nx)
    ycut = 47 if ny > 47 else ny // 2
    xmid = nx // 2
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
    axes[0].imshow(
        colors[ids[:, ycut, :]],
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=(0.0, ex2.L, 0.0, ex2.H),
    )
    axes[0].set_title(
        f"longitudinal x-z section at y-index {ycut}\n"
        f"y={(ycut + 0.5) * ex2.W / ny:.3f} mm"
    )
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("z (mm)")
    axes[1].imshow(
        colors[ids[:, :, xmid]],
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=(0.0, ex2.W, 0.0, ex2.H),
    )
    axes[1].set_title(
        f"transverse y-z section at x-index {xmid}\n"
        f"x={(xmid + 0.5) * ex2.L / nx:.3f} mm"
    )
    axes[1].set_xlabel("y (mm)")
    axes[1].set_ylabel("z (mm)")
    fig.suptitle(f"{title}: final microstructure IPF-z", fontsize=14)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _default_stage_steps(n_steps):
    if n_steps < 4:
        raise ValueError("n_steps must be at least four to render four stages")
    if n_steps == ex2.N_STEPS:
        return DEFAULT_STAGE_STEPS
    return tuple(
        sorted({
            max(1, n_steps // 7),
            max(2, 3 * n_steps // 7),
            max(3, 6 * n_steps // 7),
            n_steps,
        })
    )


def _reserve_outputs(out_dir, overwrite, output_prefix="yang2021_kernel7"):
    paths = {
        "report": out_dir / "reports" / f"{output_prefix}_report.json",
        "numpy": out_dir / "numpy" / f"{output_prefix}_forward.npz",
        "final_ipf": out_dir / "figures" / f"{output_prefix}_final_ipf.png",
        "yang2021_style": (
            out_dir / "figures" / f"{output_prefix}_nucleation_sites_yang2021_style.png"
        ),
    }
    if not overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing:
            raise FileExistsError("refusing to overwrite: " + ", ".join(existing))
    for folder in ("reports", "numpy", "figures"):
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
    return paths


def run_forward(
    scale="full",
    n_steps=ex2.N_STEPS,
    seed=0,
    rate_scale=0.01,
    stage_steps=None,
    out_dir=DEFAULT_OUT_DIR,
    overwrite=False,
    kernel_offsets=KERNEL_OFFSETS,
    conflict_offsets=CONFLICT_OFFSETS,
    kernel_name="7-cell cross",
    output_prefix="yang2021_kernel7",
):
    """Run one forward simulation and save numerical and visual diagnostics."""
    n_steps = int(n_steps)
    stage_steps = (
        _default_stage_steps(n_steps)
        if stage_steps is None
        else tuple(int(value) for value in stage_steps)
    )
    if len(stage_steps) != 4 or tuple(sorted(stage_steps)) != stage_steps:
        raise ValueError("stage_steps must contain four strictly increasing steps")
    if stage_steps[-1] != n_steps:
        raise ValueError("the last stage step must equal n_steps")
    out_dir = Path(out_dir)
    paths = _reserve_outputs(out_dir, overwrite, output_prefix)

    poly, _, y0, get_T_step, rhs_with_T, nc_args, grid_shape = _build_ex2(
        scale, n_steps
    )
    config = DEFAULT_CONFIG._replace(
        candidate_mode="adapted", rate_scale=float(rate_scale)
    )
    kernel_config = DEFAULT_DIFF_NUCLEATION_CONFIG
    power = ex2.P_ground_truth(np.arange(n_steps + 1) * ex2.DT)
    carry = initial_yang2021_kernel7_carry(
        y0, get_T_step(0, power), seed, y0.shape[1], config
    )
    advance = make_yang2021_kernel7_advance(
        get_T_step,
        rhs_with_T,
        power,
        ex2.DT,
        nc_args,
        y0.shape[1],
        grid_shape,
        config,
        kernel_config,
        rate_scale,
        kernel_offsets,
        conflict_offsets,
    )

    @jax.jit
    def step(carry_state, step_id):
        carry_next, diagnostics = advance(carry_state, step_id)
        return (
            carry_next,
            diagnostics.seed_hard,
            diagnostics.nucleus_hard,
            _step_statistics(diagnostics),
        )

    interval_seed = np.zeros((y0.shape[0],), dtype=bool)
    interval_nucleus = np.zeros((y0.shape[0],), dtype=bool)
    records = []
    statistics = []
    start = time.time()
    print(
        f"Yang2021 {kernel_name} hard-forward/soft-backward: scale={scale} "
        f"grid={grid_shape} cells={y0.shape[0]} steps={n_steps} "
        f"seed={seed} rate_scale={rate_scale}",
        flush=True,
    )
    for step_id in range(n_steps):
        carry, seed_step, nucleus_step, stats = step(
            carry, np.asarray(step_id, dtype=np.int32)
        )
        interval_seed = interval_seed | seed_step
        interval_nucleus = interval_nucleus | nucleus_step
        statistics.append(stats)
        step_number = step_id + 1
        if step_number in stage_steps:
            carry.eta.block_until_ready()
            record = _capture_stage(
                carry, interval_seed, interval_nucleus, step_number
            )
            records.append(record)
            print(
                f"stage={step_number} seeds={record['seed_count']} "
                f"nucleus_cells={record['nucleus_count']} "
                f"truncated={record['truncated_seed_count']} "
                f"elapsed={time.time() - start:.2f}s",
                flush=True,
            )
            interval_seed = np.zeros_like(interval_seed)
            interval_nucleus = np.zeros_like(interval_nucleus)
    elapsed = time.time() - start
    stats = onp.asarray(jax.device_get(np.stack(statistics)), dtype=onp.float32)

    (
        eta_final,
        melted_any,
        seed_any,
        nucleus_any,
        truncated_any,
        first_step,
        first_orientation,
        event_count,
    ) = jax.device_get(
        (
            carry.eta,
            carry.melted_any_hard,
            carry.seed_any_hard,
            carry.nucleus_any_hard,
            carry.truncated_seed_any_hard,
            carry.first_event_step,
            carry.first_event_orientation,
            carry.event_count,
        )
    )
    eta_final = onp.asarray(eta_final)
    q_final = onp.sum(eta_final**2, axis=1)
    final_orientation = eta_final.argmax(axis=1).astype(onp.int16)
    first_orientation = onp.asarray(first_orientation)
    safe_orientation = onp.maximum(first_orientation, 0)
    assigned_amplitude = eta_final[onp.arange(eta_final.shape[0]), safe_orientation]
    assigned_amplitude = onp.where(onp.asarray(seed_any), assigned_amplitude, onp.nan)
    seed_survives_local = onp.asarray(seed_any) & (
        final_orientation == first_orientation
    )
    onp.savez_compressed(
        paths["numpy"],
        final_orientation=final_orientation,
        q=onp.asarray(q_final, dtype=onp.float32),
        melted_any=onp.asarray(melted_any, dtype=onp.uint8),
        seed_any=onp.asarray(seed_any, dtype=onp.uint8),
        nucleus_any=onp.asarray(nucleus_any, dtype=onp.uint8),
        truncated_seed_any=onp.asarray(truncated_any, dtype=onp.uint8),
        first_nucleation_step=onp.asarray(first_step, dtype=onp.int32),
        first_nucleation_orientation=first_orientation.astype(onp.int16),
        nucleation_count=onp.asarray(event_count, dtype=onp.int16),
        assigned_orientation_final_amplitude=assigned_amplitude.astype(onp.float32),
        seed_survives_local=seed_survives_local.astype(onp.uint8),
        step_statistics=stats,
    )

    colors = onp.clip(onp.asarray(poly.unique_oris_rgb[2]), 0.0, 1.0)
    _render_final_ipf(
        records[-1],
        colors,
        grid_shape,
        str(paths["final_ipf"]),
        f"Yang2021 {kernel_name} ST, rate scale={rate_scale:g}",
    )
    _render_yang2021_kernel7_sites(
        records, grid_shape, str(paths["yang2021_style"]), kernel_name
    )

    stat_names = (
        "candidate_hard",
        "proposed_seed_hard",
        "accepted_seed_hard",
        "conflict_rejected_seed_hard",
        "truncated_seed_hard",
        "new_nucleus_cells_hard",
        "candidate_soft_mass",
        "seed_soft_mass",
        "nucleus_soft_mass",
        "new_episode",
    )
    report = {
        "model": f"Yang2021 {kernel_name} hard-forward/soft-backward nucleation",
        "scale": scale,
        "grid_shape": list(grid_shape),
        "n_steps": n_steps,
        "seed": int(seed),
        "rate_scale": float(rate_scale),
        "config": config._asdict(),
        "kernel_config": kernel_config._asdict(),
        "kernel": kernel_name,
        "kernel_cell_count": len(kernel_offsets),
        "kernel_offsets": [list(offset) for offset in kernel_offsets],
        "kernel_eligibility": "ever-liquid and not previously occupied",
        "elapsed_seconds": float(elapsed),
        "totals": {
            name: float(stats[:, index].sum())
            for index, name in enumerate(stat_names)
        },
        "final": {
            "melted_cells": int(onp.asarray(melted_any).sum()),
            "seed_centers": int(onp.asarray(seed_any).sum()),
            "nucleus_cells": int(onp.asarray(nucleus_any).sum()),
            "truncated_seed_centers": int(onp.asarray(truncated_any).sum()),
            "locally_surviving_seed_centers": int(seed_survives_local.sum()),
        },
        "stages": [
            {
                key: value
                for key, value in record.items()
                if not isinstance(value, onp.ndarray)
            }
            for record in records
        ],
        "outputs": {key: str(path) for key, path in paths.items()},
    }
    paths["report"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved report {paths['report']}", flush=True)
    print(f"saved numpy {paths['numpy']}", flush=True)
    print(f"saved figures in {paths['final_ipf'].parent}", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=tuple(ex2.SCALES), default="full")
    parser.add_argument("--n-steps", type=int, default=ex2.N_STEPS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate-scale", type=float, default=0.01)
    parser.add_argument("--stage-steps", type=int, nargs=4, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    ns = parser.parse_args()
    if ns.n_steps < 4:
        parser.error("--n-steps must be at least four")
    if ns.rate_scale <= 0.0:
        parser.error("--rate-scale must be positive")
    return ns


def main():
    ns = parse_args()
    run_forward(
        scale=ns.scale,
        n_steps=ns.n_steps,
        seed=ns.seed,
        rate_scale=ns.rate_scale,
        stage_steps=ns.stage_steps,
        out_dir=ns.out_dir,
        overwrite=ns.overwrite,
    )


if __name__ == "__main__":
    main()
