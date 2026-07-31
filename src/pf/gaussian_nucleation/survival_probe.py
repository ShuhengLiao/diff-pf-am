"""Diagnose why Gaussian nuclei disappear without changing implantation code."""
import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.allen_cahn import make_get_T
from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.ambbench_case0 import (
    DT,
    L,
    N_STEPS,
    POWER,
    T_AMBIENT,
    THERMAL_PARAMETERS,
    TOTAL_TIME,
    VELOCITY,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.config import (
    GaussianModelConfig,
    GaussianModelParameters,
)


PROBE_GRID_SHAPE = (21, 21, 21)
PROBE_SPACING_MM = 0.002
PROBE_ORIENTATIONS = 2
ISOTHERMAL_TEMPERATURES_K = (
    1500.0,
    1520.0,
    1530.0,
    1535.0,
    1539.0,
    1540.0,
    1550.0,
    1597.0,
)
ISOTHERMAL_RADII_CELLS = (0.0, 1.0, 2.0, 3.0, 4.0)
SCALE_SPACINGS_MM = (0.001, 0.0015, 0.002, 0.0025)
SCALE_RADII_MM = (0.004, 0.006, 0.008)
STEPS_PER_BLOCK = 100
ISOTHERMAL_BLOCKS = 12
TRACE_SITE_COUNT = 21
VISIBLE_AMPLITUDE_SQUARED = 0.5
REFERENCE_SAFE_TEMPERATURE_K = 1530.0
FRONT_GRID_SHAPE = (15, 15, 31)
FRONT_TEMPERATURES_K = (1500.0, 1520.0, 1530.0)
FRONT_PATCH_WIDTHS = (1, 3, 5)
FRONT_BLOCKS = 20


def phase_interpolation(temperature_K, melting_temperature_K):
    temperature_K = np.asarray(temperature_K, dtype=np.float64)
    return 0.5 * (
        1.0
        - np.tanh(
            100.0 * (temperature_K / float(melting_temperature_K) - 1.0)
        )
    )


def local_stability_temperature(melting_temperature_K):
    """Return where eta=0 changes from locally stable to locally unstable."""
    zeta_threshold = 1.0 - 1.0 / np.sqrt(2.0)
    tanh_value = 1.0 - 2.0 * zeta_threshold
    return float(
        melting_temperature_K
        * (1.0 + np.arctanh(tanh_value) / 100.0)
    )


def equilibrium_amplitude(temperature_K, melting_temperature_K):
    """Nonzero single-orientation local minimum, or zero when absent."""
    zeta = phase_interpolation(temperature_K, melting_temperature_K)
    squared = 1.0 - 2.0 * (1.0 - zeta) ** 2
    return np.sqrt(np.maximum(squared, 0.0))


def interface_length_mm(parameters):
    return float(np.sqrt(float(parameters.kappa_g) / float(parameters.m_g)))


def radial_distance(grid_shape, spacing_mm):
    axes = [
        (np.arange(size, dtype=np.float32) - (size - 1) / 2.0)
        * float(spacing_mm)
        for size in grid_shape
    ]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    return np.sqrt(z**2 + y**2 + x**2)


def radial_nucleus(
    grid_shape,
    spacing_mm,
    radius_mm,
    profile,
    width_mm,
):
    distance = radial_distance(grid_shape, spacing_mm)
    if profile == "single_cell":
        amplitude = np.zeros(grid_shape, dtype=np.float32)
        center = tuple((np.asarray(grid_shape) - 1) // 2)
        amplitude[center] = 1.0
        return amplitude
    if profile == "hard":
        tolerance = float(spacing_mm) * 1e-6
        return (
            distance <= float(radius_mm) + tolerance
        ).astype(np.float32)
    if profile == "diffuse":
        return (
            0.5
            * (
                1.0
                - np.tanh(
                    (distance - float(radius_mm))
                    / (np.sqrt(2.0) * float(width_mm))
                )
            )
        ).astype(np.float32)
    raise ValueError("profile must be 'single_cell', 'hard', or 'diffuse'")


def probe_config(
    grid_shape=PROBE_GRID_SHAPE,
    spacing_mm=PROBE_SPACING_MM,
    melting_temperature_K=1533.0,
):
    config = GaussianModelConfig(
        grid_shape=tuple(grid_shape),
        spacing=(float(spacing_mm),) * 3,
        dt=DT,
        num_orientations=PROBE_ORIENTATIONS,
        anisotropy_epsilon=1.0,
    )
    return config._replace(
        material=config.material._replace(
            melting_temperature=float(melting_temperature_K)
        )
    )


def _initial_eta(amplitudes):
    amplitudes = np.asarray(amplitudes, dtype=np.float32)
    batch = amplitudes.shape[0]
    cells = int(np.prod(amplitudes.shape[1:]))
    eta = np.zeros((batch, cells, PROBE_ORIENTATIONS), dtype=np.float32)
    eta[:, :, 1] = amplitudes.reshape((batch, cells))
    return eta


def run_isothermal_batch(
    config,
    parameters,
    amplitudes,
    temperatures_K,
    blocks=ISOTHERMAL_BLOCKS,
    steps_per_block=STEPS_PER_BLOCK,
):
    """Evolve isolated nuclei and return blockwise mass and visibility."""
    eta0 = jnp.asarray(_initial_eta(amplitudes))
    temperatures = jnp.asarray(temperatures_K, dtype=eta0.dtype)
    cells = eta0.shape[1]
    center_index = cells // 2
    rhs = make_allen_cahn_rhs(config)

    def one_block(eta, _):
        def one_step(values, _):
            temperature = jnp.broadcast_to(
                temperatures[:, None], (values.shape[0], cells)
            )
            rate = jax.vmap(rhs, in_axes=(0, 0, None))(
                values, temperature, parameters
            )
            return values + config.dt * rate, None

        eta_next, _ = jax.lax.scan(
            one_step, eta, None, length=int(steps_per_block)
        )
        nucleus_q = eta_next[:, :, 1] ** 2
        metrics = jnp.stack(
            (
                jnp.sum(nucleus_q, axis=1),
                jnp.sum(
                    nucleus_q >= VISIBLE_AMPLITUDE_SQUARED, axis=1
                ),
                nucleus_q[:, center_index],
                jnp.max(nucleus_q, axis=1),
            ),
            axis=1,
        )
        return eta_next, metrics

    run = jax.jit(
        lambda: jax.lax.scan(
            one_block, eta0, None, length=int(blocks)
        )
    )
    final_eta, history = run()
    final_eta.block_until_ready()
    return np.asarray(final_eta), np.asarray(history)


def collect_isothermal_scan(parameters):
    config = probe_config()
    width_mm = interface_length_mm(parameters)
    amplitudes = []
    temperatures = []
    metadata = []
    for temperature_K in ISOTHERMAL_TEMPERATURES_K:
        amplitudes.append(
            radial_nucleus(
                config.grid_shape,
                PROBE_SPACING_MM,
                0.0,
                "single_cell",
                width_mm,
            )
        )
        temperatures.append(temperature_K)
        metadata.append((temperature_K, 0.0, "single_cell"))
        for radius_cells in ISOTHERMAL_RADII_CELLS[1:]:
            radius_mm = radius_cells * PROBE_SPACING_MM
            for profile in ("hard", "diffuse"):
                amplitudes.append(
                    radial_nucleus(
                        config.grid_shape,
                        PROBE_SPACING_MM,
                        radius_mm,
                        profile,
                        width_mm,
                    )
                )
                temperatures.append(temperature_K)
                metadata.append((temperature_K, radius_cells, profile))

    initial_eta = _initial_eta(np.stack(amplitudes))
    initial_mass = np.sum(initial_eta[:, :, 1] ** 2, axis=1)
    _, history = run_isothermal_batch(
        config,
        parameters,
        np.stack(amplitudes),
        np.asarray(temperatures, dtype=np.float32),
    )
    late_blocks = min(4, history.shape[0] - 1)
    elapsed_steps = late_blocks * STEPS_PER_BLOCK
    rows = []
    for index, (temperature_K, radius_cells, profile) in enumerate(metadata):
        final_mass = float(history[-1, index, 0])
        late_mass_change = float(
            history[-1, index, 0]
            - history[-1 - late_blocks, index, 0]
        )
        rows.append(
            {
                "temperature_K": float(temperature_K),
                "radius_cells": float(radius_cells),
                "radius_um": float(
                    radius_cells * PROBE_SPACING_MM * 1000.0
                ),
                "profile": profile,
                "initial_mass_cells": float(initial_mass[index]),
                "final_mass_cells": final_mass,
                "final_visible_cells": int(history[-1, index, 1]),
                "final_center_amplitude_squared": float(
                    history[-1, index, 2]
                ),
                "final_max_amplitude_squared": float(
                    history[-1, index, 3]
                ),
                "late_mass_change_cells": late_mass_change,
                "late_mass_rate_cells_per_ms": float(
                    late_mass_change
                    / (elapsed_steps * config.dt * 1000.0)
                ),
                "late_growing": bool(late_mass_change > 0.0),
            }
        )
    return rows, history


def collect_scale_scan(parameters):
    rows = []
    histories = {}
    width_mm = interface_length_mm(parameters)
    for spacing_mm in SCALE_SPACINGS_MM:
        half_width_mm = 0.020
        size = int(round(2.0 * half_width_mm / spacing_mm)) + 1
        if size % 2 == 0:
            size += 1
        config = probe_config(
            grid_shape=(size, size, size),
            spacing_mm=spacing_mm,
        )
        amplitudes = np.stack(
            [
                radial_nucleus(
                    config.grid_shape,
                    spacing_mm,
                    radius_mm,
                    "diffuse",
                    width_mm,
                )
                for radius_mm in SCALE_RADII_MM
            ]
        )
        _, history = run_isothermal_batch(
            config,
            parameters,
            amplitudes,
            np.full(
                (len(SCALE_RADII_MM),),
                REFERENCE_SAFE_TEMPERATURE_K,
                dtype=np.float32,
            ),
        )
        histories[f"{spacing_mm:.4f}"] = history
        late_blocks = min(4, history.shape[0] - 1)
        elapsed_steps = late_blocks * STEPS_PER_BLOCK
        for index, radius_mm in enumerate(SCALE_RADII_MM):
            late_mass_change = float(
                history[-1, index, 0]
                - history[-1 - late_blocks, index, 0]
            )
            cell_volume_um3 = (spacing_mm * 1000.0) ** 3
            late_mass_rate_cells_per_ms = float(
                late_mass_change
                / (elapsed_steps * config.dt * 1000.0)
            )
            rows.append(
                {
                    "spacing_um": float(spacing_mm * 1000.0),
                    "grid_size": size,
                    "interface_cells": float(width_mm / spacing_mm),
                    "radius_um": float(radius_mm * 1000.0),
                    "radius_cells": float(radius_mm / spacing_mm),
                    "temperature_K": REFERENCE_SAFE_TEMPERATURE_K,
                    "final_mass_cells": float(history[-1, index, 0]),
                    "final_mass_um3": float(
                        history[-1, index, 0] * cell_volume_um3
                    ),
                    "final_visible_cells": int(history[-1, index, 1]),
                    "late_mass_rate_cells_per_ms": (
                        late_mass_rate_cells_per_ms
                    ),
                    "late_mass_rate_um3_per_ms": float(
                        late_mass_rate_cells_per_ms * cell_volume_um3
                    ),
                    "late_growing": bool(late_mass_change > 0.0),
                }
            )
    return rows, histories


def collect_front_scan(parameters):
    """Test whether a small orientation patch survives on a planar front."""
    config = probe_config(grid_shape=FRONT_GRID_SHAPE)
    z, y, x = np.indices(config.grid_shape)
    interface_x = config.grid_shape[2] // 2
    center_z = config.grid_shape[0] // 2
    center_y = config.grid_shape[1] // 2
    initial = []
    temperatures = []
    metadata = []
    for temperature_K in FRONT_TEMPERATURES_K:
        for patch_width in FRONT_PATCH_WIDTHS:
            eta = np.zeros(
                config.grid_shape + (PROBE_ORIENTATIONS,),
                dtype=np.float32,
            )
            eta[x < interface_x, 0] = 1.0
            half_width = patch_width // 2
            patch = (
                (x == interface_x)
                & (np.abs(y - center_y) <= half_width)
                & (np.abs(z - center_z) <= half_width)
            )
            eta[patch] = np.asarray((0.0, 1.0), dtype=np.float32)
            initial.append(eta.reshape((-1, PROBE_ORIENTATIONS)))
            temperatures.append(temperature_K)
            metadata.append(
                (temperature_K, patch_width, int(np.sum(patch)))
            )

    eta0 = jnp.asarray(np.stack(initial))
    temperatures_jax = jnp.asarray(temperatures, dtype=eta0.dtype)
    cells = eta0.shape[1]
    rhs = make_allen_cahn_rhs(config)

    def one_block(eta, _):
        def one_step(values, _):
            temperature = jnp.broadcast_to(
                temperatures_jax[:, None], (values.shape[0], cells)
            )
            rate = jax.vmap(rhs, in_axes=(0, 0, None))(
                values, temperature, parameters
            )
            return values + config.dt * rate, None

        eta_next, _ = jax.lax.scan(
            one_step, eta, None, length=STEPS_PER_BLOCK
        )
        nucleus_q = eta_next[:, :, 1] ** 2
        metrics = jnp.stack(
            (
                jnp.sum(nucleus_q, axis=1),
                jnp.sum(
                    nucleus_q >= VISIBLE_AMPLITUDE_SQUARED, axis=1
                ),
                jnp.max(nucleus_q, axis=1),
            ),
            axis=1,
        )
        return eta_next, metrics

    run = jax.jit(
        lambda: jax.lax.scan(
            one_block, eta0, None, length=FRONT_BLOCKS
        )
    )
    final_eta, history = run()
    final_eta.block_until_ready()
    history = np.asarray(history)
    rows = []
    for index, (temperature_K, patch_width, written_cells) in enumerate(
        metadata
    ):
        final_mass = float(history[-1, index, 0])
        final_visible = int(history[-1, index, 1])
        rows.append(
            {
                "temperature_K": float(temperature_K),
                "patch_width_cells": int(patch_width),
                "initial_written_cells": written_cells,
                "final_nucleated_mass_cells": final_mass,
                "final_visible_cells": final_visible,
                "final_max_amplitude_squared": float(
                    history[-1, index, 2]
                ),
                "net_mass_growth": bool(final_mass > written_cells),
                "robust_survival": bool(
                    final_visible >= int(np.ceil(0.5 * written_cells))
                    and final_mass > written_cells
                ),
            }
        )
    return rows, history


def _stratified_seed_rows(seed_table, count):
    seed_table = np.asarray(seed_table, dtype=np.int32)
    ordered = seed_table[np.argsort(seed_table[:, 1])]
    positions = np.unique(
        np.linspace(0, len(ordered) - 1, min(count, len(ordered)))
        .round()
        .astype(np.int32)
    )
    return ordered[positions]


def _selected_temperature_traces(seed_rows):
    problem = build_gaussian_case0_problem(n_steps=75, chunk=75)
    centroids = problem["centroids"][seed_rows[:, 6]]
    temperature_model = make_get_T(
        centroids,
        POWER,
        VELOCITY,
        alpha=3.2,
        rho=8.19e-6,
        cp=435.0,
        total_time=TOTAL_TIME,
        t_off=TOTAL_TIME,
        dt=DT,
        integral_steps=50,
        z_surface=L,
        T0=T_AMBIENT,
    )

    @jax.jit
    def evaluate():
        steps = jnp.arange(N_STEPS + 1, dtype=jnp.float32)
        return jax.vmap(
            lambda step: temperature_model(
                step * DT, *THERMAL_PARAMETERS
            ).reshape((-1,))
        )(steps)

    traces = evaluate()
    traces.block_until_ready()
    return np.asarray(traces, dtype=np.float32)


def _first_step_at_or_below(trace, start_step, threshold_K):
    indices = np.flatnonzero(
        (np.arange(trace.size) >= int(start_step))
        & (trace <= float(threshold_K))
    )
    return int(indices[0]) if indices.size else -1


def _linear_retention(
    trace,
    event_step,
    support_step,
    config,
    parameters,
    include_isolated_cell_curvature,
):
    if support_step < 0 or support_step <= event_step:
        return 1.0
    temperatures = np.asarray(
        trace[event_step:support_step], dtype=np.float64
    )
    zeta = phase_interpolation(
        temperatures, config.material.melting_temperature
    )
    liquid_curvature = np.maximum(
        -1.0 + 2.0 * (1.0 - zeta) ** 2, 0.0
    )
    stiffness = float(parameters.m_g) * liquid_curvature
    if include_isolated_cell_curvature:
        spacing_mm = float(config.spacing[0])
        stiffness = stiffness + (
            6.0 * float(parameters.kappa_g) / spacing_mm**2
        )
    mobility = float(config.material.L0) * np.exp(
        -float(config.material.Qg)
        / (
            temperatures
            * float(config.material.gas_const)
        )
    )
    exponent = float(np.sum(config.dt * mobility * stiffness))
    return float(np.exp(-min(exponent, 700.0)))


def collect_thermal_replay(trajectory_dir, parameters):
    events_path = Path(trajectory_dir) / "numpy" / "nucleation_events.npz"
    with np.load(events_path) as events:
        seed_rows = _stratified_seed_rows(
            events["seed_table"], TRACE_SITE_COUNT
        )
    traces = _selected_temperature_traces(seed_rows)
    config = probe_config()
    support_temperature_K = local_stability_temperature(
        config.material.melting_temperature
    )
    rows = []
    for index, seed_row in enumerate(seed_rows):
        event_step = int(seed_row[1])
        trace = traces[:, index]
        support_step = _first_step_at_or_below(
            trace, event_step, support_temperature_K
        )
        safe_step = _first_step_at_or_below(
            trace, event_step, REFERENCE_SAFE_TEMPERATURE_K
        )
        rows.append(
            {
                "seed_id": int(seed_row[0]),
                "linear_index": int(seed_row[6]),
                "event_step": event_step,
                "event_temperature_K": float(trace[event_step]),
                "support_step": support_step,
                "support_delay_steps": (
                    support_step - event_step if support_step >= 0 else -1
                ),
                "support_delay_us": (
                    (support_step - event_step) * DT * 1e6
                    if support_step >= 0
                    else -1.0
                ),
                "safe_step_1530_K": safe_step,
                "final_temperature_K": float(trace[-1]),
                "local_only_retention": _linear_retention(
                    trace,
                    event_step,
                    support_step,
                    config,
                    parameters,
                    include_isolated_cell_curvature=False,
                ),
                "isolated_cell_retention": _linear_retention(
                    trace,
                    event_step,
                    support_step,
                    config,
                    parameters,
                    include_isolated_cell_curvature=True,
                ),
            }
        )
    return rows, seed_rows, traces


def _repair_profiles(grid_shape, spacing_mm):
    width_mm = interface_length_mm(GaussianModelParameters())
    return {
        "single": radial_nucleus(
            grid_shape, spacing_mm, 0.0, "single_cell", width_mm
        ),
        "cube27": (
            (
                np.abs(
                    np.indices(grid_shape)
                    - (
                        (np.asarray(grid_shape) - 1)
                        / 2.0
                    )[:, None, None, None]
                )
                <= 1.0
            ).all(axis=0)
        ).astype(np.float32),
        "sphere_r3": radial_nucleus(
            grid_shape,
            spacing_mm,
            3.0 * spacing_mm,
            "hard",
            width_mm,
        ),
        "sphere_r4": radial_nucleus(
            grid_shape,
            spacing_mm,
            4.0 * spacing_mm,
            "hard",
            width_mm,
        ),
        "sphere_r2p5": radial_nucleus(
            grid_shape,
            spacing_mm,
            2.5 * spacing_mm,
            "hard",
            width_mm,
        ),
    }


def _run_repair_batch(
    trace,
    event_step,
    safe_step,
    parameters,
    melting_temperature_K,
    candidates,
):
    config = probe_config(
        melting_temperature_K=melting_temperature_K
    )
    profiles = _repair_profiles(
        config.grid_shape, float(config.spacing[0])
    )
    profile_batch = jnp.asarray(
        np.stack([profiles[item["profile"]] for item in candidates])
        .reshape((len(candidates), -1))
        .astype(np.bool_)
    )
    insertion_steps = jnp.asarray(
        [
            event_step if item["timing"] == "event" else safe_step
            for item in candidates
        ],
        dtype=jnp.int32,
    )
    held = jnp.asarray(
        [item["timing"] == "held" for item in candidates]
    )
    batch = len(candidates)
    cells = int(np.prod(config.grid_shape))
    eta0 = np.zeros(
        (batch, cells, PROBE_ORIENTATIONS), dtype=np.float32
    )
    eta0[:, :, 0] = 1.0
    trace_jax = jnp.asarray(trace, dtype=jnp.float32)
    rhs = make_allen_cahn_rhs(config)

    def one_step(eta, step):
        temperature = jnp.broadcast_to(
            trace_jax[step - 1], (batch, cells)
        )
        rate = jax.vmap(rhs, in_axes=(0, 0, None))(
            eta, temperature, parameters
        )
        eta_ac = eta + config.dt * rate
        activate_once = step == insertion_steps
        activate_hold = held & (step >= event_step) & (step <= safe_step)
        write = (activate_once | activate_hold)[:, None] & profile_batch
        nucleus_orientation = jnp.zeros_like(eta_ac).at[:, :, 1].set(1.0)
        eta_next = jnp.where(
            write[:, :, None], nucleus_orientation, eta_ac
        )
        nucleus_q = eta_next[:, :, 1] ** 2
        metrics = jnp.stack(
            (
                jnp.sum(nucleus_q, axis=1),
                jnp.sum(
                    nucleus_q >= VISIBLE_AMPLITUDE_SQUARED, axis=1
                ),
                nucleus_q[:, cells // 2],
            ),
            axis=1,
        )
        return eta_next, metrics

    run = jax.jit(
        lambda: jax.lax.scan(
            one_step,
            jnp.asarray(eta0),
            jnp.arange(1, N_STEPS + 1, dtype=jnp.int32),
        )
    )
    final_eta, history = run()
    final_eta.block_until_ready()
    return np.asarray(final_eta), np.asarray(history)


def collect_repair_candidates(
    seed_rows,
    traces,
    parameters,
):
    representative = len(seed_rows) // 2
    seed_row = seed_rows[representative]
    trace = traces[:, representative]
    event_step = int(seed_row[1])
    safe_step = _first_step_at_or_below(
        trace,
        event_step,
        REFERENCE_SAFE_TEMPERATURE_K,
    )
    if safe_step < 0:
        raise ValueError("representative trace never reaches 1530 K")

    current_candidates = [
        {
            "name": "current_single",
            "profile": "single",
            "timing": "event",
        },
        {
            "name": "current_cube27",
            "profile": "cube27",
            "timing": "event",
        },
        {
            "name": "current_sphere_r3",
            "profile": "sphere_r3",
            "timing": "event",
        },
        {
            "name": "delayed_single_1530",
            "profile": "single",
            "timing": "safe",
        },
        {
            "name": "held_single_to_1530",
            "profile": "single",
            "timing": "held",
        },
        {
            "name": "delayed_sphere_r3_1530",
            "profile": "sphere_r3",
            "timing": "safe",
        },
        {
            "name": "delayed_sphere_r4_1530",
            "profile": "sphere_r4",
            "timing": "safe",
        },
    ]
    aligned_candidates = [
        {
            "name": "aligned_single",
            "profile": "single",
            "timing": "event",
        },
        {
            "name": "aligned_cube27",
            "profile": "cube27",
            "timing": "event",
        },
        {
            "name": "aligned_sphere_r2p5",
            "profile": "sphere_r2p5",
            "timing": "event",
        },
    ]
    batches = (
        (
            1533.0,
            current_candidates,
            _run_repair_batch(
                trace,
                event_step,
                safe_step,
                parameters,
                1533.0,
                current_candidates,
            ),
        ),
        (
            1609.0,
            aligned_candidates,
            _run_repair_batch(
                trace,
                event_step,
                safe_step,
                parameters,
                1609.0,
                aligned_candidates,
            ),
        ),
    )
    rows = []
    histories = {}
    for melting_temperature_K, candidates, (final_eta, history) in batches:
        profiles = _repair_profiles(
            PROBE_GRID_SHAPE, PROBE_SPACING_MM
        )
        for index, candidate in enumerate(candidates):
            final_nucleus_q = final_eta[index, :, 1] ** 2
            name = candidate["name"]
            histories[name] = history[:, index]
            initial_written_cells = int(
                np.count_nonzero(profiles[candidate["profile"]])
            )
            final_visible_cells = int(
                np.sum(
                    final_nucleus_q >= VISIBLE_AMPLITUDE_SQUARED
                )
            )
            final_nucleated_mass = float(np.sum(final_nucleus_q))
            rows.append(
                {
                    "name": name,
                    "profile": candidate["profile"],
                    "timing": candidate["timing"],
                    "melting_temperature_K": melting_temperature_K,
                    "event_step": event_step,
                    "event_temperature_K": float(trace[event_step]),
                    "insertion_step": (
                        event_step
                        if candidate["timing"] in ("event", "held")
                        else safe_step
                    ),
                    "safe_step_1530_K": safe_step,
                    "initial_written_cells": initial_written_cells,
                    "final_nucleated_mass_cells": final_nucleated_mass,
                    "final_visible_cells": final_visible_cells,
                    "final_visible_fraction_of_inserted": float(
                        final_visible_cells / initial_written_cells
                    ),
                    "peak_visible_cells": int(
                        np.max(history[:, index, 1])
                    ),
                    "final_center_amplitude_squared": float(
                        history[-1, index, 2]
                    ),
                    "survives_to_final": bool(
                        final_visible_cells > 0
                    ),
                    "net_mass_growth": bool(
                        final_nucleated_mass > initial_written_cells
                    ),
                    "robust_survival": bool(
                        final_visible_cells
                        >= int(np.ceil(0.5 * initial_written_cells))
                        and final_nucleated_mass > initial_written_cells
                    ),
                }
            )
    return rows, histories, representative


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _configure_plotting():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 9.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _panel_label(axis, label):
    axis.text(
        -0.14,
        1.04,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )


def _center_edges(values):
    values = np.asarray(values, dtype=np.float64)
    interior = 0.5 * (values[:-1] + values[1:])
    return np.concatenate(
        (
            [values[0] - (interior[0] - values[0])],
            interior,
            [values[-1] + (values[-1] - interior[-1])],
        )
    )


def _save_figure(fig, base_path):
    apply_relative_frame_style(fig.axes)
    fig.savefig(base_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_survival_map(
    out_dir,
    parameters,
    isothermal_rows,
    scale_rows,
    thermal_rows,
):
    _configure_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    axes = axes.ravel()
    melting_temperature_K = 1533.0
    support_temperature_K = local_stability_temperature(
        melting_temperature_K
    )
    temperatures = np.linspace(1480.0, 1610.0, 500)
    axes[0].plot(
        temperatures,
        equilibrium_amplitude(temperatures, melting_temperature_K),
        color="#264653",
        linewidth=2.0,
    )
    axes[0].axvline(
        support_temperature_K,
        color="#d1495b",
        linewidth=1.6,
        linestyle="--",
        label=f"local onset {support_temperature_K:.1f} K",
    )
    event_temperatures = np.asarray(
        [row["event_temperature_K"] for row in thermal_rows]
    )
    axes[0].scatter(
        event_temperatures,
        np.full_like(event_temperatures, 0.035),
        s=20,
        color="#e9c46a",
        edgecolor="#222222",
        linewidth=0.4,
        label="sampled events",
        zorder=3,
    )
    axes[0].set_xlabel("$T$ (K)")
    axes[0].set_ylabel("Local equilibrium $\\eta$")
    axes[0].set_xlim(1480.0, 1610.0)
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(loc="upper right")
    _panel_label(axes[0], "a")

    hard_rows = [
        row
        for row in isothermal_rows
        if row["profile"] in ("single_cell", "hard")
    ]
    radii = np.asarray(ISOTHERMAL_RADII_CELLS)
    temperature_values = np.asarray(ISOTHERMAL_TEMPERATURES_K)
    heatmap = np.full(
        (temperature_values.size, radii.size), np.nan, dtype=np.float64
    )
    for row in hard_rows:
        t_index = int(
            np.flatnonzero(
                temperature_values == row["temperature_K"]
            )[0]
        )
        r_index = int(
            np.flatnonzero(radii == row["radius_cells"])[0]
        )
        heatmap[t_index, r_index] = row[
            "late_mass_rate_cells_per_ms"
        ]
    scale = float(np.nanmax(np.abs(heatmap)))
    image = axes[1].pcolormesh(
        _center_edges(radii),
        _center_edges(temperature_values),
        heatmap,
        cmap="RdBu_r",
        vmin=-scale,
        vmax=scale,
        shading="flat",
    )
    axes[1].set_xlim(_center_edges(radii)[[0, -1]])
    axes[1].set_ylim(_center_edges(temperature_values)[[0, -1]])
    axes[1].set_xlabel("$r_0/\\Delta x$")
    axes[1].set_ylabel("$T$ (K)")
    colorbar = fig.colorbar(image, ax=axes[1], pad=0.02)
    colorbar.set_label("Late mass rate (cells ms$^{-1}$)")
    _panel_label(axes[1], "b")

    radius_colors = {
        4.0: "#457b9d",
        6.0: "#2a9d8f",
        8.0: "#e76f51",
    }
    for radius_um, color in radius_colors.items():
        selected = sorted(
            (
                row
                for row in scale_rows
                if row["radius_um"] == radius_um
            ),
            key=lambda row: row["interface_cells"],
        )
        axes[2].plot(
            [row["interface_cells"] for row in selected],
            [row["late_mass_rate_um3_per_ms"] for row in selected],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            color=color,
            label=f"$r_0$={radius_um:.0f} µm",
        )
    axes[2].axhline(0.0, color="#222222", linewidth=1.0)
    axes[2].set_xlabel("$\\ell/\\Delta x$")
    axes[2].set_ylabel("Late volume rate (µm$^3$ ms$^{-1}$)")
    axes[2].legend(loc="best")
    _panel_label(axes[2], "c")

    delays = np.asarray(
        [row["support_delay_us"] for row in thermal_rows]
    )
    retention = np.asarray(
        [row["isolated_cell_retention"] for row in thermal_rows]
    )
    axes[3].scatter(
        delays,
        retention,
        s=34,
        color="#d1495b",
        edgecolor="#222222",
        linewidth=0.5,
    )
    axes[3].set_yscale("log")
    axes[3].set_xlabel("Delay to local support (µs)")
    axes[3].set_ylabel("One-cell retention")
    axes[3].set_ylim(
        max(float(np.min(retention)) * 0.2, 1e-30),
        min(float(np.max(retention)) * 5.0, 1.0),
    )
    _panel_label(axes[3], "d")
    fig.tight_layout(w_pad=1.4, h_pad=1.6)
    _save_figure(
        fig, out_dir / "figures" / "nucleation_survival_probe"
    )


def plot_repair_candidates(
    out_dir,
    trace,
    event_step,
    safe_step,
    repair_rows,
    repair_histories,
):
    _configure_plotting()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.0),
        gridspec_kw={"width_ratios": (1.18, 1.0)},
    )
    time_us = np.arange(trace.size) * DT * 1e6
    axes[0].plot(
        time_us,
        trace,
        color="#264653",
        linewidth=1.7,
    )
    axes[0].axhline(
        local_stability_temperature(1533.0),
        color="#d1495b",
        linewidth=1.4,
        linestyle="--",
        label="local onset",
    )
    axes[0].axvline(
        event_step * DT * 1e6,
        color="#e9c46a",
        linewidth=1.5,
        label="event",
    )
    axes[0].axvline(
        safe_step * DT * 1e6,
        color="#2a9d8f",
        linewidth=1.5,
        label="1530 K",
    )
    axes[0].set_xlabel("$t$ (µs)")
    axes[0].set_ylabel("$T$ (K)")
    axes[0].legend(loc="best")
    _panel_label(axes[0], "a")

    labels = [
        "Current: 1 cell",
        "Current: cube27",
        "Current: sphere $3\\Delta x$",
        "Delayed: 1 cell",
        "Held: 1 cell",
        "Delayed: sphere $3\\Delta x$",
        "Delayed: sphere $4\\Delta x$",
        "Aligned: 1 cell",
        "Aligned: cube27",
        "Aligned: sphere $2.5\\Delta x$",
    ]
    row_by_name = {row["name"]: row for row in repair_rows}
    names = [
        "current_single",
        "current_cube27",
        "current_sphere_r3",
        "delayed_single_1530",
        "held_single_to_1530",
        "delayed_sphere_r3_1530",
        "delayed_sphere_r4_1530",
        "aligned_single",
        "aligned_cube27",
        "aligned_sphere_r2p5",
    ]
    visible = [row_by_name[name]["final_visible_cells"] for name in names]
    colors = [
        "#9aa0a6",
        "#9aa0a6",
        "#9aa0a6",
        "#457b9d",
        "#457b9d",
        "#457b9d",
        "#2a9d8f",
        "#e9c46a",
        "#e9c46a",
        "#d1495b",
    ]
    positions = np.arange(len(names))
    axes[1].barh(
        positions,
        visible,
        color=colors,
        edgecolor="#222222",
        linewidth=0.6,
    )
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Final visible cells")
    axes[1].set_xscale("symlog", linthresh=1.0)
    _panel_label(axes[1], "b")
    fig.tight_layout(w_pad=1.6)
    _save_figure(
        fig, out_dir / "figures" / "nucleation_repair_candidates"
    )

    history_names = tuple(repair_histories)
    history_array = np.stack(
        [repair_histories[name] for name in history_names], axis=1
    )
    np.savez_compressed(
        out_dir / "numpy" / "repair_histories.npz",
        names=np.asarray(history_names),
        history=history_array,
        metric_names=np.asarray(
            (
                "nucleated_mass_cells",
                "visible_cells",
                "center_amplitude_squared",
            )
        ),
        temperature_K=trace,
    )


def _prepare_output(out_dir):
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    for child in ("logs", "reports", "numpy", "figures"):
        (out_dir / child).mkdir(parents=True, exist_ok=True)


def _configure_logging(path):
    logger = logging.getLogger("gaussian_survival_probe")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_probe(out_dir, trajectory_dir):
    out_dir = Path(out_dir)
    trajectory_dir = Path(trajectory_dir)
    _prepare_output(out_dir)
    logger = _configure_logging(
        out_dir / "logs" / "survival_probe.log"
    )
    parameters = GaussianModelParameters()
    logger.info("collecting isothermal single-nucleus scan")
    isothermal_rows, isothermal_history = collect_isothermal_scan(parameters)
    logger.info("collecting grid/interface scale scan")
    scale_rows, scale_histories = collect_scale_scan(parameters)
    logger.info("testing one-cell and small-patch planar-front assignment")
    front_rows, front_history = collect_front_scan(parameters)
    logger.info("replaying representative full-size thermal histories")
    thermal_rows, seed_rows, traces = collect_thermal_replay(
        trajectory_dir, parameters
    )
    logger.info("running repair candidates on a representative thermal trace")
    repair_rows, repair_histories, representative = (
        collect_repair_candidates(seed_rows, traces, parameters)
    )

    _write_csv(
        out_dir / "reports" / "isothermal_scan.csv",
        isothermal_rows,
    )
    _write_csv(
        out_dir / "reports" / "scale_scan.csv",
        scale_rows,
    )
    _write_csv(
        out_dir / "reports" / "front_scan.csv",
        front_rows,
    )
    _write_csv(
        out_dir / "reports" / "thermal_replay.csv",
        thermal_rows,
    )
    _write_csv(
        out_dir / "reports" / "repair_candidates.csv",
        repair_rows,
    )
    np.savez_compressed(
        out_dir / "numpy" / "probe_data.npz",
        isothermal_history=isothermal_history,
        front_history=front_history,
        selected_seed_rows=seed_rows,
        temperature_traces_K=traces,
        scale_spacing_keys=np.asarray(tuple(scale_histories)),
        scale_histories=np.stack(
            [scale_histories[key] for key in scale_histories],
        ),
    )

    support_temperature_K = local_stability_temperature(1533.0)
    single_event_rows = [
        row
        for row in isothermal_rows
        if row["temperature_K"] == 1597.0
        and row["profile"] == "single_cell"
    ]
    surviving_repairs = [
        row["name"]
        for row in repair_rows
        if row["robust_survival"]
    ]
    report = {
        "model": "Gaussian nucleation forward-survival diagnostic",
        "device": str(jax.devices()[0]),
        "source_trajectory": str(trajectory_dir),
        "parameters": parameters._asdict(),
        "probe_grid_shape": list(PROBE_GRID_SHAPE),
        "probe_spacing_um": PROBE_SPACING_MM * 1000.0,
        "interface_length_um": interface_length_mm(parameters) * 1000.0,
        "interface_cells_at_case0_spacing": (
            interface_length_mm(parameters) / PROBE_SPACING_MM
        ),
        "local_stability_temperature_K": support_temperature_K,
        "mean_gaussian_event_temperature_K": 1597.0,
        "event_to_local_support_gap_K": 1597.0 - support_temperature_K,
        "sampled_event_count": len(thermal_rows),
        "support_delay_us": {
            "min": float(
                min(row["support_delay_us"] for row in thermal_rows)
            ),
            "median": float(
                np.median(
                    [row["support_delay_us"] for row in thermal_rows]
                )
            ),
            "max": float(
                max(row["support_delay_us"] for row in thermal_rows)
            ),
        },
        "isolated_cell_retention": {
            "min": float(
                min(row["isolated_cell_retention"] for row in thermal_rows)
            ),
            "median": float(
                np.median(
                    [
                        row["isolated_cell_retention"]
                        for row in thermal_rows
                    ]
                )
            ),
            "max": float(
                max(row["isolated_cell_retention"] for row in thermal_rows)
            ),
        },
        "single_cell_at_1597_K": single_event_rows[0],
        "representative_seed": thermal_rows[representative],
        "front_scan": front_rows,
        "robust_repair_candidates": surviving_repairs,
        "repair_candidates": repair_rows,
        "interpretation": {
            "current_event_temperature_has_nonzero_local_minimum": False,
            "single_cell_repaired_by_delay_only": bool(
                next(
                    row
                    for row in repair_rows
                    if row["name"] == "delayed_single_1530"
                )["survives_to_final"]
            ),
            "single_cell_repaired_by_hold_only": bool(
                next(
                    row
                    for row in repair_rows
                    if row["name"] == "held_single_to_1530"
                )["survives_to_final"]
            ),
            "front_attached_single_cell_survives": bool(
                any(
                    row["robust_survival"]
                    for row in front_rows
                    if row["patch_width_cells"] == 1
                )
            ),
            "resolved_delayed_seed_survives": bool(
                next(
                    row
                    for row in repair_rows
                    if row["name"] == "delayed_sphere_r4_1530"
                )["robust_survival"]
            ),
            "thermodynamic_alignment_plus_resolved_seed_survives": bool(
                next(
                    row
                    for row in repair_rows
                    if row["name"] == "aligned_sphere_r2p5"
                )["robust_survival"]
            ),
        },
    }
    with (out_dir / "reports" / "report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)

    plot_survival_map(
        out_dir,
        parameters,
        isothermal_rows,
        scale_rows,
        thermal_rows,
    )
    representative_row = thermal_rows[representative]
    plot_repair_candidates(
        out_dir,
        traces[:, representative],
        representative_row["event_step"],
        representative_row["safe_step_1530_K"],
        repair_rows,
        repair_histories,
    )
    logger.info("saved probe collection to %s", out_dir)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--trajectory-dir", type=Path, required=True)
    arguments = parser.parse_args()
    out_dir = arguments.out_dir
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(
            f"data/local_results/{timestamp}_gaussian_survival_probe"
        )
    run_probe(out_dir, arguments.trajectory_dir)
    print(out_dir)


if __name__ == "__main__":
    main()
