"""Forward-only P-v morphology probe for the reduced isotropic Allen-Cahn model.

The probe deliberately excludes nucleation, anisotropy, VGG losses, and
optimization.  It asks two bounded questions: whether low heat input can retain
an initially near-equiaxed orientation field while high heat input reconstructs
columnar-like orientation domains, and whether the same distinction survives
when both conditions are evaluated inside a common remelted region.
"""

import argparse
import csv
import json
import math
import time
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_rhs
from src.checkpoint import remat_scan
from src.pf.shsh_design import config
from src.pf.shsh_design.problem import build_forward_problem
from src.pf.tasks.audit_reduced_allen_cahn_capability import _masked_run_lengths


DEFAULT_POWERS_W = (100.0, 150.0, 200.0, 250.0, 300.0)
DEFAULT_VELOCITIES_MM_S = (500.0, 750.0, 1000.0, 1250.0, 1500.0)
DEFAULT_SEEDS = (1, 2, 3, 4, 5)
TRACK_START_MM = float(config.X_START)
TRACK_STOP_MM = float(config.X_START + config.VELOCITY * config.T_OFF)
SWITCH_POSITION_MM = 0.5 * (TRACK_START_MM + TRACK_STOP_MM)
COOLING_TIME_S = 2.0e-4
BASELINE_QUADRATURE_DT_S = float(config.TOTAL_TIME / config.INTEGRAL_STEPS)
REFERENCE_ROI_Z = (3, config.NZ)
FIRST_WINDOW_MM = (0.10, 0.26)
SECOND_WINDOW_MM = (0.34, 0.50)
MINIMUM_COMMON_CELLS = 1000
MINIMUM_COMMON_FRACTION = 0.80
NEAR_EQUIAXED_NORMALIZED_BOUNDS = (0.90, 1.10)
COLUMNAR_NORMALIZED_MINIMUM = 1.25
MAXIMUM_RETAINED_REMELT_FRACTION = 0.50
MINIMUM_EFFECT_TO_SEED_RATIO = 2.0
MINIMUM_PROGRAM_MATCHING_RATIO = 2.0


def _regular_cell_centroids():
    x = (np.arange(config.NX) + 0.5) * config.DOMAIN_LENGTH / config.NX
    y = (np.arange(config.NY) + 0.5) * config.DOMAIN_WIDTH / config.NY
    z = (np.arange(config.NZ) + 0.5) * config.DOMAIN_HEIGHT / config.NZ
    z_grid, y_grid, x_grid = np.meshgrid(z, y, x, indexing="ij")
    return np.stack(
        (x_grid.reshape(-1), y_grid.reshape(-1), z_grid.reshape(-1)),
        axis=-1,
    ).astype(np.float32)


def _round_up(value, multiple):
    return int(math.ceil(float(value) / int(multiple)) * int(multiple))


def build_spatial_schedule(
    stages,
    *,
    dt=config.DT,
    cooling_time=COOLING_TIME_S,
    chunk_size=config.CHECKPOINT_CHUNK,
    track_start=TRACK_START_MM,
    track_stop=TRACK_STOP_MM,
):
    """Discretize piecewise-constant P-v stages on fixed spatial intervals."""
    if not stages:
        raise ValueError("at least one P-v stage is required")
    position = float(track_start)
    powers = []
    velocities = []
    switch_indices = []
    previous_stop = float(track_start)
    for stage_stop, power_w, velocity_mm_s in stages:
        stage_stop = float(stage_stop)
        power_w = float(power_w)
        velocity_mm_s = float(velocity_mm_s)
        if not previous_stop < stage_stop <= float(track_stop) + 1.0e-12:
            raise ValueError("stage stops must increase and remain on the track")
        if power_w <= 0.0 or velocity_mm_s <= 0.0:
            raise ValueError("power and velocity must be positive while the laser is on")
        while position < stage_stop - 1.0e-12:
            remaining = stage_stop - position
            step_velocity = min(velocity_mm_s, remaining / float(dt))
            powers.append(power_w)
            velocities.append(step_velocity)
            position += step_velocity * float(dt)
        position = stage_stop
        switch_indices.append(len(powers))
        previous_stop = stage_stop
    if not math.isclose(position, float(track_stop), rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError("the final stage must end at the fixed track stop")

    active_steps = len(powers)
    cooling_ratio = float(cooling_time) / float(dt)
    cooling_steps = int(
        round(cooling_ratio)
        if math.isclose(cooling_ratio, round(cooling_ratio), rel_tol=0.0, abs_tol=1.0e-9)
        else math.ceil(cooling_ratio)
    )
    num_steps = _round_up(active_steps + cooling_steps, chunk_size)
    last_power = powers[-1]
    powers.extend([last_power] * (num_steps + 1 - len(powers)))
    velocities.extend([0.0] * (num_steps + 1 - len(velocities)))
    power_schedule = np.asarray(powers, dtype=np.float32)
    velocity_schedule = np.asarray(velocities, dtype=np.float32)
    source_position = float(track_start) + np.cumsum(velocity_schedule) * float(dt)
    source_position -= 0.5 * velocity_schedule * float(dt)
    source_position = np.minimum(source_position, float(track_stop)).astype(np.float32)
    integral_steps = max(
        2,
        int(math.ceil(num_steps * float(dt) / BASELINE_QUADRATURE_DT_S)),
    )
    return {
        "power_schedule": power_schedule,
        "velocity_schedule": velocity_schedule,
        "source_position_schedule": source_position,
        "active_steps": int(active_steps),
        "active_duration_s": float(active_steps * float(dt)),
        "num_steps": int(num_steps),
        "integral_steps": int(integral_steps),
        "switch_indices": tuple(int(value) for value in switch_indices[:-1]),
        "switch_positions_mm": tuple(float(stage[0]) for stage in stages[:-1]),
        "stages": tuple(
            (float(stop), float(power), float(velocity))
            for stop, power, velocity in stages
        ),
    }


def constant_program(power_w, velocity_mm_s):
    return build_spatial_schedule(((TRACK_STOP_MM, power_w, velocity_mm_s),))


def two_stage_program(first, second):
    return build_spatial_schedule(
        (
            (SWITCH_POSITION_MM, first[0], first[1]),
            (TRACK_STOP_MM, second[0], second[1]),
        )
    )


def make_scheduled_temperature(
    centroids,
    *,
    total_time,
    integral_steps,
    dt=config.DT,
    track_start=TRACK_START_MM,
    track_stop=TRACK_STOP_MM,
):
    """Build the fixed-axis Goldak field for differentiable P(t) and v(t)."""
    centroids = jnp.asarray(centroids)
    x = centroids[:, [0]]
    y = centroids[:, [1]]
    z = centroids[:, [2]]
    a, b, c = (jnp.asarray(value, centroids.dtype) for value in config.GOLDAK_AXES)
    coefficient = jnp.asarray(
        2.0 / (config.RHO * config.CP * (np.pi / 3.0) ** 1.5),
        centroids.dtype,
    )
    def temperature(step, power_schedule, velocity_schedule, active_duration):
        power_schedule = jnp.asarray(power_schedule)
        velocity_schedule = jnp.asarray(velocity_schedule)
        schedule_indices = jnp.arange(
            power_schedule.shape[0], dtype=power_schedule.dtype
        )
        current_time = jnp.asarray(step, power_schedule.dtype) * jnp.asarray(
            dt, power_schedule.dtype
        )
        emission_time = jnp.linspace(
            current_time - jnp.asarray(total_time, power_schedule.dtype),
            current_time,
            int(integral_steps),
            endpoint=False,
        )
        emission_midpoint_time = emission_time + 0.5 * jnp.asarray(
            dt, power_schedule.dtype
        )
        sample_index = emission_time / jnp.asarray(dt, power_schedule.dtype)
        cumulative_position = jnp.asarray(track_start, power_schedule.dtype) + jnp.cumsum(
            velocity_schedule * jnp.asarray(dt, power_schedule.dtype)
        )
        source_position = cumulative_position - 0.5 * velocity_schedule * jnp.asarray(
            dt, power_schedule.dtype
        )
        source_position = jnp.minimum(
            source_position,
            jnp.asarray(track_stop, power_schedule.dtype),
        )
        sampled_power = jnp.interp(sample_index, schedule_indices, power_schedule)
        sampled_position = jnp.interp(sample_index, schedule_indices, source_position)
        laser_on = (
            (emission_midpoint_time > 0.0)
            & (emission_midpoint_time <= active_duration)
        )
        elapsed = current_time - emission_time
        psi_x = 12.0 * config.ALPHA * elapsed + a * a
        psi_y = 12.0 * config.ALPHA * elapsed + b * b
        psi_z = 12.0 * config.ALPHA * elapsed + c * c
        exponent = -3.0 * (
            (sampled_position[None, :] - x) ** 2 / psi_x[None, :]
            + (0.5 * config.DOMAIN_WIDTH - y) ** 2 / psi_y[None, :]
            + (config.DOMAIN_HEIGHT - z) ** 2 / psi_z[None, :]
        )
        integrand = (
            config.POWER_FRACTION
            * sampled_power[None, :]
            * laser_on[None, :]
            * jnp.exp(exponent)
            / jnp.sqrt(psi_x * psi_y * psi_z)[None, :]
        )
        integration_dt = jnp.asarray(
            total_time / int(integral_steps), power_schedule.dtype
        )
        field = config.T_AMBIENT + coefficient * jnp.sum(integrand, axis=1) * integration_dt
        return jnp.minimum(field, jnp.asarray(2000.0, field.dtype))

    return temperature


def _axis_gradient(values, spacing, axis):
    lower = [slice(None)] * values.ndim
    upper = [slice(None)] * values.ndim
    lower[axis] = slice(0, 1)
    upper[axis] = slice(1, 2)
    first = (values[tuple(upper)] - values[tuple(lower)]) / spacing
    lower[axis] = slice(-2, -1)
    upper[axis] = slice(-1, None)
    last = (values[tuple(upper)] - values[tuple(lower)]) / spacing
    lower[axis] = slice(None, -2)
    upper[axis] = slice(2, None)
    middle = (values[tuple(upper)] - values[tuple(lower)]) / (2.0 * spacing)
    return jnp.concatenate((first, middle, last), axis=axis)


def _thermal_gradient_si(temperature):
    temperature = temperature.reshape(config.NZ, config.NY, config.NX)
    dz = config.DOMAIN_HEIGHT / config.NZ
    dy = config.DOMAIN_WIDTH / config.NY
    dx = config.DOMAIN_LENGTH / config.NX
    grad_z = _axis_gradient(temperature, dz, 0)
    grad_y = _axis_gradient(temperature, dy, 1)
    grad_x = _axis_gradient(temperature, dx, 2)
    gradient_k_per_mm = jnp.sqrt(
        grad_z * grad_z + grad_y * grad_y + grad_x * grad_x + 1.0e-12
    )
    return gradient_k_per_mm.reshape(-1) * 1000.0


def _build_runtime(num_steps, integral_steps):
    centroids = _regular_cell_centroids()
    temperature = make_scheduled_temperature(
        centroids,
        total_time=num_steps * config.DT,
        integral_steps=integral_steps,
    )
    rhs = make_rhs(
        (config.NZ, config.NY, config.NX, config.NUM_ORIENTATIONS),
        (
            config.DOMAIN_LENGTH / config.NX,
            config.DOMAIN_WIDTH / config.NY,
            config.DOMAIN_HEIGHT / config.NZ,
        ),
        L0=config.L0,
        Qg=config.QG,
        gas_const=config.GAS_CONSTANT,
        T_melt=config.T_MELT,
    )

    def simulate_eta(initial_eta, power_schedule, velocity_schedule, active_duration):
        eta0 = jnp.asarray(initial_eta).reshape(-1, config.NUM_ORIENTATIONS)

        def step(eta, step_index):
            field = temperature(
                step_index,
                power_schedule,
                velocity_schedule,
                active_duration,
            )
            return eta + config.DT * rhs(
                eta,
                field[:, None],
                config.M_G,
                config.KAPPA_G,
            )

        return remat_scan(
            step,
            eta0,
            num_steps,
            config.CHECKPOINT_CHUNK,
        )

    def simulate_with_diagnostics(
        initial_eta,
        power_schedule,
        velocity_schedule,
        active_duration,
    ):
        eta0 = jnp.asarray(initial_eta).reshape(-1, config.NUM_ORIENTATIONS)
        initial_temperature = temperature(
            jnp.asarray(0, dtype=jnp.int32),
            power_schedule,
            velocity_schedule,
            active_duration,
        )
        zeros = jnp.zeros_like(initial_temperature)
        crossing_count = jnp.zeros_like(initial_temperature, dtype=jnp.int16)
        carry0 = (
            eta0,
            initial_temperature,
            initial_temperature,
            zeros,
            zeros,
            zeros,
            zeros,
            crossing_count,
        )

        def step(carry, step_index):
            (
                eta,
                previous_temperature,
                maximum_temperature,
                liquid_time,
                solidification_gradient,
                solidification_rate,
                gradient_over_rate,
                crossings,
            ) = carry
            field = temperature(
                step_index,
                power_schedule,
                velocity_schedule,
                active_duration,
            )
            eta = eta + config.DT * rhs(
                eta,
                field[:, None],
                config.M_G,
                config.KAPPA_G,
            )
            maximum_temperature = jnp.maximum(maximum_temperature, field)
            liquid_time = liquid_time + (field >= config.T_MELT).astype(field.dtype) * config.DT
            cooling_rate = jnp.maximum(
                (previous_temperature - field) / config.DT,
                0.0,
            )
            gradient = _thermal_gradient_si(field)
            rate = cooling_rate / jnp.maximum(gradient, 1.0e-12)
            ratio = gradient / jnp.maximum(rate, 1.0e-12)
            crossing = (
                (previous_temperature >= config.T_MELT)
                & (field < config.T_MELT)
                & (cooling_rate > 0.0)
            )
            solidification_gradient = jnp.where(
                crossing, gradient, solidification_gradient
            )
            solidification_rate = jnp.where(crossing, rate, solidification_rate)
            gradient_over_rate = jnp.where(crossing, ratio, gradient_over_rate)
            crossings = crossings + crossing.astype(jnp.int16)
            return (
                eta,
                field,
                maximum_temperature,
                liquid_time,
                solidification_gradient,
                solidification_rate,
                gradient_over_rate,
                crossings,
            )

        return remat_scan(
            step,
            carry0,
            num_steps,
            config.CHECKPOINT_CHUNK,
        )

    return {
        "temperature": jax.jit(temperature),
        "simulate_eta": jax.jit(simulate_eta),
        "simulate_with_diagnostics": jax.jit(simulate_with_diagnostics),
    }


def _initial_orientation_ids(seed):
    problem = build_forward_problem(int(seed))
    ids = np.argmax(
        np.asarray(problem.initial_eta).reshape(
            config.NZ,
            config.NY,
            config.NX,
            config.NUM_ORIENTATIONS,
        ),
        axis=-1,
    ).astype(np.int16)
    return problem.initial_eta, ids


def _edge_fraction(labels, mask, axis):
    lower = [slice(None)] * labels.ndim
    upper = [slice(None)] * labels.ndim
    lower[axis] = slice(None, -1)
    upper[axis] = slice(1, None)
    lower = tuple(lower)
    upper = tuple(upper)
    valid = mask[lower] & mask[upper]
    count = int(np.count_nonzero(valid))
    if count == 0:
        return float("nan")
    return float(np.count_nonzero((labels[lower] != labels[upper]) & valid) / count)


def hard_morphology_metrics(orientation_ids, initial_ids, mask):
    orientation_ids = np.asarray(orientation_ids)
    initial_ids = np.asarray(initial_ids)
    mask = np.asarray(mask, dtype=bool)
    if orientation_ids.shape != initial_ids.shape or orientation_ids.shape != mask.shape:
        raise ValueError("orientation fields and mask must have identical shapes")
    selected_cells = int(np.count_nonzero(mask))
    if selected_cells == 0:
        raise ValueError("morphology mask is empty")
    spacing = (
        config.DOMAIN_HEIGHT / config.NZ,
        config.DOMAIN_WIDTH / config.NY,
        config.DOMAIN_LENGTH / config.NX,
    )
    chords = [
        _masked_run_lengths(orientation_ids, mask, axis=axis, spacing=spacing[axis])
        for axis in range(3)
    ]
    means = [float(np.mean(values)) for values in chords]
    medians = [float(np.median(values)) for values in chords]
    edges = [_edge_fraction(orientation_ids, mask, axis) for axis in range(3)]
    build_ratio = means[0] / max(
        math.sqrt(means[1] * means[2]), np.finfo(np.float64).tiny
    )
    return {
        "selected_cells": selected_cells,
        "orientation_change_fraction": float(
            np.mean(orientation_ids[mask] != initial_ids[mask])
        ),
        "active_orientation_count": int(np.unique(orientation_ids[mask]).size),
        "mean_chord_z_mm": means[0],
        "mean_chord_y_mm": means[1],
        "mean_chord_x_mm": means[2],
        "median_chord_z_mm": medians[0],
        "median_chord_y_mm": medians[1],
        "median_chord_x_mm": medians[2],
        "boundary_edge_fraction_z": edges[0],
        "boundary_edge_fraction_y": edges[1],
        "boundary_edge_fraction_x": edges[2],
        "boundary_edge_fraction_mean": float(np.nanmean(edges)),
        "build_chord_ratio_z_over_sqrt_xy": float(build_ratio),
    }


def normalized_morphology_metrics(orientation_ids, initial_ids, mask):
    final = hard_morphology_metrics(orientation_ids, initial_ids, mask)
    initial = hard_morphology_metrics(initial_ids, initial_ids, mask)
    final["initial_build_chord_ratio"] = initial[
        "build_chord_ratio_z_over_sqrt_xy"
    ]
    final["normalized_build_chord_ratio"] = (
        final["build_chord_ratio_z_over_sqrt_xy"]
        / initial["build_chord_ratio_z_over_sqrt_xy"]
    )
    final["morphology_distance_from_initial"] = morphology_distance(final, initial)
    return final


def morphology_vector(metrics):
    epsilon = np.finfo(np.float64).tiny
    return np.log(
        np.asarray(
            [
                metrics["boundary_edge_fraction_mean"] + epsilon,
                metrics["mean_chord_z_mm"] + epsilon,
                metrics["mean_chord_y_mm"] + epsilon,
                metrics["mean_chord_x_mm"] + epsilon,
            ],
            dtype=np.float64,
        )
    )


def morphology_distance(first, second):
    return float(np.linalg.norm(morphology_vector(first) - morphology_vector(second)))


def _program_key(power_w, velocity_mm_s):
    return f"p{float(power_w):g}_v{float(velocity_mm_s):g}"


def _program_arguments(program):
    return (
        jnp.asarray(program["power_schedule"]),
        jnp.asarray(program["velocity_schedule"]),
        jnp.asarray(program["active_duration_s"], dtype=jnp.float32),
    )


def _orientation_ids(final_eta):
    return np.argmax(
        np.asarray(final_eta).reshape(
            config.NZ,
            config.NY,
            config.NX,
            config.NUM_ORIENTATIONS,
        ),
        axis=-1,
    ).astype(np.int16)


def _diagnostic_record(carry):
    (
        final_eta,
        _,
        maximum_temperature,
        liquid_time,
        gradient,
        rate,
        gradient_over_rate,
        crossings,
    ) = carry
    shape = (config.NZ, config.NY, config.NX)
    maximum_temperature = np.asarray(maximum_temperature).reshape(shape)
    liquid_time = np.asarray(liquid_time).reshape(shape)
    gradient = np.asarray(gradient).reshape(shape)
    rate = np.asarray(rate).reshape(shape)
    gradient_over_rate = np.asarray(gradient_over_rate).reshape(shape)
    crossings = np.asarray(crossings).reshape(shape)
    return {
        "orientation_ids": _orientation_ids(final_eta),
        "maximum_temperature": maximum_temperature,
        "liquid_time_s": liquid_time,
        "melt_mask": maximum_temperature >= config.T_MELT,
        "solidification_gradient_k_m": gradient,
        "solidification_rate_m_s": rate,
        "gradient_over_rate_k_s_m2": gradient_over_rate,
        "solidification_crossings": crossings,
    }


def _thermal_summary(diagnostics, reference_mask=None):
    melt_mask = diagnostics["melt_mask"]
    crossing_mask = diagnostics["solidification_crossings"] > 0
    if reference_mask is None:
        reference_mask = np.ones_like(melt_mask, dtype=bool)
    selected_crossings = crossing_mask & reference_mask
    ratio = diagnostics["gradient_over_rate_k_s_m2"]
    return {
        "melt_cells": int(np.count_nonzero(melt_mask)),
        "melt_fraction_domain": float(np.mean(melt_mask)),
        "melt_fraction_reference": float(np.mean(melt_mask[reference_mask])),
        "peak_temperature_k": float(np.max(diagnostics["maximum_temperature"])),
        "mean_liquid_time_s_in_melt": (
            float(np.mean(diagnostics["liquid_time_s"][melt_mask]))
            if np.any(melt_mask)
            else 0.0
        ),
        "solidification_crossing_cells": int(np.count_nonzero(selected_crossings)),
        "mean_gradient_over_rate_k_s_m2": (
            float(np.mean(ratio[selected_crossings]))
            if np.any(selected_crossings)
            else 0.0
        ),
    }


def _runtime_for(program, cache):
    key = (int(program["num_steps"]), int(program["integral_steps"]))
    if key not in cache:
        cache[key] = _build_runtime(*key)
    return cache[key]


def _simulate_diagnostic_case(initial_eta, program, runtime_cache):
    runtime = _runtime_for(program, runtime_cache)
    arguments = _program_arguments(program)
    start = time.time()
    carry = runtime["simulate_with_diagnostics"](initial_eta, *arguments)
    jax.block_until_ready(carry)
    result = _diagnostic_record(carry)
    result["simulation_seconds"] = time.time() - start
    return result


def _simulate_eta_case(initial_eta, program, runtime_cache):
    runtime = _runtime_for(program, runtime_cache)
    arguments = _program_arguments(program)
    start = time.time()
    final_eta = runtime["simulate_eta"](initial_eta, *arguments)
    final_eta.block_until_ready()
    return _orientation_ids(final_eta), time.time() - start


def select_endpoint_conditions(atlas_cases, reference_mask, initial_ids):
    records = []
    for case in atlas_cases:
        metrics = normalized_morphology_metrics(
            case["orientation_ids"], initial_ids, reference_mask
        )
        remelt_fraction = float(np.mean(case["melt_mask"][reference_mask]))
        records.append(
            {
                "key": case["key"],
                "power_w": case["power_w"],
                "velocity_mm_s": case["velocity_mm_s"],
                "normalized_build_chord_ratio": metrics[
                    "normalized_build_chord_ratio"
                ],
                "morphology_distance_from_initial": metrics[
                    "morphology_distance_from_initial"
                ],
                "reference_remelt_fraction": remelt_fraction,
                "melt_cells": int(np.count_nonzero(case["melt_mask"])),
            }
        )
    near = min(
        records,
        key=lambda row: (
            abs(math.log(max(row["normalized_build_chord_ratio"], 1.0e-12))),
            row["reference_remelt_fraction"],
            row["power_w"] / row["velocity_mm_s"],
        ),
    )
    columnar_candidates = [
        row
        for row in records
        if row["melt_cells"] >= MINIMUM_COMMON_CELLS
        and row["reference_remelt_fraction"] >= MINIMUM_COMMON_FRACTION
        and row["key"] != near["key"]
    ]
    if not columnar_candidates:
        columnar_candidates = [row for row in records if row["key"] != near["key"]]
    columnar = max(
        columnar_candidates,
        key=lambda row: (
            row["normalized_build_chord_ratio"],
            row["morphology_distance_from_initial"],
        ),
    )
    return near, columnar, records


def _pairwise_seed_dispersion(metrics_by_seed):
    distances = [
        morphology_distance(metrics_by_seed[first], metrics_by_seed[second])
        for first, second in combinations(sorted(metrics_by_seed), 2)
    ]
    return float(np.median(distances)) if distances else 0.0


def _replicate_assessment(replicates, pair_melt_masks, reference_mask):
    seeds = sorted(replicates)
    common_mask = pair_melt_masks["near"] & pair_melt_masks["columnar"]
    smaller_cells = min(
        np.count_nonzero(pair_melt_masks["near"]),
        np.count_nonzero(pair_melt_masks["columnar"]),
    )
    common_cells = int(np.count_nonzero(common_mask))
    common_fraction = common_cells / max(int(smaller_cells), 1)
    reference_metrics = {"near": {}, "columnar": {}}
    common_metrics = {"near": {}, "columnar": {}}
    rows = []
    for seed in seeds:
        for condition in ("near", "columnar"):
            labels = replicates[seed][condition]
            initial = replicates[seed]["initial"]
            reference_metrics[condition][seed] = normalized_morphology_metrics(
                labels, initial, reference_mask
            )
            if common_cells:
                common_metrics[condition][seed] = normalized_morphology_metrics(
                    labels, initial, common_mask
                )
            rows.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "reference_normalized_build_ratio": reference_metrics[condition][seed][
                        "normalized_build_chord_ratio"
                    ],
                    "reference_morphology_distance_from_initial": reference_metrics[
                        condition
                    ][seed]["morphology_distance_from_initial"],
                    "common_normalized_build_ratio": (
                        common_metrics[condition][seed]["normalized_build_chord_ratio"]
                        if common_cells
                        else None
                    ),
                }
            )

    required_consistent = max(1, int(math.ceil(0.8 * len(seeds))))

    def summarize(metric_set):
        near_values = np.asarray(
            [metric_set["near"][seed]["normalized_build_chord_ratio"] for seed in seeds]
        )
        columnar_values = np.asarray(
            [
                metric_set["columnar"][seed]["normalized_build_chord_ratio"]
                for seed in seeds
            ]
        )
        effects = np.asarray(
            [
                morphology_distance(
                    metric_set["near"][seed], metric_set["columnar"][seed]
                )
                for seed in seeds
            ]
        )
        seed_dispersion = max(
            _pairwise_seed_dispersion(metric_set["near"]),
            _pairwise_seed_dispersion(metric_set["columnar"]),
        )
        effect_to_seed = float(np.median(effects) / max(seed_dispersion, 1.0e-12))
        return {
            "near_normalized_build_ratio_median": float(np.median(near_values)),
            "columnar_normalized_build_ratio_median": float(
                np.median(columnar_values)
            ),
            "columnar_greater_seed_count": int(np.count_nonzero(columnar_values > near_values)),
            "required_consistent_seed_count": required_consistent,
            "median_condition_morphology_distance": float(np.median(effects)),
            "maximum_condition_seed_dispersion": float(seed_dispersion),
            "effect_to_seed_dispersion_ratio": effect_to_seed,
            "near_distance_from_initial_median": float(
                np.median(
                    [
                        metric_set["near"][seed]["morphology_distance_from_initial"]
                        for seed in seeds
                    ]
                )
            ),
            "columnar_distance_from_initial_median": float(
                np.median(
                    [
                        metric_set["columnar"][seed]["morphology_distance_from_initial"]
                        for seed in seeds
                    ]
                )
            ),
        }

    reference_summary = summarize(reference_metrics)
    common_summary = summarize(common_metrics) if common_cells else None
    near_reference_remelt = float(
        np.mean(pair_melt_masks["near"][reference_mask])
    )

    strong = bool(
        common_summary
        and common_cells >= MINIMUM_COMMON_CELLS
        and common_fraction >= MINIMUM_COMMON_FRACTION
        and NEAR_EQUIAXED_NORMALIZED_BOUNDS[0]
        <= common_summary["near_normalized_build_ratio_median"]
        <= NEAR_EQUIAXED_NORMALIZED_BOUNDS[1]
        and common_summary["columnar_normalized_build_ratio_median"]
        >= COLUMNAR_NORMALIZED_MINIMUM
        and common_summary["columnar_greater_seed_count"] >= required_consistent
        and common_summary["effect_to_seed_dispersion_ratio"]
        >= MINIMUM_EFFECT_TO_SEED_RATIO
    )
    weak = bool(
        not strong
        and near_reference_remelt < MAXIMUM_RETAINED_REMELT_FRACTION
        and reference_summary["near_distance_from_initial_median"]
        <= 0.5 * reference_summary["columnar_distance_from_initial_median"]
        and reference_summary["columnar_normalized_build_ratio_median"]
        >= COLUMNAR_NORMALIZED_MINIMUM
        and reference_summary["columnar_greater_seed_count"] >= required_consistent
        and reference_summary["effect_to_seed_dispersion_ratio"]
        >= MINIMUM_EFFECT_TO_SEED_RATIO
    )
    classification = (
        "remelted_morphology_separable"
        if strong
        else "retention_only"
        if weak
        else "not_separable"
    )
    return {
        "classification": classification,
        "strong_success": strong,
        "weak_success": weak,
        "common_remelt_cells": common_cells,
        "common_fraction_of_smaller_melt": float(common_fraction),
        "near_reference_remelt_fraction": near_reference_remelt,
        "reference_mask": reference_summary,
        "common_remelt_mask": common_summary,
        "rows": rows,
        "common_mask": common_mask,
        "reference_metrics": reference_metrics,
        "common_metrics": common_metrics,
    }


def _window_mask(base_mask, bounds):
    dx = config.DOMAIN_LENGTH / config.NX
    centers = (np.arange(config.NX) + 0.5) * dx
    selected_x = (centers >= bounds[0]) & (centers <= bounds[1])
    return np.asarray(base_mask, dtype=bool) & selected_x[None, None, :]


def _program_matching(
    dynamic_replicates,
    endpoint_replicates,
    reference_mask,
):
    first_mask = _window_mask(reference_mask, FIRST_WINDOW_MM)
    second_mask = _window_mask(reference_mask, SECOND_WINDOW_MM)
    rows = []
    passed = 0
    for seed in sorted(dynamic_replicates):
        initial = endpoint_replicates[seed]["initial"]
        endpoint = {
            condition: {
                "first": normalized_morphology_metrics(
                    endpoint_replicates[seed][condition], initial, first_mask
                ),
                "second": normalized_morphology_metrics(
                    endpoint_replicates[seed][condition], initial, second_mask
                ),
            }
            for condition in ("near", "columnar")
        }
        for order, expected in (
            ("near_to_columnar", ("near", "columnar")),
            ("columnar_to_near", ("columnar", "near")),
        ):
            first = normalized_morphology_metrics(
                dynamic_replicates[seed][order], initial, first_mask
            )
            second = normalized_morphology_metrics(
                dynamic_replicates[seed][order], initial, second_mask
            )
            matched = morphology_distance(first, endpoint[expected[0]]["first"]) + morphology_distance(
                second, endpoint[expected[1]]["second"]
            )
            swapped = morphology_distance(first, endpoint[expected[1]]["first"]) + morphology_distance(
                second, endpoint[expected[0]]["second"]
            )
            ratio = float(swapped / max(matched, 1.0e-12))
            order_passed = ratio >= MINIMUM_PROGRAM_MATCHING_RATIO
            passed += int(order_passed)
            rows.append(
                {
                    "seed": seed,
                    "order": order,
                    "matched_distance": float(matched),
                    "swapped_distance": float(swapped),
                    "swapped_to_matched_ratio": ratio,
                    "passed": order_passed,
                }
            )
    required = max(2, 2 * int(math.ceil(0.8 * len(dynamic_replicates))))
    return {
        "success": bool(passed >= required),
        "passed_ordered_seed_cases": int(passed),
        "required_ordered_seed_cases": int(required),
        "rows": rows,
        "first_window_mm": list(FIRST_WINDOW_MM),
        "second_window_mm": list(SECOND_WINDOW_MM),
    }


def _local_profile_rows(
    labels,
    initial,
    diagnostics,
    reference_mask,
    *,
    seed,
    program_name,
    half_width=2,
):
    rows = []
    x_centers = (np.arange(config.NX) + 0.5) * config.DOMAIN_LENGTH / config.NX
    for x_index, x_position in enumerate(x_centers):
        start = max(0, x_index - int(half_width))
        stop = min(config.NX, x_index + int(half_width) + 1)
        mask = np.zeros_like(reference_mask, dtype=bool)
        mask[:, :, start:stop] = reference_mask[:, :, start:stop]
        if np.count_nonzero(mask) < 10:
            continue
        metrics = normalized_morphology_metrics(labels, initial, mask)
        crossing = (diagnostics["solidification_crossings"] > 0) & mask
        ratio = diagnostics["gradient_over_rate_k_s_m2"]
        rows.append(
            {
                "seed": int(seed),
                "program": program_name,
                "x_mm": float(x_position),
                "normalized_build_chord_ratio": metrics[
                    "normalized_build_chord_ratio"
                ],
                "boundary_edge_fraction_mean": metrics[
                    "boundary_edge_fraction_mean"
                ],
                "orientation_change_fraction": metrics[
                    "orientation_change_fraction"
                ],
                "remelt_fraction": float(np.mean(diagnostics["melt_mask"][mask])),
                "mean_gradient_over_rate_k_s_m2": (
                    float(np.mean(ratio[crossing])) if np.any(crossing) else 0.0
                ),
            }
        )
    return rows


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _atlas_case_row(case):
    return {
        "key": case["key"],
        "power_w": case["power_w"],
        "velocity_mm_s": case["velocity_mm_s"],
        "line_energy_j_mm": case["power_w"] / case["velocity_mm_s"],
        "num_steps": case["program"]["num_steps"],
        "integral_steps": case["program"]["integral_steps"],
        "simulation_seconds": case["simulation_seconds"],
        **case["thermal_summary"],
        **case["metrics_reference"],
    }


def binary_mask_iou(mask_a, mask_b):
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    union_count = int(np.count_nonzero(mask_a | mask_b))
    if union_count == 0:
        return 1.0
    intersection_count = int(np.count_nonzero(mask_a & mask_b))
    return float(intersection_count / union_count)


def _double_quadrature_validation(
    initial_eta,
    initial_ids,
    selected_cases,
    reference_mask,
    runtime_cache,
):
    rows = []
    for condition, baseline in selected_cases.items():
        refined_program = dict(baseline["program"])
        refined_program["integral_steps"] = 2 * int(
            baseline["program"]["integral_steps"]
        )
        print(f"running double-quadrature endpoint={condition}", flush=True)
        refined = _simulate_diagnostic_case(
            initial_eta, refined_program, runtime_cache
        )
        baseline_metrics = normalized_morphology_metrics(
            baseline["orientation_ids"], initial_ids, reference_mask
        )
        refined_metrics = normalized_morphology_metrics(
            refined["orientation_ids"], initial_ids, reference_mask
        )
        melt_iou = binary_mask_iou(
            baseline["melt_mask"], refined["melt_mask"]
        )
        hard_disagreement = float(
            np.mean(
                baseline["orientation_ids"][reference_mask]
                != refined["orientation_ids"][reference_mask]
            )
        )
        ratio_relative_change = abs(
            refined_metrics["normalized_build_chord_ratio"]
            / max(baseline_metrics["normalized_build_chord_ratio"], 1.0e-12)
            - 1.0
        )
        rows.append(
            {
                "condition": condition,
                "baseline_integral_steps": baseline["program"]["integral_steps"],
                "refined_integral_steps": refined_program["integral_steps"],
                "baseline_melt_cells": int(
                    np.count_nonzero(baseline["melt_mask"])
                ),
                "refined_melt_cells": int(
                    np.count_nonzero(refined["melt_mask"])
                ),
                "baseline_peak_temperature_k": float(
                    np.max(baseline["maximum_temperature"])
                ),
                "refined_peak_temperature_k": float(
                    np.max(refined["maximum_temperature"])
                ),
                "melt_mask_iou": melt_iou,
                "hard_orientation_disagreement_reference": hard_disagreement,
                "normalized_build_ratio_relative_change": float(
                    ratio_relative_change
                ),
                "stable": bool(
                    melt_iou >= 0.98
                    and hard_disagreement <= 0.05
                    and ratio_relative_change <= 0.05
                ),
            }
        )
    return {
        "stable": bool(all(row["stable"] for row in rows)),
        "rows": rows,
        "thresholds": {
            "minimum_melt_mask_iou": 0.98,
            "maximum_hard_orientation_disagreement": 0.05,
            "maximum_normalized_build_ratio_relative_change": 0.05,
        },
    }


def _iso_line_energy_summary(rows):
    groups = {}
    for row in rows:
        key = round(row["line_energy_j_mm"], 8)
        groups.setdefault(key, []).append(row)
    summaries = []
    for line_energy, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        ratio = np.asarray(
            [member["normalized_build_chord_ratio"] for member in members]
        )
        melt = np.asarray([member["melt_fraction_reference"] for member in members])
        summaries.append(
            {
                "line_energy_j_mm": line_energy,
                "case_count": len(members),
                "normalized_build_ratio_range": float(np.ptp(ratio)),
                "reference_remelt_fraction_range": float(np.ptp(melt)),
            }
        )
    return summaries


def run(
    output_directory,
    *,
    powers_w=DEFAULT_POWERS_W,
    velocities_mm_s=DEFAULT_VELOCITIES_MM_S,
    seeds=DEFAULT_SEEDS,
):
    output_directory = Path(output_directory)
    if output_directory.exists():
        allowed = {"reports", "numpy", "figures", "logs"}
        entries = list(output_directory.iterdir())
        unsafe = [entry for entry in entries if entry.name not in allowed]
        nonempty = [
            entry
            for entry in entries
            if entry.name != "logs" and entry.is_dir() and any(entry.iterdir())
        ]
        files = [entry for entry in entries if not entry.is_dir()]
        if unsafe or nonempty or files:
            raise FileExistsError(
                f"output directory contains prior artifacts: {output_directory}"
            )
    report_directory = output_directory / "reports"
    numpy_directory = output_directory / "numpy"
    figure_directory = output_directory / "figures"
    log_directory = output_directory / "logs"
    for directory in (
        report_directory,
        numpy_directory,
        figure_directory,
        log_directory,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    powers_w = tuple(sorted(float(value) for value in powers_w))
    velocities_mm_s = tuple(sorted(float(value) for value in velocities_mm_s))
    seeds = tuple(int(value) for value in seeds)
    if len(powers_w) < 2 or len(velocities_mm_s) < 1 or len(seeds) < 1:
        raise ValueError("the probe requires at least two powers, one velocity, and one seed")
    if any(value <= 0.0 for value in powers_w + velocities_mm_s):
        raise ValueError("powers and velocities must be positive")

    started = time.time()
    initial_by_seed = {}
    initial_ids_by_seed = {}
    for seed in seeds:
        initial_by_seed[seed], initial_ids_by_seed[seed] = _initial_orientation_ids(seed)

    runtime_cache = {}
    atlas_cases = []
    print("running constant P-v atlas", flush=True)
    for velocity in velocities_mm_s:
        for power in powers_w:
            key = _program_key(power, velocity)
            program = constant_program(power, velocity)
            print(f"running seed={seeds[0]} {key}", flush=True)
            diagnostics = _simulate_diagnostic_case(
                initial_by_seed[seeds[0]], program, runtime_cache
            )
            atlas_cases.append(
                {
                    "key": key,
                    "power_w": power,
                    "velocity_mm_s": velocity,
                    "program": program,
                    **diagnostics,
                }
            )

    reference_case = next(
        case
        for case in atlas_cases
        if case["power_w"] == max(powers_w)
        and case["velocity_mm_s"] == min(velocities_mm_s)
    )
    reference_mask = np.asarray(reference_case["melt_mask"], dtype=bool)
    if np.count_nonzero(reference_mask) < MINIMUM_COMMON_CELLS:
        raise RuntimeError("the highest line-energy case does not provide a usable remelt mask")
    for case in atlas_cases:
        case["metrics_reference"] = normalized_morphology_metrics(
            case["orientation_ids"], initial_ids_by_seed[seeds[0]], reference_mask
        )
        case["thermal_summary"] = _thermal_summary(case, reference_mask)

    near_condition, columnar_condition, selection_rows = select_endpoint_conditions(
        atlas_cases, reference_mask, initial_ids_by_seed[seeds[0]]
    )
    cases_by_key = {case["key"]: case for case in atlas_cases}
    near_case = cases_by_key[near_condition["key"]]
    columnar_case = cases_by_key[columnar_condition["key"]]
    print(
        "selected endpoints "
        f"near={near_case['key']} columnar={columnar_case['key']}",
        flush=True,
    )

    endpoint_replicates = {}
    for seed in seeds:
        endpoint_replicates[seed] = {
            "initial": initial_ids_by_seed[seed],
        }
        for condition, case in (("near", near_case), ("columnar", columnar_case)):
            if seed == seeds[0]:
                labels = case["orientation_ids"]
            else:
                print(f"running seed={seed} endpoint={condition}", flush=True)
                labels, seconds = _simulate_eta_case(
                    initial_by_seed[seed], case["program"], runtime_cache
                )
                print(
                    f"finished seed={seed} endpoint={condition} seconds={seconds:.3f}",
                    flush=True,
                )
            endpoint_replicates[seed][condition] = labels

    assessment = _replicate_assessment(
        endpoint_replicates,
        {
            "near": near_case["melt_mask"],
            "columnar": columnar_case["melt_mask"],
        },
        reference_mask,
    )
    quadrature_validation = _double_quadrature_validation(
        initial_by_seed[seeds[0]],
        initial_ids_by_seed[seeds[0]],
        {"near": near_case, "columnar": columnar_case},
        reference_mask,
        runtime_cache,
    )
    assessment["quadrature_stable"] = quadrature_validation["stable"]
    if not quadrature_validation["stable"]:
        assessment["strong_success"] = False
        assessment["weak_success"] = False
        assessment["classification"] = "not_separable"

    near_pv = (near_case["power_w"], near_case["velocity_mm_s"])
    columnar_pv = (columnar_case["power_w"], columnar_case["velocity_mm_s"])
    dynamic_programs = {
        "near_to_columnar": two_stage_program(near_pv, columnar_pv),
        "columnar_to_near": two_stage_program(columnar_pv, near_pv),
    }
    dynamic_diagnostics = {}
    dynamic_replicates = {seed: {} for seed in seeds}
    for order, program in dynamic_programs.items():
        print(f"running seed={seeds[0]} program={order}", flush=True)
        diagnostics = _simulate_diagnostic_case(
            initial_by_seed[seeds[0]], program, runtime_cache
        )
        dynamic_diagnostics[order] = diagnostics
        dynamic_replicates[seeds[0]][order] = diagnostics["orientation_ids"]
        for seed in seeds[1:]:
            print(f"running seed={seed} program={order}", flush=True)
            labels, seconds = _simulate_eta_case(
                initial_by_seed[seed], program, runtime_cache
            )
            dynamic_replicates[seed][order] = labels
            print(
                f"finished seed={seed} program={order} seconds={seconds:.3f}",
                flush=True,
            )

    program_matching = _program_matching(
        dynamic_replicates, endpoint_replicates, reference_mask
    )
    program_matching["morphology_programming_supported"] = bool(
        program_matching["success"]
        and assessment["classification"] != "not_separable"
    )
    program_matching["role"] = (
        "morphology_programming_test"
        if assessment["classification"] != "not_separable"
        else "negative_control_endpoint_order_tracking"
    )
    profile_rows = []
    for order, diagnostics in dynamic_diagnostics.items():
        for seed in seeds:
            profile_rows.extend(
                _local_profile_rows(
                    dynamic_replicates[seed][order],
                    initial_ids_by_seed[seed],
                    diagnostics,
                    reference_mask,
                    seed=seed,
                    program_name=order,
                )
            )

    atlas_rows = [_atlas_case_row(case) for case in atlas_cases]
    iso_energy = _iso_line_energy_summary(atlas_rows)
    _write_csv(report_directory / "atlas_cases.csv", atlas_rows)
    _write_csv(report_directory / "endpoint_selection.csv", selection_rows)
    _write_csv(report_directory / "endpoint_replicates.csv", assessment["rows"])
    _write_csv(report_directory / "program_matching.csv", program_matching["rows"])
    _write_csv(report_directory / "local_profiles.csv", profile_rows)
    _write_csv(report_directory / "iso_line_energy.csv", iso_energy)
    _write_csv(
        report_directory / "quadrature_validation.csv",
        quadrature_validation["rows"],
    )

    atlas_shape = (len(velocities_mm_s), len(powers_w))
    atlas_orientation = np.stack(
        [case["orientation_ids"] for case in atlas_cases]
    ).reshape(*atlas_shape, config.NZ, config.NY, config.NX)
    atlas_build_ratio = np.asarray(
        [case["metrics_reference"]["normalized_build_chord_ratio"] for case in atlas_cases]
    ).reshape(atlas_shape)
    atlas_remelt = np.asarray(
        [case["thermal_summary"]["melt_fraction_reference"] for case in atlas_cases]
    ).reshape(atlas_shape)
    atlas_gr = np.asarray(
        [case["thermal_summary"]["mean_gradient_over_rate_k_s_m2"] for case in atlas_cases]
    ).reshape(atlas_shape)
    np.savez_compressed(
        numpy_directory / "atlas.npz",
        powers_w=np.asarray(powers_w),
        velocities_mm_s=np.asarray(velocities_mm_s),
        orientation_ids=atlas_orientation,
        normalized_build_chord_ratio=atlas_build_ratio,
        reference_remelt_fraction=atlas_remelt,
        mean_gradient_over_rate_k_s_m2=atlas_gr,
        reference_mask=reference_mask.astype(np.uint8),
    )
    np.savez_compressed(
        numpy_directory / "selected_cases.npz",
        near_orientation_ids=near_case["orientation_ids"],
        columnar_orientation_ids=columnar_case["orientation_ids"],
        near_melt_mask=near_case["melt_mask"].astype(np.uint8),
        columnar_melt_mask=columnar_case["melt_mask"].astype(np.uint8),
        common_melt_mask=assessment["common_mask"].astype(np.uint8),
        near_maximum_temperature=near_case["maximum_temperature"],
        columnar_maximum_temperature=columnar_case["maximum_temperature"],
        near_gradient_over_rate=near_case["gradient_over_rate_k_s_m2"],
        columnar_gradient_over_rate=columnar_case["gradient_over_rate_k_s_m2"],
    )
    np.savez_compressed(
        numpy_directory / "dynamic_programs.npz",
        near_to_columnar_orientation_ids=dynamic_replicates[seeds[0]][
            "near_to_columnar"
        ],
        columnar_to_near_orientation_ids=dynamic_replicates[seeds[0]][
            "columnar_to_near"
        ],
        near_to_columnar_melt_mask=dynamic_diagnostics["near_to_columnar"][
            "melt_mask"
        ].astype(np.uint8),
        columnar_to_near_melt_mask=dynamic_diagnostics["columnar_to_near"][
            "melt_mask"
        ].astype(np.uint8),
        near_to_columnar_gradient_over_rate=dynamic_diagnostics[
            "near_to_columnar"
        ]["gradient_over_rate_k_s_m2"],
        columnar_to_near_gradient_over_rate=dynamic_diagnostics[
            "columnar_to_near"
        ]["gradient_over_rate_k_s_m2"],
        near_to_columnar_power=dynamic_programs["near_to_columnar"]["power_schedule"],
        near_to_columnar_velocity=dynamic_programs["near_to_columnar"][
            "velocity_schedule"
        ],
        near_to_columnar_position=dynamic_programs["near_to_columnar"][
            "source_position_schedule"
        ],
        columnar_to_near_power=dynamic_programs["columnar_to_near"]["power_schedule"],
        columnar_to_near_velocity=dynamic_programs["columnar_to_near"][
            "velocity_schedule"
        ],
        columnar_to_near_position=dynamic_programs["columnar_to_near"][
            "source_position_schedule"
        ],
    )

    report = {
        "experiment": "reduced_isotropic_allen_cahn_pv_morphology_probe",
        "model": "isotropic_allen_cahn_without_anisotropy_or_nucleation",
        "claim_boundary": (
            "near-equiaxed/columnar-like orientation-domain classification only; "
            "not new-grain formation and not CET"
        ),
        "forward_only": True,
        "vgg_used": False,
        "optimizer_updates": 0,
        "grid_nx_ny_nz": [config.NX, config.NY, config.NZ],
        "num_orientations": config.NUM_ORIENTATIONS,
        "dt_s": config.DT,
        "track_start_mm": TRACK_START_MM,
        "track_stop_mm": TRACK_STOP_MM,
        "switch_position_mm": SWITCH_POSITION_MM,
        "cooling_time_s": COOLING_TIME_S,
        "powers_w": list(powers_w),
        "velocities_mm_s": list(velocities_mm_s),
        "seeds": list(seeds),
        "reference_case": reference_case["key"],
        "selected_near_equiaxed_condition": near_condition,
        "selected_columnar_condition": columnar_condition,
        "assessment": {
            key: value
            for key, value in assessment.items()
            if key
            not in {
                "rows",
                "common_mask",
                "reference_metrics",
                "common_metrics",
            }
        },
        "program_matching": {
            key: value for key, value in program_matching.items() if key != "rows"
        },
        "quadrature_validation": quadrature_validation,
        "iso_line_energy_controls": iso_energy,
        "acceptance_thresholds": {
            "minimum_common_cells": MINIMUM_COMMON_CELLS,
            "minimum_common_fraction": MINIMUM_COMMON_FRACTION,
            "near_equiaxed_normalized_bounds": list(
                NEAR_EQUIAXED_NORMALIZED_BOUNDS
            ),
            "columnar_normalized_minimum": COLUMNAR_NORMALIZED_MINIMUM,
            "maximum_retained_remelt_fraction": MAXIMUM_RETAINED_REMELT_FRACTION,
            "minimum_effect_to_seed_ratio": MINIMUM_EFFECT_TO_SEED_RATIO,
            "minimum_program_matching_ratio": MINIMUM_PROGRAM_MATCHING_RATIO,
        },
        "thermal_metric_units": {
            "gradient": "K/m",
            "solidification_rate": "m/s",
            "gradient_over_rate": "K s/m^2",
        },
        "elapsed_seconds": time.time() - started,
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    with (report_directory / "report.json").open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
    print(
        f"classification={assessment['classification']} "
        f"program_success={program_matching['success']}",
        flush=True,
    )
    print(f"saved probe to {output_directory.resolve()}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--powers",
        type=float,
        nargs="+",
        default=DEFAULT_POWERS_W,
    )
    parser.add_argument(
        "--velocities",
        type=float,
        nargs="+",
        default=DEFAULT_VELOCITIES_MM_S,
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
    )
    options = parser.parse_args()
    run(
        options.output_dir,
        powers_w=options.powers,
        velocities_mm_s=options.velocities,
        seeds=options.seeds,
    )


if __name__ == "__main__":
    main()
