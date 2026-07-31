"""Forward-only capability audit for the reduced isotropic Allen--Cahn model."""

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design import config
from src.pf.shsh_design.problem import build_forward_problem
from src.pf.vgg_design import boundaries


DEFAULT_POWERS_W = (100.0, 150.0, 200.0, 250.0, 300.0)
DEFAULT_ROI_ZX = (3, 24, 0, 96)
DEFAULT_MELT_STRIDE = 20
DEFAULT_SENSITIVITY_BINS = 8
SOFT_BETA = 100.0
ENDPOINT_MINIMUM_MAX_MELT_FRACTION = 0.20
ENDPOINT_MINIMUM_COMMON_FRACTION = 0.80
ENDPOINT_MINIMUM_COMMON_CELLS = 100
TRANSITION_HALF_WIDTH_FRACTION = 0.08


def constant_power_schedule(time_grid, power_w):
    return jnp.full_like(time_grid, float(power_w))


def step_power_schedule(
    time_grid,
    first_power_w,
    second_power_w,
    switch_time=config.T_OFF / 2.0,
):
    return jnp.where(
        time_grid < float(switch_time),
        float(first_power_w),
        float(second_power_w),
    )


def perturbed_bin_schedule(
    time_grid,
    baseline_power_w,
    bin_index,
    bin_count,
    delta_power_w,
):
    if not 0 <= int(bin_index) < int(bin_count):
        raise ValueError("bin_index is outside the active power bins")
    edges = jnp.linspace(0.0, config.T_OFF, int(bin_count) + 1)
    start = edges[int(bin_index)]
    stop = edges[int(bin_index) + 1]
    if int(bin_index) == int(bin_count) - 1:
        in_bin = (time_grid >= start) & (time_grid <= stop)
    else:
        in_bin = (time_grid >= start) & (time_grid < stop)
    active = time_grid <= config.T_OFF
    return jnp.where(
        active & in_bin,
        float(baseline_power_w) + float(delta_power_w),
        float(baseline_power_w),
    )


def _masked_run_lengths(labels, mask, axis, spacing):
    labels = np.asarray(labels)
    mask = np.asarray(mask, dtype=bool)
    if labels.shape != mask.shape:
        raise ValueError("labels and mask must have the same shape")
    if axis < 0:
        axis += labels.ndim
    if not 0 <= axis < labels.ndim:
        raise ValueError("axis is outside the label dimensions")
    moved_labels = np.moveaxis(labels, axis, -1).reshape(-1, labels.shape[axis])
    moved_mask = np.moveaxis(mask, axis, -1).reshape(-1, mask.shape[axis])
    lengths = []
    for line_labels, line_mask in zip(moved_labels, moved_mask):
        start = None
        previous_label = None
        run_length = 0
        for label, valid in zip(line_labels, line_mask):
            if not valid:
                if start is not None:
                    lengths.append(run_length * spacing)
                start = None
                previous_label = None
                run_length = 0
                continue
            if start is None:
                start = True
                previous_label = label
                run_length = 1
            elif label == previous_label:
                run_length += 1
            else:
                lengths.append(run_length * spacing)
                previous_label = label
                run_length = 1
        if start is not None:
            lengths.append(run_length * spacing)
    return np.asarray(lengths, dtype=np.float64)


def _edge_fraction(labels, mask, axis):
    lower = [slice(None)] * labels.ndim
    upper = [slice(None)] * labels.ndim
    lower[axis] = slice(None, -1)
    upper[axis] = slice(1, None)
    lower = tuple(lower)
    upper = tuple(upper)
    valid = mask[lower] & mask[upper]
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return float("nan")
    return float(np.count_nonzero((labels[lower] != labels[upper]) & valid) / valid_count)


def morphology_metrics(
    orientation_ids,
    initial_orientation_ids,
    mask,
    *,
    dx=config.DOMAIN_LENGTH / config.NX,
    dz=config.DOMAIN_HEIGHT / config.NZ,
):
    orientation_ids = np.asarray(orientation_ids)
    initial_orientation_ids = np.asarray(initial_orientation_ids)
    mask = np.asarray(mask, dtype=bool)
    if orientation_ids.shape != initial_orientation_ids.shape:
        raise ValueError("initial and final orientation arrays must match")
    if orientation_ids.shape != mask.shape:
        raise ValueError("orientation arrays and mask must match")
    selected_cells = int(np.count_nonzero(mask))
    if selected_cells == 0:
        raise ValueError("morphology mask is empty")

    chords_x = _masked_run_lengths(orientation_ids, mask, axis=2, spacing=dx)
    chords_z = _masked_run_lengths(orientation_ids, mask, axis=0, spacing=dz)
    mean_x = float(np.mean(chords_x))
    mean_z = float(np.mean(chords_z))
    median_x = float(np.median(chords_x))
    median_z = float(np.median(chords_z))
    ratio = mean_z / max(mean_x, np.finfo(np.float64).tiny)
    anisotropy = (mean_z - mean_x) / max(
        mean_z + mean_x,
        np.finfo(np.float64).tiny,
    )
    boundary_x = _edge_fraction(orientation_ids, mask, axis=2)
    boundary_z = _edge_fraction(orientation_ids, mask, axis=0)
    boundary_density = float(np.nanmean((boundary_x, boundary_z)))
    return {
        "selected_cells": selected_cells,
        "orientation_change_fraction": float(
            np.mean(orientation_ids[mask] != initial_orientation_ids[mask])
        ),
        "active_orientation_count": int(np.unique(orientation_ids[mask]).size),
        "boundary_edge_fraction_x": boundary_x,
        "boundary_edge_fraction_z": boundary_z,
        "boundary_edge_fraction_mean": boundary_density,
        "mean_chord_x": mean_x,
        "mean_chord_z": mean_z,
        "median_chord_x": median_x,
        "median_chord_z": median_z,
        "p90_chord_x": float(np.percentile(chords_x, 90.0)),
        "p90_chord_z": float(np.percentile(chords_z, 90.0)),
        "columnarity_ratio_z_over_x": float(ratio),
        "directional_anisotropy_z_minus_x": float(anisotropy),
        "chord_count_x": int(chords_x.size),
        "chord_count_z": int(chords_z.size),
    }


def local_morphology_profiles(orientation_ids, initial_orientation_ids, mask):
    orientation_ids = np.asarray(orientation_ids)
    initial_orientation_ids = np.asarray(initial_orientation_ids)
    mask = np.asarray(mask, dtype=bool)
    nx = orientation_ids.shape[2]
    boundary_x = np.full(nx, np.nan, dtype=np.float64)
    boundary_z = np.full(nx, np.nan, dtype=np.float64)
    change = np.full(nx, np.nan, dtype=np.float64)
    melt_fraction = np.mean(mask, axis=(0, 1), dtype=np.float64)

    for x_index in range(nx):
        local_mask = mask[:, :, x_index]
        if np.any(local_mask):
            change[x_index] = np.mean(
                orientation_ids[:, :, x_index][local_mask]
                != initial_orientation_ids[:, :, x_index][local_mask]
            )
        if x_index > 0:
            valid_x = mask[:, :, x_index - 1] & local_mask
            if np.any(valid_x):
                boundary_x[x_index] = np.mean(
                    orientation_ids[:, :, x_index - 1][valid_x]
                    != orientation_ids[:, :, x_index][valid_x]
                )
        if orientation_ids.shape[0] > 1:
            valid_z = mask[:-1, :, x_index] & mask[1:, :, x_index]
            if np.any(valid_z):
                boundary_z[x_index] = np.mean(
                    orientation_ids[:-1, :, x_index][valid_z]
                    != orientation_ids[1:, :, x_index][valid_z]
                )

    stacked_boundaries = np.stack((boundary_x, boundary_z))
    finite_boundary_count = np.sum(np.isfinite(stacked_boundaries), axis=0)
    density = np.divide(
        np.nansum(stacked_boundaries, axis=0),
        finite_boundary_count,
        out=np.full(nx, np.nan, dtype=np.float64),
        where=finite_boundary_count > 0,
    )
    columnarity = (boundary_x - boundary_z) / np.maximum(
        boundary_x + boundary_z,
        np.finfo(np.float64).tiny,
    )
    return {
        "boundary_x": boundary_x,
        "boundary_z": boundary_z,
        "boundary_density": density,
        "columnarity_proxy": columnarity,
        "orientation_change_fraction": change,
        "melt_fraction": melt_fraction,
    }


def morphology_distance(first, second):
    epsilon = np.finfo(np.float64).tiny
    vector_first = np.asarray(
        [
            np.log(first["boundary_edge_fraction_mean"] + epsilon),
            np.log(first["mean_chord_x"] + epsilon),
            np.log(first["mean_chord_z"] + epsilon),
            np.log(first["columnarity_ratio_z_over_x"] + epsilon),
        ],
        dtype=np.float64,
    )
    vector_second = np.asarray(
        [
            np.log(second["boundary_edge_fraction_mean"] + epsilon),
            np.log(second["mean_chord_x"] + epsilon),
            np.log(second["mean_chord_z"] + epsilon),
            np.log(second["columnarity_ratio_z_over_x"] + epsilon),
        ],
        dtype=np.float64,
    )
    return float(np.linalg.norm(vector_first - vector_second))


def select_endpoint_pair(constant_cases, initial_orientation_ids):
    if len(constant_cases) < 2:
        raise ValueError("at least two constant-power cases are required")
    maximum_melt_cells = max(case["melt_cells"] for case in constant_cases)
    pair_rows = []
    for first_index, first in enumerate(constant_cases[:-1]):
        for second in constant_cases[first_index + 1 :]:
            common = first["melt_mask"] & second["melt_mask"]
            common_cells = int(np.count_nonzero(common))
            minimum_case_melt = min(first["melt_cells"], second["melt_cells"])
            common_fraction = common_cells / max(minimum_case_melt, 1)
            sufficiently_melted = (
                first["melt_cells"]
                >= ENDPOINT_MINIMUM_MAX_MELT_FRACTION * maximum_melt_cells
                and second["melt_cells"]
                >= ENDPOINT_MINIMUM_MAX_MELT_FRACTION * maximum_melt_cells
            )
            eligible = (
                sufficiently_melted
                and common_cells >= ENDPOINT_MINIMUM_COMMON_CELLS
                and common_fraction >= ENDPOINT_MINIMUM_COMMON_FRACTION
            )
            if common_cells:
                first_metrics = morphology_metrics(
                    first["orientation_ids"],
                    initial_orientation_ids,
                    common,
                )
                second_metrics = morphology_metrics(
                    second["orientation_ids"],
                    initial_orientation_ids,
                    common,
                )
                disagreement = float(
                    np.mean(
                        first["orientation_ids"][common]
                        != second["orientation_ids"][common]
                    )
                )
                distance = morphology_distance(first_metrics, second_metrics)
            else:
                disagreement = 0.0
                distance = 0.0
            score = disagreement + 0.25 * distance
            pair_rows.append(
                {
                    "first_power_w": first["power_w"],
                    "second_power_w": second["power_w"],
                    "first_melt_cells": first["melt_cells"],
                    "second_melt_cells": second["melt_cells"],
                    "common_melt_cells": common_cells,
                    "common_fraction_of_smaller_melt": common_fraction,
                    "hard_orientation_disagreement": disagreement,
                    "morphology_distance": distance,
                    "selection_score": score,
                    "eligible": bool(eligible),
                }
            )

    eligible_rows = [row for row in pair_rows if row["eligible"]]
    fallback_used = not eligible_rows
    candidates = eligible_rows or [
        row
        for row in pair_rows
        if row["common_melt_cells"] >= ENDPOINT_MINIMUM_COMMON_CELLS
    ]
    if not candidates:
        raise ValueError("no endpoint pair has a nontrivial common-remelt region")
    selected = max(
        candidates,
        key=lambda row: (
            row["selection_score"],
            row["second_power_w"] - row["first_power_w"],
        ),
    )
    selected = dict(selected)
    selected["fallback_used"] = fallback_used
    return selected, pair_rows


def _make_runtime(problem, roi):
    return {
        "problem": problem,
        "simulate": jax.jit(problem.simulate),
        "temperature": jax.jit(
            lambda step, power: problem.get_temperature(step, power)[:, 0]
        ),
        "render_soft": jax.jit(
            lambda eta: boundaries.soft_xz_boundaries(
                eta,
                roi,
                SOFT_BETA,
            )
        ),
        "render_hard": jax.jit(
            lambda eta: boundaries.hard_xz_boundaries(eta, roi)
        ),
    }


def _temperature_history(runtime, power_schedule, stride):
    steps = list(range(0, config.NUM_STEPS + 1, int(stride)))
    if steps[-1] != config.NUM_STEPS:
        steps.append(config.NUM_STEPS)
    maximum = np.full(
        (config.NZ, config.NY, config.NX),
        -np.inf,
        dtype=np.float32,
    )
    exposure_samples = np.zeros_like(maximum, dtype=np.int16)
    peak_temperature = -np.inf
    for step in steps:
        temperature = np.asarray(
            runtime["temperature"](
                jnp.asarray(step, dtype=jnp.int32),
                power_schedule,
            )
        ).reshape(config.NZ, config.NY, config.NX)
        maximum = np.maximum(maximum, temperature)
        exposure_samples += temperature >= config.T_MELT
        peak_temperature = max(peak_temperature, float(np.max(temperature)))
    return {
        "melt_mask": maximum >= config.T_MELT,
        "maximum_temperature": maximum,
        "melt_exposure_samples": exposure_samples,
        "peak_temperature": float(peak_temperature),
        "sampled_steps": np.asarray(steps, dtype=np.int32),
    }


def _soft_profile(soft_boundaries):
    return np.mean(
        np.asarray(soft_boundaries, dtype=np.float64),
        axis=(0, 1),
    )


def _simulate_state(runtime, power_schedule):
    start = time.time()
    eta = runtime["simulate"](power_schedule)
    eta.block_until_ready()
    simulation_seconds = time.time() - start
    eta_grid = np.asarray(eta).reshape(
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    orientation_ids = np.argmax(eta_grid, axis=-1).astype(np.int16)
    soft_boundary = np.asarray(runtime["render_soft"](eta), dtype=np.float32)
    hard_boundary = np.asarray(runtime["render_hard"](eta), dtype=np.float32)
    return {
        "orientation_ids": orientation_ids,
        "soft_boundary": soft_boundary,
        "hard_boundary": hard_boundary,
        "soft_profile": _soft_profile(soft_boundary),
        "soft_hard_mse": float(np.mean((soft_boundary - hard_boundary) ** 2)),
        "simulation_seconds": simulation_seconds,
    }


def _case_record(
    *,
    name,
    seed,
    schedule_kind,
    power_schedule,
    state,
    thermal,
    initial_orientation_ids,
):
    melt_mask = thermal["melt_mask"]
    power_schedule_np = np.asarray(power_schedule, dtype=np.float32)
    active_time_mask = (
        np.arange(power_schedule_np.size, dtype=np.float64) * config.DT
        <= config.T_OFF
    )
    metrics = morphology_metrics(
        state["orientation_ids"],
        initial_orientation_ids,
        melt_mask,
    )
    profiles = local_morphology_profiles(
        state["orientation_ids"],
        initial_orientation_ids,
        melt_mask,
    )
    return {
        "name": name,
        "seed": int(seed),
        "schedule_kind": schedule_kind,
        "power_minimum_w": float(np.min(power_schedule_np)),
        "power_maximum_w": float(np.max(power_schedule_np)),
        "power_mean_active_w": float(
            np.mean(power_schedule_np[active_time_mask])
        ),
        "peak_temperature": thermal["peak_temperature"],
        "melt_cells": int(np.count_nonzero(melt_mask)),
        "melt_fraction": float(np.mean(melt_mask)),
        "soft_hard_mse_beta100": state["soft_hard_mse"],
        "simulation_seconds": state["simulation_seconds"],
        "metrics_own_melt": metrics,
        "orientation_ids": state["orientation_ids"],
        "melt_mask": melt_mask,
        "maximum_temperature": thermal["maximum_temperature"],
        "melt_exposure_samples": thermal["melt_exposure_samples"],
        "soft_boundary": state["soft_boundary"],
        "hard_boundary": state["hard_boundary"],
        "soft_profile": state["soft_profile"],
        "profiles_own_melt": profiles,
        "power_schedule": power_schedule_np,
    }


def _json_case(case):
    return {
        key: value
        for key, value in case.items()
        if key
        not in {
            "orientation_ids",
            "melt_mask",
            "maximum_temperature",
            "melt_exposure_samples",
            "soft_boundary",
            "hard_boundary",
            "soft_profile",
            "profiles_own_melt",
            "power_schedule",
        }
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _flatten_case_rows(cases):
    rows = []
    for case in cases:
        row = {
            "name": case["name"],
            "seed": case["seed"],
            "schedule_kind": case["schedule_kind"],
            "power_minimum_w": case["power_minimum_w"],
            "power_maximum_w": case["power_maximum_w"],
            "power_mean_active_w": case["power_mean_active_w"],
            "peak_temperature": case["peak_temperature"],
            "melt_cells": case["melt_cells"],
            "melt_fraction": case["melt_fraction"],
            "soft_hard_mse_beta100": case["soft_hard_mse_beta100"],
            "simulation_seconds": case["simulation_seconds"],
        }
        row.update(case["metrics_own_melt"])
        rows.append(row)
    return rows


def _region_mask(base_mask, x_start, x_stop):
    x_indices = np.arange(config.NX)[None, None, :]
    return base_mask & (x_indices >= int(x_start)) & (x_indices < int(x_stop))


def _step_programmability(
    cases_by_name,
    initial_ids_by_seed,
    low_power,
    high_power,
):
    switch_index = int(round(config.X_START / (config.DOMAIN_LENGTH / config.NX)))
    switch_index += int(
        round(
            config.VELOCITY
            * (config.T_OFF / 2.0)
            / (config.DOMAIN_LENGTH / config.NX)
        )
    )
    transition_half_width = max(
        1,
        int(round(TRANSITION_HALF_WIDTH_FRACTION * config.NX)),
    )
    left_stop = max(1, switch_index - transition_half_width)
    right_start = min(config.NX - 1, switch_index + transition_half_width)
    output = {
        "switch_x_index": switch_index,
        "transition_half_width_cells": transition_half_width,
        "left_x_stop": left_stop,
        "right_x_start": right_start,
        "by_seed": {},
    }

    for seed in sorted(initial_ids_by_seed):
        prefix = f"seed{seed}"
        names = {
            "low": f"{prefix}_const_{low_power:g}",
            "high": f"{prefix}_const_{high_power:g}",
            "low_to_high": f"{prefix}_step_{low_power:g}_to_{high_power:g}",
            "high_to_low": f"{prefix}_step_{high_power:g}_to_{low_power:g}",
        }
        selected = {
            key: cases_by_name[name]
            for key, name in names.items()
        }
        common = np.logical_and.reduce(
            [case["melt_mask"] for case in selected.values()]
        )
        region_masks = {
            "left": _region_mask(common, 0, left_stop),
            "right": _region_mask(common, right_start, config.NX),
        }
        region_metrics = {}
        for case_name, case in selected.items():
            region_metrics[case_name] = {}
            for region_name, mask in region_masks.items():
                region_metrics[case_name][region_name] = morphology_metrics(
                    case["orientation_ids"],
                    initial_ids_by_seed[seed],
                    mask,
                )

        low_to_high_matched = (
            morphology_distance(
                region_metrics["low_to_high"]["left"],
                region_metrics["low"]["left"],
            )
            + morphology_distance(
                region_metrics["low_to_high"]["right"],
                region_metrics["high"]["right"],
            )
        )
        low_to_high_swapped = (
            morphology_distance(
                region_metrics["low_to_high"]["left"],
                region_metrics["high"]["left"],
            )
            + morphology_distance(
                region_metrics["low_to_high"]["right"],
                region_metrics["low"]["right"],
            )
        )
        high_to_low_matched = (
            morphology_distance(
                region_metrics["high_to_low"]["left"],
                region_metrics["high"]["left"],
            )
            + morphology_distance(
                region_metrics["high_to_low"]["right"],
                region_metrics["low"]["right"],
            )
        )
        high_to_low_swapped = (
            morphology_distance(
                region_metrics["high_to_low"]["left"],
                region_metrics["low"]["left"],
            )
            + morphology_distance(
                region_metrics["high_to_low"]["right"],
                region_metrics["high"]["right"],
            )
        )
        output["by_seed"][str(seed)] = {
            "common_melt_cells": int(np.count_nonzero(common)),
            "left_cells": int(np.count_nonzero(region_masks["left"])),
            "right_cells": int(np.count_nonzero(region_masks["right"])),
            "region_metrics": region_metrics,
            "low_to_high_matched_distance": low_to_high_matched,
            "low_to_high_swapped_distance": low_to_high_swapped,
            "low_to_high_programmability_margin": (
                low_to_high_swapped - low_to_high_matched
            ),
            "high_to_low_matched_distance": high_to_low_matched,
            "high_to_low_swapped_distance": high_to_low_swapped,
            "high_to_low_programmability_margin": (
                high_to_low_swapped - high_to_low_matched
            ),
        }
    return output


def _seed_robustness(
    cases_by_name,
    initial_ids_by_seed,
    low_power,
    high_power,
):
    common = np.logical_and.reduce(
        [
            cases_by_name[f"seed{seed}_const_{power:g}"]["melt_mask"]
            for seed in initial_ids_by_seed
            for power in (low_power, high_power)
        ]
    )
    metrics = {}
    for seed in sorted(initial_ids_by_seed):
        metrics[str(seed)] = {}
        for power in (low_power, high_power):
            case = cases_by_name[f"seed{seed}_const_{power:g}"]
            metrics[str(seed)][f"{power:g}"] = morphology_metrics(
                case["orientation_ids"],
                initial_ids_by_seed[seed],
                common,
            )
    power_distances = [
        morphology_distance(
            metrics[str(seed)][f"{low_power:g}"],
            metrics[str(seed)][f"{high_power:g}"],
        )
        for seed in sorted(initial_ids_by_seed)
    ]
    seed_distances = [
        morphology_distance(
            metrics["1"][f"{power:g}"],
            metrics["2"][f"{power:g}"],
        )
        for power in (low_power, high_power)
    ]
    mean_power = float(np.mean(power_distances))
    mean_seed = float(np.mean(seed_distances))
    return {
        "common_melt_cells": int(np.count_nonzero(common)),
        "metrics": metrics,
        "power_effect_distances": power_distances,
        "seed_effect_distances": seed_distances,
        "mean_power_effect_distance": mean_power,
        "mean_seed_effect_distance": mean_seed,
        "power_to_seed_effect_ratio": mean_power
        / max(mean_seed, np.finfo(np.float64).tiny),
    }


def _sensitivity_audit(
    runtime,
    initial_orientation_ids,
    baseline_power_w,
    low_power_w,
    high_power_w,
    melt_mask,
    bin_count,
):
    delta_power_w = max(
        5.0,
        min(20.0, 0.10 * abs(float(high_power_w) - float(low_power_w))),
    )
    time_grid = runtime["problem"].time_grid
    rows = []
    sensitivity = []
    hard_disagreement = []
    for bin_index in range(int(bin_count)):
        plus_schedule = perturbed_bin_schedule(
            time_grid,
            baseline_power_w,
            bin_index,
            bin_count,
            delta_power_w,
        )
        minus_schedule = perturbed_bin_schedule(
            time_grid,
            baseline_power_w,
            bin_index,
            bin_count,
            -delta_power_w,
        )
        plus = _simulate_state(runtime, plus_schedule)
        minus = _simulate_state(runtime, minus_schedule)
        sensitivity.append(
            (plus["soft_profile"] - minus["soft_profile"])
            / (2.0 * delta_power_w)
        )
        disagreement = float(
            np.mean(
                plus["orientation_ids"][melt_mask]
                != minus["orientation_ids"][melt_mask]
            )
        )
        hard_disagreement.append(disagreement)
        plus_metrics = morphology_metrics(
            plus["orientation_ids"],
            initial_orientation_ids,
            melt_mask,
        )
        minus_metrics = morphology_metrics(
            minus["orientation_ids"],
            initial_orientation_ids,
            melt_mask,
        )
        rows.append(
            {
                "bin_index": bin_index,
                "delta_power_w": delta_power_w,
                "hard_orientation_disagreement": disagreement,
                "morphology_distance_plus_minus": morphology_distance(
                    plus_metrics,
                    minus_metrics,
                ),
                "plus_simulation_seconds": plus["simulation_seconds"],
                "minus_simulation_seconds": minus["simulation_seconds"],
            }
        )
        print(
            f"sensitivity bin={bin_index} "
            f"hard_disagreement={disagreement:.6f}",
            flush=True,
        )

    sensitivity = np.asarray(sensitivity, dtype=np.float64)
    z_start, z_stop, x_start, x_stop = DEFAULT_ROI_ZX
    del z_start, z_stop
    x_coordinates = np.linspace(
        x_start * config.DOMAIN_LENGTH / config.NX,
        x_stop * config.DOMAIN_LENGTH / config.NX,
        sensitivity.shape[1],
    )
    time_edges = np.linspace(0.0, config.T_OFF, int(bin_count) + 1)
    expected_centers = config.X_START + config.VELOCITY * 0.5 * (
        time_edges[:-1] + time_edges[1:]
    )
    centroids = []
    diagonal_mass_fraction = []
    for bin_index, row in enumerate(sensitivity):
        weights = np.abs(row)
        total = float(np.sum(weights))
        if total == 0.0:
            centroids.append(float("nan"))
            diagonal_mass_fraction.append(0.0)
            continue
        centroids.append(float(np.sum(weights * x_coordinates) / total))
        lower = config.X_START + config.VELOCITY * time_edges[bin_index]
        upper = config.X_START + config.VELOCITY * time_edges[bin_index + 1]
        inside = (x_coordinates >= lower) & (x_coordinates <= upper)
        diagonal_mass_fraction.append(float(np.sum(weights[inside]) / total))

    singular_values = np.linalg.svd(
        np.nan_to_num(sensitivity),
        compute_uv=False,
    )
    normalized_singular_values = (
        singular_values / singular_values[0]
        if singular_values.size and singular_values[0] > 0.0
        else singular_values
    )
    participation_rank = (
        float(np.sum(singular_values) ** 2 / np.sum(singular_values**2))
        if np.any(singular_values)
        else 0.0
    )
    finite = np.isfinite(centroids)
    localization_correlation = (
        float(np.corrcoef(expected_centers[finite], np.asarray(centroids)[finite])[0, 1])
        if np.count_nonzero(finite) >= 2
        else float("nan")
    )
    return {
        "rows": rows,
        "sensitivity": sensitivity,
        "x_coordinates": x_coordinates,
        "expected_centers": expected_centers,
        "sensitivity_centroids": np.asarray(centroids),
        "diagonal_mass_fraction": np.asarray(diagonal_mass_fraction),
        "hard_disagreement": np.asarray(hard_disagreement),
        "singular_values": singular_values,
        "normalized_singular_values": normalized_singular_values,
        "participation_rank": participation_rank,
        "localization_correlation": localization_correlation,
        "delta_power_w": delta_power_w,
        "baseline_power_w": baseline_power_w,
    }


def _save_case_arrays(numpy_directory, cases, initial_ids_by_seed, time_grid):
    states = {}
    profiles = {}
    schedules = {"time": np.asarray(time_grid)}
    thermal = {}
    for seed, values in initial_ids_by_seed.items():
        states[f"seed{seed}_initial_orientation_ids"] = values
    for case in cases:
        name = case["name"]
        states[f"{name}_orientation_ids"] = case["orientation_ids"]
        states[f"{name}_hard_boundary"] = case["hard_boundary"]
        states[f"{name}_soft_boundary_beta100"] = case["soft_boundary"]
        states[f"{name}_melt_mask"] = case["melt_mask"].astype(np.uint8)
        profiles[f"{name}_soft_boundary"] = case["soft_profile"]
        for profile_name, values in case["profiles_own_melt"].items():
            profiles[f"{name}_{profile_name}"] = values
        schedules[name] = case["power_schedule"]
        thermal[f"{name}_maximum_temperature"] = case["maximum_temperature"]
        thermal[f"{name}_melt_exposure_samples"] = case[
            "melt_exposure_samples"
        ]
    np.savez_compressed(numpy_directory / "states.npz", **states)
    np.savez_compressed(numpy_directory / "profiles.npz", **profiles)
    np.savez_compressed(numpy_directory / "power_schedules.npz", **schedules)
    np.savez_compressed(numpy_directory / "thermal.npz", **thermal)


def run(
    output_directory,
    *,
    powers_w=DEFAULT_POWERS_W,
    melt_stride=DEFAULT_MELT_STRIDE,
    sensitivity_bins=DEFAULT_SENSITIVITY_BINS,
):
    output_directory = Path(output_directory)
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output_directory}"
        )
    reports = output_directory / "reports"
    numpy_directory = output_directory / "numpy"
    for directory in (reports, numpy_directory):
        directory.mkdir(parents=True, exist_ok=True)

    powers_w = tuple(sorted(float(value) for value in powers_w))
    if len(powers_w) < 2:
        raise ValueError("at least two constant powers are required")
    if powers_w[0] < config.POWER_MIN or powers_w[-1] > config.POWER_MAX:
        raise ValueError(
            f"powers must stay within [{config.POWER_MIN}, {config.POWER_MAX}] W"
        )

    start_time = time.time()
    problems = {
        seed: build_forward_problem(seed)
        for seed in (1, 2)
    }
    runtimes = {
        seed: _make_runtime(problem, DEFAULT_ROI_ZX)
        for seed, problem in problems.items()
    }
    initial_ids_by_seed = {
        seed: np.argmax(
            np.asarray(problem.initial_eta).reshape(
                config.NZ,
                config.NY,
                config.NX,
                config.NUM_ORIENTATIONS,
            ),
            axis=-1,
        ).astype(np.int16)
        for seed, problem in problems.items()
    }

    cases = []
    constant_cases = []
    thermal_by_schedule = {}
    for power_w in powers_w:
        name = f"seed1_const_{power_w:g}"
        schedule = constant_power_schedule(problems[1].time_grid, power_w)
        print(f"running {name}", flush=True)
        thermal = _temperature_history(
            runtimes[1],
            schedule,
            melt_stride,
        )
        thermal_by_schedule[f"const_{power_w:g}"] = thermal
        state = _simulate_state(runtimes[1], schedule)
        case = _case_record(
            name=name,
            seed=1,
            schedule_kind="constant",
            power_schedule=schedule,
            state=state,
            thermal=thermal,
            initial_orientation_ids=initial_ids_by_seed[1],
        )
        case["power_w"] = power_w
        cases.append(case)
        constant_cases.append(case)
        print(
            f"{name} melt={case['melt_fraction']:.4f} "
            f"change={case['metrics_own_melt']['orientation_change_fraction']:.4f} "
            f"columnarity={case['metrics_own_melt']['columnarity_ratio_z_over_x']:.4f}",
            flush=True,
        )

    selected_pair, pair_rows = select_endpoint_pair(
        constant_cases,
        initial_ids_by_seed[1],
    )
    low_power = float(selected_pair["first_power_w"])
    high_power = float(selected_pair["second_power_w"])
    print(
        f"selected endpoints {low_power:g} W and {high_power:g} W "
        f"score={selected_pair['selection_score']:.6f}",
        flush=True,
    )

    for first, second in (
        (low_power, high_power),
        (high_power, low_power),
    ):
        schedule_key = f"step_{first:g}_to_{second:g}"
        schedule = step_power_schedule(
            problems[1].time_grid,
            first,
            second,
        )
        print(f"running seed1_{schedule_key}", flush=True)
        thermal = _temperature_history(
            runtimes[1],
            schedule,
            melt_stride,
        )
        thermal_by_schedule[schedule_key] = thermal
        state = _simulate_state(runtimes[1], schedule)
        cases.append(
            _case_record(
                name=f"seed1_{schedule_key}",
                seed=1,
                schedule_kind="step",
                power_schedule=schedule,
                state=state,
                thermal=thermal,
                initial_orientation_ids=initial_ids_by_seed[1],
            )
        )

    for power_w in (low_power, high_power):
        name = f"seed2_const_{power_w:g}"
        schedule = constant_power_schedule(problems[2].time_grid, power_w)
        print(f"running {name}", flush=True)
        state = _simulate_state(runtimes[2], schedule)
        cases.append(
            _case_record(
                name=name,
                seed=2,
                schedule_kind="constant",
                power_schedule=schedule,
                state=state,
                thermal=thermal_by_schedule[f"const_{power_w:g}"],
                initial_orientation_ids=initial_ids_by_seed[2],
            )
        )
    for first, second in (
        (low_power, high_power),
        (high_power, low_power),
    ):
        schedule_key = f"step_{first:g}_to_{second:g}"
        name = f"seed2_{schedule_key}"
        schedule = step_power_schedule(
            problems[2].time_grid,
            first,
            second,
        )
        print(f"running {name}", flush=True)
        state = _simulate_state(runtimes[2], schedule)
        cases.append(
            _case_record(
                name=name,
                seed=2,
                schedule_kind="step",
                power_schedule=schedule,
                state=state,
                thermal=thermal_by_schedule[schedule_key],
                initial_orientation_ids=initial_ids_by_seed[2],
            )
        )

    cases_by_name = {
        case["name"]: case
        for case in cases
    }
    eligible_powers = sorted(
        {
            row["first_power_w"]
            for row in pair_rows
            if row["eligible"]
        }
        | {
            row["second_power_w"]
            for row in pair_rows
            if row["eligible"]
        }
    )
    if not eligible_powers:
        eligible_powers = [low_power, high_power]
    atlas_common = np.logical_and.reduce(
        [
            cases_by_name[f"seed1_const_{power:g}"]["melt_mask"]
            for power in eligible_powers
        ]
    )
    constant_common_metrics = {}
    for power in powers_w:
        case = cases_by_name[f"seed1_const_{power:g}"]
        if np.any(atlas_common):
            constant_common_metrics[f"{power:g}"] = morphology_metrics(
                case["orientation_ids"],
                initial_ids_by_seed[1],
                atlas_common,
            )

    step_programmability = _step_programmability(
        cases_by_name,
        initial_ids_by_seed,
        low_power,
        high_power,
    )
    seed_robustness = _seed_robustness(
        cases_by_name,
        initial_ids_by_seed,
        low_power,
        high_power,
    )

    baseline_power = 0.5 * (low_power + high_power)
    baseline_schedule = constant_power_schedule(
        problems[1].time_grid,
        baseline_power,
    )
    if f"const_{baseline_power:g}" in thermal_by_schedule:
        baseline_thermal = thermal_by_schedule[f"const_{baseline_power:g}"]
    else:
        baseline_thermal = _temperature_history(
            runtimes[1],
            baseline_schedule,
            melt_stride,
        )
    sensitivity = _sensitivity_audit(
        runtimes[1],
        initial_ids_by_seed[1],
        baseline_power,
        low_power,
        high_power,
        baseline_thermal["melt_mask"],
        sensitivity_bins,
    )

    _write_csv(reports / "cases.csv", _flatten_case_rows(cases))
    _write_csv(reports / "endpoint_pairs.csv", pair_rows)
    _write_csv(reports / "sensitivity_bins.csv", sensitivity["rows"])
    _save_case_arrays(
        numpy_directory,
        cases,
        initial_ids_by_seed,
        problems[1].time_grid,
    )
    np.savez_compressed(
        numpy_directory / "sensitivity.npz",
        sensitivity=sensitivity["sensitivity"],
        x_coordinates=sensitivity["x_coordinates"],
        expected_centers=sensitivity["expected_centers"],
        sensitivity_centroids=sensitivity["sensitivity_centroids"],
        diagonal_mass_fraction=sensitivity["diagonal_mass_fraction"],
        hard_disagreement=sensitivity["hard_disagreement"],
        singular_values=sensitivity["singular_values"],
        normalized_singular_values=sensitivity[
            "normalized_singular_values"
        ],
        baseline_power_w=np.asarray(sensitivity["baseline_power_w"]),
        delta_power_w=np.asarray(sensitivity["delta_power_w"]),
    )
    np.save(
        numpy_directory / "atlas_common_melt_mask.npy",
        atlas_common.astype(np.uint8),
    )

    report = {
        "experiment": "reduced_allen_cahn_capability_audit",
        "model": "reduced_isotropic_allen_cahn_without_anisotropy_or_nucleation",
        "forward_only": True,
        "optimizer_updates": 0,
        "vgg_used": False,
        "hard_primary_evidence": True,
        "soft_beta100_sensitivity_only": True,
        "grid_nx_ny_nz": [config.NX, config.NY, config.NZ],
        "num_orientations": config.NUM_ORIENTATIONS,
        "num_steps": config.NUM_STEPS,
        "powers_w": list(powers_w),
        "melt_history_stride": int(melt_stride),
        "melt_threshold_temperature": config.T_MELT,
        "roi_zx": list(DEFAULT_ROI_ZX),
        "selected_endpoint_pair": selected_pair,
        "endpoint_pair_candidates": pair_rows,
        "eligible_constant_powers_w": eligible_powers,
        "atlas_common_melt_cells": int(np.count_nonzero(atlas_common)),
        "constant_common_melt_metrics": constant_common_metrics,
        "cases": [_json_case(case) for case in cases],
        "step_programmability": step_programmability,
        "seed_robustness": seed_robustness,
        "sensitivity": {
            "bin_count": int(sensitivity_bins),
            "baseline_power_w": sensitivity["baseline_power_w"],
            "delta_power_w": sensitivity["delta_power_w"],
            "participation_rank": sensitivity["participation_rank"],
            "localization_correlation": (
                sensitivity["localization_correlation"]
                if np.isfinite(sensitivity["localization_correlation"])
                else None
            ),
            "mean_diagonal_mass_fraction": float(
                np.mean(sensitivity["diagonal_mass_fraction"])
            ),
            "mean_hard_orientation_disagreement": float(
                np.mean(sensitivity["hard_disagreement"])
            ),
            "normalized_singular_values": sensitivity[
                "normalized_singular_values"
            ].tolist(),
        },
        "metric_interpretation": {
            "boundary_edge_fraction_mean": "orientation-boundary density proxy",
            "mean_chord_x": "mean hard orientation-domain chord along x",
            "mean_chord_z": "mean hard orientation-domain chord along z",
            "columnarity_ratio_z_over_x": (
                "greater than one indicates longer domains along z"
            ),
            "orientation_change_fraction": (
                "hard argmax change relative to the fixed initial orientation map"
            ),
            "grain_identity_warning": (
                "metrics describe orientation domains, not persistent grain lineages"
            ),
        },
        "selection_contract": {
            "minimum_melt_fraction_of_maximum": (
                ENDPOINT_MINIMUM_MAX_MELT_FRACTION
            ),
            "minimum_common_fraction_of_smaller_melt": (
                ENDPOINT_MINIMUM_COMMON_FRACTION
            ),
            "minimum_common_cells": ENDPOINT_MINIMUM_COMMON_CELLS,
            "score": (
                "hard_orientation_disagreement + "
                "0.25 * morphology_distance"
            ),
        },
        "elapsed_seconds": time.time() - start_time,
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
    }
    with (reports / "report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(
        f"saved capability audit to {output_directory.resolve()}",
        flush=True,
    )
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
        "--melt-stride",
        type=int,
        default=DEFAULT_MELT_STRIDE,
    )
    parser.add_argument(
        "--sensitivity-bins",
        type=int,
        default=DEFAULT_SENSITIVITY_BINS,
    )
    options = parser.parse_args()
    run(
        options.output_dir,
        powers_w=options.powers,
        melt_stride=options.melt_stride,
        sensitivity_bins=options.sensitivity_bins,
    )


if __name__ == "__main__":
    main()
