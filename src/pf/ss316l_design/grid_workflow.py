"""Execution and persistence for the independent SS316L phase-two grid."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.checkpoint import remat_scan
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.ss316l_design.grid_config import (
    MAIN_BANK_SEED,
    MAIN_DENSITY_M3,
    POWERS_W,
    SLICES_PER_PLANE,
    STEADY_X_MM,
    VELOCITIES_MM_PER_S,
    X_PROFILE_BIN_UM,
    case_key,
    grid_cases,
)
from src.pf.ss316l_design.grid_metrics import (
    build_common_core,
    compact_argmax_slices,
    compute_region_statistics,
    fixed_slice_indices,
    thermal_crossing_statistics,
)
from src.pf.ss316l_design.parameters import (
    AMBIENT_TEMPERATURE_K,
    DT_S,
    LIQUIDUS_TEMPERATURE_K,
    NUM_ORIENTATIONS,
)
from src.pf.ss316l_design.problem import build_grid_case


SCHEMA_VERSION = 1


def create_result_root(parent="data/local_results"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(parent) / f"{stamp}_ss316l_design_phase2_grid"
    ensure_output_tree(root)
    return root


def ensure_output_tree(root):
    root = Path(root)
    for relative in (
        "logs",
        "reports",
        "reports/cases",
        "numpy",
        "numpy/cases",
        "numpy/slices",
        "figures",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    return root


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path, value):
    Path(path).write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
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
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _axis_derivative(field, spacing_m, axis):
    lower = [slice(None)] * 3
    upper = [slice(None)] * 3
    lower[axis] = slice(0, 1)
    upper[axis] = slice(1, 2)
    front = (field[tuple(upper)] - field[tuple(lower)]) / spacing_m
    lower[axis] = slice(-2, -1)
    upper[axis] = slice(-1, None)
    back = (field[tuple(upper)] - field[tuple(lower)]) / spacing_m
    lower[axis] = slice(None, -2)
    upper[axis] = slice(2, None)
    middle = (field[tuple(upper)] - field[tuple(lower)]) / (2.0 * spacing_m)
    return jnp.concatenate((front, middle, back), axis=axis)


def make_grid_runtime(case):
    """Build one JIT forward that retains only final diagnostic arrays."""
    initialize, step = make_compact_sphere_stepper(
        case["config"], case["bank"], case["sphere_config"]
    )
    shape = tuple(case["config"].grid_shape)
    hx, hy, hz = (float(value) * 1.0e-3 for value in case["config"].spacing)
    n_steps = int(case["n_steps"])

    @jax.jit
    def run(initial_eta, power_W, parameters):
        initial_temperature = jnp.reshape(
            case["temperature_at_step"](0, power_W), (-1,)
        )
        state = initialize(initial_eta, initial_temperature)
        ever_liquid = initial_temperature >= LIQUIDUS_TEMPERATURE_K
        crossed = jnp.zeros_like(ever_liquid)
        nan = jnp.full_like(initial_temperature, jnp.nan)

        def one(carry, step_id):
            state_value, ever, crossed_value, g_value, r_value, gr_value = carry
            temperature = jnp.reshape(
                case["temperature_at_step"](step_id + 1, power_W), (-1,)
            )
            state_next, _ = step(state_value, temperature, parameters)
            temperature_3d = jnp.reshape(temperature, shape)
            gx = _axis_derivative(temperature_3d, hx, 2)
            gy = _axis_derivative(temperature_3d, hy, 1)
            gz = _axis_derivative(temperature_3d, hz, 0)
            gradient = jnp.reshape(jnp.sqrt(gx * gx + gy * gy + gz * gz), (-1,))
            cooling_rate = (state_value.temperature_prev - temperature) / DT_S
            velocity = jnp.where(gradient > 0.0, cooling_rate / gradient, jnp.nan)
            first = (
                (~crossed_value)
                & (state_value.temperature_prev >= LIQUIDUS_TEMPERATURE_K)
                & (temperature < LIQUIDUS_TEMPERATURE_K)
                & (cooling_rate > 0.0)
                & (gradient > 0.0)
                & (velocity > 0.0)
            )
            ratio = jnp.where(velocity > 0.0, gradient / velocity, jnp.nan)
            return (
                state_next,
                ever | (temperature >= LIQUIDUS_TEMPERATURE_K),
                crossed_value | first,
                jnp.where(first, gradient, g_value),
                jnp.where(first, velocity, r_value),
                jnp.where(first, ratio, gr_value),
            )

        return remat_scan(
            one,
            (state, ever_liquid, crossed, nan, nan, nan),
            n_steps,
            50,
        )

    return run


def make_thermal_mask_runtime(case):
    n_steps = int(case["n_steps"])

    @jax.jit
    def run(power_W):
        initial = jnp.reshape(case["temperature_at_step"](0, power_W), (-1,))

        def one(index, ever):
            temperature = jnp.reshape(
                case["temperature_at_step"](index + 1, power_W), (-1,)
            )
            return ever | (temperature >= LIQUIDUS_TEMPERATURE_K)

        return jax.lax.fori_loop(
            0,
            n_steps,
            one,
            initial >= LIQUIDUS_TEMPERATURE_K,
        )

    return run


def make_thermal_masks_runtime(case, powers_W):
    """Compute all powers for one velocity from one exact unit-power heat kernel."""
    n_steps = int(case["n_steps"])
    powers = jnp.asarray(tuple(float(value) for value in powers_W))[:, None]

    def masks_at_step(step):
        unit_power = jnp.reshape(case["temperature_at_step"](step, 1.0), (-1,))
        temperature = AMBIENT_TEMPERATURE_K + powers * (
            unit_power[None, :] - AMBIENT_TEMPERATURE_K
        )
        return temperature >= LIQUIDUS_TEMPERATURE_K

    @jax.jit
    def run():
        def one(index, ever):
            return ever | masks_at_step(index + 1)

        return jax.lax.fori_loop(0, n_steps, one, masks_at_step(0))

    return run


def melt_envelope(ever_liquid, spacing_xyz_um):
    mask = np.asarray(ever_liquid, dtype=bool)
    occupied_z = np.any(mask, axis=(1, 2))
    occupied_y = np.any(mask, axis=(0, 2))
    occupied_x = np.any(mask, axis=(0, 1))
    return {
        "melt_length_um": float(np.count_nonzero(occupied_x) * spacing_xyz_um[0]),
        "melt_width_um": float(np.count_nonzero(occupied_y) * spacing_xyz_um[1]),
        "melt_depth_um": float(np.count_nonzero(occupied_z) * spacing_xyz_um[2]),
        "liquid_cell_count": int(np.count_nonzero(mask)),
        "through_thickness": bool(np.all(occupied_z)),
    }


def prepare_grid(
    output_dir,
    *,
    powers=POWERS_W,
    velocities=VELOCITIES_MM_PER_S,
    grid="full",
):
    """Compute the exact 30-case thermal intersection before PF sharding."""
    root = ensure_output_tree(output_dir)
    powers = tuple(float(value) for value in powers)
    velocities = tuple(float(value) for value in velocities)
    masks = []
    rows = []
    reference = None
    for velocity in velocities:
        case = build_grid_case(powers[0], velocity, MAIN_BANK_SEED, MAIN_DENSITY_M3, grid=grid)
        reference = case
        run_masks = make_thermal_masks_runtime(case, powers)
        spacing_um = tuple(float(value) * 1000.0 for value in case["config"].spacing)
        shape = tuple(case["config"].grid_shape)
        started = time.perf_counter()
        velocity_masks = np.asarray(jax.device_get(run_masks()), dtype=bool).reshape(
            (len(powers),) + shape
        )
        elapsed = time.perf_counter() - started
        for power, mask in zip(powers, velocity_masks):
            masks.append(mask)
            rows.append(
                {
                    "case_key": case_key(power, velocity),
                    "power_W": power,
                    "velocity_mm_per_s": velocity,
                    **melt_envelope(mask, spacing_um),
                    "thermal_group_seconds": elapsed,
                    "thermal_seconds_per_case_equivalent": elapsed / len(powers),
                }
            )
    common = build_common_core(
        masks,
        reference["centroids"],
        reference["config"].grid_shape,
        STEADY_X_MM,
    )
    xz_y, yz_x = fixed_slice_indices(common, SLICES_PER_PLANE)
    np.savez_compressed(
        root / "numpy/common_core.npz",
        common_core=common.astype(bool),
        xz_y_indices=xz_y,
        yz_x_indices=yz_x,
        shape_zyx=np.asarray(reference["config"].grid_shape, dtype=np.int32),
        spacing_xyz_um=np.asarray(
            [float(value) * 1000.0 for value in reference["config"].spacing]
        ),
    )
    write_csv(root / "reports/thermal_summary.csv", rows)
    write_json(root / "reports/thermal_summary.json", rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "ss316l_design_phase2_grid",
        "grid": grid,
        "powers_W": powers,
        "velocities_mm_per_s": velocities,
        "cases": [
            {"index": index, "power_W": power, "velocity_mm_per_s": velocity}
            for index, (power, velocity) in enumerate(grid_cases(powers, velocities))
        ],
        "main_bank_seed": MAIN_BANK_SEED,
        "main_density_m3": MAIN_DENSITY_M3,
        "common_core_cell_count": int(np.count_nonzero(common)),
        "xz_y_indices": xz_y,
        "yz_x_indices": yz_x,
    }
    write_json(root / "reports/grid_manifest.json", manifest)
    return manifest


def _diagnostic_summary(values, mask, prefix):
    values = np.asarray(values, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    result = {f"{prefix}_count": int(values.size)}
    for name, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
        result[f"{prefix}_{name}"] = float(np.quantile(values, q)) if values.size else np.nan
    return result


def run_and_save_case(
    case,
    runtime,
    common_contract,
    output_dir,
    *,
    density_m3,
    bank_seed,
):
    """Run one PF case and persist no full three-dimensional field."""
    root = ensure_output_tree(output_dir)
    power = float(case["power_W"])
    velocity = float(case["scan_velocity_mm_per_s"])
    key = case_key(power, velocity, bank_seed, density_m3)
    started = time.perf_counter()
    result = runtime(
        jnp.asarray(case["initial_eta"]),
        jnp.asarray(power),
        case["parameters"],
    )
    state, ever, crossed, g_cross, r_cross, gr_cross = result

    @jax.jit
    def compact_products(eta):
        squared = eta * eta
        q = jnp.sum(squared, axis=1)
        top = jnp.max(squared, axis=1) / jnp.maximum(q, 1.0e-12)
        labels = jnp.argmax(eta, axis=1).astype(jnp.uint8)
        return labels, q, top

    labels, q, top = compact_products(state.eta)
    labels, q, top, ever, crossed, g_cross, r_cross, gr_cross = jax.device_get(
        (labels, q, top, ever, crossed, g_cross, r_cross, gr_cross)
    )
    elapsed = time.perf_counter() - started
    shape = tuple(case["config"].grid_shape)
    labels = np.asarray(labels, dtype=np.uint8).reshape(shape)
    q = np.asarray(q).reshape(shape)
    top = np.asarray(top).reshape(shape)
    ever = np.asarray(ever, dtype=bool).reshape(shape)
    crossed = np.asarray(crossed, dtype=bool).reshape(shape)
    g_cross = np.asarray(g_cross).reshape(shape)
    r_cross = np.asarray(r_cross).reshape(shape)
    gr_cross = np.asarray(gr_cross).reshape(shape)
    common = np.asarray(common_contract["common_core"], dtype=bool)
    spacing_um = tuple(float(value) for value in common_contract["spacing_xyz_um"])
    if common.shape != shape:
        raise ValueError("common ROI shape does not match case grid")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "case_key": key,
        "status": "complete",
        "power_W": power,
        "velocity_mm_per_s": velocity,
        "line_energy_J_per_mm": power / velocity,
        "bank_seed": int(bank_seed),
        "density_m3": float(density_m3),
        "grid": case["grid"],
        "grid_shape_zyx": list(shape),
        "spacing_xyz_um": list(spacing_um),
        "n_steps": int(case["n_steps"]),
        "laser_on_time_s": float(case["laser_on_time_s"]),
        "simulation_time_s": float(case["simulation_time_s"]),
        "thermal_integral_steps": int(case["thermal_integral_steps"]),
        "runtime_seconds": elapsed,
        **melt_envelope(ever, spacing_um),
    }
    arrays = {}
    for name, roi in (("common", common), ("own", ever)):
        scalar, distribution = compute_region_statistics(
            labels,
            roi,
            spacing_um,
            region_name=name,
            bin_width_um=X_PROFILE_BIN_UM,
        )
        summary.update(scalar)
        arrays.update(distribution)
        scalar, distribution = thermal_crossing_statistics(
            g_cross,
            r_cross,
            gr_cross,
            roi & crossed,
            name,
        )
        summary.update(scalar)
        arrays.update(distribution)
        summary.update(_diagnostic_summary(q, roi, f"{name}_q"))
        summary.update(_diagnostic_summary(top, roi, f"{name}_top_channel_dominance"))
    site_count = int(case["stencil"].num_sites)
    fired = np.asarray(jax.device_get(state.hard.fired))[:site_count]
    captured = np.asarray(jax.device_get(state.hard.captured))[:site_count]
    summary["proposal_site_count"] = site_count
    summary["raw_event_count"] = int(np.count_nonzero(fired))
    summary["captured_event_count"] = int(np.count_nonzero(captured))
    summary["finite"] = bool(
        np.all(np.isfinite(q))
        and np.all(np.isfinite(top))
        and np.all(np.isfinite(labels))
    )
    np.savez_compressed(root / f"numpy/cases/{key}.npz", **arrays)
    xz, yz = compact_argmax_slices(
        labels,
        common_contract["xz_y_indices"],
        common_contract["yz_x_indices"],
    )
    xz_ever, yz_ever = compact_argmax_slices(
        ever.astype(np.uint8),
        common_contract["xz_y_indices"],
        common_contract["yz_x_indices"],
    )
    xz_common, yz_common = compact_argmax_slices(
        common.astype(np.uint8),
        common_contract["xz_y_indices"],
        common_contract["yz_x_indices"],
    )
    np.savez_compressed(
        root / f"numpy/slices/{key}.npz",
        xz_argmax=xz,
        yz_argmax=yz,
        xz_ever_liquid=xz_ever.astype(bool),
        yz_ever_liquid=yz_ever.astype(bool),
        xz_common_core=xz_common.astype(bool),
        yz_common_core=yz_common.astype(bool),
        xz_y_indices=np.asarray(common_contract["xz_y_indices"], dtype=np.int32),
        yz_x_indices=np.asarray(common_contract["yz_x_indices"], dtype=np.int32),
    )
    write_json(root / f"reports/cases/{key}.json", summary)
    return summary


def load_common_contract(output_dir):
    with np.load(Path(output_dir) / "numpy/common_core.npz") as data:
        return {key: np.asarray(data[key]) for key in data.files}


def assigned_main_cases(output_dir, shard_index, shard_count):
    manifest = read_json(Path(output_dir) / "reports/grid_manifest.json")
    shard_index = int(shard_index)
    shard_count = int(shard_count)
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must lie in [0, shard_count)")
    return [
        case
        for case in manifest["cases"]
        if int(case["index"]) % shard_count == shard_index
    ], manifest


def run_main_shard(output_dir, shard_index, shard_count):
    assigned, manifest = assigned_main_cases(output_dir, shard_index, shard_count)
    common = load_common_contract(output_dir)
    rows = []
    grouped = {}
    for item in assigned:
        grouped.setdefault(float(item["velocity_mm_per_s"]), []).append(item)
    for velocity in sorted(grouped):
        first = grouped[velocity][0]
        base = build_grid_case(
            first["power_W"],
            velocity,
            manifest["main_bank_seed"],
            manifest["main_density_m3"],
            grid=manifest["grid"],
        )
        runtime = make_grid_runtime(base)
        for item in sorted(grouped[velocity], key=lambda value: value["power_W"]):
            case = dict(base)
            case["power_W"] = float(item["power_W"])
            rows.append(
                run_and_save_case(
                    case,
                    runtime,
                    common,
                    output_dir,
                    density_m3=manifest["main_density_m3"],
                    bank_seed=manifest["main_bank_seed"],
                )
            )
    write_json(
        Path(output_dir) / f"reports/shard_{int(shard_index):02d}.json",
        {
            "schema_version": SCHEMA_VERSION,
            "shard_index": int(shard_index),
            "shard_count": int(shard_count),
            "case_count": len(rows),
            "cases": [row["case_key"] for row in rows],
            "complete": bool(rows) and all(row["status"] == "complete" and row["finite"] for row in rows),
        },
    )
    return rows


def collect_main_atlas(output_dir):
    root = Path(output_dir)
    manifest = read_json(root / "reports/grid_manifest.json")
    expected = {
        case_key(
            item["power_W"],
            item["velocity_mm_per_s"],
            manifest["main_bank_seed"],
            manifest["main_density_m3"],
        )
        for item in manifest["cases"]
    }
    rows = []
    missing = []
    distributions = {}
    for key in sorted(expected):
        report_path = root / f"reports/cases/{key}.json"
        distribution_path = root / f"numpy/cases/{key}.npz"
        slice_path = root / f"numpy/slices/{key}.npz"
        if not (report_path.exists() and distribution_path.exists() and slice_path.exists()):
            missing.append(key)
            continue
        rows.append(read_json(report_path))
        with np.load(distribution_path) as data:
            for name in data.files:
                distributions[f"{key}__{name}"] = np.asarray(data[name])
    write_csv(root / "reports/atlas_summary.csv", rows)
    write_json(
        root / "reports/atlas_summary.json",
        {
            "schema_version": SCHEMA_VERSION,
            "expected_case_count": len(expected),
            "complete_case_count": len(rows),
            "missing_cases": missing,
            "all_finite": bool(rows) and all(bool(row["finite"]) for row in rows),
            "cases": rows,
        },
    )
    if distributions:
        np.savez_compressed(root / "numpy/atlas_distributions.npz", **distributions)
    if missing:
        raise RuntimeError(f"main atlas is incomplete; missing {len(missing)} cases")
    return rows
