"""Run one formal fixed-update 12-DoF B-spline ROI design at 2 um."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    compare_rectangular_target_melt_mask_roi_2um as roi_diagnostic,
)
from src.pf.tasks.stochastic_gradient import (
    evaluate_bspline_hard_target_reachability_2um as reachability,
)
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    NUM_COEFFICIENTS,
    NUM_TIME_BINS,
    _build_basis,
)


ROI_MODES = ("rectangular", "target-melt-masked")
N_UPDATES = 10
INITIAL_COEFFICIENT_W = 190.0
COEFFICIENT_MIN_W = 0.0
COEFFICIENT_MAX_W = 700.0
LEARNING_RATE = 0.05
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
REMAT_MODE = "three_level"
REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64
EXPECTED_TARGET_MELT_CELLS = 7139
EXPECTED_BBOX_CELLS = 12450
U0_EXPECTED = {
    "rectangular": 2.5585234602386078,
    "target-melt-masked": 2.5330941091120924,
}
U0_ABSOLUTE_TOLERANCE = 1.0e-3
POSITIVE_CONTRAST_TOLERANCE_W = 1.0e-3
DELTA_SIGN_TOLERANCE_W = 1.0e-6
MORPHOLOGY_SCHEMA_VERSION = 1


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def _atomic_csv(path, rows, fieldnames):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination)


def _atomic_savez(path, **arrays):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, destination)


def _run_compiled(compiled, *arguments):
    started = time.perf_counter()
    result = compiled(*arguments)
    leaves = []
    try:
        import jax

        leaves = jax.tree_util.tree_leaves(result)
    except TypeError:
        pass
    for leaf in leaves:
        block = getattr(leaf, "block_until_ready", None)
        if block is not None:
            block()
            break
    return result, time.perf_counter() - started


def _prepare_output(output_dir):
    output = Path(output_dir).expanduser().resolve()
    live_log = output / "logs" / "run.log"
    if output.exists():
        existing = [
            path for path in output.rglob("*") if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    paths = {
        name: output / name
        for name in ("logs", "reports", "numpy", "checkpoints", "figures")
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return output, paths


def state_fieldnames():
    fields = [
        "update",
        "roi_mode",
        "total_loss",
        "style_raw",
        "content_raw",
        "weighted_style",
        "weighted_content",
        "fired",
        "blocked",
        "maximum_opportunities",
        "finite",
        "overflow_count",
        "invalid_time_count",
        "ordering_error_count",
        "software_valid",
        "P_min",
        "P_mean",
        "P_max",
        "P_front_mean",
        "P_back_mean",
        "P_front_minus_back",
        "state_runtime_seconds",
        "best_update_so_far",
        "best_loss_so_far",
    ]
    fields.extend(f"c_{index:02d}_W" for index in range(1, NUM_COEFFICIENTS + 1))
    fields.extend(f"P_bin_{index:03d}_W" for index in range(1, NUM_TIME_BINS + 1))
    return tuple(fields)


def update_fieldnames():
    fields = ["from_update", "to_update", "gradient_l2", "gradient_max_abs"]
    for prefix in (
        "gradient",
        "gradient_abs",
        "adam_delta_raw",
        "projection_correction",
        "delta_actual",
        "coefficient_post",
        "clipped_low",
        "clipped_high",
        "post_at_low",
        "post_at_high",
    ):
        fields.extend(
            f"{prefix}_c_{index:02d}" for index in range(1, NUM_COEFFICIENTS + 1)
        )
    return tuple(fields)


def target_melt_support(target):
    shape = tuple(int(value) for value in target["shape_zyx"])
    xz_index = int(target["xz_index"])
    z0, z1, x0, x1 = target["fixed_observation_bbox"]
    maximum_xz = np.asarray(target["maximum_temperature"]).reshape(shape)[
        :, xz_index, :
    ]
    cells = maximum_xz[z0:z1, x0:x1] >= float(
        target["liquidus_temperature"]
    )
    edge_support = roi_diagnostic.edge_centered_union_support(cells)
    checks = {
        "cell_shape": cells.shape == (50, 249),
        "cell_count": int(np.count_nonzero(cells)) == EXPECTED_TARGET_MELT_CELLS,
        "bbox_cell_count": int(cells.size) == EXPECTED_BBOX_CELLS,
        "edge_shape": edge_support.shape == reachability.EXPECTED_BOUNDARY_SHAPE,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Target melt support changed: {checks}")
    return cells, edge_support


def apply_roi_mode(rectangular_boundary, edge_support, roi_mode):
    values = np.asarray(rectangular_boundary)
    support = np.asarray(edge_support, dtype=bool)
    if roi_mode not in ROI_MODES:
        raise ValueError(f"unknown ROI mode {roi_mode}")
    if values.shape != reachability.EXPECTED_BOUNDARY_SHAPE:
        raise ValueError("rectangular boundary has the wrong shape")
    if support.shape != values.shape:
        raise ValueError("edge support and boundary shapes differ")
    return values if roi_mode == "rectangular" else np.where(support, values, 0.0)


def projection_diagnostics(current, raw_next):
    current_values = np.asarray(current, dtype=np.float64)
    raw_values = np.asarray(raw_next, dtype=np.float64)
    if current_values.shape != (NUM_COEFFICIENTS,) or raw_values.shape != (
        NUM_COEFFICIENTS,
    ):
        raise ValueError("projection diagnostics require 12 coefficients")
    projected = np.clip(raw_values, COEFFICIENT_MIN_W, COEFFICIENT_MAX_W)
    return {
        "post": projected,
        "adam_delta_raw": raw_values - current_values,
        "projection_correction": projected - raw_values,
        "delta_actual": projected - current_values,
        "clipped_low": raw_values < COEFFICIENT_MIN_W,
        "clipped_high": raw_values > COEFFICIENT_MAX_W,
        "post_at_low": projected == COEFFICIENT_MIN_W,
        "post_at_high": projected == COEFFICIENT_MAX_W,
    }


def _state_record(update, roi_mode, coefficients, power, value, auxiliary, runtime):
    coefficient_values = np.asarray(coefficients, dtype=np.float64)
    power_values = np.asarray(power, dtype=np.float64)
    if coefficient_values.shape != (NUM_COEFFICIENTS,):
        raise RuntimeError("coefficient state must have shape (12,)")
    if power_values.shape != (NUM_TIME_BINS,):
        raise RuntimeError("power state must have shape (134,)")
    style_raw = float(auxiliary["style_raw"])
    content_raw = float(auxiliary["content_raw"])
    total = float(value)
    weighted_style = reachability.STYLE_WEIGHT * style_raw / reachability.EXPECTED_S0
    weighted_content = (
        reachability.CONTENT_WEIGHT * content_raw / reachability.EXPECTED_C0
    )
    software_valid = bool(
        np.all(np.isfinite(coefficient_values))
        and np.all(np.isfinite(power_values))
        and np.all(
            np.isfinite(
                (total, style_raw, content_raw, weighted_style, weighted_content)
            )
        )
        and bool(auxiliary["finite"])
        and int(auxiliary["overflow_count"]) == 0
        and int(auxiliary["invalid_time_count"]) == 0
        and int(auxiliary["ordering_error_count"]) == 0
        and np.isclose(
            total,
            weighted_style + weighted_content,
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        and float(np.min(coefficient_values)) >= COEFFICIENT_MIN_W
        and float(np.max(coefficient_values)) <= COEFFICIENT_MAX_W
        and float(np.min(power_values)) >= COEFFICIENT_MIN_W - 1.0e-3
        and float(np.max(power_values)) <= COEFFICIENT_MAX_W + 1.0e-3
    )
    row = {
        "update": int(update),
        "roi_mode": roi_mode,
        "total_loss": total,
        "style_raw": style_raw,
        "content_raw": content_raw,
        "weighted_style": weighted_style,
        "weighted_content": weighted_content,
        "fired": int(np.count_nonzero(auxiliary["fired"])),
        "blocked": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "finite": bool(auxiliary["finite"]),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        "software_valid": software_valid,
        "P_min": float(np.min(power_values)),
        "P_mean": float(np.mean(power_values)),
        "P_max": float(np.max(power_values)),
        "P_front_mean": float(np.mean(power_values[:67])),
        "P_back_mean": float(np.mean(power_values[67:])),
        "P_front_minus_back": float(
            np.mean(power_values[:67]) - np.mean(power_values[67:])
        ),
        "state_runtime_seconds": float(runtime),
        "best_update_so_far": "",
        "best_loss_so_far": "",
    }
    row.update(
        {
            f"c_{index:02d}_W": float(value)
            for index, value in enumerate(coefficient_values, start=1)
        }
    )
    row.update(
        {
            f"P_bin_{index:03d}_W": float(value)
            for index, value in enumerate(power_values, start=1)
        }
    )
    return row


def _update_record(update, gradient, projection):
    gradient_values = np.asarray(gradient, dtype=np.float64)
    if gradient_values.shape != (NUM_COEFFICIENTS,) or not np.all(
        np.isfinite(gradient_values)
    ):
        raise RuntimeError("coefficient gradient is invalid")
    row = {
        "from_update": int(update),
        "to_update": int(update + 1),
        "gradient_l2": float(np.linalg.norm(gradient_values)),
        "gradient_max_abs": float(np.max(np.abs(gradient_values))),
    }
    arrays = {
        "gradient": gradient_values,
        "gradient_abs": np.abs(gradient_values),
        "adam_delta_raw": projection["adam_delta_raw"],
        "projection_correction": projection["projection_correction"],
        "delta_actual": projection["delta_actual"],
        "coefficient_post": projection["post"],
        "clipped_low": projection["clipped_low"],
        "clipped_high": projection["clipped_high"],
        "post_at_low": projection["post_at_low"],
        "post_at_high": projection["post_at_high"],
    }
    for prefix, values in arrays.items():
        row.update(
            {
                f"{prefix}_c_{index:02d}": (
                    bool(value) if np.asarray(values).dtype == bool else float(value)
                )
                for index, value in enumerate(values, start=1)
            }
        )
    return row


def _print_state_and_update(state, update_row=None):
    coefficient_values = np.asarray(
        [state[f"c_{index:02d}_W"] for index in range(1, 13)]
    )
    print(f"u{state['update']}", flush=True)
    print(
        f"Loss={state['total_loss']:.10g} Style={state['style_raw']:.10g} "
        f"Content={state['content_raw']:.10g} "
        f"weighted=({state['weighted_style']:.10g}, "
        f"{state['weighted_content']:.10g})",
        flush=True,
    )
    print("c=" + np.array2string(coefficient_values, precision=8), flush=True)
    if update_row is not None:
        for prefix, label in (
            ("gradient", "grad"),
            ("gradient_abs", "|grad|"),
            ("delta_actual", "delta_c"),
            ("coefficient_post", "c_post"),
        ):
            values = np.asarray(
                [update_row[f"{prefix}_c_{index:02d}"] for index in range(1, 13)]
            )
            print(label + "=" + np.array2string(values, precision=8), flush=True)
        clipped = [
            index
            for index in range(1, 13)
            if update_row[f"clipped_low_c_{index:02d}"]
            or update_row[f"clipped_high_c_{index:02d}"]
        ]
        print(
            f"grad_L2={update_row['gradient_l2']:.10g} "
            f"grad_max={update_row['gradient_max_abs']:.10g} clipped={clipped}",
            flush=True,
        )
    print(
        "P min/mean/max="
        f"{state['P_min']:.8f}/{state['P_mean']:.8f}/{state['P_max']:.8f} W",
        flush=True,
    )
    print(
        "P front/back="
        f"{state['P_front_mean']:.8f}/{state['P_back_mean']:.8f} W "
        f"front-back={state['P_front_minus_back']:.8f} W",
        flush=True,
    )


def _invalid_state_reasons(state, gradient=None):
    reasons = []
    if not np.isfinite(state["total_loss"]):
        reasons.append("nonfinite_loss")
    if not state["finite"]:
        reasons.append("forward_finite_false")
    for field in (
        "overflow_count",
        "invalid_time_count",
        "ordering_error_count",
    ):
        if state[field] != 0:
            reasons.append(f"{field}={state[field]}")
    if not all(
        np.isfinite(state[field])
        for field in ("P_min", "P_mean", "P_max")
    ):
        reasons.append("nonfinite_power")
    if gradient is not None:
        nonfinite = np.flatnonzero(~np.isfinite(np.asarray(gradient)))
        if nonfinite.size:
            indices = ",".join(str(int(index + 1)) for index in nonfinite)
            reasons.append(f"nonfinite_gradient_coefficients={indices}")
    if not state["software_valid"] and not reasons:
        reasons.append("software_valid_false")
    return reasons


def _record_fail_closed(path, update, state, reasons):
    payload = {
        "fail_closed": True,
        "attempted_update": int(update),
        "reasons": tuple(reasons),
        "state_health": {
            field: state[field]
            for field in (
                "total_loss",
                "finite",
                "overflow_count",
                "invalid_time_count",
                "ordering_error_count",
                "software_valid",
                "P_min",
                "P_mean",
                "P_max",
                "P_front_mean",
                "P_back_mean",
                "P_front_minus_back",
            )
        },
    }
    _atomic_json(path, payload)
    print(json.dumps({"event": "fail_closed", **_jsonable(payload)}), flush=True)


def _save_checkpoint(path, coefficients, optimizer_state, update, loss):
    first_state = optimizer_state[0]
    _atomic_savez(
        path,
        schema_version=np.asarray(1, dtype=np.int32),
        update=np.asarray(update, dtype=np.int32),
        loss=np.asarray(np.nan if loss is None else loss, dtype=np.float64),
        coefficients_W=np.asarray(coefficients, dtype=np.float32),
        adam_count=np.asarray(first_state.count),
        adam_mu=np.asarray(first_state.mu),
        adam_nu=np.asarray(first_state.nu),
    )


def save_morphology_archive(path, experiment, panels, coefficient_states):
    labels = tuple(panel[0] for panel in panels)
    roles = tuple(panel[1] for panel in panels)
    if roles != ("initial", "best", "final", "target"):
        raise ValueError("morphology archive requires Initial/Best/Final/Target")
    target_power = np.asarray(experiment["target"]["P_active"], dtype=np.float32)
    candidate_powers = [
        np.asarray(experiment["basis_host"], dtype=np.float64)
        @ np.asarray(coefficients, dtype=np.float64)
        for coefficients in coefficient_states
    ]
    _atomic_savez(
        path,
        schema_version=np.asarray(MORPHOLOGY_SCHEMA_VERSION, dtype=np.int32),
        labels=np.asarray(labels),
        state_roles=np.asarray(roles),
        eta=np.stack([np.asarray(panel[2]["eta"]) for panel in panels]),
        maximum_temperature=np.stack(
            [np.asarray(panel[2]["maximum_temperature"]) for panel in panels]
        ),
        shape_zyx=np.asarray(experiment["shape"], dtype=np.int32),
        spacing_mm=np.asarray(
            experiment["problem"]["config"].spacing, dtype=np.float64
        ),
        xz_index=np.asarray(experiment["problem"]["xz_index"], dtype=np.int32),
        liquidus_temperature=np.asarray(
            experiment["problem"]["config"].nucleation.liquidus_temperature,
            dtype=np.float64,
        ),
        colors=np.asarray(experiment["target"]["colors"]),
        state_seeds=np.asarray((2, 2, 2, 1), dtype=np.int32),
        candidate_updates=np.asarray(
            (0, experiment["best_update"], N_UPDATES), dtype=np.int32
        ),
        candidate_coefficients_W=np.asarray(coefficient_states, dtype=np.float32),
        power_schedules_W=np.stack((*candidate_powers, target_power)).astype(
            np.float32
        ),
        basis_tau=np.asarray(experiment["basis_tau_host"], dtype=np.float64),
        fixed_velocity_mm_per_s=np.asarray(
            reachability.FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
    )
    load_morphology_archive(path)


def load_morphology_archive(path):
    required = (
        "schema_version",
        "labels",
        "state_roles",
        "eta",
        "maximum_temperature",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "colors",
        "state_seeds",
        "candidate_updates",
        "candidate_coefficients_W",
        "power_schedules_W",
        "basis_tau",
        "fixed_velocity_mm_per_s",
    )
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"morphology archive missing {missing}")
        values = {name: np.asarray(archive[name]) for name in required}
    shape = tuple(int(value) for value in values["shape_zyx"])
    checks = {
        "schema": int(values["schema_version"]) == MORPHOLOGY_SCHEMA_VERSION,
        "roles": tuple(str(value) for value in values["state_roles"])
        == ("initial", "best", "final", "target"),
        "eta": values["eta"].shape[:2] == (4, int(np.prod(shape))),
        "maximum_temperature": values["maximum_temperature"].shape
        == (4, int(np.prod(shape))),
        "coefficients": values["candidate_coefficients_W"].shape == (3, 12),
        "power": values["power_schedules_W"].shape == (4, 134),
        "basis_tau": values["basis_tau"].shape == (134,),
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid morphology archive: {checks}")
    values["shape_zyx"] = shape
    values["spacing_mm"] = tuple(float(v) for v in values["spacing_mm"])
    values["xz_index"] = int(values["xz_index"])
    values["liquidus_temperature"] = float(values["liquidus_temperature"])
    return values


def _build_experiment(
    arguments,
    compile_gradient,
    *,
    initial_controller=None,
    power_scale=1.0,
    visual_loss=None,
    retain_eta=False,
):
    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
        make_hard_v2_backward_forward,
    )
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        make_differentiable_temperature,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        _eta_xz,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import (
        build_different_init_problems,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        fixed_rectangle_observation,
    )
    from src.pf.vgg_design import vgg_bridge

    initial_path = Path(arguments.initial_tesr).expanduser().resolve()
    candidate_sha = reachability._validate_sha256(
        initial_path,
        reachability.CANDIDATE_TESR_SHA256,
        "seed-2 Candidate TESR",
    )
    target = reachability.load_hard_target(arguments.target_archive)
    baseline = reachability.load_baseline_boundary(arguments.baseline_archive)
    normalizers = reachability.load_native_normalizers(arguments.normalizer_archive)
    if normalizers["S0"] != reachability.EXPECTED_S0 or normalizers[
        "C0"
    ] != reachability.EXPECTED_C0:
        raise RuntimeError("Native-VGG normalizers changed")
    cells, edge_support = target_melt_support(target)

    problem, _, source_metadata = build_different_init_problems(initial_path)
    problem = dict(problem)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing = tuple(float(value) for value in problem["config"].spacing)
    checks = {
        "shape": shape == reachability.EXPECTED_SHAPE_ZYX,
        "spacing": np.allclose(
            spacing, reachability.EXPECTED_SPACING_MM, rtol=0.0, atol=1.0e-12
        ),
        "xz_index": int(problem["xz_index"]) == reachability.EXPECTED_XZ_INDEX,
        "target_shape": target["shape_zyx"] == shape,
        "target_bbox": target["fixed_observation_bbox"]
        == reachability.FIXED_OBSERVATION_BBOX,
    }
    if not all(checks.values()):
        raise RuntimeError(f"2 um design domain changed: {checks}")
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"],
        NUM_TIME_BINS,
        kernel=problem.get("thermal_kernel", "dense"),
        shape_zyx=shape,
        fixed_velocity_mm_per_s=reachability.FIXED_VELOCITY_MM_PER_S,
    )
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=reachability.MEAN_UNDERCOOLING_K,
        std_undercooling_K=reachability.STD_UNDERCOOLING_K,
    )
    basis_tau_host, knots_host, basis_host, greville_host = _build_basis()
    if basis_host.shape != (NUM_TIME_BINS, NUM_COEFFICIENTS):
        raise RuntimeError("B-spline basis shape changed")
    if not np.all(np.isfinite(basis_host)) or np.min(basis_host) < 0.0:
        raise RuntimeError("B-spline basis is invalid")
    if not np.allclose(np.sum(basis_host, axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("B-spline partition of unity changed")
    basis_device = jax.lax.stop_gradient(jnp.asarray(basis_host, dtype=jnp.float32))
    power_scale = float(power_scale)
    if not np.isfinite(power_scale) or power_scale <= 0.0:
        raise ValueError("power_scale must be finite and positive")
    if initial_controller is None:
        initial_controller = np.full(
            NUM_COEFFICIENTS, INITIAL_COEFFICIENT_W, dtype=np.float32
        )
    initial_controller_host = np.asarray(initial_controller, dtype=np.float32)
    if initial_controller_host.shape != (NUM_COEFFICIENTS,) or not np.all(
        np.isfinite(initial_controller_host)
    ):
        raise ValueError("initial_controller must contain 12 finite values")
    initial_coefficients = jnp.asarray(initial_controller_host, dtype=jnp.float32)
    initial_power = power_scale * (basis_device @ initial_coefficients)
    expected_initial_power = power_scale * (basis_host @ initial_controller_host)
    if not np.allclose(
        np.asarray(initial_power), expected_initial_power, rtol=1e-6, atol=1e-5
    ):
        raise RuntimeError("controller-to-power mapping changed")

    fixed_roi, bbox, _ = fixed_rectangle_observation(
        shape,
        reachability.FIXED_OBSERVATION_BBOX,
        tuple(1000.0 * value for value in spacing),
    )
    target_boundary_rectangular = reachability._soft_boundary(
        target["eta"], shape, target["xz_index"], bbox
    )
    target_boundary_objective = apply_roi_mode(
        target_boundary_rectangular, edge_support, arguments.roi_mode
    ).astype(np.float32)
    if visual_loss is None:
        configure_vgg_target(
            target_boundary_objective,
            device="cpu",
            vertical_flip=True,
            preprocessing="native",
        )
    fixed_roi_device = jax.lax.stop_gradient(jnp.asarray(fixed_roi, dtype=jnp.float32))
    edge_support_device = jax.lax.stop_gradient(
        jnp.asarray(edge_support, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary_objective, dtype=jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray(
            (
                reachability.STYLE_WEIGHT / normalizers["S0"],
                reachability.CONTENT_WEIGHT / normalizers["C0"],
            ),
            dtype=jnp.float32,
        )
    )
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=reachability.N_STEPS,
        capacity=reachability.CAPACITY,
        backward_kind="time_only",
        q_occ_max=reachability.Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode=REMAT_MODE,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )

    def objective(coefficients):
        power = power_scale * (basis_device @ coefficients)
        result = time_forward(power, parameters)
        rectangular = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bbox,
            beta=reachability.BOUNDARY_BETA,
        )
        rendered = (
            rectangular
            if arguments.roi_mode == "rectangular"
            else rectangular * edge_support_device
        )
        if visual_loss is None:
            total, (style, content) = vgg_bridge.weighted_vgg_loss_with_aux(
                rendered[None, ...], weights_device
            )
            loss_auxiliary = {"style_raw": style, "content_raw": content}
        else:
            total, loss_auxiliary = visual_loss(rendered[None, ...])
        auxiliary = {
            **loss_auxiliary,
            "rectangular_boundary": rectangular,
            "objective_boundary_mse": jnp.mean(
                (rendered - target_boundary_device) ** 2
            ),
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        if retain_eta:
            auxiliary.update(eta=result["eta"], power_W=power)
        return total, auxiliary

    forward_compile_started = time.perf_counter()
    forward_compiled = jax.jit(objective).lower(initial_coefficients).compile()
    forward_compile_seconds = time.perf_counter() - forward_compile_started
    gradient_compiled = None
    gradient_compile_seconds = None
    if compile_gradient:
        gradient_compile_started = time.perf_counter()
        gradient_compiled = jax.jit(
            jax.value_and_grad(objective, has_aux=True)
        ).lower(initial_coefficients).compile()
        gradient_compile_seconds = time.perf_counter() - gradient_compile_started
    return {
        "problem": problem,
        "parameters": parameters,
        "shape": shape,
        "source_metadata": source_metadata,
        "target": target,
        "baseline": baseline,
        "normalizers": normalizers,
        "target_cells": cells,
        "edge_support": edge_support,
        "target_boundary_rectangular": target_boundary_rectangular,
        "target_boundary_objective": target_boundary_objective,
        "basis_tau_host": basis_tau_host,
        "knots_host": knots_host,
        "basis_host": basis_host,
        "greville_host": greville_host,
        "basis_device": basis_device,
        "power_scale": power_scale,
        "initial_coefficients": initial_coefficients,
        "forward_compiled": forward_compiled,
        "gradient_compiled": gradient_compiled,
        "candidate_path": initial_path,
        "candidate_sha256": candidate_sha,
        "timing": {
            "forward_compile_seconds": forward_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
        },
    }


def _configuration(arguments, experiment):
    return {
        "source_commit": arguments.source_commit,
        "roi_mode": arguments.roi_mode,
        "candidate": {
            "path": experiment["candidate_path"],
            "sha256": experiment["candidate_sha256"],
            "seed": 2,
        },
        "target": {
            "path": experiment["target"]["path"],
            "sha256": experiment["target"]["sha256"],
            "source_commit": experiment["target"]["source_commit"],
            "seed": 1,
            "schedule": "bins 1-67: 600 W; bins 68-134: 100 W",
        },
        "baseline": {
            "path": experiment["baseline"]["path"],
            "sha256": experiment["baseline"]["sha256"],
        },
        "normalizers": {
            "path": experiment["normalizers"]["path"],
            "sha256": experiment["normalizers"]["sha256"],
            "S0": experiment["normalizers"]["S0"],
            "C0": experiment["normalizers"]["C0"],
            "source_target": "retained seed-1 500-to-100 W target",
        },
        "loss": {
            "formula": "0.5*Style/S0 + 1.5*Content/C0",
            "preprocessing": "native",
            "vertical_flip": True,
            "vgg_device": "cpu",
            "boundary_beta": reachability.BOUNDARY_BETA,
            "fixed_bbox": reachability.FIXED_OBSERVATION_BBOX,
        },
        "target_melt_mask": {
            "definition": "Target center-XZ maximum_temperature >= 1723 K",
            "cell_shape": experiment["target_cells"].shape,
            "melted_cell_count": int(np.count_nonzero(experiment["target_cells"])),
            "bbox_cell_count": int(experiment["target_cells"].size),
            "coverage_fraction": float(np.mean(experiment["target_cells"])),
            "edge_shape": experiment["edge_support"].shape,
            "fixed": True,
        },
        "controller": {
            "kind": "12-DoF cubic B-spline",
            "coefficient_count": NUM_COEFFICIENTS,
            "coefficient_units": "W",
            "coefficient_bounds_W": [COEFFICIENT_MIN_W, COEFFICIENT_MAX_W],
            "initial_coefficients_W": [INITIAL_COEFFICIENT_W] * NUM_COEFFICIENTS,
            "active_bins": NUM_TIME_BINS,
            "basis_tau": "linspace(0,1,134)",
            "knots": experiment["knots_host"],
            "greville": experiment["greville_host"],
            "mapping": "P=B@c; no nonlinear map",
        },
        "optimizer": {
            "name": "optax.adam",
            "learning_rate": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
            "projection": "clip post-Adam coefficients to [0,700] W",
            "updates": N_UPDATES,
        },
        "physics": {
            "n_steps": reachability.N_STEPS,
            "fixed_velocity_mm_per_s": reachability.FIXED_VELOCITY_MM_PER_S,
            "capacity": reachability.CAPACITY,
            "q_occ_max": reachability.Q_OCC_MAX,
            "backward_kind": "time_only",
            "exact_event_time_ad": True,
            "local_fire_st": False,
            "precision": "global_fp32",
            "remat_mode": REMAT_MODE,
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "remat_inner_steps": REMAT_INNER_STEPS,
            "remat_chunks_per_block": REMAT_CHUNKS_PER_BLOCK,
        },
        "startup_only": bool(arguments.startup_only),
        "source_metadata": experiment["source_metadata"],
    }


def _u0_check(value, auxiliary, experiment, roi_mode):
    expected = U0_EXPECTED[roi_mode]
    boundary = np.asarray(auxiliary["rectangular_boundary"], dtype=np.float32)
    baseline_boundary = np.asarray(
        experiment["baseline"]["reference_boundary"], dtype=np.float32
    )
    checks = {
        "loss_within_tolerance": abs(float(value) - expected)
        <= U0_ABSOLUTE_TOLERANCE,
        "loss_finite": bool(np.isfinite(float(value))),
        "forward_finite": bool(auxiliary["finite"]),
        "overflow_zero": int(auxiliary["overflow_count"]) == 0,
        "invalid_time_zero": int(auxiliary["invalid_time_count"]) == 0,
        "ordering_error_zero": int(auxiliary["ordering_error_count"]) == 0,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "observed_loss": float(value),
        "expected_loss": expected,
        "absolute_error": abs(float(value) - expected),
        "absolute_tolerance": U0_ABSOLUTE_TOLERANCE,
        "rectangular_boundary_vs_retained_baseline_max_abs": float(
            np.max(np.abs(boundary - baseline_boundary))
        ),
    }


def _run_startup(paths, arguments, experiment, configuration):
    import jax

    result_device, runtime = _run_compiled(
        experiment["forward_compiled"], experiment["initial_coefficients"]
    )
    value, auxiliary = jax.device_get(result_device)
    gate = _u0_check(value, auxiliary, experiment, arguments.roi_mode)
    report = {
        "complete": True,
        "passed": gate["passed"],
        "roi_mode": arguments.roi_mode,
        "u0": gate,
        "style_raw": float(auxiliary["style_raw"]),
        "content_raw": float(auxiliary["content_raw"]),
        "runtime_seconds": runtime,
        "configuration": configuration,
        "timing": experiment["timing"],
    }
    _atomic_json(paths["reports"] / "startup.json", report)
    print(json.dumps({"event": "startup", **_jsonable(report)}), flush=True)
    if not gate["passed"]:
        raise RuntimeError(f"{arguments.roi_mode} u0 startup gate failed")
    return report


def _hard_forward_states(experiment, coefficient_states):
    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward

    hard_forward = make_hard_v2_forward(
        experiment["problem"],
        n_steps=reachability.N_STEPS,
        capacity=reachability.CAPACITY,
        q_occ_max=reachability.Q_OCC_MAX,
    )
    basis = experiment["basis_device"]
    parameters = experiment["parameters"]
    power_scale = float(experiment.get("power_scale", 1.0))
    compiled = jax.jit(
        lambda coefficients: hard_forward(
            power_scale * (basis @ coefficients), parameters
        )
    ).lower(jnp.asarray(coefficient_states[0], dtype=jnp.float32)).compile()
    states = []
    runtimes = []
    for coefficients in coefficient_states:
        device, runtime = _run_compiled(
            compiled, jnp.asarray(coefficients, dtype=jnp.float32)
        )
        result = jax.device_get(device)
        valid = bool(
            result["finite"]
            and int(result["overflow_count"]) == 0
            and int(result["invalid_time_count"]) == 0
            and int(result["ordering_error_count"]) == 0
        )
        if not valid:
            raise RuntimeError("retained morphology hard forward is invalid")
        states.append(result)
        runtimes.append(runtime)
    return states, runtimes


def _cross_roi_endpoint_audit(experiment, named_states):
    from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
    from src.pf.vgg_design import vgg_bridge

    target_boundary = experiment["target_boundary_rectangular"]
    boundaries = {
        name: reachability._soft_boundary(
            result["eta"],
            experiment["shape"],
            experiment["target"]["xz_index"],
            experiment["target"]["fixed_observation_bbox"],
        )
        for name, result in named_states.items()
    }
    output = {}
    for mode in ROI_MODES:
        target_input = apply_roi_mode(
            target_boundary, experiment["edge_support"], mode
        ).astype(np.float32)
        configure_vgg_target(
            target_input, device="cpu", vertical_flip=True, preprocessing="native"
        )
        output[mode] = {}
        for name, boundary in boundaries.items():
            values = apply_roi_mode(boundary, experiment["edge_support"], mode)
            components = vgg_bridge.components_np(values[None, ...])
            output[mode][name] = reachability.compose_native_vgg_loss(
                components["style"],
                components["content"],
                experiment["normalizers"]["S0"],
                experiment["normalizers"]["C0"],
            )
    return output


def _summary_diagnostics(states, updates):
    losses = np.asarray([float(row["total_loss"]) for row in states])
    contrasts = np.asarray([float(row["P_front_minus_back"]) for row in states])
    gradients = np.asarray(
        [
            [row[f"gradient_c_{index:02d}"] for index in range(1, 13)]
            for row in updates
        ],
        dtype=np.float64,
    )
    deltas = np.asarray(
        [
            [row[f"delta_actual_c_{index:02d}"] for index in range(1, 13)]
            for row in updates
        ],
        dtype=np.float64,
    )
    positive = np.flatnonzero(contrasts > POSITIVE_CONTRAST_TOLERANCE_W)
    collective = []
    for index, values in enumerate(deltas):
        if np.all(values > DELTA_SIGN_TOLERANCE_W):
            direction = "all_up"
        elif np.all(values < -DELTA_SIGN_TOLERANCE_W):
            direction = "all_down"
        else:
            direction = "mixed"
        collective.append({"from_update": index, "direction": direction})
    sign_flips = (
        np.sum(gradients[1:] * gradients[:-1] < 0.0, axis=0).astype(int)
        if len(gradients) > 1
        else np.zeros(12, dtype=int)
    )
    differences = np.diff(losses)
    return {
        "net_best_decrease": float(losses[0] - np.min(losses)),
        "relative_best_decrease": float((losses[0] - np.min(losses)) / losses[0]),
        "nonincreasing_step_fraction": float(np.mean(differences <= 0.0)),
        "maximum_single_step_increase": float(max(0.0, np.max(differences))),
        "late_degradation": float(losses[-1] - np.min(losses)),
        "earliest_positive_contrast_update": (
            None if not len(positive) else int(positive[0])
        ),
        "positive_contrast_tolerance_W": POSITIVE_CONTRAST_TOLERANCE_W,
        "collective_actual_delta_direction": collective,
        "gradient_sign_flip_count_by_coefficient": sign_flips.tolist(),
        "any_clipping": bool(
            any(
                row[f"clipped_low_c_{index:02d}"]
                or row[f"clipped_high_c_{index:02d}"]
                for row in updates
                for index in range(1, 13)
            )
        ),
    }


def _run_optimization(paths, arguments, experiment, configuration):
    import jax
    import jax.numpy as jnp
    import optax

    optimizer = optax.adam(
        LEARNING_RATE, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )
    coefficients = experiment["initial_coefficients"]
    optimizer_state = optimizer.init(coefficients)
    state_rows = []
    update_rows = []
    coefficient_history = []
    best_loss = np.inf
    best_update = None
    best_coefficients = None
    states_path = paths["reports"] / "states.csv"
    updates_path = paths["reports"] / "updates.csv"
    summary_path = paths["reports"] / "summary.json"
    failure_path = paths["reports"] / "failure.json"
    latest_path = paths["checkpoints"] / "latest.npz"
    best_path = paths["checkpoints"] / "best.npz"
    run_started = time.perf_counter()

    for update in range(N_UPDATES):
        result_device, runtime = _run_compiled(
            experiment["gradient_compiled"], coefficients
        )
        (value_aux, gradient_device) = result_device
        value_device, auxiliary_device = value_aux
        value = float(jax.device_get(value_device))
        auxiliary = jax.device_get(auxiliary_device)
        gradient_host = np.asarray(jax.device_get(gradient_device), dtype=np.float64)
        coefficients_host = np.asarray(jax.device_get(coefficients), dtype=np.float64)
        power_host = np.asarray(
            experiment["basis_host"] @ coefficients_host, dtype=np.float64
        )
        state_row = _state_record(
            update,
            arguments.roi_mode,
            coefficients_host,
            power_host,
            value,
            auxiliary,
            runtime,
        )
        if update == 0:
            gate = _u0_check(value, auxiliary, experiment, arguments.roi_mode)
            if not gate["passed"]:
                raise RuntimeError(f"{arguments.roi_mode} full-run u0 gate failed")
        invalid_reasons = _invalid_state_reasons(state_row, gradient_host)
        if invalid_reasons:
            _record_fail_closed(failure_path, update, state_row, invalid_reasons)
            raise RuntimeError(
                f"invalid optimization state u{update}: "
                + "; ".join(invalid_reasons)
            )
        if value < best_loss:
            best_loss = value
            best_update = update
            best_coefficients = coefficients_host.copy()
            _save_checkpoint(
                best_path, coefficients, optimizer_state, update, value
            )
        state_row["best_update_so_far"] = best_update
        state_row["best_loss_so_far"] = best_loss
        coefficient_history.append(coefficients_host.copy())

        adam_updates, optimizer_state = optimizer.update(
            gradient_device, optimizer_state, coefficients
        )
        raw_next = optax.apply_updates(coefficients, adam_updates)
        raw_next_host = np.asarray(jax.device_get(raw_next), dtype=np.float64)
        projection = projection_diagnostics(coefficients_host, raw_next_host)
        coefficients = jnp.clip(
            raw_next, COEFFICIENT_MIN_W, COEFFICIENT_MAX_W
        )
        update_row = _update_record(update, gradient_host, projection)
        state_rows.append(state_row)
        update_rows.append(update_row)
        _atomic_csv(states_path, state_rows, state_fieldnames())
        _atomic_csv(updates_path, update_rows, update_fieldnames())
        _save_checkpoint(latest_path, coefficients, optimizer_state, update + 1, None)
        _atomic_json(
            summary_path,
            {
                "complete": False,
                "roi_mode": arguments.roi_mode,
                "evaluated_states": len(state_rows),
                "completed_updates": len(update_rows),
                "best_update": best_update,
                "best_loss": best_loss,
                "last_state": state_row,
                "configuration": configuration,
            },
        )
        _print_state_and_update(state_row, update_row)

    final_device, final_runtime = _run_compiled(
        experiment["forward_compiled"], coefficients
    )
    final_value_device, final_auxiliary_device = final_device
    final_value = float(jax.device_get(final_value_device))
    final_auxiliary = jax.device_get(final_auxiliary_device)
    final_coefficients = np.asarray(jax.device_get(coefficients), dtype=np.float64)
    final_power = experiment["basis_host"] @ final_coefficients
    final_row = _state_record(
        N_UPDATES,
        arguments.roi_mode,
        final_coefficients,
        final_power,
        final_value,
        final_auxiliary,
        final_runtime,
    )
    invalid_reasons = _invalid_state_reasons(final_row)
    if invalid_reasons:
        _record_fail_closed(
            failure_path, N_UPDATES, final_row, invalid_reasons
        )
        raise RuntimeError(
            f"invalid terminal state u{N_UPDATES}: "
            + "; ".join(invalid_reasons)
        )
    if final_value < best_loss:
        best_loss = final_value
        best_update = N_UPDATES
        best_coefficients = final_coefficients.copy()
        _save_checkpoint(
            best_path, coefficients, optimizer_state, N_UPDATES, final_value
        )
    final_row["best_update_so_far"] = best_update
    final_row["best_loss_so_far"] = best_loss
    state_rows.append(final_row)
    coefficient_history.append(final_coefficients.copy())
    _atomic_csv(states_path, state_rows, state_fieldnames())
    _atomic_csv(updates_path, update_rows, update_fieldnames())
    _save_checkpoint(
        latest_path, coefficients, optimizer_state, N_UPDATES, final_value
    )
    _print_state_and_update(final_row)
    if len(state_rows) != N_UPDATES + 1 or len(update_rows) != N_UPDATES:
        raise RuntimeError(
            f"formal run must contain {N_UPDATES + 1} states and "
            f"{N_UPDATES} transitions"
        )
    if best_coefficients is None or best_update is None:
        raise RuntimeError("no valid best state")

    experiment["best_update"] = int(best_update)
    hard_coefficients = (
        coefficient_history[0],
        coefficient_history[best_update],
        coefficient_history[-1],
    )
    hard_states, hard_runtimes = _hard_forward_states(
        experiment, hard_coefficients
    )
    target_state = {
        "eta": experiment["target"]["eta"],
        "maximum_temperature": experiment["target"]["maximum_temperature"],
    }
    morphology_path = paths["numpy"] / "morphology_forward_states.npz"
    panels = (
        ("Initial u0", "initial", hard_states[0]),
        (f"Best u{best_update}", "best", hard_states[1]),
        (f"Final u{N_UPDATES}", "final", hard_states[2]),
        ("Target", "target", target_state),
    )
    save_morphology_archive(
        morphology_path, experiment, panels, hard_coefficients
    )
    endpoint_audit = _cross_roi_endpoint_audit(
        experiment,
        {
            "initial": hard_states[0],
            "best": hard_states[1],
            "final": hard_states[2],
        },
    )
    diagnostics = _summary_diagnostics(state_rows, update_rows)
    summary = {
        "complete": True,
        "software_valid": bool(all(row["software_valid"] for row in state_rows)),
        "roi_mode": arguments.roi_mode,
        "configuration": configuration,
        "u0": state_rows[0],
        "best": state_rows[best_update],
        f"u{N_UPDATES}": state_rows[-1],
        "best_update": int(best_update),
        "best_loss": float(best_loss),
        "history_state_count": len(state_rows),
        "history_transition_count": len(update_rows),
        "diagnostics": diagnostics,
        "cross_roi_endpoint_audit": endpoint_audit,
        "timing": {
            **experiment["timing"],
            "hard_forward_seconds": hard_runtimes,
            "total_seconds": time.perf_counter() - run_started,
        },
        "outputs": {
            "states": states_path,
            "updates": updates_path,
            "latest_checkpoint": latest_path,
            "best_checkpoint": best_path,
            "morphology_forward_states": morphology_path,
        },
    }
    _atomic_json(summary_path, summary)
    print(json.dumps({"event": "complete", **_jsonable(summary)}), flush=True)
    return summary


def run(arguments):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
        configure_global_fp32,
    )

    configure_global_fp32()
    import jax

    _, paths = _prepare_output(arguments.output_dir)
    experiment = _build_experiment(arguments, compile_gradient=not arguments.startup_only)
    configuration = _configuration(arguments, experiment)
    configuration["device"] = str(jax.devices()[0])
    configuration["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    configuration["allocator_environment"] = {
        name: os.environ.get(name)
        for name in (
            "XLA_PYTHON_CLIENT_PREALLOCATE",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "TF_GPU_ALLOCATOR",
        )
    }
    _atomic_json(paths["reports"] / "run_config.json", configuration)
    print(
        json.dumps(
            {
                "event": "configuration",
                "roi_mode": arguments.roi_mode,
                "device": configuration["device"],
                "CUDA_VISIBLE_DEVICES": configuration["CUDA_VISIBLE_DEVICES"],
                "remat": {
                    "mode": REMAT_MODE,
                    "inner_steps": REMAT_INNER_STEPS,
                    "chunks_per_block": REMAT_CHUNKS_PER_BLOCK,
                },
            }
        ),
        flush=True,
    )
    if arguments.startup_only:
        return _run_startup(paths, arguments, experiment, configuration)
    return _run_optimization(paths, arguments, experiment, configuration)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-mode", choices=ROI_MODES, required=True)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--baseline-archive", required=True, type=Path)
    parser.add_argument("--normalizer-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--startup-only", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
