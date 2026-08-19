"""Compare 5 um and 2 um Thin-to-Thick loss landscapes and VAG runtime."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.vgg_design import vgg_bridge
from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM
from src.pf.ss316l_design.parameters import DT_S, NEPER_SEED
from src.pf.ss316l_design.roi_vgg_design import (
    GAUSSIAN_BANK_SEED,
    configure_vgg_target,
    log_parameters_from_process,
    make_process_forward,
    target_from_forward_result,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    DOMAIN_UM,
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.screen_ss316l_design_x_domain import build_x_problem
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    CONTINUOUS_REMAT_BLOCK_STEPS,
    CONTINUOUS_REMAT_CHUNKS_PER_BLOCK,
    CONTINUOUS_REMAT_INNER_STEPS,
    make_continuous_hard_forward,
    make_crossing_preflight,
)
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_smoke_5um import (
    _GpuMemorySampler,
    _block_tree,
    _capacity,
    _gpu_info,
    _load_json,
    _write_json,
)


THIN_POWER_W = 250.0
THIN_VELOCITY_MM_PER_S = 300.0
THICK_POWER_W = 460.0
THICK_VELOCITY_MM_PER_S = 1100.0
N_ALPHA = 21
TARGET_ZERO_ATOL = 1.0e-6
REMAT_SCALAR_ATOL = 1.0e-6
REMAT_GRADIENT_RELATIVE_TOLERANCE = 1.0e-6
REMAT_GRADIENT_COSINE_TOLERANCE = 0.999999
EXPECTED_2UM_LEGACY_VGG = 0.0017991662176201628
ORIENTATION_SEED = 0
CSV_FIELDS = (
    "resolution_um",
    "alpha",
    "P",
    "V",
    "vgg_loss",
    "melt_loss",
    "total_loss",
)


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _path_points():
    alphas = np.linspace(0.0, 1.0, N_ALPHA, dtype=np.float64)
    powers = (1.0 - alphas) * THIN_POWER_W + alphas * THICK_POWER_W
    velocities = (
        (1.0 - alphas) * THIN_VELOCITY_MM_PER_S
        + alphas * THICK_VELOCITY_MM_PER_S
    )
    if powers[0] != THIN_POWER_W or velocities[0] != THIN_VELOCITY_MM_PER_S:
        raise RuntimeError("alpha=0 does not reproduce the Thin endpoint")
    if powers[-1] != THICK_POWER_W or velocities[-1] != THICK_VELOCITY_MM_PER_S:
        raise RuntimeError("alpha=1 does not reproduce the Thick endpoint")
    return [
        {
            "alpha": float(alpha),
            "P": float(power),
            "V": float(velocity),
            "laser_on_time_s": float(TRACK_LENGTH_MM / velocity),
            "q": np.asarray(
                log_parameters_from_process(power, velocity), dtype=np.float32
            ),
        }
        for alpha, power, velocity in zip(alphas, powers, velocities)
    ]


def _namedtuple_dict(value):
    return {
        name: item
        for name, item in value._asdict().items()
        if isinstance(item, (bool, int, float, str)) or item is None
    }


def _case_contract(problem, resolution_um):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    domain = (
        shape[2] * spacing[0],
        shape[1] * spacing[1],
        shape[0] * spacing[2],
    )
    return {
        "resolution_um": float(resolution_um),
        "grid_shape_zyx": list(shape),
        "spacing_xyz_um": list(spacing),
        "domain_xyz_um": list(domain),
        "dt_s": float(problem["config"].dt),
        "n_steps": POC_N_STEPS,
        "total_simulation_time_s": float(POC_N_STEPS * DT_S),
        "track_length_mm": float(TRACK_LENGTH_MM),
        "thermal_kernel": problem["thermal_kernel"],
        "thermal_integral_steps": int(problem["thermal_integral_steps"]),
        "neper_seed": NEPER_SEED,
        "gaussian_bank_seed": GAUSSIAN_BANK_SEED,
        "orientation_seed": ORIENTATION_SEED,
        "material": _namedtuple_dict(problem["config"].material),
        "nucleation": _namedtuple_dict(problem["config"].nucleation),
        "sphere_config": _namedtuple_dict(problem["sphere_config"]),
        "pf_parameters": _namedtuple_dict(problem["parameters"]),
        "accepted_gaussian_sites": int(problem["bank"].accepted_count),
        "bank_sha256": problem["bank_sha256"],
    }


def _validate_shared_physics(problem_5um, problem_2um, contracts):
    contract_5um = contracts["5um"]
    contract_2um = contracts["2um"]
    expected_shapes = {"5um": [20, 40, 104], "2um": [50, 100, 260]}
    for name, expected in expected_shapes.items():
        if contracts[name]["grid_shape_zyx"] != expected:
            raise RuntimeError(
                f"{name} shape is {contracts[name]['grid_shape_zyx']}, expected {expected}"
            )
        if not np.allclose(
            contracts[name]["domain_xyz_um"], DOMAIN_UM, rtol=0.0, atol=1.0e-12
        ):
            raise RuntimeError(f"{name} physical domain changed")
        if contracts[name]["dt_s"] != DT_S:
            raise RuntimeError(f"{name} dt changed")
        if contracts[name]["n_steps"] != POC_N_STEPS:
            raise RuntimeError(f"{name} step count changed")
    equal_values = (
        problem_5um["config"].material == problem_2um["config"].material,
        problem_5um["config"].nucleation == problem_2um["config"].nucleation,
        problem_5um["config"].num_orientations
        == problem_2um["config"].num_orientations,
        problem_5um["config"].anisotropy_epsilon
        == problem_2um["config"].anisotropy_epsilon,
        problem_5um["sphere_config"] == problem_2um["sphere_config"],
        problem_5um["parameters"] == problem_2um["parameters"],
        problem_5um["thermal_kernel"] == problem_2um["thermal_kernel"],
        problem_5um["thermal_integral_steps"]
        == problem_2um["thermal_integral_steps"],
        problem_5um["bank"].accepted_count
        == problem_2um["bank"].accepted_count,
    )
    if not all(equal_values):
        raise RuntimeError("5 um and 2 um physical-model contracts differ")
    thresholds_equal = np.array_equal(
        np.asarray(problem_5um["bank"].threshold_uniform),
        np.asarray(problem_2um["bank"].threshold_uniform),
    )
    priorities_equal = np.array_equal(
        np.asarray(problem_5um["bank"].priority),
        np.asarray(problem_2um["bank"].priority),
    )
    if not thresholds_equal or not priorities_equal:
        raise RuntimeError("5 um and 2 um do not share the Gaussian CRN stream")
    if contract_5um["total_simulation_time_s"] != contract_2um[
        "total_simulation_time_s"
    ]:
        raise RuntimeError("5 um and 2 um simulation horizons differ")
    return {
        "only_grid_differs": True,
        "gaussian_thresholds_equal": thresholds_equal,
        "gaussian_priorities_equal": priorities_equal,
    }


def _validate_5um_target_report(report):
    expected = (
        int(report["n_steps"]) == POC_N_STEPS,
        float(report["target_power_W"]) == THIN_POWER_W,
        float(report["target_velocity_mm_per_s"])
        == THIN_VELOCITY_MM_PER_S,
        float(report["scale_audit"]["dt_s"]) == DT_S,
        bool(report["same_grid_recover_target"]),
        bool(report["self_check"]["passed"]),
    )
    if not all(expected):
        raise RuntimeError("the frozen 5 um target contract is not the Thin endpoint")


def _wrap_target(frozen):
    return {
        "frozen": frozen,
        "roi_mask_xz": np.asarray(frozen["roi_mask_xz"], dtype=bool),
        "roi_bounding_box": tuple(
            int(value) for value in frozen["roi_bounding_box"]
        ),
    }


def _target_metadata(problem, target, *, source, **extra):
    frozen = target["frozen"]
    return {
        "target_power_W": THIN_POWER_W,
        "target_velocity_mm_per_s": THIN_VELOCITY_MM_PER_S,
        "n_steps": POC_N_STEPS,
        "dt_s": DT_S,
        "grid_shape_zyx": list(problem["shape_zyx"]),
        "roi_bounding_box": list(target["roi_bounding_box"]),
        "boundary_shape": list(frozen["boundary_soft_roi"].shape),
        "melt_shape": list(frozen["melt_mask_soft_xz"].shape),
        "source": source,
        **extra,
    }


def _generate_2um_legacy_target(problem, q_target):
    forward = make_process_forward(
        problem,
        use_remat=False,
        n_steps=POC_N_STEPS,
    )
    compiled = jax.jit(forward).lower(q_target).compile()
    result_device = compiled(q_target)
    _block_tree(result_device)
    result = jax.device_get(result_device)
    frozen = target_from_forward_result(problem, result)
    target = _wrap_target(frozen)
    return target, result, _target_metadata(
        problem, target, source="make_process_forward"
    )


def _endpoint_capacity(problem, q_target):
    preflight = jax.jit(make_crossing_preflight(problem)).lower(
        q_target
    ).compile()
    observed = preflight(q_target)
    observed.block_until_ready()
    observed = int(np.asarray(observed))
    return _capacity(observed), observed


def _run_production_diagnostic(problem, target, scales, capacity, q_target):
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_loss_components=True,
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    compiled = jax.jit(forward).lower(q_target).compile()
    value = compiled(q_target)
    _block_tree(value)
    return value


def _production_record(value, scales, point):
    loss, aux = jax.device_get(value)
    (
        process,
        fired,
        written,
        capacity_overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        components,
        diagnostics,
    ) = aux
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    components = jax.tree.map(lambda leaf: float(np.asarray(leaf)), components)
    forward_result = {
        "eta_xz": np.asarray(diagnostics["final_eta_xz"]),
        "q_xz": np.asarray(diagnostics["final_q_xz"]),
        "orientation_ids_xz": np.argmax(
            np.asarray(diagnostics["final_eta_xz"]), axis=-1
        ).astype(np.int16),
        "maximum_temperature_xz": np.asarray(
            diagnostics["maximum_temperature_xz"]
        ),
        "maximum_boundary_temperature": np.asarray(
            diagnostics["maximum_boundary_temperature"]
        ),
        "melt_mask_soft_xz": np.asarray(diagnostics["melt_mask_soft_xz"]),
        "melt_mask_hard_xz": np.asarray(
            diagnostics["melt_mask_hard_xz"], dtype=bool
        ),
        "overflow_loss": np.asarray(
            components["overflow_loss"], dtype=np.float32
        ),
    }
    raw_vgg = components["vgg_loss"] * scales["vgg"]
    raw_melt = components["melt_loss"] * scales["mask"]
    valid = bool(
        np.all(np.isfinite((float(loss), raw_vgg, raw_melt)))
        and np.allclose(
            process,
            (point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        and int(np.asarray(capacity_overflow)) == 0
        and int(np.asarray(invalid_times)) == 0
        and int(np.asarray(ordering_errors)) == 0
        and np.array_equal(fired, written)
    )
    if not valid:
        raise RuntimeError("invalid 2 um Thin production diagnostic")
    return {
        "process": process,
        "loss": float(np.asarray(loss)),
        "components": {
            "vgg_raw": raw_vgg,
            "melt_raw": raw_melt,
            "vgg_normalized": components["vgg_loss"],
            "melt_normalized": components["melt_loss"],
            "overflow_loss": components["overflow_loss"],
            "overflow_weighted_contribution": components[
                "overflow_weighted_contribution"
            ],
        },
        "events": {
            "fired": int(np.count_nonzero(fired)),
            "written": int(np.count_nonzero(written)),
            "fired_ids_equal_written_ids": bool(np.array_equal(fired, written)),
            "max_crossings": int(np.asarray(max_crossings)),
            "capacity_overflow": int(np.asarray(capacity_overflow)),
            "invalid_times": int(np.asarray(invalid_times)),
            "ordering_errors": int(np.asarray(ordering_errors)),
        },
        "forward_result": forward_result,
        "rendered_boundary": np.asarray(diagnostics["boundary_soft_roi"]),
    }


def _freeze_production_target(problem, record, *, capacity, observed_crossings):
    frozen = target_from_forward_result(problem, record["forward_result"])
    target = _wrap_target(frozen)
    metadata = _target_metadata(
        problem,
        target,
        source="continuous_production_hard_forward",
        capacity=int(capacity),
        observed_crossings=int(observed_crossings),
        fired=int(record["events"]["fired"]),
        written=int(record["events"]["written"]),
    )
    return target, metadata


def _generate_2um_target(problem, q_target, scales):
    bootstrap_target, _, _ = _generate_2um_legacy_target(problem, q_target)
    capacity, observed = _endpoint_capacity(problem, q_target)
    production_value = _run_production_diagnostic(
        problem, bootstrap_target, scales, capacity, q_target
    )
    production_record = _production_record(
        production_value,
        scales,
        {"P": THIN_POWER_W, "V": THIN_VELOCITY_MM_PER_S},
    )
    return _freeze_production_target(
        problem,
        production_record,
        capacity=capacity,
        observed_crossings=observed,
    )


def _parse_forward(resolution_um, point, value, scales):
    loss_device, aux_device = value
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        capacity_overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        components,
    ) = aux
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    components = jax.tree.map(lambda leaf: float(np.asarray(leaf)), components)
    row = {
        "resolution_um": float(resolution_um),
        "alpha": point["alpha"],
        "P": float(process[0]),
        "V": float(process[1]),
        "vgg_loss": components["vgg_loss"] * scales["vgg"],
        "melt_loss": components["melt_loss"] * scales["mask"],
        "total_loss": float(np.asarray(loss)),
    }
    valid = bool(
        np.all(np.isfinite(tuple(row.values())))
        and np.allclose(
            process,
            (point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        and int(np.asarray(capacity_overflow)) == 0
        and int(np.asarray(invalid_times)) == 0
        and int(np.asarray(ordering_errors)) == 0
        and np.array_equal(fired, written)
    )
    if not valid:
        raise RuntimeError(
            f"invalid {resolution_um:g} um forward at alpha={point['alpha']:.2f}"
        )
    diagnostics = {
        "fired": int(np.count_nonzero(fired)),
        "written": int(np.count_nonzero(written)),
        "max_crossings": int(np.asarray(max_crossings)),
        "overflow_loss": components["overflow_loss"],
    }
    return row, diagnostics


def _preflight_capacity(problem, points):
    sample = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    compiled = jax.jit(make_crossing_preflight(problem)).lower(sample).compile()
    observed = []
    for point in points:
        value = compiled(jnp.asarray(point["q"], dtype=jnp.float32))
        value.block_until_ready()
        observed.append(int(np.asarray(value)))
    return _capacity(max(observed)), observed


def _endpoint_gate(resolution_um, row):
    passed = bool(
        np.isclose(row["vgg_loss"], 0.0, rtol=0.0, atol=TARGET_ZERO_ATOL)
        and np.isclose(
            row["melt_loss"], 0.0, rtol=0.0, atol=TARGET_ZERO_ATOL
        )
    )
    if not passed:
        raise RuntimeError(
            f"{resolution_um:g} um Thin endpoint is not self-consistent: "
            f"VGG={row['vgg_loss']}, melt={row['melt_loss']}"
        )
    return {
        "passed": True,
        "atol": TARGET_ZERO_ATOL,
        "vgg_loss": row["vgg_loss"],
        "melt_loss": row["melt_loss"],
    }


def _time_value_and_grad(forward, point):
    q = jnp.asarray(point["q"], dtype=jnp.float32)
    value_and_grad = jax.jit(jax.value_and_grad(forward, has_aux=True))
    first_started = time.perf_counter()
    first = value_and_grad(q)
    _block_tree(first)
    first_seconds = time.perf_counter() - first_started
    second_started = time.perf_counter()
    second = value_and_grad(q)
    _block_tree(second)
    steady_seconds = time.perf_counter() - second_started
    ((loss, aux), gradient) = jax.device_get(second)
    gradient = np.asarray(gradient, dtype=np.float64)
    process = np.asarray(aux[0], dtype=np.float64)
    if not np.isfinite(float(np.asarray(loss))) or not np.all(
        np.isfinite(gradient)
    ):
        raise RuntimeError("midpoint value_and_grad is non-finite")
    if not np.allclose(
        process, (point["P"], point["V"]), rtol=1.0e-6, atol=1.0e-6
    ):
        raise RuntimeError("midpoint value_and_grad used the wrong P/V")
    return {
        "alpha": point["alpha"],
        "P": float(process[0]),
        "V": float(process[1]),
        "first_value_and_grad_s": first_seconds,
        "steady_value_and_grad_s": steady_seconds,
        "steady_loss": float(np.asarray(loss)),
        "gradient": gradient.tolist(),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "gradient_finite": True,
    }


def _timed_call_with_memory(function, argument, physical_gpu):
    sampler = _GpuMemorySampler(physical_gpu)
    sampler.start()
    started = time.perf_counter()
    try:
        value = _block_tree(function(argument))
    except Exception as error:
        seconds = time.perf_counter() - started
        peak_mib = sampler.stop()
        return None, seconds, peak_mib, error
    seconds = time.perf_counter() - started
    peak_mib = sampler.stop()
    return value, seconds, peak_mib, None


def _vag_record(value, point, scales):
    ((loss_device, aux_device), gradient_device) = value
    loss, aux, gradient = jax.device_get(
        (loss_device, aux_device, gradient_device)
    )
    (
        process,
        fired,
        written,
        capacity_overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        components,
    ) = aux
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    gradient = np.asarray(gradient, dtype=np.float64)
    components = jax.tree.map(lambda leaf: float(np.asarray(leaf)), components)
    record = {
        "loss": float(np.asarray(loss)),
        "vgg_loss": components["vgg_loss"] * scales["vgg"],
        "melt_loss": components["melt_loss"] * scales["mask"],
        "gradient": gradient.tolist(),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "gradient_finite": bool(np.all(np.isfinite(gradient))),
        "fired": int(np.count_nonzero(fired)),
        "written": int(np.count_nonzero(written)),
        "fired_ids_equal_written_ids": bool(np.array_equal(fired, written)),
        "capacity_overflow": int(np.asarray(capacity_overflow)),
        "max_crossings": int(np.asarray(max_crossings)),
        "invalid_times": int(np.asarray(invalid_times)),
        "ordering_errors": int(np.asarray(ordering_errors)),
    }
    valid = bool(
        np.all(
            np.isfinite(
                [
                    record["loss"],
                    record["vgg_loss"],
                    record["melt_loss"],
                    *gradient,
                ]
            )
        )
        and np.allclose(
            process,
            (point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        and record["fired_ids_equal_written_ids"]
        and record["capacity_overflow"] == 0
        and record["invalid_times"] == 0
        and record["ordering_errors"] == 0
    )
    if not valid:
        raise RuntimeError("invalid midpoint value_and_grad result")
    return record, {"fired": fired, "written": written}


def _time_value_and_grad_with_memory(forward, point, scales, physical_gpu):
    q = jnp.asarray(point["q"], dtype=jnp.float32)
    value_and_grad = jax.jit(jax.value_and_grad(forward, has_aux=True))
    first, first_seconds, first_peak, first_error = _timed_call_with_memory(
        value_and_grad, q, physical_gpu
    )
    if first_error is not None:
        return {
            "passed": False,
            "failed_call": "first",
            "first_value_and_grad_s": first_seconds,
            "first_peak_gpu_memory_mib": first_peak,
            "error": str(first_error),
        }, None
    first_record, first_masks = _vag_record(first, point, scales)
    second, steady_seconds, steady_peak, steady_error = _timed_call_with_memory(
        value_and_grad, q, physical_gpu
    )
    if steady_error is not None:
        return {
            "passed": False,
            "failed_call": "steady",
            "first_value_and_grad_s": first_seconds,
            "first_peak_gpu_memory_mib": first_peak,
            "first_result": first_record,
            "steady_value_and_grad_s": steady_seconds,
            "steady_peak_gpu_memory_mib": steady_peak,
            "error": str(steady_error),
        }, None
    steady_record, steady_masks = _vag_record(second, point, scales)
    repeat_gradient = np.asarray(steady_record["gradient"]) - np.asarray(
        first_record["gradient"]
    )
    result = {
        "passed": True,
        "alpha": point["alpha"],
        "P": point["P"],
        "V": point["V"],
        "first_value_and_grad_s": first_seconds,
        "first_peak_gpu_memory_mib": first_peak,
        "steady_value_and_grad_s": steady_seconds,
        "steady_peak_gpu_memory_mib": steady_peak,
        "first_loss": first_record["loss"],
        "steady_loss": steady_record["loss"],
        "gradient": steady_record["gradient"],
        "gradient_norm": steady_record["gradient_norm"],
        "gradient_finite": steady_record["gradient_finite"],
        "fired": steady_record["fired"],
        "written": steady_record["written"],
        "fired_ids_equal_written_ids": steady_record[
            "fired_ids_equal_written_ids"
        ],
        "capacity_overflow": steady_record["capacity_overflow"],
        "max_crossings": steady_record["max_crossings"],
        "invalid_times": steady_record["invalid_times"],
        "ordering_errors": steady_record["ordering_errors"],
        "repeat_gradient_max_absolute_difference": float(
            np.max(np.abs(repeat_gradient))
        ),
        "repeat_event_ids_equal": bool(
            np.array_equal(first_masks["fired"], steady_masks["fired"])
            and np.array_equal(first_masks["written"], steady_masks["written"])
        ),
    }
    return result, steady_masks


def _forward_validation_record(resolution_um, point, value, scales):
    row, diagnostics = _parse_forward(resolution_um, point, value, scales)
    aux = jax.device_get(value[1])
    return row, diagnostics, {
        "fired": np.asarray(aux[1], dtype=bool),
        "written": np.asarray(aux[2], dtype=bool),
    }


def _plot(rows, output, loss_name, ylabel):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for resolution, color in ((5.0, "#3366A3"), (2.0, "#D9792B")):
        selected = [
            row for row in rows if float(row["resolution_um"]) == resolution
        ]
        axis.plot(
            [row["alpha"] for row in selected],
            [row[loss_name] for row in selected],
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=color,
            label=f"{resolution:g} µm",
        )
    axis.set_xlabel("Alpha")
    axis.set_ylabel(ylabel)
    axis.set_xlim(0.0, 1.0)
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def _array_comparison(reference, candidate):
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    result = {
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "exact": bool(np.array_equal(reference, candidate)),
    }
    if reference.shape != candidate.shape:
        return {
            **result,
            "max_absolute_difference": None,
            "mean_absolute_difference": None,
        }
    difference = np.abs(
        reference.astype(np.float64) - candidate.astype(np.float64)
    )
    return {
        **result,
        "max_absolute_difference": float(np.max(difference, initial=0.0)),
        "mean_absolute_difference": float(np.mean(difference)),
    }


def _vgg_preprocessing_comparison(target_boundary, candidate_boundary):
    settings = vgg_bridge._require_settings()
    cache = vgg_bridge._ensure_cache()
    torch = cache["torch"]
    with torch.no_grad():
        target_images = vgg_bridge._prepare_images(
            torch,
            torch.as_tensor(
                np.asarray(target_boundary, dtype=np.float32)[None, ...],
                dtype=torch.float32,
                device=cache["device"],
            ),
            settings["input_shape"],
            cache["device"],
        )
        candidate_images = vgg_bridge._prepare_images(
            torch,
            torch.as_tensor(
                np.asarray(candidate_boundary, dtype=np.float32)[None, ...],
                dtype=torch.float32,
                device=cache["device"],
            ),
            settings["input_shape"],
            cache["device"],
        )
        target_features = vgg_bridge._extract_features(
            cache["model"], target_images
        )
        candidate_features = vgg_bridge._extract_features(
            cache["model"], candidate_images
        )
    return {
        "input_tensor": _array_comparison(
            target_images.detach().cpu().numpy(),
            candidate_images.detach().cpu().numpy(),
        ),
        "features": {
            name: _array_comparison(
                target_features[name].detach().cpu().numpy(),
                candidate_features[name].detach().cpu().numpy(),
            )
            for name in target_features
        },
    }


def _layer_diagnostics(
    legacy_result, legacy_target, production_record, aligned_target
):
    layers = {
        "final_morphology": _array_comparison(
            legacy_result["eta_xz"],
            production_record["forward_result"]["eta_xz"],
        )
    }
    if not layers["final_morphology"]["exact"]:
        return {
            "first_difference": "final_morphology",
            "layers": layers,
            "downstream_comparison": "skipped_after_first_difference",
        }

    layers["soft_melt_mask"] = _array_comparison(
        legacy_target["frozen"]["melt_mask_soft_xz"],
        production_record["forward_result"]["melt_mask_soft_xz"],
    )
    layers["hard_melt_mask"] = _array_comparison(
        legacy_target["frozen"]["melt_mask_hard_xz"],
        production_record["forward_result"]["melt_mask_hard_xz"],
    )
    if not all(
        layers[name]["exact"] for name in ("soft_melt_mask", "hard_melt_mask")
    ):
        return {"first_difference": "melt_mask", "layers": layers}

    layers["roi_mask"] = _array_comparison(
        legacy_target["roi_mask_xz"], aligned_target["roi_mask_xz"]
    )
    layers["roi_bounding_box"] = {
        "reference": list(legacy_target["roi_bounding_box"]),
        "candidate": list(aligned_target["roi_bounding_box"]),
        "exact": bool(
            legacy_target["roi_bounding_box"]
            == aligned_target["roi_bounding_box"]
        ),
    }
    if not (
        layers["roi_mask"]["exact"]
        and layers["roi_bounding_box"]["exact"]
    ):
        return {"first_difference": "roi", "layers": layers}

    layers["rendered_boundary"] = _array_comparison(
        legacy_target["frozen"]["boundary_soft_roi"],
        production_record["rendered_boundary"],
    )
    if not layers["rendered_boundary"]["exact"]:
        return {"first_difference": "rendered_boundary", "layers": layers}

    layers["vgg"] = _vgg_preprocessing_comparison(
        legacy_target["frozen"]["boundary_soft_roi"],
        production_record["rendered_boundary"],
    )
    if not layers["vgg"]["input_tensor"]["exact"]:
        first = "vgg_input_tensor"
    elif not all(value["exact"] for value in layers["vgg"]["features"].values()):
        first = "vgg_features"
    else:
        first = None
    return {"first_difference": first, "layers": layers}


def _run_2um_thin_check(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"output directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    summary_path = reports / "target_alignment_summary.json"

    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    point = _path_points()[0]
    q_target = jnp.asarray(point["q"], dtype=jnp.float32)
    problem = build_x_problem(520)
    summary = {
        "scope": "2um_thin_target_production_alignment",
        "status": "running",
        "stage": "legacy_target_preparation",
        "run_exit_code": None,
        "point": {key: point[key] for key in ("alpha", "P", "V")},
        "contract": _case_contract(problem, 2.0),
        "normalization": scales,
        "gpu": _gpu_info(arguments.physical_gpu),
    }
    _write_json(summary_path, summary)

    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    legacy_target, legacy_result, legacy_metadata = _generate_2um_legacy_target(
        problem, q_target
    )
    capacity, observed = _endpoint_capacity(problem, q_target)
    summary["legacy_target"] = legacy_metadata
    summary["preflight"] = {
        "capacity": capacity,
        "observed_crossings": observed,
    }
    summary["stage"] = "legacy_target_production_reproduction"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    legacy_value = _run_production_diagnostic(
        problem, legacy_target, scales, capacity, q_target
    )
    legacy_record = _production_record(legacy_value, scales, point)
    reproduced = bool(
        np.isclose(
            legacy_record["components"]["vgg_raw"],
            EXPECTED_2UM_LEGACY_VGG,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        and np.isclose(
            legacy_record["components"]["melt_raw"],
            0.0,
            rtol=0.0,
            atol=TARGET_ZERO_ATOL,
        )
    )
    summary["legacy_reproduction"] = {
        "expected_vgg_raw": EXPECTED_2UM_LEGACY_VGG,
        "expected_melt_raw": 0.0,
        "rtol": 1.0e-6,
        "atol": 1.0e-6,
        "reproduced": reproduced,
        "loss": legacy_record["loss"],
        "components": legacy_record["components"],
        "events": legacy_record["events"],
    }
    _write_json(summary_path, summary)
    if not reproduced:
        summary.update(
            {
                "status": "failed",
                "stage": "legacy_reproduction",
                "run_exit_code": 1,
            }
        )
        _write_json(summary_path, summary)
        raise RuntimeError(
            "the original 2 um Thin endpoint mismatch did not reproduce"
        )

    aligned_target, aligned_metadata = _freeze_production_target(
        problem,
        legacy_record,
        capacity=capacity,
        observed_crossings=observed,
    )
    summary["alignment_diagnosis"] = _layer_diagnostics(
        legacy_result, legacy_target, legacy_record, aligned_target
    )
    summary["aligned_target"] = aligned_metadata
    summary["stage"] = "aligned_target_gate"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    aligned_value = _run_production_diagnostic(
        problem, aligned_target, scales, capacity, q_target
    )
    aligned_record = _production_record(aligned_value, scales, point)
    repeat_comparison = _array_comparison(
        legacy_record["forward_result"]["eta_xz"],
        aligned_record["forward_result"]["eta_xz"],
    )
    gate_passed = bool(
        aligned_record["components"]["vgg_raw"] <= TARGET_ZERO_ATOL
        and aligned_record["components"]["melt_raw"] <= TARGET_ZERO_ATOL
        and aligned_record["events"]["fired_ids_equal_written_ids"]
        and aligned_record["events"]["capacity_overflow"] == 0
        and aligned_record["events"]["invalid_times"] == 0
        and aligned_record["events"]["ordering_errors"] == 0
        and np.all(
            np.isfinite(
                [aligned_record["loss"], *aligned_record["components"].values()]
            )
        )
    )
    summary["aligned_gate"] = {
        "atol": TARGET_ZERO_ATOL,
        "passed": gate_passed,
        "loss": aligned_record["loss"],
        "components": aligned_record["components"],
        "events": aligned_record["events"],
        "production_repeat_final_morphology": repeat_comparison,
    }
    if not gate_passed:
        summary.update(
            {
                "status": "failed",
                "stage": "aligned_target_gate",
                "run_exit_code": 1,
            }
        )
        _write_json(summary_path, summary)
        raise RuntimeError("aligned 2 um Thin endpoint failed the 1e-6 gate")

    summary.update(
        {
            "status": "complete",
            "stage": "complete",
            "run_exit_code": 0,
            "output": str(summary_path),
        }
    )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


def _load_existing_5um(result_dir, points):
    result_dir = Path(result_dir).resolve()
    csv_path = result_dir / "reports" / "loss_landscape_5um_2um.csv"
    summary_path = result_dir / "reports" / "benchmark_summary.json"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    rows = [
        {field: float(row[field]) for field in CSV_FIELDS}
        for row in source_rows
        if float(row["resolution_um"]) == 5.0
    ]
    rows.sort(key=lambda row: row["alpha"])
    if len(rows) != N_ALPHA:
        raise RuntimeError(f"existing result has {len(rows)} 5 um rows")
    for row, point in zip(rows, points):
        if not np.allclose(
            (row["alpha"], row["P"], row["V"]),
            (point["alpha"], point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        ):
            raise RuntimeError("existing 5 um path does not match the locked path")
    losses = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("existing 5 um landscape contains non-finite losses")
    if not (
        rows[0]["vgg_loss"] <= TARGET_ZERO_ATOL
        and rows[0]["melt_loss"] <= TARGET_ZERO_ATOL
    ):
        raise RuntimeError("existing 5 um Thin endpoint did not pass")

    source_summary = _load_json(summary_path)
    gate = source_summary["endpoint_gates"]["5um"]
    timing = source_summary["timing"]["5um"]
    gradient = np.asarray(timing["gradient"], dtype=np.float64)
    timing_values = np.asarray(
        [
            timing["first_value_and_grad_s"],
            timing["steady_value_and_grad_s"],
            timing["steady_loss"],
            timing["gradient_norm"],
            *gradient,
        ],
        dtype=np.float64,
    )
    if not (
        bool(gate["passed"])
        and bool(timing["gradient_finite"])
        and gradient.shape == (2,)
        and np.all(np.isfinite(timing_values))
    ):
        raise RuntimeError("existing 5 um VAG is incomplete or invalid")
    return rows, gate, timing, {
        "result_dir": str(result_dir),
        "csv": str(csv_path),
        "summary": str(summary_path),
        "source_row_count": len(source_rows),
        "reused_5um_rows": len(rows),
        "discarded_2um_rows": len(source_rows) - len(rows),
    }


def _load_recovery_prefix(result_dir, points):
    rows_5um, gate_5um, timing_5um, source_record = _load_existing_5um(
        result_dir, points
    )
    result_dir = Path(result_dir).resolve()
    csv_path = result_dir / "reports" / "loss_landscape_5um_2um.csv"
    summary_path = result_dir / "reports" / "benchmark_summary.json"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    rows_2um = [
        {field: float(row[field]) for field in CSV_FIELDS}
        for row in source_rows
        if float(row["resolution_um"]) == 2.0
    ]
    rows_2um.sort(key=lambda row: row["alpha"])
    if not 1 <= len(rows_2um) <= N_ALPHA:
        raise RuntimeError(
            f"existing result has {len(rows_2um)} reusable 2 um rows"
        )
    for row, point in zip(rows_2um, points):
        if not np.allclose(
            (row["alpha"], row["P"], row["V"]),
            (point["alpha"], point["P"], point["V"]),
            rtol=1.0e-6,
            atol=1.0e-6,
        ):
            raise RuntimeError(
                "existing 2 um rows are not a contiguous locked-path prefix"
            )
    losses = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in rows_2um
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("existing 2 um landscape contains non-finite losses")
    if not (
        rows_2um[0]["vgg_loss"] <= TARGET_ZERO_ATOL
        and rows_2um[0]["melt_loss"] <= TARGET_ZERO_ATOL
    ):
        raise RuntimeError("existing 2 um Thin endpoint did not pass")

    source_summary = _load_json(summary_path)
    gate_2um = source_summary["endpoint_gates"]["2um"]
    if not bool(gate_2um["passed"]):
        raise RuntimeError("existing 2 um endpoint gate is not valid")
    source_record.update(
        {
            "reused_2um_rows": len(rows_2um),
            "discarded_2um_rows": 0,
            "next_alpha": (
                None
                if len(rows_2um) == N_ALPHA
                else points[len(rows_2um)]["alpha"]
            ),
        }
    )
    return (
        [*rows_5um, *rows_2um],
        gate_5um,
        gate_2um,
        timing_5um,
        source_record,
    )


def _load_completed_landscape(result_dir, points):
    result_dir = Path(result_dir).resolve()
    csv_path = result_dir / "reports" / "loss_landscape_5um_2um.csv"
    summary_path = result_dir / "reports" / "benchmark_summary.json"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = [
            {field: float(row[field]) for field in CSV_FIELDS}
            for row in csv.DictReader(stream)
        ]
    if len(rows) != 2 * N_ALPHA:
        raise RuntimeError(f"completed landscape has {len(rows)} rows")
    ordered = []
    for resolution in (5.0, 2.0):
        selected = sorted(
            (
                row
                for row in rows
                if float(row["resolution_um"]) == resolution
            ),
            key=lambda row: row["alpha"],
        )
        if len(selected) != N_ALPHA:
            raise RuntimeError(
                f"completed landscape has {len(selected)} {resolution:g} um rows"
            )
        for row, point in zip(selected, points):
            if not np.allclose(
                (row["alpha"], row["P"], row["V"]),
                (point["alpha"], point["P"], point["V"]),
                rtol=1.0e-6,
                atol=1.0e-6,
            ):
                raise RuntimeError("completed landscape path is not locked")
        if not (
            selected[0]["vgg_loss"] <= TARGET_ZERO_ATOL
            and selected[0]["melt_loss"] <= TARGET_ZERO_ATOL
        ):
            raise RuntimeError(
                f"completed {resolution:g} um Thin endpoint did not pass"
            )
        ordered.extend(selected)
    losses = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in ordered
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("completed landscape contains non-finite losses")
    source_summary = _load_json(summary_path)
    endpoint_gates = source_summary["endpoint_gates"]
    if not all(bool(endpoint_gates[name]["passed"]) for name in ("5um", "2um")):
        raise RuntimeError("completed landscape endpoint gate is invalid")
    baseline_5um = source_summary["timing"]["5um"]
    baseline_gradient = np.asarray(baseline_5um["gradient"], dtype=np.float64)
    if baseline_gradient.shape != (2,) or not np.all(np.isfinite(baseline_gradient)):
        raise RuntimeError("existing 5 um gradient baseline is invalid")
    return ordered, endpoint_gates, baseline_5um, {
        "result_dir": str(result_dir),
        "csv": str(csv_path),
        "summary": str(summary_path),
        "row_count": len(ordered),
    }


def _landscape_metrics(rows):
    metrics = {}
    for resolution in (5.0, 2.0):
        selected = sorted(
            (
                row
                for row in rows
                if float(row["resolution_um"]) == resolution
            ),
            key=lambda row: row["alpha"],
        )
        resolution_metrics = {}
        for field in ("vgg_loss", "melt_loss", "total_loss"):
            values = np.asarray([row[field] for row in selected], dtype=np.float64)
            differences = np.diff(values)
            signs = np.sign(differences)
            nonzero_signs = signs[signs != 0.0]
            resolution_metrics[field] = {
                "thin": float(values[0]),
                "thick": float(values[-1]),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "dynamic_range": float(np.max(values) - np.min(values)),
                "net_thin_to_thick": float(values[-1] - values[0]),
                "increasing_steps": int(np.count_nonzero(differences > 0.0)),
                "decreasing_steps": int(np.count_nonzero(differences < 0.0)),
                "flat_steps": int(np.count_nonzero(differences == 0.0)),
                "direction_reversals": int(
                    np.count_nonzero(nonzero_signs[1:] != nonzero_signs[:-1])
                ),
                "total_variation": float(np.sum(np.abs(differences))),
                "excess_variation_over_net": float(
                    np.sum(np.abs(differences))
                    - abs(values[-1] - values[0])
                ),
                "largest_increase": float(np.max(differences)),
                "largest_decrease": float(np.min(differences)),
            }
        metrics[f"{resolution:g}um"] = resolution_metrics
    return metrics


def _gradient_comparison(timing):
    gradient_5um = np.asarray(timing["5um"]["gradient"], dtype=np.float64)
    gradient_2um = np.asarray(timing["2um"]["gradient"], dtype=np.float64)
    norm_5um = float(np.linalg.norm(gradient_5um))
    norm_2um = float(np.linalg.norm(gradient_2um))
    return {
        "dot_product": float(np.dot(gradient_5um, gradient_2um)),
        "cosine": float(
            np.dot(gradient_5um, gradient_2um) / (norm_5um * norm_2um)
        ),
        "norm_ratio_2um_over_5um": norm_2um / norm_5um,
        "component_signs_equal": bool(
            np.array_equal(np.sign(gradient_5um), np.sign(gradient_2um))
        ),
    }


def _gradient_equivalence(reference, candidate):
    reference_gradient = np.asarray(reference["gradient"], dtype=np.float64)
    candidate_gradient = np.asarray(candidate["gradient"], dtype=np.float64)
    difference = candidate_gradient - reference_gradient
    reference_norm = float(np.linalg.norm(reference_gradient))
    candidate_norm = float(np.linalg.norm(candidate_gradient))
    relative_l2 = float(
        np.linalg.norm(difference) / max(reference_norm, 1.0e-30)
    )
    cosine = float(
        np.dot(reference_gradient, candidate_gradient)
        / max(reference_norm * candidate_norm, 1.0e-30)
    )
    scalar_close = bool(
        np.isclose(
            float(reference["steady_loss"]),
            float(candidate["steady_loss"]),
            rtol=REMAT_SCALAR_ATOL,
            atol=REMAT_SCALAR_ATOL,
        )
    )
    passed = bool(
        scalar_close
        and candidate["gradient_finite"]
        and relative_l2 <= REMAT_GRADIENT_RELATIVE_TOLERANCE
        and cosine >= REMAT_GRADIENT_COSINE_TOLERANCE
        and np.array_equal(
            np.signbit(reference_gradient), np.signbit(candidate_gradient)
        )
    )
    return {
        "passed": passed,
        "reference_gradient": reference_gradient.tolist(),
        "candidate_gradient": candidate_gradient.tolist(),
        "difference": difference.tolist(),
        "relative_l2_error": relative_l2,
        "cosine": cosine,
        "component_signs_equal": bool(
            np.array_equal(
                np.signbit(reference_gradient), np.signbit(candidate_gradient)
            )
        ),
        "scalar_close": scalar_close,
    }


def _path_gradient_alignment(rows, timing):
    tangent = np.asarray(
        (
            (THICK_POWER_W - THIN_POWER_W) / 355.0,
            (THICK_VELOCITY_MM_PER_S - THIN_VELOCITY_MM_PER_S) / 700.0,
        ),
        dtype=np.float64,
    )
    result = {"midpoint_dq_dalpha": tangent.tolist()}
    for resolution in (5.0, 2.0):
        selected = {
            round(float(row["alpha"]), 10): float(row["total_loss"])
            for row in rows
            if float(row["resolution_um"]) == resolution
        }
        hard_slope = (selected[0.55] - selected[0.45]) / 0.10
        gradient = np.asarray(
            timing[f"{resolution:g}um"]["gradient"], dtype=np.float64
        )
        vag_slope = float(np.dot(gradient, tangent))
        result[f"{resolution:g}um"] = {
            "hard_central_difference_dL_dalpha": hard_slope,
            "vag_directional_dL_dalpha": vag_slope,
            "signs_equal": bool(np.signbit(hard_slope) == np.signbit(vag_slope)),
            "absolute_difference": abs(vag_slope - hard_slope),
        }
    return result


def _run_2um_recovery(arguments):
    output = Path(arguments.output_dir).resolve()
    source = Path(arguments.resume_2um_from_5um_result).resolve()
    if output == source:
        raise ValueError("recovery output must not overwrite the source result")
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "loss_landscape_5um_2um.csv"
    summary_path = reports / "benchmark_summary.json"
    vgg_figure = figures / "vgg_loss_landscape.png"
    melt_figure = figures / "melt_loss_landscape.png"

    points = _path_points()
    midpoint = points[N_ALPHA // 2]
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    rows, gate_5um, gate_2um, timing_5um, source_record = (
        _load_recovery_prefix(source, points)
    )
    stop_after_alpha = arguments.stop_after_alpha
    if stop_after_alpha is not None:
        matching = [
            index
            for index, point in enumerate(points)
            if np.isclose(
                stop_after_alpha,
                point["alpha"],
                rtol=0.0,
                atol=1.0e-12,
            )
        ]
        if len(matching) != 1:
            raise ValueError("--stop-after-alpha must be on the locked alpha grid")
        stop_index = matching[0]
        if stop_index < source_record["reused_2um_rows"]:
            raise ValueError("--stop-after-alpha is already present in the source")
    else:
        stop_index = N_ALPHA - 1
    problem = build_x_problem(520)
    q0 = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    summary = {
        "scope": "thin_thick_loss_landscape_5um_2um_recovery",
        "status": "running",
        "stage": "generate_2um_target",
        "run_exit_code": None,
        "path": [
            {
                "alpha": point["alpha"],
                "P": point["P"],
                "V": point["V"],
                "laser_on_time_s": point["laser_on_time_s"],
            }
            for point in points
        ],
        "contracts": {"2um": _case_contract(problem, 2.0)},
        "normalization": scales,
        "gpu": _gpu_info(arguments.physical_gpu),
        "recovery_source": source_record,
        "endpoint_gates": {"5um": gate_5um, "2um": gate_2um},
        "timing": {"5um": timing_5um},
        "stop_after_alpha": stop_after_alpha,
    }
    _write_csv(csv_path, rows)
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)

    target, target_metadata = _generate_2um_target(problem, q0, scales)
    summary["target_2um"] = target_metadata
    summary["stage"] = "2um_crossing_preflight"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    capacity, observed = _preflight_capacity(problem, points)
    summary["preflight"] = {
        "2um": {
            "capacity": capacity,
            "observed_max_crossings_by_alpha": observed,
        }
    }

    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_loss_components=True,
    )
    summary["stage"] = "2um_compile_forward"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    compiled_forward = jax.jit(forward).lower(q0).compile()

    diagnostics = []
    first_missing_index = source_record["reused_2um_rows"]
    for index, point in enumerate(points):
        if index < first_missing_index or index > stop_index:
            continue
        summary["stage"] = f"2um_landscape_alpha_{point['alpha']:.2f}"
        _write_json(summary_path, summary)
        print(
            json.dumps(
                {
                    "event": "forward",
                    "resolution_um": 2.0,
                    "index": index,
                    "alpha": point["alpha"],
                    "P": point["P"],
                    "V": point["V"],
                }
            ),
            flush=True,
        )
        start = time.perf_counter()
        value = compiled_forward(jnp.asarray(point["q"], dtype=jnp.float32))
        _block_tree(value)
        wall_time_s = time.perf_counter() - start
        row, diagnostic = _parse_forward(2.0, point, value, scales)
        diagnostic["wall_time_s"] = wall_time_s
        rows.append(row)
        diagnostics.append(diagnostic)
        _write_csv(csv_path, rows)
        summary["diagnostics"] = {"2um_new": diagnostics}
        _write_json(summary_path, summary)

    if stop_after_alpha is not None:
        expected_2um_rows = stop_index + 1
        actual_2um_rows = sum(
            float(row["resolution_um"]) == 2.0 for row in rows
        )
        if actual_2um_rows != expected_2um_rows:
            raise RuntimeError(
                f"expected {expected_2um_rows} 2 um rows, got {actual_2um_rows}"
            )
        summary.update(
            {
                "status": "probe_complete",
                "stage": "complete",
                "run_exit_code": 0,
                "row_count": len(rows),
                "diagnostics": {"2um_new": diagnostics},
                "outputs": {"csv": str(csv_path)},
            }
        )
        _write_json(summary_path, summary)
        print(json.dumps({"event": "complete", "summary": summary}), flush=True)
        return

    summary["stage"] = "2um_value_and_grad"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    timing = {
        "5um": timing_5um,
        "2um": _time_value_and_grad(forward, midpoint),
    }

    rows.sort(key=lambda row: (-float(row["resolution_um"]), row["alpha"]))
    _write_csv(csv_path, rows)
    if len(rows) != 2 * N_ALPHA:
        raise RuntimeError(f"expected 42 landscape rows, got {len(rows)}")
    for alpha_index in range(N_ALPHA):
        pair = [rows[alpha_index], rows[N_ALPHA + alpha_index]]
        for field in ("alpha", "P", "V"):
            if pair[0][field] != pair[1][field]:
                raise RuntimeError(f"5 um and 2 um differ in {field}")
    loss_values = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(loss_values)):
        raise RuntimeError("landscape contains non-finite losses")

    summary["stage"] = "plot"
    _write_json(summary_path, summary)
    _plot(rows, vgg_figure, "vgg_loss", "Raw VGG loss")
    _plot(rows, melt_figure, "melt_loss", "Raw melt loss")
    ratio = timing["2um"]["steady_value_and_grad_s"] / timing["5um"][
        "steady_value_and_grad_s"
    ]
    summary.update(
        {
            "status": "complete",
            "stage": "complete",
            "run_exit_code": 0,
            "row_count": len(rows),
            "timing": timing,
            "steady_runtime_ratio_2um_over_5um": ratio,
            "gradient_comparison": _gradient_comparison(timing),
            "landscape_metrics": _landscape_metrics(rows),
            "diagnostics": {"2um": diagnostics},
            "outputs": {
                "csv": str(csv_path),
                "vgg_figure": str(vgg_figure),
                "melt_figure": str(melt_figure),
            },
        }
    )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


def _run_vag_recovery(arguments):
    output = Path(arguments.output_dir).resolve()
    source = Path(arguments.resume_vag_from_landscape_result).resolve()
    if output == source:
        raise ValueError("VAG recovery output must not overwrite its source")
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "loss_landscape_5um_2um.csv"
    summary_path = reports / "benchmark_summary.json"
    vgg_figure = figures / "vgg_loss_landscape.png"
    melt_figure = figures / "melt_loss_landscape.png"

    points = _path_points()
    midpoint = points[N_ALPHA // 2]
    rows, endpoint_gates, baseline_5um, source_record = (
        _load_completed_landscape(source, points)
    )
    _write_csv(csv_path, rows)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    target_report_5um = _load_json(arguments.target_report_5um)
    _validate_5um_target_report(target_report_5um)
    gpu = _gpu_info(arguments.physical_gpu)
    remat = {
        "mode": "three_level",
        "inner_steps": CONTINUOUS_REMAT_INNER_STEPS,
        "chunks_per_block": CONTINUOUS_REMAT_CHUNKS_PER_BLOCK,
        "block_steps": CONTINUOUS_REMAT_BLOCK_STEPS,
        "prevent_cse": True,
        "n_steps": POC_N_STEPS,
    }
    summary = {
        "scope": "thin_thick_loss_landscape_5um_2um_vag_recovery",
        "status": "running",
        "stage": "5um_build",
        "run_exit_code": None,
        "landscape_source": source_record,
        "row_count": len(rows),
        "endpoint_gates": endpoint_gates,
        "normalization": scales,
        "gpu": gpu,
        "rematerialization": remat,
        "baseline_5um_timing": baseline_5um,
    }
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)

    problem_5um = build_poc_problem(arguments.tesr_5um)
    target_5um = prepare_target(arguments.target_5um)
    configure_vgg_target(target_5um["frozen"]["boundary_soft_roi"], device="cpu")
    capacity_5um, observed_5um = _preflight_capacity(problem_5um, points)
    summary["preflight"] = {
        "5um": {
            "capacity": capacity_5um,
            "observed_max_crossings_by_alpha": observed_5um,
        }
    }
    old_forward = make_continuous_hard_forward(
        problem_5um,
        target_5um,
        scales,
        capacity_5um,
        remat_mode="nested",
        remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
        return_loss_components=True,
    )
    new_forward_5um = make_continuous_hard_forward(
        problem_5um,
        target_5um,
        scales,
        capacity_5um,
        return_loss_components=True,
    )
    q_midpoint = jnp.asarray(midpoint["q"], dtype=jnp.float32)
    summary["stage"] = "5um_forward_equivalence"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    old_value = jax.jit(old_forward).lower(q_midpoint).compile()(q_midpoint)
    new_value = jax.jit(new_forward_5um).lower(q_midpoint).compile()(q_midpoint)
    _block_tree((old_value, new_value))
    old_row, old_diagnostics, old_masks = _forward_validation_record(
        5.0, midpoint, old_value, scales
    )
    new_row, new_diagnostics, new_masks = _forward_validation_record(
        5.0, midpoint, new_value, scales
    )
    forward_close = {
        field: bool(
            np.isclose(
                old_row[field],
                new_row[field],
                rtol=REMAT_SCALAR_ATOL,
                atol=REMAT_SCALAR_ATOL,
            )
        )
        for field in ("total_loss", "vgg_loss", "melt_loss")
    }
    event_ids_equal = bool(
        np.array_equal(old_masks["fired"], new_masks["fired"])
        and np.array_equal(old_masks["written"], new_masks["written"])
    )
    forward_gate = {
        "passed": bool(all(forward_close.values()) and event_ids_equal),
        "scalar_close": forward_close,
        "event_ids_equal": event_ids_equal,
        "old": {"row": old_row, "events": old_diagnostics},
        "three_level": {"row": new_row, "events": new_diagnostics},
    }
    summary["five_um_forward_gate"] = forward_gate
    del old_value, new_value
    jax.clear_caches()
    summary["stage"] = "5um_value_and_grad"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    timing_5um, vag_masks_5um = _time_value_and_grad_with_memory(
        new_forward_5um,
        midpoint,
        scales,
        arguments.physical_gpu,
    )
    summary["timing"] = {"5um": timing_5um}
    if timing_5um["passed"]:
        gradient_gate = _gradient_equivalence(baseline_5um, timing_5um)
        vag_events_equal = bool(
            np.array_equal(old_masks["fired"], vag_masks_5um["fired"])
            and np.array_equal(old_masks["written"], vag_masks_5um["written"])
        )
        peaks_below_memory = bool(
            timing_5um["first_peak_gpu_memory_mib"] < gpu["total_memory_mib"]
            and timing_5um["steady_peak_gpu_memory_mib"]
            < gpu["total_memory_mib"]
        )
    else:
        gradient_gate = {"passed": False, "error": timing_5um["error"]}
        vag_events_equal = False
        peaks_below_memory = False
    five_um_gate = {
        "passed": bool(
            forward_gate["passed"]
            and timing_5um["passed"]
            and gradient_gate["passed"]
            and vag_events_equal
            and peaks_below_memory
        ),
        "forward": forward_gate,
        "gradient": gradient_gate,
        "vag_event_ids_equal_old_forward": vag_events_equal,
        "peaks_below_physical_memory": peaks_below_memory,
    }
    summary["five_um_gate"] = five_um_gate
    _write_json(summary_path, summary)
    if not five_um_gate["passed"]:
        summary.update(
            {
                "status": "failed",
                "stage": "5um_gate",
                "run_exit_code": 1,
            }
        )
        _write_json(summary_path, summary)
        raise RuntimeError("5 um three-level remat gate failed")

    del old_forward, new_forward_5um, problem_5um, target_5um
    jax.clear_caches()
    summary["stage"] = "2um_build_target"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    problem_2um = build_x_problem(520)
    target_2um, target_2um_metadata = _generate_2um_target(
        problem_2um,
        jnp.asarray(points[0]["q"], dtype=jnp.float32),
        scales,
    )
    summary["target_2um"] = target_2um_metadata
    configure_vgg_target(target_2um["frozen"]["boundary_soft_roi"], device="cpu")
    capacity_2um, observed_2um = _preflight_capacity(problem_2um, points)
    summary["preflight"]["2um"] = {
        "capacity": capacity_2um,
        "observed_max_crossings_by_alpha": observed_2um,
    }
    jax.clear_caches()
    forward_2um = make_continuous_hard_forward(
        problem_2um,
        target_2um,
        scales,
        capacity_2um,
        return_loss_components=True,
    )
    summary["stage"] = "2um_value_and_grad"
    _write_json(summary_path, summary)
    print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
    timing_2um, unused_masks_2um = _time_value_and_grad_with_memory(
        forward_2um,
        midpoint,
        scales,
        arguments.physical_gpu,
    )
    del unused_masks_2um
    summary["timing"]["2um"] = timing_2um
    peaks_below_memory_2um = bool(
        timing_2um["passed"]
        and timing_2um["first_peak_gpu_memory_mib"] < gpu["total_memory_mib"]
        and timing_2um["steady_peak_gpu_memory_mib"] < gpu["total_memory_mib"]
    )
    summary["two_um_gate"] = {
        "passed": bool(timing_2um["passed"] and peaks_below_memory_2um),
        "peaks_below_physical_memory": peaks_below_memory_2um,
    }
    if not summary["two_um_gate"]["passed"]:
        summary.update(
            {
                "status": "failed",
                "stage": "2um_value_and_grad",
                "run_exit_code": 1,
            }
        )
        _write_json(summary_path, summary)
        raise RuntimeError("2 um three-level value_and_grad failed")

    summary["stage"] = "plot"
    _write_json(summary_path, summary)
    _plot(rows, vgg_figure, "vgg_loss", "Raw VGG loss")
    _plot(rows, melt_figure, "melt_loss", "Raw melt loss")
    timing = {"5um": timing_5um, "2um": timing_2um}
    summary.update(
        {
            "status": "complete",
            "stage": "complete",
            "run_exit_code": 0,
            "steady_runtime_ratio_2um_over_5um": (
                timing_2um["steady_value_and_grad_s"]
                / timing_5um["steady_value_and_grad_s"]
            ),
            "gradient_comparison": _gradient_comparison(timing),
            "path_gradient_alignment": _path_gradient_alignment(rows, timing),
            "landscape_metrics": _landscape_metrics(rows),
            "outputs": {
                "csv": str(csv_path),
                "vgg_figure": str(vgg_figure),
                "melt_figure": str(melt_figure),
            },
        }
    )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


def run(arguments):
    selected_modes = sum(
        (
            bool(arguments.check_2um_thin_only),
            arguments.resume_2um_from_5um_result is not None,
            arguments.resume_vag_from_landscape_result is not None,
        )
    )
    if selected_modes > 1:
        raise ValueError("Thin-only, landscape recovery, and VAG recovery conflict")
    if arguments.resume_vag_from_landscape_result is not None:
        required = {
            "tesr_5um": arguments.tesr_5um,
            "target_5um": arguments.target_5um,
            "target_report_5um": arguments.target_report_5um,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                "VAG recovery requires: " + ", ".join(sorted(missing))
            )
        if arguments.stop_after_alpha is not None:
            raise ValueError("--stop-after-alpha is only valid in landscape recovery")
        _run_vag_recovery(arguments)
        return
    if (
        arguments.check_2um_thin_only
        and arguments.resume_2um_from_5um_result is not None
    ):
        raise ValueError("Thin-only and recovery modes are mutually exclusive")
    if arguments.check_2um_thin_only:
        if arguments.stop_after_alpha is not None:
            raise ValueError("--stop-after-alpha is only valid in recovery mode")
        _run_2um_thin_check(arguments)
        return
    if arguments.resume_2um_from_5um_result is not None:
        _run_2um_recovery(arguments)
        return
    if arguments.stop_after_alpha is not None:
        raise ValueError("--stop-after-alpha is only valid in recovery mode")
    required = {
        "tesr_5um": arguments.tesr_5um,
        "target_5um": arguments.target_5um,
        "target_report_5um": arguments.target_report_5um,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "full landscape mode requires: " + ", ".join(sorted(missing))
        )
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "loss_landscape_5um_2um.csv"
    summary_path = reports / "benchmark_summary.json"
    vgg_figure = figures / "vgg_loss_landscape.png"
    melt_figure = figures / "melt_loss_landscape.png"

    points = _path_points()
    midpoint = points[N_ALPHA // 2]
    if midpoint["alpha"] != 0.5 or midpoint["P"] != 355.0 or midpoint["V"] != 700.0:
        raise RuntimeError("the midpoint benchmark is not 355 W / 700 mm/s")
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    target_report_5um = _load_json(arguments.target_report_5um)
    _validate_5um_target_report(target_report_5um)

    problem_5um = build_poc_problem(arguments.tesr_5um)
    problem_2um = build_x_problem(520)
    contracts = {
        "5um": _case_contract(problem_5um, 5.0),
        "2um": _case_contract(problem_2um, 2.0),
    }
    shared_physics = _validate_shared_physics(
        problem_5um, problem_2um, contracts
    )
    print(json.dumps({"event": "grid_contracts", **contracts}), flush=True)
    gpu = _gpu_info(arguments.physical_gpu)
    summary = {
        "scope": "thin_thick_loss_landscape_5um_2um",
        "status": "running",
        "stage": "build_targets",
        "run_exit_code": None,
        "path": [
            {
                "alpha": point["alpha"],
                "P": point["P"],
                "V": point["V"],
                "laser_on_time_s": point["laser_on_time_s"],
            }
            for point in points
        ],
        "contracts": contracts,
        "shared_physics": shared_physics,
        "normalization": scales,
        "gpu": gpu,
        "target_5um": {
            "path": str(Path(arguments.target_5um).resolve()),
            "report": str(Path(arguments.target_report_5um).resolve()),
            "n_steps": int(target_report_5um["n_steps"]),
            "target_power_W": float(target_report_5um["target_power_W"]),
            "target_velocity_mm_per_s": float(
                target_report_5um["target_velocity_mm_per_s"]
            ),
        },
    }
    _write_json(summary_path, summary)

    target_5um = prepare_target(arguments.target_5um)
    print(json.dumps({"event": "stage", "stage": "generate_2um_target"}), flush=True)
    summary["stage"] = "generate_2um_target"
    _write_json(summary_path, summary)
    target_2um, target_2um_metadata = _generate_2um_target(
        problem_2um,
        jnp.asarray(points[0]["q"], dtype=jnp.float32),
        scales,
    )
    summary["target_2um"] = target_2um_metadata
    _write_json(summary_path, summary)

    rows = []
    diagnostics = {"5um": [], "2um": []}
    timing = {}
    endpoint_gates = {}
    for name, resolution, problem, target in (
        ("5um", 5.0, problem_5um, target_5um),
        ("2um", 2.0, problem_2um, target_2um),
    ):
        summary["stage"] = f"{name}_crossing_preflight"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
        capacity, observed = _preflight_capacity(problem, points)
        summary.setdefault("preflight", {})[name] = {
            "capacity": capacity,
            "observed_max_crossings_by_alpha": observed,
        }
        forward = make_continuous_hard_forward(
            problem,
            target,
            scales,
            capacity,
            return_loss_components=True,
        )
        q0 = jnp.asarray(points[0]["q"], dtype=jnp.float32)
        summary["stage"] = f"{name}_compile_forward"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        compiled_forward = jax.jit(forward).lower(q0).compile()

        summary["stage"] = f"{name}_endpoint_gate"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        endpoint_value = compiled_forward(q0)
        _block_tree(endpoint_value)
        endpoint_row, endpoint_diagnostics = _parse_forward(
            resolution, points[0], endpoint_value, scales
        )
        rows.append(endpoint_row)
        diagnostics[name].append(endpoint_diagnostics)
        _write_csv(csv_path, rows)
        endpoint_gates[name] = {
            "passed": False,
            "atol": TARGET_ZERO_ATOL,
            "vgg_loss": endpoint_row["vgg_loss"],
            "melt_loss": endpoint_row["melt_loss"],
        }
        summary["endpoint_gates"] = endpoint_gates
        _write_json(summary_path, summary)
        endpoint_gates[name] = _endpoint_gate(resolution, endpoint_row)
        summary["endpoint_gates"] = endpoint_gates
        _write_json(summary_path, summary)

        for index, point in enumerate(points[1:], start=1):
            summary["stage"] = f"{name}_landscape_alpha_{point['alpha']:.2f}"
            _write_json(summary_path, summary)
            print(
                json.dumps(
                    {
                        "event": "forward",
                        "resolution_um": resolution,
                        "index": index,
                        "alpha": point["alpha"],
                        "P": point["P"],
                        "V": point["V"],
                    }
                ),
                flush=True,
            )
            value = compiled_forward(
                jnp.asarray(point["q"], dtype=jnp.float32)
            )
            _block_tree(value)
            row, diagnostic = _parse_forward(resolution, point, value, scales)
            rows.append(row)
            diagnostics[name].append(diagnostic)
            _write_csv(csv_path, rows)

        summary["stage"] = f"{name}_value_and_grad"
        _write_json(summary_path, summary)
        print(json.dumps({"event": "stage", "stage": summary["stage"]}), flush=True)
        timing[name] = _time_value_and_grad(forward, midpoint)
        summary["timing"] = timing
        _write_json(summary_path, summary)

    rows.sort(key=lambda row: (-float(row["resolution_um"]), row["alpha"]))
    _write_csv(csv_path, rows)
    if len(rows) != 2 * N_ALPHA:
        raise RuntimeError(f"expected 42 landscape rows, got {len(rows)}")
    for alpha_index in range(N_ALPHA):
        pair = [rows[alpha_index], rows[N_ALPHA + alpha_index]]
        for field in ("alpha", "P", "V"):
            if pair[0][field] != pair[1][field]:
                raise RuntimeError(f"5 um and 2 um differ in {field}")
    loss_values = np.asarray(
        [
            (row["vgg_loss"], row["melt_loss"], row["total_loss"])
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(loss_values)):
        raise RuntimeError("landscape contains non-finite losses")

    summary["stage"] = "plot"
    _write_json(summary_path, summary)
    _plot(rows, vgg_figure, "vgg_loss", "Raw VGG loss")
    _plot(rows, melt_figure, "melt_loss", "Raw melt loss")
    ratio = timing["2um"]["steady_value_and_grad_s"] / timing["5um"][
        "steady_value_and_grad_s"
    ]
    summary.update(
        {
            "status": "complete",
            "stage": "complete",
            "run_exit_code": 0,
            "row_count": len(rows),
            "endpoint_gates": endpoint_gates,
            "timing": timing,
            "steady_runtime_ratio_2um_over_5um": ratio,
            "diagnostics": diagnostics,
            "outputs": {
                "csv": str(csv_path),
                "vgg_figure": str(vgg_figure),
                "melt_figure": str(melt_figure),
            },
        }
    )
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr-5um", type=Path)
    parser.add_argument("--target-5um", type=Path)
    parser.add_argument("--target-report-5um", type=Path)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--check-2um-thin-only", action="store_true")
    parser.add_argument("--resume-2um-from-5um-result", type=Path)
    parser.add_argument("--resume-vag-from-landscape-result", type=Path)
    parser.add_argument("--stop-after-alpha", type=float)
    return parser


def main():
    run(_parser().parse_args())


if __name__ == "__main__":
    main()
