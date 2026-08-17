"""Benchmark an exact custom VJP for the SS316L fractional PF advance."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_custom_vjp_integrator,
    make_fractional_subcycled_ac_integrator,
)
from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.benchmark_continuous_time_backward_breakdown_5um import (
    EXPECTED_FIRED,
    EXPECTED_Q3,
    _block_tree,
    _compile,
    _load_json,
    _load_q3,
    _time_call,
    _warm_up,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.benchmark_continuous_time_remat_p3_5um import (
    _diagnostic_record,
    _gpu_memory_info,
    _gradient_record,
    _is_oom,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)


SCIENTIFIC_BASELINE_COMMIT = "becb056cba404da41e64ff011cc980887362a4d8"
C1_BASE_COMMIT = "3e60a881bbdd734319021ea07a0df00e49508800"
SCALAR_TOLERANCE = 1.0e-6
RELATIVE_L2_TOLERANCE = 1.0e-6
COSINE_TOLERANCE = 0.999999
ABSOLUTE_TOLERANCE = 1.0e-6
NEAR_ZERO_NORM = 1.0e-12
MINIMUM_SPEEDUP_FRACTION = 0.10
MAXIMUM_FORWARD_SLOWDOWN = 0.10
MAXIMUM_PEAK_MEMORY_MIB = 25600.0


def _physics_snapshot(result, unused_target, unused_scales):
    del unused_target, unused_scales
    return {"L_ref": jnp.mean(result["eta_xz"] ** 2)}


def _save(report, report_path):
    _write_json(report_path, report)
    print(
        json.dumps(
            {
                "event": "report_saved",
                "decision": report["decision"],
            }
        ),
        flush=True,
    )


def _json_gradient_record(record):
    return {
        key: value
        for key, value in record.items()
        if key not in ("fired", "written")
    }


def _array_comparison(reference, candidate):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    difference = candidate - reference
    reference_norm = float(np.linalg.norm(reference.reshape(-1)))
    candidate_norm = float(np.linalg.norm(candidate.reshape(-1)))
    absolute_l2 = float(np.linalg.norm(difference.reshape(-1)))
    maximum_absolute = float(np.max(np.abs(difference)))
    finite = bool(
        np.all(np.isfinite(reference)) and np.all(np.isfinite(candidate))
    )
    near_zero = reference_norm <= NEAR_ZERO_NORM
    relative_l2 = (
        None if near_zero else absolute_l2 / max(reference_norm, 1.0e-30)
    )
    cosine = (
        None
        if near_zero
        else float(
            np.vdot(reference.reshape(-1), candidate.reshape(-1)).real
            / max(reference_norm * candidate_norm, 1.0e-30)
        )
    )
    passed = bool(
        finite
        and (
            (
                absolute_l2 <= ABSOLUTE_TOLERANCE
                and maximum_absolute <= ABSOLUTE_TOLERANCE
            )
            if near_zero
            else (
                relative_l2 <= RELATIVE_L2_TOLERANCE
                and cosine >= COSINE_TOLERANCE
            )
        )
    )
    return {
        "shape": list(reference.shape),
        "reference_norm": reference_norm,
        "candidate_norm": candidate_norm,
        "absolute_l2_error": absolute_l2,
        "maximum_absolute_error": maximum_absolute,
        "near_zero_reference": near_zero,
        "relative_l2_error": relative_l2,
        "cosine": cosine,
        "finite": finite,
        "passed": passed,
    }


def _gradient_comparison(baseline, custom):
    comparison = _array_comparison(
        np.asarray(baseline["gradient"], dtype=np.float64),
        np.asarray(custom["gradient"], dtype=np.float64),
    )
    baseline_norm = float(baseline["gradient_norm"])
    custom_norm = float(custom["gradient_norm"])
    norm_relative = abs(custom_norm - baseline_norm) / max(
        baseline_norm, 1.0e-30
    )
    scalar_close = bool(
        np.isclose(
            baseline["scalar"],
            custom["scalar"],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    event_state_exact = bool(
        np.array_equal(baseline["fired"], custom["fired"])
        and np.array_equal(baseline["written"], custom["written"])
        and baseline["fired_count"] == EXPECTED_FIRED
        and baseline["written_count"] == EXPECTED_FIRED
        and custom["fired_count"] == EXPECTED_FIRED
        and custom["written_count"] == EXPECTED_FIRED
        and baseline["overflow"] == custom["overflow"] == 0
        and baseline["invalid_times"] == custom["invalid_times"] == 0
        and baseline["ordering_errors"] == custom["ordering_errors"] == 0
    )
    passed = bool(
        comparison["passed"]
        and norm_relative <= RELATIVE_L2_TOLERANCE
        and scalar_close
        and event_state_exact
    )
    return {
        "baseline": list(baseline["gradient"]),
        "custom": list(custom["gradient"]),
        **comparison,
        "norm_relative_error": norm_relative,
        "scalar_close": scalar_close,
        "event_state_exact": event_state_exact,
        "passed": passed,
    }


def _diagnostic_summary(record):
    diagnostics = record["diagnostics"]
    return {
        "scalar": record["scalar"],
        "process": record["process"].tolist(),
        "fired_count": int(np.count_nonzero(record["fired"])),
        "written_count": int(np.count_nonzero(record["written"])),
        "overflow": record["overflow"],
        "max_crossings": record["max_crossings"],
        "invalid_times": record["invalid_times"],
        "ordering_errors": record["ordering_errors"],
        "final_eta_xz_shape": list(diagnostics["final_eta_xz"].shape),
    }


def _trajectory_comparison(baseline, custom):
    exact_keys = (
        "intrinsic_crossing_count",
        "first_crossing_interval",
        "first_crossing_armed",
        "first_crossing_prior_captured",
        "first_crossing_qpass_known",
        "first_crossing_qpass",
        "fire_interval",
        "fire_rank",
        "fire_armed",
        "fire_prior_captured",
        "fire_qpass",
        "final_armed",
        "final_captured",
    )
    time_keys = ("first_crossing_fraction", "fire_fraction")
    baseline_diagnostics = baseline["diagnostics"]
    custom_diagnostics = custom["diagnostics"]
    eta_comparison = _array_comparison(
        baseline_diagnostics["final_eta_xz"],
        custom_diagnostics["final_eta_xz"],
    )
    scalar_close = bool(
        np.isclose(
            baseline["scalar"],
            custom["scalar"],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    process_close = bool(
        np.allclose(
            baseline["process"],
            custom["process"],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    fired_exact = bool(np.array_equal(baseline["fired"], custom["fired"]))
    written_exact = bool(
        np.array_equal(baseline["written"], custom["written"])
    )
    lifecycle_exact = bool(
        all(
            np.array_equal(
                baseline_diagnostics[key], custom_diagnostics[key]
            )
            for key in exact_keys
        )
    )
    firing_times_close = bool(
        all(
            np.allclose(
                baseline_diagnostics[key],
                custom_diagnostics[key],
                rtol=SCALAR_TOLERANCE,
                atol=SCALAR_TOLERANCE,
                equal_nan=True,
            )
            for key in time_keys
        )
    )
    state_valid = bool(
        baseline["overflow"] == custom["overflow"] == 0
        and baseline["invalid_times"] == custom["invalid_times"] == 0
        and baseline["ordering_errors"] == custom["ordering_errors"] == 0
        and np.count_nonzero(baseline["fired"]) == EXPECTED_FIRED
        and np.count_nonzero(custom["fired"]) == EXPECTED_FIRED
        and np.array_equal(baseline["fired"], baseline["written"])
        and np.array_equal(custom["fired"], custom["written"])
    )
    passed = bool(
        scalar_close
        and process_close
        and fired_exact
        and written_exact
        and lifecycle_exact
        and firing_times_close
        and eta_comparison["passed"]
        and state_valid
    )
    return {
        "scalar_close": scalar_close,
        "process_close": process_close,
        "fired_ids_exact": fired_exact,
        "written_ids_exact": written_exact,
        "hard_lifecycle_exact": lifecycle_exact,
        "firing_times_close": firing_times_close,
        "final_eta_xz": eta_comparison,
        "event_state_valid": state_valid,
        "passed": passed,
    }


def _representative_event(record):
    diagnostics = record["diagnostics"]
    ranks = np.asarray(diagnostics["fire_rank"], dtype=np.int64)
    fired_ids = np.flatnonzero(ranks >= 0)
    if fired_ids.size != EXPECTED_FIRED:
        raise RuntimeError("q3 representative forward changed its fired count")
    ordered = fired_ids[np.argsort(ranks[fired_ids], kind="stable")]
    event_id = int(ordered[len(ordered) // 2])
    return {
        "event_id": event_id,
        "fire_rank": int(ranks[event_id]),
        "fire_interval": int(diagnostics["fire_interval"][event_id]),
        "fire_fraction": float(diagnostics["fire_fraction"][event_id]),
    }


def _extract_pf_snapshot(record, representative):
    diagnostics = record["diagnostics"]
    if not bool(diagnostics["pf_input_snapshot_written"]):
        raise RuntimeError("representative PF input snapshot was not written")
    if int(diagnostics["pf_input_snapshot_event_id"]) != representative["event_id"]:
        raise RuntimeError("representative PF input snapshot event changed")
    return {
        "eta": diagnostics["pf_input_snapshot_eta"],
        "temperature_previous": diagnostics[
            "pf_input_snapshot_temperature_previous"
        ],
        "temperature_next": diagnostics["pf_input_snapshot_temperature_next"],
        "fraction_start": diagnostics["pf_input_snapshot_fraction_start"],
        "fraction_end": diagnostics["pf_input_snapshot_fraction_end"],
        "interval": int(diagnostics["pf_input_snapshot_interval"]),
    }


def _isolated_kernel_probe(problem, snapshot):
    baseline = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    custom = make_fractional_subcycled_ac_custom_vjp_integrator(
        problem["config"],
        problem["sphere_config"],
        problem["parameters"],
    )
    eta = jnp.asarray(snapshot["eta"], dtype=jnp.float32)
    previous = jnp.asarray(snapshot["temperature_previous"], dtype=jnp.float32)
    following = jnp.asarray(snapshot["temperature_next"], dtype=jnp.float32)
    start = jnp.asarray(snapshot["fraction_start"], dtype=jnp.float32)
    end = jnp.asarray(snapshot["fraction_end"], dtype=jnp.float32)
    cotangent = jnp.sin(
        0.001
        * (
            jnp.arange(eta.size, dtype=eta.dtype).reshape(eta.shape)
            + jnp.asarray(1.0, dtype=eta.dtype)
        )
    )

    def make_evaluate(integrator):
        def evaluate(
            eta_value,
            previous_value,
            following_value,
            start_value,
            end_value,
            cotangent_value,
        ):
            output, pullback = jax.vjp(
                lambda current_eta, current_previous, current_following,
                current_start, current_end: integrator(
                    current_eta,
                    current_previous,
                    current_following,
                    problem["parameters"],
                    current_start,
                    current_end,
                ),
                eta_value,
                previous_value,
                following_value,
                start_value,
                end_value,
            )
            return output, pullback(cotangent_value)

        return jax.jit(evaluate)

    arguments = (eta, previous, following, start, end, cotangent)
    baseline_value = _block_tree(make_evaluate(baseline)(*arguments))
    custom_value = _block_tree(make_evaluate(custom)(*arguments))
    baseline_host, custom_host = jax.device_get(
        (baseline_value, custom_value)
    )
    primal = _array_comparison(baseline_host[0], custom_host[0])
    vjp_names = (
        "eta",
        "temperature_previous",
        "temperature_next",
        "fraction_start",
        "fraction_end",
    )
    vjp = {
        name: _array_comparison(reference, candidate)
        for name, reference, candidate in zip(
            vjp_names, baseline_host[1], custom_host[1]
        )
    }
    primal_allclose = bool(
        np.allclose(
            baseline_host[0],
            custom_host[0],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    return {
        "snapshot": {
            "eta_shape": list(eta.shape),
            "temperature_shape": list(previous.shape),
            "interval": int(snapshot["interval"]),
            "fraction_start": float(np.asarray(snapshot["fraction_start"])),
            "fraction_end": float(np.asarray(snapshot["fraction_end"])),
        },
        "primal": {**primal, "allclose_rtol_atol_1e-6": primal_allclose},
        "vjp": vjp,
        "passed": bool(
            primal_allclose
            and primal["maximum_absolute_error"] <= ABSOLUTE_TOLERANCE
            and all(value["passed"] for value in vjp.values())
        ),
    }


def _compile_and_warm(function, argument, name):
    print(json.dumps({"event": "compile_start", "case": name}), flush=True)
    compiled, compilation = _compile(function, argument)
    print(json.dumps({"event": "warmup_start", "case": name}), flush=True)
    value, warmup_seconds = _warm_up(compiled, argument)
    return compiled, compilation, value, warmup_seconds


def _forward_case(forward, q_device, physical_gpu, name):
    compiled, compilation, unused_warm, warmup_seconds = _compile_and_warm(
        forward, q_device, name
    )
    del unused_warm
    value, seconds, peak = _time_call(
        compiled, q_device, physical_gpu=physical_gpu
    )
    record = _gradient_record(
        ((value[0], value[1]), jnp.zeros_like(q_device))
    )
    return {
        "compile": compilation,
        "warmup_seconds": warmup_seconds,
        "timed_seconds": seconds,
        "peak_gpu_memory_mib": peak,
        "result": _json_gradient_record(record),
    }


def _timed_value_and_grad(
    compiled,
    q_device,
    repeats,
    physical_gpu,
    name,
):
    samples = []
    peaks = []
    last_value = None
    for sample in range(repeats):
        print(
            json.dumps(
                {"event": "timed_start", "case": name, "sample": sample}
            ),
            flush=True,
        )
        last_value, seconds, peak = _time_call(
            compiled, q_device, physical_gpu=physical_gpu
        )
        samples.append(seconds)
        peaks.append(peak)
        print(
            json.dumps(
                {
                    "event": "timed_complete",
                    "case": name,
                    "sample": sample,
                    "seconds": seconds,
                    "peak_gpu_memory_mib": peak,
                }
            ),
            flush=True,
        )
    return {
        "samples_seconds": samples,
        "median_seconds": float(np.median(samples)),
        "peak_gpu_memory_mib_samples": peaks,
        "peak_gpu_memory_mib": max(float(value) for value in peaks),
        "result": _json_gradient_record(_gradient_record(last_value)),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    report_path = reports / "pf_custom_vjp_c1.json"

    source = _load_q3(arguments.adam_trajectory, arguments.adam_summary)
    if not np.array_equal(source["q"], EXPECTED_Q3):
        raise RuntimeError("corrected Adam q3 changed")
    if source["fired"] != EXPECTED_FIRED:
        raise RuntimeError("corrected Adam q3 fired count changed")
    q_device = jnp.asarray(source["q"], dtype=jnp.float32)
    gpu = _gpu_memory_info(arguments.physical_gpu)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    report = {
        "scope": "ss316l_5um_continuous_time_custom_vjp_c1",
        "scientific_baseline_commit": SCIENTIFIC_BASELINE_COMMIT,
        "c1_base_commit": C1_BASE_COMMIT,
        "q3": source["q"].tolist(),
        "capacity": source["capacity"],
        "environment": {
            "jax_version": jax.__version__,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "devices": [str(device) for device in jax.devices()],
            "gpu": gpu,
        },
        "fixed_configuration": {
            "production_steps": POC_N_STEPS,
            "remat_mode": "nested",
            "chunk_steps": POC_REMAT_CHUNK_STEPS,
            "step_checkpoint": True,
            "chunk_checkpoint": True,
            "prevent_cse": True,
            "outer_state_offload": False,
            "fractional_allen_cahn_substeps": 4,
        },
        "gates": {
            "scalar_tolerance": SCALAR_TOLERANCE,
            "relative_l2_tolerance": RELATIVE_L2_TOLERANCE,
            "cosine_tolerance": COSINE_TOLERANCE,
            "absolute_tolerance": ABSOLUTE_TOLERANCE,
            "minimum_speedup_fraction": MINIMUM_SPEEDUP_FRACTION,
            "maximum_forward_slowdown": MAXIMUM_FORWARD_SLOWDOWN,
            "maximum_peak_memory_mib": MAXIMUM_PEAK_MEMORY_MIB,
        },
        "decision": "running",
    }
    _save(report, report_path)

    baseline_diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="baseline",
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    (
        baseline_diagnostic_compiled,
        baseline_diagnostic_compile,
        baseline_diagnostic_value,
        baseline_diagnostic_seconds,
    ) = _compile_and_warm(
        baseline_diagnostic_forward, q_device, "baseline_physics_diagnostic"
    )
    baseline_diagnostic = _diagnostic_record(baseline_diagnostic_value)
    representative = _representative_event(baseline_diagnostic)

    snapshot_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="baseline",
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
        pf_input_snapshot_event_id=representative["event_id"],
    )
    (
        snapshot_compiled,
        snapshot_compile,
        snapshot_value,
        snapshot_seconds,
    ) = _compile_and_warm(snapshot_forward, q_device, "representative_pf_snapshot")
    snapshot_record = _diagnostic_record(snapshot_value)
    snapshot = _extract_pf_snapshot(snapshot_record, representative)
    report["representative_pf_input"] = {
        **representative,
        "actual_interval": snapshot["interval"],
        "fraction_start": float(np.asarray(snapshot["fraction_start"])),
        "fraction_end": float(np.asarray(snapshot["fraction_end"])),
        "eta_shape": list(np.asarray(snapshot["eta"]).shape),
        "temperature_shape": list(
            np.asarray(snapshot["temperature_previous"]).shape
        ),
        "compile": snapshot_compile,
        "warmup_seconds": snapshot_seconds,
    }
    report["isolated_kernel"] = _isolated_kernel_probe(problem, snapshot)
    _save(report, report_path)
    del snapshot_compiled, snapshot_value, snapshot_record, snapshot
    gc.collect()
    if not report["isolated_kernel"]["passed"]:
        report["decision"] = "reject_isolated_kernel_correctness_failed"
        _save(report, report_path)
        return

    custom_diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="custom_vjp",
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    (
        custom_diagnostic_compiled,
        custom_diagnostic_compile,
        custom_diagnostic_value,
        custom_diagnostic_seconds,
    ) = _compile_and_warm(
        custom_diagnostic_forward, q_device, "custom_physics_diagnostic"
    )
    custom_diagnostic = _diagnostic_record(custom_diagnostic_value)
    trajectory = _trajectory_comparison(
        baseline_diagnostic, custom_diagnostic
    )
    report["physics_forward_correctness"] = {
        "baseline": {
            "compile": baseline_diagnostic_compile,
            "warmup_seconds": baseline_diagnostic_seconds,
            "result": _diagnostic_summary(baseline_diagnostic),
        },
        "custom": {
            "compile": custom_diagnostic_compile,
            "warmup_seconds": custom_diagnostic_seconds,
            "result": _diagnostic_summary(custom_diagnostic),
        },
        "trajectory_comparison": trajectory,
    }
    _save(report, report_path)
    if not trajectory["passed"]:
        report["decision"] = "reject_full_physics_forward_correctness_failed"
        _save(report, report_path)
        return

    baseline_physics = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="baseline",
        loss_snapshot_fn=_physics_snapshot,
    )
    custom_physics = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="custom_vjp",
        loss_snapshot_fn=_physics_snapshot,
    )
    try:
        (
            baseline_physics_compiled,
            baseline_physics_compile,
            baseline_physics_warm,
            baseline_physics_warm_seconds,
        ) = _compile_and_warm(
            jax.value_and_grad(baseline_physics, has_aux=True),
            q_device,
            "baseline_physics_value_and_grad",
        )
        (
            custom_physics_compiled,
            custom_physics_compile,
            custom_physics_warm,
            custom_physics_warm_seconds,
        ) = _compile_and_warm(
            jax.value_and_grad(custom_physics, has_aux=True),
            q_device,
            "custom_physics_value_and_grad",
        )
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["physics"] = {"oom": True, "error": str(error)}
        report["decision"] = "reject_physics_oom"
        _save(report, report_path)
        return

    baseline_physics_warm_record = _gradient_record(baseline_physics_warm)
    custom_physics_warm_record = _gradient_record(custom_physics_warm)
    physics_gradient = _gradient_comparison(
        baseline_physics_warm_record, custom_physics_warm_record
    )
    report["physics_gradient_correctness"] = physics_gradient
    _save(report, report_path)
    if not physics_gradient["passed"]:
        report["decision"] = "reject_full_physics_gradient_correctness_failed"
        _save(report, report_path)
        return

    try:
        baseline_physics_timing = _timed_value_and_grad(
            baseline_physics_compiled,
            q_device,
            1,
            arguments.physical_gpu,
            "baseline_physics_value_and_grad",
        )
        custom_physics_timing = _timed_value_and_grad(
            custom_physics_compiled,
            q_device,
            2,
            arguments.physical_gpu,
            "custom_physics_value_and_grad",
        )
        baseline_physics_forward = _forward_case(
            baseline_physics,
            q_device,
            arguments.physical_gpu,
            "baseline_physics_forward",
        )
        custom_physics_forward = _forward_case(
            custom_physics,
            q_device,
            arguments.physical_gpu,
            "custom_physics_forward",
        )
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["physics"] = {"oom": True, "error": str(error)}
        report["decision"] = "reject_physics_oom"
        _save(report, report_path)
        return

    physics_speedup = (
        baseline_physics_timing["median_seconds"]
        / custom_physics_timing["median_seconds"]
    )
    physics_speedup_fraction = 1.0 - (
        custom_physics_timing["median_seconds"]
        / baseline_physics_timing["median_seconds"]
    )
    physics_forward_slowdown = (
        custom_physics_forward["timed_seconds"]
        / baseline_physics_forward["timed_seconds"]
        - 1.0
    )
    custom_physics_peak = max(
        custom_physics_timing["peak_gpu_memory_mib"],
        float(custom_physics_forward["peak_gpu_memory_mib"]),
    )
    physics_gates = {
        "correctness_passed": bool(
            trajectory["passed"] and physics_gradient["passed"]
        ),
        "custom_median_at_least_10pct_faster": bool(
            physics_speedup_fraction >= MINIMUM_SPEEDUP_FRACTION
        ),
        "forward_slowdown_within_10pct": bool(
            physics_forward_slowdown <= MAXIMUM_FORWARD_SLOWDOWN
        ),
        "custom_peak_within_25600_mib": bool(
            custom_physics_peak <= MAXIMUM_PEAK_MEMORY_MIB
        ),
    }
    physics_gates["passed"] = bool(all(physics_gates.values()))
    report["physics"] = {
        "baseline": {
            "compile": baseline_physics_compile,
            "warmup_seconds": baseline_physics_warm_seconds,
            **baseline_physics_timing,
            "forward": baseline_physics_forward,
        },
        "custom": {
            "compile": custom_physics_compile,
            "warmup_seconds": custom_physics_warm_seconds,
            **custom_physics_timing,
            "forward": custom_physics_forward,
        },
        "speedup_ratio": physics_speedup,
        "speedup_fraction": physics_speedup_fraction,
        "forward_slowdown_fraction": physics_forward_slowdown,
        "custom_peak_gpu_memory_mib": custom_physics_peak,
        "gates": physics_gates,
    }
    _save(report, report_path)
    if not physics_gates["passed"]:
        report["decision"] = "reject_custom_vjp_physics_performance_gate_failed"
        _save(report, report_path)
        return

    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )
    baseline_full_diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="baseline",
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    custom_full_diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="custom_vjp",
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    (
        baseline_full_diagnostic_compiled,
        baseline_full_diagnostic_compile,
        baseline_full_diagnostic_value,
        baseline_full_diagnostic_seconds,
    ) = _compile_and_warm(
        baseline_full_diagnostic_forward,
        q_device,
        "baseline_full_diagnostic",
    )
    (
        custom_full_diagnostic_compiled,
        custom_full_diagnostic_compile,
        custom_full_diagnostic_value,
        custom_full_diagnostic_seconds,
    ) = _compile_and_warm(
        custom_full_diagnostic_forward,
        q_device,
        "custom_full_diagnostic",
    )
    baseline_full_diagnostic = _diagnostic_record(
        baseline_full_diagnostic_value
    )
    custom_full_diagnostic = _diagnostic_record(custom_full_diagnostic_value)
    full_trajectory = _trajectory_comparison(
        baseline_full_diagnostic, custom_full_diagnostic
    )

    baseline_full = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="baseline",
    )
    custom_full = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        pf_integrator="custom_vjp",
    )
    try:
        (
            baseline_full_compiled,
            baseline_full_compile,
            baseline_full_warm,
            baseline_full_warm_seconds,
        ) = _compile_and_warm(
            jax.value_and_grad(baseline_full, has_aux=True),
            q_device,
            "baseline_full_value_and_grad",
        )
        (
            custom_full_compiled,
            custom_full_compile,
            custom_full_warm,
            custom_full_warm_seconds,
        ) = _compile_and_warm(
            jax.value_and_grad(custom_full, has_aux=True),
            q_device,
            "custom_full_value_and_grad",
        )
        baseline_full_warm_record = _gradient_record(baseline_full_warm)
        custom_full_warm_record = _gradient_record(custom_full_warm)
        full_gradient = _gradient_comparison(
            baseline_full_warm_record, custom_full_warm_record
        )
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["full"] = {"executed": True, "oom": True, "error": str(error)}
        report["decision"] = "reject_full_oom"
        _save(report, report_path)
        return

    baseline_loss_matches_adam = bool(
        np.isclose(
            baseline_full_warm_record["scalar"],
            source["loss"],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    report["full_correctness"] = {
        "trajectory_comparison": full_trajectory,
        "gradient_comparison": full_gradient,
        "baseline_loss_matches_adam_q3": baseline_loss_matches_adam,
    }
    _save(report, report_path)
    if not (
        full_trajectory["passed"]
        and full_gradient["passed"]
        and baseline_loss_matches_adam
    ):
        report["decision"] = "reject_full_correctness_failed"
        _save(report, report_path)
        return

    try:
        baseline_full_timing = _timed_value_and_grad(
            baseline_full_compiled,
            q_device,
            1,
            arguments.physical_gpu,
            "baseline_full_value_and_grad",
        )
        custom_full_timing = _timed_value_and_grad(
            custom_full_compiled,
            q_device,
            1,
            arguments.physical_gpu,
            "custom_full_value_and_grad",
        )
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["full"] = {"executed": True, "oom": True, "error": str(error)}
        report["decision"] = "reject_full_oom"
        _save(report, report_path)
        return

    full_speedup = (
        baseline_full_timing["median_seconds"]
        / custom_full_timing["median_seconds"]
    )
    full_speedup_fraction = 1.0 - (
        custom_full_timing["median_seconds"]
        / baseline_full_timing["median_seconds"]
    )
    full_custom_peak = custom_full_timing["peak_gpu_memory_mib"]
    full_gates = {
        "trajectory_equivalent": full_trajectory["passed"],
        "loss_and_gradient_equivalent": full_gradient["passed"],
        "baseline_loss_matches_adam_q3": baseline_loss_matches_adam,
        "custom_at_least_10pct_faster": bool(
            full_speedup_fraction >= MINIMUM_SPEEDUP_FRACTION
        ),
        "custom_peak_within_25600_mib": bool(
            full_custom_peak <= MAXIMUM_PEAK_MEMORY_MIB
        ),
    }
    full_gates["passed"] = bool(all(full_gates.values()))
    report["full"] = {
        "executed": True,
        "baseline_diagnostic": {
            "compile": baseline_full_diagnostic_compile,
            "warmup_seconds": baseline_full_diagnostic_seconds,
            "result": _diagnostic_summary(baseline_full_diagnostic),
        },
        "custom_diagnostic": {
            "compile": custom_full_diagnostic_compile,
            "warmup_seconds": custom_full_diagnostic_seconds,
            "result": _diagnostic_summary(custom_full_diagnostic),
        },
        "trajectory_comparison": full_trajectory,
        "gradient_comparison": full_gradient,
        "baseline": {
            "compile": baseline_full_compile,
            "warmup_seconds": baseline_full_warm_seconds,
            **baseline_full_timing,
        },
        "custom": {
            "compile": custom_full_compile,
            "warmup_seconds": custom_full_warm_seconds,
            **custom_full_timing,
        },
        "speedup_ratio": full_speedup,
        "speedup_fraction": full_speedup_fraction,
        "custom_peak_gpu_memory_mib": full_custom_peak,
        "gates": full_gates,
    }
    report["decision"] = (
        "adopt_custom_vjp_c1"
        if full_gates["passed"]
        else "reject_custom_vjp_full_gate_failed"
    )
    _save(report, report_path)
    print(
        json.dumps(
            {
                "event": "complete",
                "decision": report["decision"],
                "physics_speedup_fraction": physics_speedup_fraction,
                "full_speedup_fraction": full_speedup_fraction,
            }
        ),
        flush=True,
    )


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--adam-trajectory", type=Path, required=True)
    value.add_argument("--adam-summary", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=0)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
