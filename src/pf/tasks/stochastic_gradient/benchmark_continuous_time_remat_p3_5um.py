"""Benchmark nested versus chunk-only remat for continuous-time PF reverse mode."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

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
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)


SCALAR_TOLERANCE = 1.0e-6
GRADIENT_RELATIVE_TOLERANCE = 1.0e-6
GRADIENT_COSINE_TOLERANCE = 0.999999
MINIMUM_SPEEDUP_FRACTION = 0.10
MAXIMUM_REPEAT_SPREAD = 0.05
MAXIMUM_FORWARD_SLOWDOWN = 0.10
MAXIMUM_REFERENCE_DRIFT = 0.10
UNIVERSAL_DEFAULT_MEMORY_FRACTION = 0.50
SCIENTIFIC_BASELINE_COMMIT = "becb056cba404da41e64ff011cc980887362a4d8"


def _physics_snapshot(result, unused_target, unused_scales):
    del unused_target, unused_scales
    return {"L_ref": jnp.mean(result["eta_xz"] ** 2)}


def _gpu_memory_info(physical_gpu):
    output = subprocess.check_output(
        (
            "nvidia-smi",
            f"--id={int(physical_gpu)}",
            "--query-gpu=memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ),
        text=True,
    )
    total, used, utilization = (
        float(value.strip()) for value in output.strip().split(",")
    )
    return {
        "physical_gpu": int(physical_gpu),
        "total_mib": total,
        "used_before_run_mib": used,
        "utilization_before_run_percent": utilization,
        "universal_default_peak_limit_mib": (
            UNIVERSAL_DEFAULT_MEMORY_FRACTION * total
        ),
    }


def _gradient_record(value):
    (loss_aux, gradient_device) = value
    loss_device, aux_device = loss_aux
    loss, aux, gradient = jax.device_get(
        (loss_device, aux_device, gradient_device)
    )
    process, fired, written, overflow, max_cross, invalid, ordering = aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    gradient = np.asarray(gradient, dtype=np.float64)
    return {
        "scalar": float(np.asarray(loss)),
        "process": np.asarray(process, dtype=np.float64).tolist(),
        "gradient": gradient.tolist(),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "gradient_finite": bool(np.all(np.isfinite(gradient))),
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "fired_written_closed": bool(np.array_equal(fired, written)),
        "overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(max_cross)),
        "invalid_times": int(np.asarray(invalid)),
        "ordering_errors": int(np.asarray(ordering)),
        "fired": fired,
        "written": written,
    }


def _diagnostic_record(value):
    loss_device, aux_device = value
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        overflow,
        max_cross,
        invalid,
        ordering,
        diagnostics,
    ) = aux
    return {
        "scalar": float(np.asarray(loss)),
        "process": np.asarray(process, dtype=np.float64),
        "fired": np.asarray(fired, dtype=bool),
        "written": np.asarray(written, dtype=bool),
        "overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(max_cross)),
        "invalid_times": int(np.asarray(invalid)),
        "ordering_errors": int(np.asarray(ordering)),
        "diagnostics": {
            key: np.asarray(item) for key, item in diagnostics.items()
        },
    }


def _compare_diagnostics(nested, chunk_only):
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
    gates = {
        "scalar_close": bool(
            np.isclose(
                nested["scalar"],
                chunk_only["scalar"],
                rtol=SCALAR_TOLERANCE,
                atol=SCALAR_TOLERANCE,
            )
        ),
        "process_close": bool(
            np.allclose(
                nested["process"],
                chunk_only["process"],
                rtol=SCALAR_TOLERANCE,
                atol=SCALAR_TOLERANCE,
            )
        ),
        "fired_exact": bool(
            np.array_equal(nested["fired"], chunk_only["fired"])
        ),
        "written_exact": bool(
            np.array_equal(nested["written"], chunk_only["written"])
        ),
        "hard_diagnostics_exact": bool(
            all(
                np.array_equal(
                    nested["diagnostics"][key],
                    chunk_only["diagnostics"][key],
                )
                for key in exact_keys
            )
        ),
        "firing_times_close": bool(
            all(
                np.allclose(
                    nested["diagnostics"][key],
                    chunk_only["diagnostics"][key],
                    rtol=SCALAR_TOLERANCE,
                    atol=SCALAR_TOLERANCE,
                    equal_nan=True,
                )
                for key in time_keys
            )
        ),
        "nested_event_state_valid": bool(
            nested["overflow"] == 0
            and nested["invalid_times"] == 0
            and nested["ordering_errors"] == 0
            and np.array_equal(nested["fired"], nested["written"])
            and np.count_nonzero(nested["fired"]) == EXPECTED_FIRED
        ),
        "chunk_only_event_state_valid": bool(
            chunk_only["overflow"] == 0
            and chunk_only["invalid_times"] == 0
            and chunk_only["ordering_errors"] == 0
            and np.array_equal(chunk_only["fired"], chunk_only["written"])
            and np.count_nonzero(chunk_only["fired"]) == EXPECTED_FIRED
        ),
    }
    gates["passed"] = bool(all(gates.values()))
    return gates


def _compare_gradients(nested, chunk_only):
    left = np.asarray(nested["gradient"], dtype=np.float64)
    right = np.asarray(chunk_only["gradient"], dtype=np.float64)
    difference = right - left
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    relative_l2 = float(
        np.linalg.norm(difference) / max(left_norm, 1.0e-30)
    )
    norm_relative = float(
        abs(right_norm - left_norm) / max(left_norm, 1.0e-30)
    )
    cosine = float(
        np.dot(left, right) / max(left_norm * right_norm, 1.0e-30)
    )
    finite = bool(np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
    signs_same = bool(np.array_equal(np.signbit(left), np.signbit(right)))
    scalar_close = bool(
        np.isclose(
            nested["scalar"],
            chunk_only["scalar"],
            rtol=SCALAR_TOLERANCE,
            atol=SCALAR_TOLERANCE,
        )
    )
    passed = bool(
        finite
        and signs_same
        and scalar_close
        and relative_l2 <= GRADIENT_RELATIVE_TOLERANCE
        and norm_relative <= GRADIENT_RELATIVE_TOLERANCE
        and cosine >= GRADIENT_COSINE_TOLERANCE
    )
    return {
        "nested": left.tolist(),
        "chunk_only": right.tolist(),
        "difference": difference.tolist(),
        "nested_norm": left_norm,
        "chunk_only_norm": right_norm,
        "relative_l2_error": relative_l2,
        "norm_relative_error": norm_relative,
        "cosine": cosine,
        "finite": finite,
        "component_signs_same": signs_same,
        "scalar_close": scalar_close,
        "passed": passed,
    }


def _forward_case(forward, q_device):
    compiled, compilation = _compile(forward, q_device)
    warm_value, warm_seconds = _warm_up(compiled, q_device)
    timed_value, elapsed, unused_peak = _time_call(compiled, q_device)
    del unused_peak
    record = _gradient_record(
        ((timed_value[0], timed_value[1]), jnp.zeros_like(q_device))
    )
    return {
        **compilation,
        "warmup_seconds": warm_seconds,
        "timed_seconds": elapsed,
        "scalar": record["scalar"],
        "fired_count": record["fired_count"],
        "written_count": record["written_count"],
    }


def _is_oom(error):
    message = str(error).lower()
    return any(
        token in message
        for token in ("resource_exhausted", "out of memory", "oom")
    )


def _json_record(record):
    return {
        key: value
        for key, value in record.items()
        if key not in ("fired", "written")
    }


def _save_and_print(report, report_path):
    _write_json(report_path, report)
    print(
        json.dumps(
            {
                "event": "complete",
                "decision": report["decision"],
                "physics_speedup": report.get("physics", {}).get(
                    "speedup"
                ),
                "full_speedup": report.get("full", {}).get("speedup"),
            }
        ),
        flush=True,
    )


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    report_path = reports / "continuous_time_remat_p3.json"

    source = _load_q3(arguments.adam_trajectory, arguments.adam_summary)
    if not np.array_equal(source["q"], EXPECTED_Q3):
        raise RuntimeError("corrected Adam q3 changed")
    p2 = _load_json(arguments.p2_report)
    p2_physics_seconds = float(
        p2["cases"]["continuous_pf_physics"]["median_seconds"]
    )
    p2_full_seconds = float(p2["cases"]["full"]["median_seconds"])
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
        "scope": "p3_step_checkpoint_removal_only",
        "scientific_baseline_commit": SCIENTIFIC_BASELINE_COMMIT,
        "q3": source["q"].tolist(),
        "capacity": source["capacity"],
        "fixed_remat_configuration": {
            "production_steps": POC_N_STEPS,
            "chunk_steps": POC_REMAT_CHUNK_STEPS,
            "chunk_checkpoint": True,
            "prevent_cse": True,
            "outer_state_offload": False,
        },
        "gpu": gpu,
        "p2_reference": {
            "physics_median_seconds": p2_physics_seconds,
            "full_seconds": p2_full_seconds,
        },
        "gates": {
            "minimum_speedup_fraction": MINIMUM_SPEEDUP_FRACTION,
            "maximum_repeat_spread": MAXIMUM_REPEAT_SPREAD,
            "maximum_forward_slowdown": MAXIMUM_FORWARD_SLOWDOWN,
            "maximum_reference_drift": MAXIMUM_REFERENCE_DRIFT,
            "universal_default_memory_fraction": (
                UNIVERSAL_DEFAULT_MEMORY_FRACTION
            ),
        },
        "decision": "running",
    }

    nested_diagnostic = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
    )
    chunk_diagnostic = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="chunk_only",
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
    )
    nested_diag_compiled, nested_diag_compile = _compile(
        nested_diagnostic, q_device
    )
    chunk_diag_compiled, chunk_diag_compile = _compile(
        chunk_diagnostic, q_device
    )
    nested_diag_value, nested_diag_seconds = _warm_up(
        nested_diag_compiled, q_device
    )
    chunk_diag_value, chunk_diag_seconds = _warm_up(
        chunk_diag_compiled, q_device
    )
    nested_diag = _diagnostic_record(nested_diag_value)
    chunk_diag = _diagnostic_record(chunk_diag_value)
    diagnostic_gates = _compare_diagnostics(nested_diag, chunk_diag)
    report["diagnostic_forward"] = {
        "nested_compile": nested_diag_compile,
        "chunk_only_compile": chunk_diag_compile,
        "nested_seconds": nested_diag_seconds,
        "chunk_only_seconds": chunk_diag_seconds,
        "nested_scalar": nested_diag["scalar"],
        "chunk_only_scalar": chunk_diag["scalar"],
        "gates": diagnostic_gates,
    }
    if not diagnostic_gates["passed"]:
        report["decision"] = "benchmark_only_forward_equivalence_failed"
        _save_and_print(report, report_path)
        return

    nested_physics = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        loss_snapshot_fn=_physics_snapshot,
    )
    chunk_physics = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="chunk_only",
        loss_snapshot_fn=_physics_snapshot,
    )
    nested_vg = jax.value_and_grad(nested_physics, has_aux=True)
    chunk_vg = jax.value_and_grad(chunk_physics, has_aux=True)

    print(json.dumps({"event": "compile", "variant": "nested"}), flush=True)
    nested_compiled, nested_compile = _compile(nested_vg, q_device)
    nested_warm, nested_warm_seconds = _warm_up(nested_compiled, q_device)
    nested_record = _gradient_record(nested_warm)
    nested_timed, nested_seconds, nested_peak = _time_call(
        nested_compiled, q_device, physical_gpu=arguments.physical_gpu
    )
    nested_record = _gradient_record(nested_timed)
    reference_drift = abs(nested_seconds - p2_physics_seconds) / p2_physics_seconds

    chunk_compile = None
    chunk_warm_seconds = None
    chunk_samples = []
    chunk_peaks = []
    try:
        print(
            json.dumps({"event": "compile", "variant": "chunk_only"}),
            flush=True,
        )
        chunk_compiled, chunk_compile = _compile(chunk_vg, q_device)
        chunk_warm, chunk_warm_seconds = _warm_up(chunk_compiled, q_device)
        chunk_record = _gradient_record(chunk_warm)
        for sample in range(2):
            print(
                json.dumps(
                    {
                        "event": "timed_start",
                        "variant": "chunk_only",
                        "sample": sample,
                    }
                ),
                flush=True,
            )
            value, seconds, peak = _time_call(
                chunk_compiled,
                q_device,
                physical_gpu=arguments.physical_gpu,
            )
            chunk_record = _gradient_record(value)
            chunk_samples.append(seconds)
            chunk_peaks.append(peak)
            print(
                json.dumps(
                    {
                        "event": "timed_complete",
                        "variant": "chunk_only",
                        "sample": sample,
                        "seconds": seconds,
                        "peak_gpu_memory_mib": peak,
                    }
                ),
                flush=True,
            )
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["physics"] = {
            "nested": {
                "compile": nested_compile,
                "warmup_seconds": nested_warm_seconds,
                "timed_seconds": nested_seconds,
                "peak_gpu_memory_mib": nested_peak,
                "result": _json_record(nested_record),
            },
            "chunk_only": {
                "compile": chunk_compile,
                "warmup_seconds": chunk_warm_seconds,
                "timed_samples_seconds": chunk_samples,
                "peak_gpu_memory_mib_samples": chunk_peaks,
                "oom": True,
                "error": str(error),
            },
            "reference_drift": reference_drift,
        }
        report["decision"] = "benchmark_only_chunk_only_oom"
        _save_and_print(report, report_path)
        return

    gradient_gates = _compare_gradients(nested_record, chunk_record)
    nested_forward = _forward_case(nested_physics, q_device)
    chunk_forward = _forward_case(chunk_physics, q_device)
    chunk_median = float(np.median(chunk_samples))
    speedup = nested_seconds / chunk_median
    repeat_spread = (max(chunk_samples) - min(chunk_samples)) / chunk_median
    forward_slowdown = (
        chunk_forward["timed_seconds"] / nested_forward["timed_seconds"]
    )
    every_sample_fast = bool(
        all(
            seconds <= nested_seconds * (1.0 - MINIMUM_SPEEDUP_FRACTION)
            for seconds in chunk_samples
        )
    )
    physics_gates = {
        "diagnostic_forward_equivalent": diagnostic_gates["passed"],
        "gradient_equivalent": gradient_gates["passed"],
        "every_chunk_only_sample_at_least_10pct_faster": every_sample_fast,
        "repeat_spread_within_5pct": bool(
            repeat_spread <= MAXIMUM_REPEAT_SPREAD
        ),
        "forward_slowdown_within_10pct": bool(
            forward_slowdown <= 1.0 + MAXIMUM_FORWARD_SLOWDOWN
        ),
        "candidate_event_state_valid": bool(
            chunk_record["fired_count"] == EXPECTED_FIRED
            and chunk_record["written_count"] == EXPECTED_FIRED
            and chunk_record["fired_written_closed"]
            and chunk_record["overflow"] == 0
            and chunk_record["invalid_times"] == 0
            and chunk_record["ordering_errors"] == 0
            and chunk_record["gradient_finite"]
        ),
    }
    physics_gates["passed"] = bool(all(physics_gates.values()))
    candidate_physics_peak = max(float(value) for value in chunk_peaks)
    report["physics"] = {
        "nested": {
            "compile": nested_compile,
            "warmup_seconds": nested_warm_seconds,
            "timed_seconds": nested_seconds,
            "peak_gpu_memory_mib": nested_peak,
            "result": _json_record(nested_record),
            "forward": nested_forward,
        },
        "chunk_only": {
            "compile": chunk_compile,
            "warmup_seconds": chunk_warm_seconds,
            "timed_samples_seconds": chunk_samples,
            "median_seconds": chunk_median,
            "peak_gpu_memory_mib_samples": chunk_peaks,
            "peak_gpu_memory_mib": candidate_physics_peak,
            "result": _json_record(chunk_record),
            "forward": chunk_forward,
        },
        "reference_drift": reference_drift,
        "p2_exact_ratio_comparison_valid": bool(
            reference_drift <= MAXIMUM_REFERENCE_DRIFT
        ),
        "speedup": speedup,
        "repeat_spread": repeat_spread,
        "forward_slowdown": forward_slowdown,
        "gradient_comparison": gradient_gates,
        "gates": physics_gates,
    }
    if not physics_gates["passed"]:
        report["decision"] = "benchmark_only_physics_gate_failed"
        _save_and_print(report, report_path)
        return

    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )
    p2_full_result = p2["cases"]["full"]["result"]
    full_reference_seconds = p2_full_seconds
    full_reference_result = {
        "scalar": float(p2_full_result["scalar"]),
        "gradient": list(p2_full_result["gradient"]["components"]),
        "gradient_norm": float(p2_full_result["gradient"]["norm"]),
        "gradient_finite": bool(p2_full_result["gradient"]["finite"]),
        "fired_count": int(p2_full_result["fired_count"]),
        "written_count": int(p2_full_result["written_count"]),
        "fired_written_closed": bool(
            p2_full_result["validation"]["fired_written_closed"]
        ),
        "overflow": int(p2_full_result["overflow"]),
        "invalid_times": int(p2_full_result["invalid_times"]),
        "ordering_errors": int(p2_full_result["ordering_errors"]),
    }
    nested_full_record = None
    nested_full_timing = None
    if reference_drift > MAXIMUM_REFERENCE_DRIFT:
        nested_full = make_continuous_hard_forward(
            problem,
            target,
            scales,
            source["capacity"],
            remat_mode="nested",
        )
        nested_full_compiled, nested_full_compile = _compile(
            jax.value_and_grad(nested_full, has_aux=True), q_device
        )
        unused_warm, nested_full_warm_seconds = _warm_up(
            nested_full_compiled, q_device
        )
        del unused_warm
        nested_full_value, nested_full_seconds, nested_full_peak = _time_call(
            nested_full_compiled,
            q_device,
            physical_gpu=arguments.physical_gpu,
        )
        nested_full_record = _gradient_record(nested_full_value)
        full_reference_seconds = nested_full_seconds
        full_reference_result = nested_full_record
        nested_full_timing = {
            "compile": nested_full_compile,
            "warmup_seconds": nested_full_warm_seconds,
            "timed_seconds": nested_full_seconds,
            "peak_gpu_memory_mib": nested_full_peak,
        }

    chunk_full = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="chunk_only",
    )
    try:
        chunk_full_compiled, chunk_full_compile = _compile(
            jax.value_and_grad(chunk_full, has_aux=True), q_device
        )
        chunk_full_warm, chunk_full_warm_seconds = _warm_up(
            chunk_full_compiled, q_device
        )
        chunk_full_record = _gradient_record(chunk_full_warm)
        chunk_full_value, chunk_full_seconds, chunk_full_peak = _time_call(
            chunk_full_compiled,
            q_device,
            physical_gpu=arguments.physical_gpu,
        )
        chunk_full_record = _gradient_record(chunk_full_value)
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["full"] = {
            "executed": True,
            "chunk_only_oom": True,
            "error": str(error),
            "nested_same_run": nested_full_timing,
        }
        report["decision"] = "benchmark_only_chunk_only_full_oom"
        _save_and_print(report, report_path)
        return

    full_gradient_gates = _compare_gradients(
        full_reference_result, chunk_full_record
    )
    full_speedup = full_reference_seconds / chunk_full_seconds
    full_fast = bool(
        chunk_full_seconds
        <= full_reference_seconds * (1.0 - MINIMUM_SPEEDUP_FRACTION)
    )
    full_state_valid = bool(
        chunk_full_record["fired_count"] == EXPECTED_FIRED
        and chunk_full_record["written_count"] == EXPECTED_FIRED
        and chunk_full_record["fired_written_closed"]
        and chunk_full_record["overflow"] == 0
        and chunk_full_record["invalid_times"] == 0
        and chunk_full_record["ordering_errors"] == 0
        and chunk_full_record["gradient_finite"]
    )
    full_gates = {
        "gradient_and_scalar_equivalent": full_gradient_gates["passed"],
        "at_least_10pct_faster": full_fast,
        "event_state_valid": full_state_valid,
    }
    full_gates["passed"] = bool(all(full_gates.values()))
    candidate_peak = max(candidate_physics_peak, float(chunk_full_peak))
    memory_gate = bool(
        candidate_peak <= gpu["universal_default_peak_limit_mib"]
    )
    report["full"] = {
        "executed": True,
        "reference_source": (
            "same_run_nested"
            if nested_full_record is not None
            else "p2_full"
        ),
        "reference_seconds": full_reference_seconds,
        "nested_same_run": nested_full_timing,
        "chunk_only": {
            "compile": chunk_full_compile,
            "warmup_seconds": chunk_full_warm_seconds,
            "timed_seconds": chunk_full_seconds,
            "peak_gpu_memory_mib": chunk_full_peak,
            "result": _json_record(chunk_full_record),
        },
        "speedup": full_speedup,
        "gradient_comparison": full_gradient_gates,
        "gates": full_gates,
    }
    report["memory_decision"] = {
        "candidate_peak_gpu_memory_mib": candidate_peak,
        "physical_total_memory_mib": gpu["total_mib"],
        "peak_fraction_of_total": candidate_peak / gpu["total_mib"],
        "universal_default_peak_limit_mib": gpu[
            "universal_default_peak_limit_mib"
        ],
        "universal_default_memory_gate_passed": memory_gate,
    }
    if not full_gates["passed"]:
        report["decision"] = "benchmark_only_full_gate_failed"
    elif memory_gate:
        report["decision"] = "adopt_chunk_only_as_universal_default"
    else:
        report["decision"] = "retain_chunk_only_as_5um_fast_mode_only"
    _save_and_print(report, report_path)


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
    value.add_argument("--p2-report", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
