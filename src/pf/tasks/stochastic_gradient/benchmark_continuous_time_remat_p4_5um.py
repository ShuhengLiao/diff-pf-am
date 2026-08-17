"""Benchmark small chunk-only remat blocks for continuous-time PF reverse mode."""

from __future__ import annotations

import argparse
import json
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
    _compile,
    _load_json,
    _load_q3,
    _time_call,
    _warm_up,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.benchmark_continuous_time_remat_p3_5um import (
    GRADIENT_COSINE_TOLERANCE,
    GRADIENT_RELATIVE_TOLERANCE,
    MAXIMUM_FORWARD_SLOWDOWN,
    MAXIMUM_REFERENCE_DRIFT,
    MAXIMUM_REPEAT_SPREAD,
    MINIMUM_SPEEDUP_FRACTION,
    SCALAR_TOLERANCE,
    SCIENTIFIC_BASELINE_COMMIT,
    _compare_diagnostics,
    _compare_gradients,
    _diagnostic_record,
    _gpu_memory_info,
    _gradient_record,
    _is_oom,
    _json_record,
    _physics_snapshot,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)


CANDIDATE_CHUNK_STEPS = (2, 4, 8)
DEFAULT_PEAK_LIMIT_MIB = 25 * 1024
P3_BASELINE_COMMIT = "3e60a88"


def _estimated_device_bytes(compilation):
    memory = compilation.get("memory_analysis")
    if memory is None:
        return None
    required = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
    )
    if any(memory.get(name) is None for name in required):
        return None
    return max(
        0,
        int(memory["argument_size_in_bytes"])
        + int(memory["output_size_in_bytes"])
        + int(memory["temp_size_in_bytes"])
        - int(memory["alias_size_in_bytes"]),
    )


def _full_reference(p2):
    result = p2["cases"]["full"]["result"]
    return {
        "seconds": float(p2["cases"]["full"]["median_seconds"]),
        "result": {
            "scalar": float(result["scalar"]),
            "gradient": list(result["gradient"]["components"]),
            "gradient_norm": float(result["gradient"]["norm"]),
            "gradient_finite": bool(result["gradient"]["finite"]),
            "fired_count": int(result["fired_count"]),
            "written_count": int(result["written_count"]),
            "fired_written_closed": bool(
                result["validation"]["fired_written_closed"]
            ),
            "overflow": int(result["overflow"]),
            "invalid_times": int(result["invalid_times"]),
            "ordering_errors": int(result["ordering_errors"]),
        },
    }


def _candidate_forward(
    problem,
    target,
    scales,
    capacity,
    q_device,
    chunk_steps,
):
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        remat_mode="chunk_only",
        remat_chunk_steps=chunk_steps,
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
    )
    compiled, compilation = _compile(forward, q_device)
    unused_warm, warmup_seconds = _warm_up(compiled, q_device)
    del unused_warm
    value, timed_seconds, unused_peak = _time_call(compiled, q_device)
    del unused_peak
    return {
        "compile": compilation,
        "warmup_seconds": warmup_seconds,
        "timed_seconds": timed_seconds,
        "record": _diagnostic_record(value),
    }


def _event_state_valid(record):
    return bool(
        record["fired_count"] == EXPECTED_FIRED
        and record["written_count"] == EXPECTED_FIRED
        and record["fired_written_closed"]
        and record["overflow"] == 0
        and record["invalid_times"] == 0
        and record["ordering_errors"] == 0
        and record["gradient_finite"]
    )


def _save_progress(report, path):
    _write_json(path, report)
    print(
        json.dumps(
            {
                "event": "progress",
                "stage": report.get("stage"),
                "decision": report.get("decision"),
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
    report_path = reports / "continuous_time_remat_p4.json"

    source = _load_q3(arguments.adam_trajectory, arguments.adam_summary)
    if not np.array_equal(source["q"], EXPECTED_Q3):
        raise RuntimeError("corrected Adam q3 changed")
    p2 = _load_json(arguments.p2_report)
    p3 = _load_json(arguments.p3_report)
    q_device = jnp.asarray(source["q"], dtype=jnp.float32)
    gpu = _gpu_memory_info(arguments.physical_gpu)
    physical_total_bytes = int(gpu["total_mib"] * 1024 * 1024)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }

    report = {
        "scope": "p4_small_chunk_single_level_remat",
        "scientific_baseline_commit": SCIENTIFIC_BASELINE_COMMIT,
        "p3_baseline_commit": P3_BASELINE_COMMIT,
        "q3": source["q"].tolist(),
        "capacity": source["capacity"],
        "production_steps": POC_N_STEPS,
        "authoritative_baseline": {
            "remat_mode": "nested",
            "chunk_steps": POC_REMAT_CHUNK_STEPS,
            "checkpoint_step": True,
            "prevent_cse": True,
            "outer_state_offload": False,
        },
        "candidate_chunk_steps": list(CANDIDATE_CHUNK_STEPS),
        "gpu": {
            **gpu,
            "default_peak_limit_mib": DEFAULT_PEAK_LIMIT_MIB,
            "physical_total_bytes": physical_total_bytes,
        },
        "references": {
            "p2_physics_seconds": float(
                p2["cases"]["continuous_pf_physics"]["median_seconds"]
            ),
            "p2_full_seconds": float(p2["cases"]["full"]["median_seconds"]),
            "p3_nested_physics_seconds": float(
                p3["physics"]["nested"]["timed_seconds"]
            ),
        },
        "gates": {
            "scalar_rtol_atol": SCALAR_TOLERANCE,
            "gradient_relative_tolerance": GRADIENT_RELATIVE_TOLERANCE,
            "gradient_cosine_tolerance": GRADIENT_COSINE_TOLERANCE,
            "minimum_speedup_fraction": MINIMUM_SPEEDUP_FRACTION,
            "maximum_repeat_spread": MAXIMUM_REPEAT_SPREAD,
            "maximum_forward_slowdown": MAXIMUM_FORWARD_SLOWDOWN,
            "maximum_reference_drift": MAXIMUM_REFERENCE_DRIFT,
            "default_peak_limit_mib": DEFAULT_PEAK_LIMIT_MIB,
        },
        "candidates": {},
        "stage": "compile_candidates",
        "decision": "running",
    }
    _save_progress(report, report_path)

    compiled_candidates = {}
    for chunk_steps in CANDIDATE_CHUNK_STEPS:
        print(
            json.dumps(
                {
                    "event": "compile",
                    "variant": "chunk_only",
                    "chunk_steps": chunk_steps,
                }
            ),
            flush=True,
        )
        physics = make_continuous_hard_forward(
            problem,
            target,
            scales,
            source["capacity"],
            remat_mode="chunk_only",
            remat_chunk_steps=chunk_steps,
            loss_snapshot_fn=_physics_snapshot,
        )
        compiled, compilation = _compile(
            jax.value_and_grad(physics, has_aux=True), q_device
        )
        estimated_bytes = _estimated_device_bytes(compilation)
        preflight_passed = bool(
            estimated_bytes is None or estimated_bytes <= physical_total_bytes
        )
        report["candidates"][str(chunk_steps)] = {
            "chunk_steps": chunk_steps,
            "compile": compilation,
            "estimated_device_bytes": estimated_bytes,
            "compile_memory_preflight_passed": preflight_passed,
            "status": "compiled" if preflight_passed else "skipped_estimate_exceeds_physical_gpu",
        }
        if preflight_passed:
            compiled_candidates[chunk_steps] = compiled
        _save_progress(report, report_path)

    report["stage"] = "nested_reference"
    nested_diagnostic = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
        loss_snapshot_fn=_physics_snapshot,
        return_event_diagnostics=True,
    )
    nested_diag_compiled, nested_diag_compile = _compile(
        nested_diagnostic, q_device
    )
    unused_nested_diag_warm, nested_diag_warm_seconds = _warm_up(
        nested_diag_compiled, q_device
    )
    del unused_nested_diag_warm
    nested_diag_value, nested_diag_seconds, unused_peak = _time_call(
        nested_diag_compiled, q_device
    )
    del unused_peak
    nested_diag = _diagnostic_record(nested_diag_value)

    nested_physics = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="nested",
        remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
        loss_snapshot_fn=_physics_snapshot,
    )
    nested_compiled, nested_compile = _compile(
        jax.value_and_grad(nested_physics, has_aux=True), q_device
    )
    nested_warm, nested_warm_seconds = _warm_up(
        nested_compiled, q_device
    )
    nested_record = _gradient_record(nested_warm)
    nested_value, nested_seconds, nested_peak = _time_call(
        nested_compiled, q_device, physical_gpu=arguments.physical_gpu
    )
    nested_record = _gradient_record(nested_value)
    p2_physics_seconds = float(
        p2["cases"]["continuous_pf_physics"]["median_seconds"]
    )
    reference_drift = abs(nested_seconds - p2_physics_seconds) / p2_physics_seconds
    report["nested"] = {
        "diagnostic_forward": {
            "compile": nested_diag_compile,
            "warmup_seconds": nested_diag_warm_seconds,
            "timed_seconds": nested_diag_seconds,
            "scalar": nested_diag["scalar"],
        },
        "physics": {
            "compile": nested_compile,
            "warmup_seconds": nested_warm_seconds,
            "timed_seconds": nested_seconds,
            "peak_gpu_memory_mib": nested_peak,
            "result": _json_record(nested_record),
        },
        "p2_reference_drift": reference_drift,
    }
    _save_progress(report, report_path)

    report["stage"] = "benchmark_candidates"
    for chunk_steps in CANDIDATE_CHUNK_STEPS:
        key = str(chunk_steps)
        candidate = report["candidates"][key]
        if chunk_steps not in compiled_candidates:
            continue
        compiled = compiled_candidates[chunk_steps]
        try:
            warm, warmup_seconds = _warm_up(compiled, q_device)
            candidate_record = _gradient_record(warm)
            samples = []
            peaks = []
            for sample_id in range(2):
                print(
                    json.dumps(
                        {
                            "event": "timed_start",
                            "variant": "chunk_only",
                            "chunk_steps": chunk_steps,
                            "sample": sample_id,
                        }
                    ),
                    flush=True,
                )
                value, seconds, peak = _time_call(
                    compiled,
                    q_device,
                    physical_gpu=arguments.physical_gpu,
                )
                candidate_record = _gradient_record(value)
                samples.append(seconds)
                peaks.append(peak)
                print(
                    json.dumps(
                        {
                            "event": "timed_complete",
                            "variant": "chunk_only",
                            "chunk_steps": chunk_steps,
                            "sample": sample_id,
                            "seconds": seconds,
                            "peak_gpu_memory_mib": peak,
                        }
                    ),
                    flush=True,
                )
        except jax.errors.JaxRuntimeError as error:
            if not _is_oom(error):
                raise
            candidate.update(
                {
                    "status": "oom",
                    "oom": True,
                    "error": str(error),
                }
            )
            _save_progress(report, report_path)
            continue

        diagnostic = _candidate_forward(
            problem,
            target,
            scales,
            source["capacity"],
            q_device,
            chunk_steps,
        )
        diagnostic_gates = _compare_diagnostics(
            nested_diag, diagnostic["record"]
        )
        gradient_gates = _compare_gradients(
            nested_record, candidate_record
        )
        median = float(np.median(samples))
        spread = float((max(samples) - min(samples)) / median)
        speedup = float(nested_seconds / median)
        every_sample_fast = bool(
            all(
                seconds
                <= nested_seconds * (1.0 - MINIMUM_SPEEDUP_FRACTION)
                for seconds in samples
            )
        )
        forward_slowdown = float(
            diagnostic["timed_seconds"] / nested_diag_seconds
        )
        peak = float(max(value for value in peaks if value is not None))
        correctness_passed = bool(
            diagnostic_gates["passed"]
            and gradient_gates["passed"]
            and _event_state_valid(candidate_record)
        )
        performance_passed = bool(
            every_sample_fast
            and spread <= MAXIMUM_REPEAT_SPREAD
            and forward_slowdown <= 1.0 + MAXIMUM_FORWARD_SLOWDOWN
        )
        memory_passed = bool(peak <= DEFAULT_PEAK_LIMIT_MIB)
        candidate.update(
            {
                "status": "benchmarked",
                "warmup_seconds": warmup_seconds,
                "timed_samples_seconds": samples,
                "median_seconds": median,
                "speedup": speedup,
                "repeat_spread": spread,
                "peak_gpu_memory_mib_samples": peaks,
                "peak_gpu_memory_mib": peak,
                "result": _json_record(candidate_record),
                "diagnostic_forward": {
                    "compile": diagnostic["compile"],
                    "warmup_seconds": diagnostic["warmup_seconds"],
                    "timed_seconds": diagnostic["timed_seconds"],
                    "forward_slowdown": forward_slowdown,
                },
                "diagnostic_comparison": diagnostic_gates,
                "gradient_comparison": gradient_gates,
                "gates": {
                    "scientific_correctness": correctness_passed,
                    "both_samples_at_least_10pct_faster": every_sample_fast,
                    "repeat_spread_within_5pct": bool(
                        spread <= MAXIMUM_REPEAT_SPREAD
                    ),
                    "forward_slowdown_within_10pct": bool(
                        forward_slowdown
                        <= 1.0 + MAXIMUM_FORWARD_SLOWDOWN
                    ),
                    "performance": performance_passed,
                    "peak_at_most_25600_mib": memory_passed,
                    "default_eligible": bool(
                        correctness_passed
                        and performance_passed
                        and memory_passed
                    ),
                },
            }
        )
        _save_progress(report, report_path)

    eligible = [
        value
        for value in report["candidates"].values()
        if value.get("gates", {}).get("default_eligible", False)
    ]
    if not eligible:
        report["stage"] = "complete"
        report["decision"] = "retain_nested_no_eligible_candidate"
        _save_progress(report, report_path)
        return

    winner = min(eligible, key=lambda value: value["median_seconds"])
    winner_steps = int(winner["chunk_steps"])
    report["selected_candidate"] = {
        "chunk_steps": winner_steps,
        "physics_median_seconds": winner["median_seconds"],
        "physics_speedup": winner["speedup"],
        "physics_peak_gpu_memory_mib": winner["peak_gpu_memory_mib"],
    }
    report["stage"] = "full_validation"
    _save_progress(report, report_path)

    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )
    full_reference = _full_reference(p2)
    nested_full = None
    if reference_drift > MAXIMUM_REFERENCE_DRIFT:
        nested_full_forward = make_continuous_hard_forward(
            problem,
            target,
            scales,
            source["capacity"],
            remat_mode="nested",
            remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
        )
        nested_full_compiled, nested_full_compile = _compile(
            jax.value_and_grad(nested_full_forward, has_aux=True), q_device
        )
        unused_nested_full_warm, nested_full_warm_seconds = _warm_up(
            nested_full_compiled, q_device
        )
        del unused_nested_full_warm
        nested_full_value, nested_full_seconds, nested_full_peak = _time_call(
            nested_full_compiled,
            q_device,
            physical_gpu=arguments.physical_gpu,
        )
        nested_full_record = _gradient_record(nested_full_value)
        full_reference = {
            "seconds": nested_full_seconds,
            "result": nested_full_record,
        }
        nested_full = {
            "compile": nested_full_compile,
            "warmup_seconds": nested_full_warm_seconds,
            "timed_seconds": nested_full_seconds,
            "peak_gpu_memory_mib": nested_full_peak,
            "result": _json_record(nested_full_record),
        }

    winner_full_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        remat_mode="chunk_only",
        remat_chunk_steps=winner_steps,
    )
    try:
        winner_full_compiled, winner_full_compile = _compile(
            jax.value_and_grad(winner_full_forward, has_aux=True), q_device
        )
        winner_full_warm, winner_full_warm_seconds = _warm_up(
            winner_full_compiled, q_device
        )
        winner_full_record = _gradient_record(winner_full_warm)
        winner_full_value, winner_full_seconds, winner_full_peak = _time_call(
            winner_full_compiled,
            q_device,
            physical_gpu=arguments.physical_gpu,
        )
        winner_full_record = _gradient_record(winner_full_value)
    except jax.errors.JaxRuntimeError as error:
        if not _is_oom(error):
            raise
        report["full"] = {
            "executed": True,
            "oom": True,
            "error": str(error),
            "nested_same_run": nested_full,
        }
        report["stage"] = "complete"
        report["decision"] = "retain_nested_full_oom"
        _save_progress(report, report_path)
        return

    full_gradient_gates = _compare_gradients(
        full_reference["result"], winner_full_record
    )
    full_speedup = float(
        full_reference["seconds"] / winner_full_seconds
    )
    full_fast = bool(
        winner_full_seconds
        <= full_reference["seconds"] * (1.0 - MINIMUM_SPEEDUP_FRACTION)
    )
    full_event_valid = _event_state_valid(winner_full_record)
    full_peak_passed = bool(
        winner_full_peak is not None
        and winner_full_peak <= DEFAULT_PEAK_LIMIT_MIB
    )
    full_passed = bool(
        full_gradient_gates["passed"]
        and full_fast
        and full_event_valid
        and full_peak_passed
    )
    report["full"] = {
        "executed": True,
        "reference_source": (
            "same_run_nested" if nested_full is not None else "p2_full"
        ),
        "reference_seconds": full_reference["seconds"],
        "nested_same_run": nested_full,
        "candidate": {
            "chunk_steps": winner_steps,
            "compile": winner_full_compile,
            "warmup_seconds": winner_full_warm_seconds,
            "timed_seconds": winner_full_seconds,
            "peak_gpu_memory_mib": winner_full_peak,
            "result": _json_record(winner_full_record),
        },
        "speedup": full_speedup,
        "gradient_comparison": full_gradient_gates,
        "gates": {
            "scientific_correctness": full_gradient_gates["passed"],
            "at_least_10pct_faster": full_fast,
            "event_state_valid": full_event_valid,
            "peak_at_most_25600_mib": full_peak_passed,
            "passed": full_passed,
        },
    }
    report["stage"] = "complete"
    report["decision"] = (
        "adopt_small_chunk_only_default"
        if full_passed
        else "retain_nested_full_gate_failed"
    )
    _save_progress(report, report_path)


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
    value.add_argument("--p3-report", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
