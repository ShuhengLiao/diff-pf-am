"""Validate production PF custom VJP and run five large-LR Adam updates."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
    make_crossing_preflight,
)


N_UPDATES = 5
LEARNING_RATE = 2.0e-4
BETA1 = 0.9
BETA2 = 0.999
C1_GRADIENT_RELATIVE_L2_TOLERANCE = 5.0e-5
C1_GRADIENT_NORM_RELATIVE_TOLERANCE = 5.0e-5
C1_GRADIENT_COSINE_TOLERANCE = 0.999999
EXPECTED_Q3 = np.asarray(
    (-0.21091662347316742, 0.20066377520561218), dtype=np.float64
)
LARGE_LR_SOURCE = (
    "historical Full-VGG Large-LR Adam plan; repeated in the P1 performance "
    "plan as lr=2e-4 (4x the former 5e-5)"
)
CSV_FIELDS = (
    "iteration",
    "source_q_logP",
    "source_q_logv",
    "source_P",
    "source_v",
    "proposal_loss",
    "gradient_logP",
    "gradient_logv",
    "gradient_norm",
    "candidate_q_logP",
    "candidate_q_logv",
    "candidate_P",
    "candidate_v",
    "hard_forward_candidate_loss",
    "hard_loss_delta",
    "source_fired",
    "source_written",
    "candidate_fired",
    "candidate_written",
    "value_and_grad_seconds",
    "hard_forward_seconds",
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_q3(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    matches = [row for row in rows if int(row["update"]) == 3]
    if len(matches) != 1:
        raise RuntimeError("corrected Adam trajectory must contain one update 3")
    row = matches[0]
    q = np.asarray(
        (float(row["q_logP"]), float(row["q_logv"])), dtype=np.float64
    )
    if not np.allclose(q, EXPECTED_Q3, rtol=0.0, atol=1.0e-12):
        raise RuntimeError("corrected Adam q3 changed")
    return q


def _capacity(observed):
    required = max(8, 2 * int(observed))
    value = 1
    while value < required:
        value *= 2
    if value > 128:
        raise RuntimeError(f"crossing capacity {value} exceeds limit 128")
    return value


def _block_tree(value):
    return jax.tree.map(
        lambda leaf: leaf.block_until_ready()
        if hasattr(leaf, "block_until_ready")
        else leaf,
        value,
    )


def _memory_analysis(compiled):
    value = compiled.memory_analysis()
    if value is None:
        return None
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "temp_size_in_bytes",
        "alias_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {name: int(getattr(value, name)) for name in names}


def _compile(function, sample):
    lower_started = time.perf_counter()
    lowered = jax.jit(function).lower(sample)
    lower_seconds = time.perf_counter() - lower_started
    compile_started = time.perf_counter()
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - compile_started
    return compiled, {
        "lower_seconds": lower_seconds,
        "compile_seconds": compile_seconds,
        "memory_analysis": _memory_analysis(compiled),
    }


def _gpu_info(physical_gpu):
    output = subprocess.check_output(
        (
            "nvidia-smi",
            f"--id={int(physical_gpu)}",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ),
        text=True,
    )
    name, total, used, utilization = (
        value.strip() for value in output.strip().split(",")
    )
    return {
        "physical_gpu": int(physical_gpu),
        "name": name,
        "total_memory_mib": float(total),
        "used_before_run_mib": float(used),
        "utilization_before_run_percent": float(utilization),
    }


class _GpuMemorySampler:
    def __init__(self, physical_gpu):
        self.physical_gpu = int(physical_gpu)
        self.stop_event = threading.Event()
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _read(self):
        output = subprocess.check_output(
            (
                "nvidia-smi",
                f"--id={self.physical_gpu}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ),
            text=True,
        )
        return float(output.strip().splitlines()[0])

    def _run(self):
        try:
            while not self.stop_event.is_set():
                self.samples.append(self._read())
                self.stop_event.wait(0.2)
            self.samples.append(self._read())
        except Exception as error:
            self.error = error

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("nvidia-smi memory sampler failed") from self.error
        return None if not self.samples else max(self.samples)


def _time_call(compiled, argument, physical_gpu):
    sampler = _GpuMemorySampler(physical_gpu)
    sampler.start()
    started = time.perf_counter()
    try:
        value = _block_tree(compiled(argument))
    finally:
        seconds = time.perf_counter() - started
        peak_mib = sampler.stop()
    return value, seconds, peak_mib


def _base_record(value):
    (loss_aux, gradient_device) = value
    loss_device, aux_device = loss_aux
    loss, aux, gradient = jax.device_get(
        (loss_device, aux_device, gradient_device)
    )
    process, fired, written, overflow, maximum, invalid, ordering = aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    gradient = np.asarray(gradient, dtype=np.float64)
    return {
        "loss": float(np.asarray(loss)),
        "process": np.asarray(process, dtype=np.float64),
        "gradient": gradient,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "fired": fired,
        "written": written,
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(maximum)),
        "invalid_times": int(np.asarray(invalid)),
        "ordering_errors": int(np.asarray(ordering)),
    }


def _diagnostic_record(value):
    loss_device, aux_device = value
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        overflow,
        maximum,
        invalid,
        ordering,
        diagnostics,
    ) = aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    diagnostics = jax.tree.map(np.asarray, diagnostics)
    return {
        "loss": float(np.asarray(loss)),
        "process": np.asarray(process, dtype=np.float64),
        "fired": fired,
        "written": written,
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(maximum)),
        "invalid_times": int(np.asarray(invalid)),
        "ordering_errors": int(np.asarray(ordering)),
        "diagnostics": diagnostics,
    }


def _event_record_valid(record, require_gradient=False):
    diagnostics = record.get("diagnostics")
    valid = bool(
        np.isfinite(record["loss"])
        and np.all(np.isfinite(record["process"]))
        and record["overflow"] == 0
        and record["invalid_times"] == 0
        and record["ordering_errors"] == 0
        and record["fired_count"] == record["written_count"]
        and np.array_equal(record["fired"], record["written"])
    )
    if require_gradient:
        valid = bool(
            valid
            and np.all(np.isfinite(record["gradient"]))
            and record["gradient_norm"] > 1.0e-12
        )
    if diagnostics is not None:
        fired_ids = np.flatnonzero(record["fired"])
        final_captured = np.asarray(diagnostics["final_captured"], dtype=bool)
        ranks = np.asarray(diagnostics["fire_rank"], dtype=np.int64)
        fractions = np.asarray(diagnostics["fire_fraction"], dtype=np.float64)
        fired_ranks = ranks[fired_ids]
        valid = bool(
            valid
            and not np.any(final_captured & record["fired"])
            and np.all(fired_ranks >= 0)
            and np.unique(fired_ranks).size == fired_ids.size
            and np.all(np.isfinite(fractions[fired_ids]))
            and np.all(np.asarray(diagnostics["fire_armed"])[fired_ids])
            and not np.any(
                np.asarray(diagnostics["fire_prior_captured"])[fired_ids]
            )
            and np.all(np.asarray(diagnostics["fire_qpass"])[fired_ids])
        )
    return valid


def _diagnostic_summary(record):
    diagnostics = record["diagnostics"]
    return {
        "loss": record["loss"],
        "process": record["process"].tolist(),
        "fired_count": record["fired_count"],
        "written_count": record["written_count"],
        "overflow": record["overflow"],
        "max_crossings": record["max_crossings"],
        "invalid_times": record["invalid_times"],
        "ordering_errors": record["ordering_errors"],
        "final_armed_count": int(
            np.count_nonzero(diagnostics["final_armed"])
        ),
        "final_captured_count": int(
            np.count_nonzero(diagnostics["final_captured"])
        ),
        "fired_captured_overlap": int(
            np.count_nonzero(
                record["fired"]
                & np.asarray(diagnostics["final_captured"], dtype=bool)
            )
        ),
        "valid": _event_record_valid(record),
    }


def _forward_comparison(reference, production):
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
    reference_diagnostics = reference["diagnostics"]
    production_diagnostics = production["diagnostics"]
    final_eta_difference = (
        np.asarray(production_diagnostics["final_eta_xz"], dtype=np.float64)
        - np.asarray(reference_diagnostics["final_eta_xz"], dtype=np.float64)
    )
    checks = {
        "loss_close": bool(
            np.isclose(
                production["loss"],
                reference["loss"],
                rtol=LOSS_RTOL,
                atol=LOSS_ATOL,
            )
        ),
        "process_close": bool(
            np.allclose(
                production["process"],
                reference["process"],
                rtol=LOSS_RTOL,
                atol=LOSS_ATOL,
            )
        ),
        "fired_exact": bool(
            np.array_equal(production["fired"], reference["fired"])
        ),
        "written_exact": bool(
            np.array_equal(production["written"], reference["written"])
        ),
        "lifecycle_exact": bool(
            all(
                np.array_equal(
                    production_diagnostics[key], reference_diagnostics[key]
                )
                for key in exact_keys
            )
        ),
        "firing_times_close": bool(
            all(
                np.allclose(
                    production_diagnostics[key],
                    reference_diagnostics[key],
                    rtol=LOSS_RTOL,
                    atol=LOSS_ATOL,
                    equal_nan=True,
                )
                for key in time_keys
            )
        ),
        "final_eta_max_abs_error": float(
            np.max(np.abs(final_eta_difference))
        ),
        "final_eta_l2_error": float(np.linalg.norm(final_eta_difference)),
    }
    checks["passed"] = bool(
        checks["loss_close"]
        and checks["process_close"]
        and checks["fired_exact"]
        and checks["written_exact"]
        and checks["lifecycle_exact"]
        and checks["firing_times_close"]
        and checks["final_eta_max_abs_error"] <= LOSS_ATOL
        and _event_record_valid(reference)
        and _event_record_valid(production)
    )
    return checks


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    q0_source = _load_json(arguments.mismatch_summary)
    q0 = np.asarray(q0_source["current"]["q"], dtype=np.float64)
    q3 = _load_q3(arguments.adam_trajectory)
    c1 = _load_json(arguments.c1_report)
    expected_q3_loss = float(c1["full"]["custom"]["result"]["scalar"])
    expected_q3_gradient = np.asarray(
        c1["full"]["custom"]["result"]["gradient"], dtype=np.float64
    )
    expected_q3_fired = int(
        c1["full"]["custom"]["result"]["fired_count"]
    )
    if not np.allclose(q3, np.asarray(c1["q3"]), rtol=0.0, atol=1.0e-12):
        raise RuntimeError("C1 q3 and corrected Adam q3 differ")

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )

    q0_device = jnp.asarray(q0, dtype=jnp.float32)
    q3_device = jnp.asarray(q3, dtype=jnp.float32)
    preflight = jax.jit(make_crossing_preflight(problem)).lower(
        q0_device
    ).compile()
    observed_crossings = int(np.asarray(jax.device_get(preflight(q0_device))))
    capacity = _capacity(observed_crossings)

    reference_diagnostic = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        pf_integrator="baseline",
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    production_diagnostic = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    production = make_continuous_hard_forward(
        problem, target, scales, capacity
    )
    value_and_grad = jax.value_and_grad(production, has_aux=True)

    reference_compiled, reference_compile = _compile(
        reference_diagnostic, q3_device
    )
    production_forward_compiled, forward_compile = _compile(
        production_diagnostic, q3_device
    )
    value_and_grad_compiled, gradient_compile = _compile(
        value_and_grad, q3_device
    )

    reference_q3 = _diagnostic_record(
        _block_tree(reference_compiled(q3_device))
    )
    production_q3 = _diagnostic_record(
        _block_tree(production_forward_compiled(q3_device))
    )
    forward_comparison = _forward_comparison(reference_q3, production_q3)

    _block_tree(value_and_grad_compiled(q3_device))
    q3_timed_value, q3_gradient_seconds, q3_gradient_peak = _time_call(
        value_and_grad_compiled, q3_device, arguments.physical_gpu
    )
    q3_gradient = _base_record(q3_timed_value)
    q3_gradient_difference = q3_gradient["gradient"] - expected_q3_gradient
    expected_q3_gradient_norm = float(np.linalg.norm(expected_q3_gradient))
    q3_gradient_relative_l2_error = float(
        np.linalg.norm(q3_gradient_difference) / expected_q3_gradient_norm
    )
    q3_gradient_norm_relative_error = float(
        abs(q3_gradient["gradient_norm"] - expected_q3_gradient_norm)
        / expected_q3_gradient_norm
    )
    q3_gradient_cosine = float(
        np.dot(q3_gradient["gradient"], expected_q3_gradient)
        / (q3_gradient["gradient_norm"] * expected_q3_gradient_norm)
    )
    q3_gradient_close = bool(
        np.array_equal(
            np.signbit(q3_gradient["gradient"]),
            np.signbit(expected_q3_gradient),
        )
        and q3_gradient_relative_l2_error
        <= C1_GRADIENT_RELATIVE_L2_TOLERANCE
        and q3_gradient_norm_relative_error
        <= C1_GRADIENT_NORM_RELATIVE_TOLERANCE
        and q3_gradient_cosine >= C1_GRADIENT_COSINE_TOLERANCE
    )
    q3_gate = bool(
        forward_comparison["passed"]
        and np.isclose(
            q3_gradient["loss"],
            expected_q3_loss,
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        )
        and q3_gradient_close
        and q3_gradient["fired_count"] == expected_q3_fired
        and q3_gradient["written_count"] == expected_q3_fired
        and _event_record_valid(q3_gradient, require_gradient=True)
    )

    gpu = _gpu_info(arguments.physical_gpu)
    report = {
        "scope": "production_pf_custom_vjp_and_five_step_large_lr_adam",
        "learning_rate": LEARNING_RATE,
        "learning_rate_source": LARGE_LR_SOURCE,
        "adam": {"beta1": BETA1, "beta2": BETA2, "updates": N_UPDATES},
        "q0_exact_source": q0.tolist(),
        "q0_runtime_float32": np.asarray(q0_device, dtype=np.float64).tolist(),
        "q3": q3.tolist(),
        "capacity": capacity,
        "preflight_max_crossings": observed_crossings,
        "gpu": gpu,
        "compile": {
            "reference_forward": reference_compile,
            "production_forward": forward_compile,
            "production_value_and_grad": gradient_compile,
        },
        "q3_production_gate": {
            "passed": q3_gate,
            "expected_loss": expected_q3_loss,
            "actual_loss": q3_gradient["loss"],
            "expected_gradient": expected_q3_gradient.tolist(),
            "actual_gradient": q3_gradient["gradient"].tolist(),
            "gradient_norm": q3_gradient["gradient_norm"],
            "gradient_relative_l2_error": q3_gradient_relative_l2_error,
            "gradient_norm_relative_error": q3_gradient_norm_relative_error,
            "gradient_cosine": q3_gradient_cosine,
            "gradient_cross_host_float32_tolerances": {
                "relative_l2": C1_GRADIENT_RELATIVE_L2_TOLERANCE,
                "norm_relative": C1_GRADIENT_NORM_RELATIVE_TOLERANCE,
                "cosine": C1_GRADIENT_COSINE_TOLERANCE,
            },
            "fired_count": q3_gradient["fired_count"],
            "written_count": q3_gradient["written_count"],
            "value_and_grad_seconds": q3_gradient_seconds,
            "peak_gpu_memory_mib": q3_gradient_peak,
            "reference_forward": _diagnostic_summary(reference_q3),
            "production_forward": _diagnostic_summary(production_q3),
            "reference_vs_production": forward_comparison,
        },
        "iterations": [],
        "completed_updates": 0,
        "stop_reason": None,
        "passed": False,
    }
    report_path = reports / "summary.json"
    if not q3_gate:
        report["stop_reason"] = "q3_production_gate_failed"
        _write_json(report_path, report)
        raise RuntimeError("q3 production custom-VJP gate failed")

    optimizer = optax.adam(LEARNING_RATE, b1=BETA1, b2=BETA2)
    q_device = q0_device
    optimizer_state = optimizer.init(q_device)
    csv_rows = []
    previous_candidate_loss = None
    gradient_times = []
    forward_times = []
    peak_samples = [q3_gradient_peak]
    stop_reason = "completed_5_updates"

    for iteration in range(1, N_UPDATES + 1):
        gradient_value, gradient_seconds, gradient_peak = _time_call(
            value_and_grad_compiled, q_device, arguments.physical_gpu
        )
        source = _base_record(gradient_value)
        gradient_times.append(gradient_seconds)
        peak_samples.append(gradient_peak)
        if not _event_record_valid(source, require_gradient=True):
            stop_reason = "invalid_source_value_or_gradient"
            break
        source_matches_previous = bool(
            previous_candidate_loss is None
            or np.isclose(
                source["loss"],
                previous_candidate_loss,
                rtol=LOSS_RTOL,
                atol=LOSS_ATOL,
            )
        )
        if not source_matches_previous:
            stop_reason = "source_does_not_match_previous_hard_candidate"
            break

        gradient_device = gradient_value[1]
        updates, optimizer_state = optimizer.update(
            gradient_device,
            optimizer_state,
            q_device,
        )
        candidate_q = optax.apply_updates(q_device, updates)
        candidate_value, forward_seconds, forward_peak = _time_call(
            production_forward_compiled,
            candidate_q,
            arguments.physical_gpu,
        )
        candidate = _diagnostic_record(candidate_value)
        forward_times.append(forward_seconds)
        peak_samples.append(forward_peak)
        candidate_valid = _event_record_valid(candidate)

        source_q_host = np.asarray(jax.device_get(q_device), dtype=np.float64)
        candidate_q_host = np.asarray(
            jax.device_get(candidate_q), dtype=np.float64
        )
        row = {
            "iteration": iteration,
            "source_q_logP": float(source_q_host[0]),
            "source_q_logv": float(source_q_host[1]),
            "source_P": float(source["process"][0]),
            "source_v": float(source["process"][1]),
            "proposal_loss": source["loss"],
            "gradient_logP": float(source["gradient"][0]),
            "gradient_logv": float(source["gradient"][1]),
            "gradient_norm": source["gradient_norm"],
            "candidate_q_logP": float(candidate_q_host[0]),
            "candidate_q_logv": float(candidate_q_host[1]),
            "candidate_P": float(candidate["process"][0]),
            "candidate_v": float(candidate["process"][1]),
            "hard_forward_candidate_loss": candidate["loss"],
            "hard_loss_delta": candidate["loss"] - source["loss"],
            "source_fired": source["fired_count"],
            "source_written": source["written_count"],
            "candidate_fired": candidate["fired_count"],
            "candidate_written": candidate["written_count"],
            "value_and_grad_seconds": gradient_seconds,
            "hard_forward_seconds": forward_seconds,
        }
        csv_rows.append(row)
        iteration_report = {
            **row,
            "source_matches_previous_hard_candidate": source_matches_previous,
            "candidate_event_lifecycle": _diagnostic_summary(candidate),
            "candidate_valid": candidate_valid,
            "gradient_peak_gpu_memory_mib": gradient_peak,
            "hard_forward_peak_gpu_memory_mib": forward_peak,
        }
        report["iterations"].append(iteration_report)
        print(json.dumps({"event": "iteration", **row}), flush=True)
        if not candidate_valid or not np.all(np.isfinite(candidate_q_host)):
            stop_reason = "invalid_hard_forward_candidate"
            break

        q_device = candidate_q
        previous_candidate_loss = candidate["loss"]
        report["completed_updates"] = iteration

    with (
        reports / "continuous_time_custom_vjp_adam_5step.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)

    finite_peaks = [value for value in peak_samples if value is not None]
    hard_losses = [
        row["hard_forward_candidate_loss"] for row in csv_rows
    ]
    report["stop_reason"] = stop_reason
    report["passed"] = bool(
        q3_gate
        and report["completed_updates"] == N_UPDATES
        and stop_reason == "completed_5_updates"
    )
    report["timing"] = {
        "value_and_grad_samples_seconds": gradient_times,
        "value_and_grad_first_seconds": (
            None if not gradient_times else gradient_times[0]
        ),
        "value_and_grad_iterations_2_to_5_median_seconds": (
            None
            if len(gradient_times) < 2
            else float(np.median(gradient_times[1:]))
        ),
        "hard_forward_samples_seconds": forward_times,
        "hard_forward_median_seconds": (
            None if not forward_times else float(np.median(forward_times))
        ),
    }
    report["peak_gpu_memory_mib"] = (
        None if not finite_peaks else max(finite_peaks)
    )
    report["oom"] = False
    report["hard_forward_loss_trajectory"] = hard_losses
    report["hard_forward_loss_range"] = (
        None
        if not hard_losses
        else float(max(hard_losses) - min(hard_losses))
    )
    _write_json(report_path, report)
    print(
        json.dumps(
            {
                "event": "complete",
                "passed": report["passed"],
                "completed_updates": report["completed_updates"],
                "stop_reason": stop_reason,
            }
        ),
        flush=True,
    )
    if not report["passed"]:
        raise RuntimeError(f"five-step smoke failed: {stop_reason}")


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--mismatch-summary", type=Path, required=True)
    value.add_argument("--adam-trajectory", type=Path, required=True)
    value.add_argument("--c1-report", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
