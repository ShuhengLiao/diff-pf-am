"""Attribute corrected continuous-time reverse-mode cost at Adam update 3."""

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

from src.pf.ss316l_design.roi_vgg_design import (
    BOUNDARY_BETA,
    _two_level_remat_scan,
    configure_vgg_target,
    roi_soft_boundary,
    xz_center_slice,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
)
from src.pf.vgg_design import vgg_bridge


SOURCE_UPDATE = 3
EXPECTED_Q3 = np.asarray(
    (-0.21091662347316742, 0.20066377520561218), dtype=np.float64
)
EXPECTED_FIRED = 202
P1_DEVIATION_LIMIT = 0.10
SCIENTIFIC_BASELINE_COMMIT = "becb056cba404da41e64ff011cc980887362a4d8"


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_q3(trajectory_path, summary_path):
    record = None
    with Path(trajectory_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["update"]) == SOURCE_UPDATE:
                record = row
                break
    if record is None:
        raise RuntimeError("corrected Adam trajectory lacks update 3")
    q = np.asarray(
        (float(record["q_logP"]), float(record["q_logv"])),
        dtype=np.float64,
    )
    if not np.array_equal(q, EXPECTED_Q3):
        raise RuntimeError("corrected Adam q3 changed")
    summary = _load_json(summary_path)
    if int(summary["best_update"]) != SOURCE_UPDATE:
        raise RuntimeError("corrected Adam best update is not 3")
    if not np.array_equal(q, np.asarray(summary["best_q"], dtype=np.float64)):
        raise RuntimeError("trajectory q3 and summary best q differ")
    return {
        "q": q,
        "loss": float(record["continuous_hard_loss"]),
        "fired": int(record["fired_events"]),
        "capacity": int(summary["capacity"]),
    }


def _block_tree(value):
    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return value


def _compiled_memory(compiled):
    statistics = compiled.memory_analysis()
    if statistics is None:
        return None
    names = (
        "generated_code_size_in_bytes",
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_generated_code_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_alias_size_in_bytes",
        "host_temp_size_in_bytes",
    )
    return {
        name: None
        if getattr(statistics, name, None) is None
        else int(getattr(statistics, name))
        for name in names
    }


def _compile(function, sample):
    lowered_start = time.perf_counter()
    lowered = jax.jit(function).lower(sample)
    lower_seconds = time.perf_counter() - lowered_start
    compile_start = time.perf_counter()
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - compile_start
    return compiled, {
        "lower_seconds": lower_seconds,
        "compile_seconds": compile_seconds,
        "memory_analysis": _compiled_memory(compiled),
    }


class _GpuMemorySampler:
    def __init__(self, physical_gpu):
        self.physical_gpu = int(physical_gpu)
        self.stop_event = threading.Event()
        self.samples_mib = []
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
                self.samples_mib.append(self._read())
                self.stop_event.wait(0.2)
            self.samples_mib.append(self._read())
        except Exception as error:  # thread errors must be returned to the caller
            self.error = error

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        if self.error is not None:
            raise RuntimeError("nvidia-smi memory sampler failed") from self.error
        return None if not self.samples_mib else max(self.samples_mib)


def _time_call(compiled, argument, physical_gpu=None):
    sampler = (
        None
        if physical_gpu is None
        else _GpuMemorySampler(physical_gpu)
    )
    if sampler is not None:
        sampler.start()
    started = time.perf_counter()
    try:
        value = _block_tree(compiled(argument))
    finally:
        elapsed = time.perf_counter() - started
        peak_mib = None if sampler is None else sampler.stop()
    return value, elapsed, peak_mib


def _warm_up(compiled, argument):
    started = time.perf_counter()
    value = _block_tree(compiled(argument))
    return value, time.perf_counter() - started


def _gradient_summary(gradient):
    array = np.asarray(jax.device_get(gradient), dtype=np.float64)
    return {
        "shape": list(array.shape),
        "finite": bool(np.all(np.isfinite(array))),
        "norm": float(np.linalg.norm(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
        "components": array.tolist() if array.size <= 16 else None,
    }


def _full_result(value, expected_loss, expected_fired):
    (loss_aux, gradient) = value
    loss, aux = loss_aux
    host_loss, host_aux = jax.device_get((loss, aux))
    process, fired, written, overflow, max_cross, invalid, ordering = host_aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    result = {
        "scalar": float(np.asarray(host_loss)),
        "process": np.asarray(process, dtype=np.float64).tolist(),
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(max_cross)),
        "invalid_times": int(np.asarray(invalid)),
        "ordering_errors": int(np.asarray(ordering)),
        "gradient": _gradient_summary(gradient),
    }
    result["validation"] = {
        "loss_matches_trajectory": bool(
            np.isclose(result["scalar"], expected_loss, rtol=1.0e-6, atol=1.0e-6)
        ),
        "fired_count_matches": result["fired_count"] == expected_fired,
        "fired_written_closed": bool(np.array_equal(fired, written)),
        "finite": bool(
            np.isfinite(result["scalar"])
            and result["gradient"]["finite"]
        ),
        "event_state_valid": bool(
            result["overflow"] == 0
            and result["invalid_times"] == 0
            and result["ordering_errors"] == 0
        ),
    }
    return result


def _simple_result(value):
    scalar, gradient = value
    scalar_host = float(np.asarray(jax.device_get(scalar)))
    return {
        "scalar": scalar_host,
        "gradient": _gradient_summary(gradient),
        "finite": bool(
            np.isfinite(scalar_host)
            and _gradient_summary(gradient)["finite"]
        ),
    }


def _make_vgg_only(target, scale):
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    vgg_scale = jnp.asarray(scale, dtype=jnp.float32)

    def objective(eta_xz):
        boundary = roi_soft_boundary(
            eta_xz,
            fixed_roi,
            bounding_box,
            beta=BOUNDARY_BETA,
        )
        raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        return raw / vgg_scale

    return objective


def _make_thermal_only(problem):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    temperature = problem["temperature_for_process"]

    def objective(q):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        initial = jnp.reshape(temperature(0, process), (-1,))
        maximum_xz = xz_center_slice(initial, shape)

        def one_step(maximum, step_id):
            current = jnp.reshape(
                temperature(step_id + 1, process), (-1,)
            )
            return jnp.maximum(maximum, xz_center_slice(current, shape))

        final = _two_level_remat_scan(
            one_step,
            maximum_xz,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        return jnp.mean(final)

    return objective


def _physics_snapshot(result, unused_target, unused_scales):
    del unused_target, unused_scales
    return {"L_ref": jnp.mean(result["eta_xz"] ** 2)}


def _benchmark_case(
    name,
    value_and_grad,
    argument,
    repeats,
    *,
    physical_gpu=None,
    summarize=_simple_result,
):
    print(json.dumps({"event": "compile_start", "case": name}), flush=True)
    compiled, compilation = _compile(value_and_grad, argument)
    print(json.dumps({"event": "warmup_start", "case": name}), flush=True)
    warm_value, warm_seconds = _warm_up(compiled, argument)
    samples = []
    peaks = []
    last_value = warm_value
    for index in range(repeats):
        print(
            json.dumps(
                {"event": "timed_start", "case": name, "sample": index}
            ),
            flush=True,
        )
        last_value, elapsed, peak_mib = _time_call(
            compiled, argument, physical_gpu=physical_gpu
        )
        samples.append(elapsed)
        if peak_mib is not None:
            peaks.append(peak_mib)
        print(
            json.dumps(
                {
                    "event": "timed_complete",
                    "case": name,
                    "sample": index,
                    "seconds": elapsed,
                    "peak_gpu_memory_mib": peak_mib,
                }
            ),
            flush=True,
        )
    record = {
        **compilation,
        "warmup_seconds": warm_seconds,
        "timed_samples_seconds": samples,
        "median_seconds": float(np.median(samples)),
        "peak_gpu_memory_mib_samples": peaks,
        "peak_gpu_memory_mib": None if not peaks else max(peaks),
        "result": summarize(last_value),
    }
    return record, compiled


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    source = _load_q3(arguments.adam_trajectory, arguments.adam_summary)
    if source["fired"] != EXPECTED_FIRED:
        raise RuntimeError("corrected Adam q3 fired count changed")
    p1 = _load_json(arguments.p1_report)
    p1_median = float(
        p1["timing"]["baseline_value_and_grad_median_seconds"]
    )
    q_device = jnp.asarray(source["q"], dtype=jnp.float32)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )

    full_forward = make_continuous_hard_forward(
        problem, target, scales, source["capacity"]
    )
    full_vg = jax.value_and_grad(full_forward, has_aux=True)
    full_summarize = lambda value: _full_result(
        value, source["loss"], source["fired"]
    )
    full, full_compiled = _benchmark_case(
        "full",
        full_vg,
        q_device,
        1,
        physical_gpu=arguments.physical_gpu,
        summarize=full_summarize,
    )
    full_deviation = abs(full["median_seconds"] - p1_median) / p1_median
    p1_comparable = bool(full_deviation <= P1_DEVIATION_LIMIT)

    diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        return_event_diagnostics=True,
        return_final_fields=True,
    )
    diagnostic_compiled, diagnostic_compilation = _compile(
        diagnostic_forward, q_device
    )
    diagnostic_value, diagnostic_seconds = _warm_up(
        diagnostic_compiled, q_device
    )
    _, diagnostic_aux = jax.device_get(diagnostic_value)
    diagnostics = diagnostic_aux[-1]
    eta_xz = jnp.asarray(diagnostics["final_eta_xz"])
    if int(np.count_nonzero(np.asarray(diagnostic_aux[1], dtype=bool))) != EXPECTED_FIRED:
        raise RuntimeError("diagnostic q3 fired count changed")

    vgg_only = jax.value_and_grad(
        _make_vgg_only(target, scales["vgg"])
    )
    vgg, vgg_compiled = _benchmark_case(
        "renderer_vgg_only", vgg_only, eta_xz, 2
    )

    thermal_only = jax.value_and_grad(_make_thermal_only(problem))
    thermal, thermal_compiled = _benchmark_case(
        "thermal_only", thermal_only, q_device, 2
    )

    physics_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        source["capacity"],
        loss_snapshot_fn=_physics_snapshot,
    )
    physics_vg = jax.value_and_grad(physics_forward, has_aux=True)
    physics, physics_compiled = _benchmark_case(
        "continuous_pf_physics",
        physics_vg,
        q_device,
        2,
        physical_gpu=arguments.physical_gpu,
        summarize=lambda value: _full_result(
            value,
            float(np.asarray(jax.device_get(value[0][0]))),
            source["fired"],
        ),
    )

    del (
        full_compiled,
        diagnostic_compiled,
        vgg_compiled,
        thermal_compiled,
        physics_compiled,
    )

    cases = {
        "full": full,
        "renderer_vgg_only": vgg,
        "thermal_only": thermal,
        "continuous_pf_physics": physics,
    }
    ranking = sorted(
        (
            {"case": name, "median_seconds": record["median_seconds"]}
            for name, record in cases.items()
        ),
        key=lambda item: item["median_seconds"],
        reverse=True,
    )
    report = {
        "scope": "independent_reverse_mode_cost_order_of_magnitude",
        "scientific_baseline_commit": SCIENTIFIC_BASELINE_COMMIT,
        "q3": source["q"].tolist(),
        "capacity": source["capacity"],
        "p1_reference": {
            "baseline_value_and_grad_median_seconds": p1_median,
            "current_full_seconds": full["median_seconds"],
            "relative_deviation": full_deviation,
            "allowed_relative_deviation": P1_DEVIATION_LIMIT,
            "p1_exact_ratio_comparison_valid": p1_comparable,
            "interpretation": (
                "cross_run_exact_ratios_allowed"
                if p1_comparable
                else "use_current_full_as_same_run_order_of_magnitude_reference"
            ),
        },
        "diagnostic_eta_forward": {
            **diagnostic_compilation,
            "warmup_seconds": diagnostic_seconds,
            "eta_xz_shape": list(np.asarray(diagnostics["final_eta_xz"]).shape),
        },
        "cases": cases,
        "ranking_by_median_seconds": ranking,
        "remat_audit": {
            "production_steps": POC_N_STEPS,
            "scheme": "two_level_remat_scan",
            "chunk_steps": POC_REMAT_CHUNK_STEPS,
            "step_checkpoint": True,
            "chunk_checkpoint": True,
            "prevent_cse": True,
            "outer_state_offload": False,
            "event_loop": "jax.lax.fori_loop_without_separate_checkpoint",
            "fractional_allen_cahn_substeps": 4,
            "fractional_loop": "jax.lax.fori_loop_without_separate_checkpoint",
            "thermal_location": "inside_rematerialized_production_step",
        },
        "interpretation_contract": {
            "independent_graphs_not_additive": True,
            "strict_subtractive_cost_attribution_allowed": False,
            "ranking_is_order_of_magnitude_only": True,
        },
    }
    all_finite = all(
        record["result"].get("finite", record["result"]["gradient"]["finite"])
        for record in cases.values()
    )
    full_valid = all(full["result"]["validation"].values())
    physics_valid = all(physics["result"]["validation"].values())
    report["validation"] = {
        "all_case_results_finite": bool(all_finite),
        "full_state_valid": bool(full_valid),
        "physics_state_valid": bool(physics_valid),
        "passed": bool(all_finite and full_valid and physics_valid),
    }
    if not report["validation"]["passed"]:
        raise RuntimeError("P2 backward breakdown validation failed")
    _write_json(reports / "continuous_time_backward_breakdown.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "p1_exact_ratio_comparison_valid": p1_comparable,
                "ranking": ranking,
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
    value.add_argument("--p1-report", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
