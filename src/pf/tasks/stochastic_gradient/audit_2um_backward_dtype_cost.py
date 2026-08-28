"""Audit FP32/FP64 cost in fixed 2 um hard-V2 320-step probes."""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_custom_vjp_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    _rematerialized_scan,
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.state import initialize_hard_state
from src.pf.ss316l_design import roi_vgg_design as thermal_model
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_lr003_30step_2um as production,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_50step_5um as common,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
)


FIXED_Q = np.asarray((-0.03, -0.03), dtype=np.float32)
DEFAULT_STEPS = 320
REMAT_CHUNK_STEPS = 320
CAPACITY = 16
Q_OCC_MAX = 0.1
STEADY_REPEATS = 3
HISTORICAL_FULL_LOSS = 2.007411241531372
HISTORICAL_FULL_GRADIENT = np.asarray(
    (-100.87335205078125, 155.92074584960938), dtype=np.float64
)
HISTORICAL_FULL_FIRED = 215
HISTORICAL_FULL_BLOCKED = 471


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _block_tree(value):
    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _gpu_used_mib(physical_gpu):
    output = subprocess.check_output(
        (
            "nvidia-smi",
            f"--id={int(physical_gpu)}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ),
        text=True,
    )
    return float(output.strip().splitlines()[0])


def _timed(compiled, arguments, physical_gpu):
    samples = []
    stop = threading.Event()
    if physical_gpu is not None:
        samples.append(_gpu_used_mib(physical_gpu))

        def sample():
            while not stop.wait(1.0):
                samples.append(_gpu_used_mib(physical_gpu))

        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
    else:
        worker = None
    started = time.perf_counter()
    try:
        result = compiled(*arguments)
        _block_tree(result)
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        if worker is not None:
            worker.join()
            samples.append(_gpu_used_mib(physical_gpu))
    return result, elapsed, (max(samples) if samples else None), samples


def _timing_summary(values):
    numbers = [float(value) for value in values]
    return {
        "samples_seconds": numbers,
        "median_seconds": float(statistics.median(numbers)),
        "minimum_seconds": min(numbers),
        "maximum_seconds": max(numbers),
        "range_seconds": max(numbers) - min(numbers),
    }


def _hlo_summary(lowered):
    text = str(lowered.compiler_ir(dialect="stablehlo"))
    keywords = (
        "stablehlo.dot_general",
        "stablehlo.exponential",
        "stablehlo.sqrt",
        "stablehlo.transpose",
        "pf_primal",
        "pf_reverse",
        "pf_checkpoint_scan",
    )
    selected = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(keyword in stripped for keyword in keywords):
            selected.append(stripped)
        if len(selected) == 240:
            break
    return {
        "selected_line_count": len(selected),
        "selected_lines": selected,
        "f32_tensor_mentions": len(re.findall(r"tensor<[^>]*f32", text)),
        "f64_tensor_mentions": len(re.findall(r"tensor<[^>]*f64", text)),
        "dot_general_count": text.count("stablehlo.dot_general"),
        "exponential_count": text.count("stablehlo.exponential"),
        "transpose_count": text.count("stablehlo.transpose"),
    }


def _compile_and_measure(name, function, arguments, physical_gpu):
    lowered_started = time.perf_counter()
    lowered = jax.jit(function).lower(*arguments)
    lowering_seconds = time.perf_counter() - lowered_started
    hlo = _hlo_summary(lowered)
    compile_started = time.perf_counter()
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - compile_started
    warm_result, warm_seconds, warm_peak, warm_samples = _timed(
        compiled, arguments, physical_gpu
    )
    steady_seconds = []
    steady_peaks = []
    steady_memory_samples = []
    last_result = warm_result
    for _ in range(STEADY_REPEATS):
        last_result, elapsed, peak, samples = _timed(
            compiled, arguments, physical_gpu
        )
        steady_seconds.append(elapsed)
        steady_peaks.append(peak)
        steady_memory_samples.append(samples)
    return last_result, {
        "name": name,
        "lowering_seconds": lowering_seconds,
        "compile_seconds": compile_seconds,
        "warmup_seconds": warm_seconds,
        "warmup_peak_memory_mib": warm_peak,
        "warmup_memory_samples_mib": warm_samples,
        "steady": _timing_summary(steady_seconds),
        "steady_peak_memory_mib": (
            max(value for value in steady_peaks if value is not None)
            if any(value is not None for value in steady_peaks)
            else None
        ),
        "steady_memory_samples_mib": steady_memory_samples,
        "hlo": hlo,
    }


def _write_memory_csv(path, timings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("operation", "call", "sample_index", "memory_used_mib"),
        )
        writer.writeheader()
        for operation, report in timings.items():
            for index, value in enumerate(report["warmup_memory_samples_mib"]):
                writer.writerow(
                    {
                        "operation": operation,
                        "call": "warmup",
                        "sample_index": index,
                        "memory_used_mib": value,
                    }
                )
            for repeat, samples in enumerate(
                report["steady_memory_samples_mib"], start=1
            ):
                for index, value in enumerate(samples):
                    writer.writerow(
                        {
                            "operation": operation,
                            "call": f"steady_{repeat}",
                            "sample_index": index,
                            "memory_used_mib": value,
                        }
                    )


def _array_record(value, *, provenance):
    array = np.asarray(jax.device_get(value))
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "provenance": provenance,
    }


def _load_fixed_q(checkpoint):
    if checkpoint is None:
        return FIXED_Q.copy()
    with np.load(Path(checkpoint), allow_pickle=False) as archive:
        q = np.asarray(archive["q"], dtype=np.float32)
    if q.shape != (2,):
        raise RuntimeError("fixed checkpoint q must have shape (2,)")
    if not np.allclose(q, FIXED_Q, rtol=0.0, atol=1.0e-7):
        raise RuntimeError(f"checkpoint q changed: {q.tolist()}")
    return q


def _contract_report():
    expected = {
        "make_hard_v2_backward_forward": (
            "problem",
            "n_steps",
            "capacity",
            "backward_kind",
            "q_occ_max",
            "remat_chunk_steps",
            "remat_mode",
            "remat_inner_steps",
            "remat_chunks_per_block",
            "pf_integrator",
            "fixed_pf_parameters",
            "timing_diagnostic",
            "stop_pf_temperature_gradient",
            "triangular_delta",
        ),
        "_rematerialized_scan": (
            "step",
            "initial",
            "n_steps",
            "chunk_steps",
            "checkpoint_step",
        ),
        "make_differentiable_temperature": (
            "centroids",
            "integral_steps",
            "kernel",
            "shape_zyx",
        ),
    }
    functions = {
        "make_hard_v2_backward_forward": make_hard_v2_backward_forward,
        "_rematerialized_scan": _rematerialized_scan,
        "make_differentiable_temperature": (
            thermal_model.make_differentiable_temperature
        ),
    }
    observed = {}
    for name, function in functions.items():
        parameters = tuple(inspect.signature(function).parameters)
        observed[name] = list(parameters)
        if parameters != expected[name]:
            raise RuntimeError(
                f"{name} signature changed: expected {expected[name]}, got {parameters}"
            )
    return {"passed": True, "signatures": observed}


def _dtype_report(problem, q, *, loss, gradient):
    initial_eta = jnp.asarray(problem["initial_eta"])
    host_coordinates = np.asarray(problem["centroids"])
    device_coordinates = jnp.asarray(problem["centroids"])
    process = common.process_from_q(jnp.asarray(q, dtype=jnp.float32))
    temperature = problem["temperature_for_process"](0, process)
    thermal_dtype = temperature.dtype
    count = int(problem["thermal_integral_steps"])
    fractions = jnp.arange(count, dtype=device_coordinates.dtype)
    emission = fractions * jnp.asarray(1.0, dtype=device_coordinates.dtype)
    time_value = jnp.asarray(0, dtype=device_coordinates.dtype)
    lag = jnp.maximum(time_value - emission, 0.0)
    psi = 12.0 * thermal_model.THERMAL_DIFFUSIVITY_MM2_PER_S * lag
    kernel_sample = jnp.exp(
        -jnp.ones((2, count), dtype=device_coordinates.dtype)
    )
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    accepted = int(problem["bank"].accepted_count)
    site_temperature = jnp.asarray(
        jnp.reshape(temperature, (-1,)), dtype=initial_eta.dtype
    )[stencil.site_linear_indices[:accepted]]
    liquidus = jnp.asarray(
        problem["config"].nucleation.liquidus_temperature,
        dtype=initial_eta.dtype,
    )
    event_state = initialize_hard_state(site_temperature, liquidus)
    return {
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "environment_JAX_ENABLE_X64": os.environ.get("JAX_ENABLE_X64"),
        "q": _array_record(jnp.asarray(q), provenance="fixed checkpoint"),
        "process": _array_record(process, provenance="production process_from_q"),
        "host_coordinates": {
            "shape": list(host_coordinates.shape),
            "dtype": str(host_coordinates.dtype),
            "provenance": "problem centroids before device placement",
        },
        "device_coordinates": _array_record(
            device_coordinates, provenance="jnp.asarray(problem centroids)"
        ),
        "thermal": {
            "emission": _array_record(emission, provenance="dtype-equivalent diagnostic"),
            "time": _array_record(time_value, provenance="dtype-equivalent diagnostic"),
            "lag": _array_record(lag, provenance="dtype-equivalent diagnostic"),
            "psi": _array_record(psi, provenance="dtype-equivalent diagnostic"),
            "kernel_sample": _array_record(
                kernel_sample, provenance="dtype-equivalent diagnostic exponential"
            ),
            "temperature": _array_record(
                temperature, provenance="actual production thermal operator"
            ),
            "production_boundary_temperature": _array_record(
                jnp.asarray(temperature, dtype=initial_eta.dtype),
                provenance="explicit hard-V2 carry cast",
            ),
        },
        "phase_field": {
            "eta": _array_record(initial_eta, provenance="actual production initial_eta"),
            "coefficients": {
                "dtype": str(initial_eta.dtype),
                "provenance": "integrator explicitly casts parameters to eta.dtype",
            },
            "stencil_temporaries": {
                "dtype": str(initial_eta.dtype),
                "provenance": "Allen-Cahn RHS is constructed for eta dtype",
            },
            "cotangents": {
                "dtype": str(initial_eta.dtype),
                "provenance": "VJP cotangents match primal leaf dtype",
            },
        },
        "event": {
            "melt_peak_margin_K": _array_record(
                event_state.melt_peak_margin_K, provenance="actual initialized hard state"
            ),
            "resolved": _array_record(
                event_state.resolved, provenance="actual initialized hard state"
            ),
            "fired": _array_record(
                event_state.fired, provenance="actual initialized hard state"
            ),
            "site_indices": _array_record(
                stencil.site_linear_indices[:accepted], provenance="actual stencil"
            ),
            "step_and_counters": {
                "shape": [],
                "dtype": "int32",
                "provenance": "hard-V2 scan construction",
            },
        },
        "terminal": {
            "morphology_input": {
                "dtype": str(initial_eta.dtype),
                "provenance": "production terminal eta/XZ observation",
            },
            "vgg_input": {
                "dtype": "float32",
                "provenance": "production VGG bridge contract; not executed by chunk objective",
            },
            "chunk_loss": _array_record(loss, provenance="actual probe result"),
            "final_gradient": _array_record(
                gradient, provenance="actual probe value_and_grad result"
            ),
        },
        "thermal_operator_output_dtype": str(thermal_dtype),
    }


def _full_chunk_functions(problem, steps):
    parameters = problem["parameters"]
    forward = make_hard_v2_backward_forward(
        problem,
        n_steps=steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )

    def objective(q):
        result = forward(common.process_from_q(q), parameters)
        loss = jnp.mean(result["eta"] ** 2)
        auxiliary = {
            "fired": jnp.sum(result["state"].fired, dtype=jnp.int32),
            "blocked": jnp.sum(result["blocked"], dtype=jnp.int32),
            "exact_opportunities": result["exact_opportunity_count"],
            "guard_only_opportunities": result["guard_only_opportunity_count"],
            "overflow_count": result["overflow_count"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
        }
        return loss, auxiliary

    return objective, jax.value_and_grad(objective, has_aux=True)


def _temperature_history(problem, process, steps):
    temperature = problem["temperature_for_process"]
    eta_dtype = jnp.asarray(problem["initial_eta"]).dtype

    def generate():
        def one(step):
            return jnp.asarray(
                jnp.reshape(temperature(step, process), (-1,)),
                dtype=eta_dtype,
            )

        return jax.lax.map(
            one, jnp.arange(steps + 1, dtype=jnp.int32), batch_size=1
        )

    return jax.jit(generate)()


def _pf_only_functions(problem, steps):
    parameters = problem["parameters"]
    integrate = make_fractional_subcycled_ac_custom_vjp_integrator(
        problem["config"], problem["sphere_config"], parameters
    )

    def objective(initial_eta, temperatures):
        def one_step(eta, step_id):
            return integrate(
                eta,
                temperatures[step_id],
                temperatures[step_id + 1],
                parameters,
                jnp.asarray(0.0, dtype=eta.dtype),
                jnp.asarray(1.0, dtype=eta.dtype),
            )

        final_eta = _rematerialized_scan(
            one_step,
            initial_eta,
            steps,
            REMAT_CHUNK_STEPS,
            checkpoint_step=True,
        )
        return jnp.mean(final_eta**2)

    return objective, jax.value_and_grad(objective, argnums=(0, 1))


def _streaming_thermal_objective(temperature, steps, cell_count):
    def objective(process):
        initial = jnp.sum(temperature(0, process))

        def one_step(total, step_id):
            return total + jnp.sum(temperature(step_id + 1, process))

        total = _rematerialized_scan(
            one_step,
            initial,
            steps,
            REMAT_CHUNK_STEPS,
            checkpoint_step=True,
        )
        normalizer = jnp.asarray(
            (steps + 1) * cell_count, dtype=total.dtype
        )
        return total / normalizer

    return objective


def _result_summary(case, primal_result, gradient_result):
    if case == "full-chunk":
        primal_loss, primal_aux = primal_result
        (loss, auxiliary), gradient = gradient_result
        return {
            "primal_loss": float(jax.device_get(primal_loss)),
            "primal_auxiliary": {
                key: int(jax.device_get(value))
                if np.asarray(jax.device_get(value)).dtype != np.bool_
                else bool(jax.device_get(value))
                for key, value in primal_aux.items()
            },
            "loss": float(jax.device_get(loss)),
            "gradient": np.asarray(jax.device_get(gradient)).tolist(),
            "auxiliary": {
                key: int(jax.device_get(value))
                if np.asarray(jax.device_get(value)).dtype != np.bool_
                else bool(jax.device_get(value))
                for key, value in auxiliary.items()
            },
        }, loss, gradient
    if case == "pf-only":
        loss, (eta_cotangent, temperature_cotangent) = gradient_result
        return {
            "primal_loss": float(jax.device_get(primal_result)),
            "loss": float(jax.device_get(loss)),
            "initial_eta_cotangent_l2": float(
                jnp.linalg.norm(eta_cotangent)
            ),
            "temperature_history_cotangent_l2": float(
                jnp.linalg.norm(temperature_cotangent)
            ),
            "initial_eta_cotangent_shape": list(eta_cotangent.shape),
            "temperature_history_cotangent_shape": list(
                temperature_cotangent.shape
            ),
            "initial_eta_cotangent_dtype": str(eta_cotangent.dtype),
            "temperature_history_cotangent_dtype": str(
                temperature_cotangent.dtype
            ),
        }, loss, jnp.asarray((0.0, 0.0), dtype=jnp.float32)
    loss, gradient = gradient_result
    return {
        "primal_loss": float(jax.device_get(primal_result)),
        "loss": float(jax.device_get(loss)),
        "gradient": np.asarray(jax.device_get(gradient)).tolist(),
    }, loss, gradient


def _is_full_production_gradient(result):
    if not isinstance(result, tuple) or len(result) != 2:
        return False
    value, gradient = result
    if np.shape(gradient) != (2,) or not isinstance(value, tuple):
        return False
    return len(value) == 2 and isinstance(value[1], dict) and "style_loss" in value[1]


def _full_gradient_record(result, seconds, peak_mib, memory_samples):
    ((loss, auxiliary), gradient) = result
    gradient_host = np.asarray(jax.device_get(gradient), dtype=np.float64)
    fired = np.asarray(jax.device_get(auxiliary["fired"]), dtype=bool)
    blocked = np.asarray(jax.device_get(auxiliary["blocked"]), dtype=bool)
    return {
        "seconds": float(seconds),
        "peak_memory_mib": float(peak_mib),
        "memory_samples_mib": memory_samples,
        "loss": float(np.asarray(jax.device_get(loss))),
        "gradient": gradient_host.tolist(),
        "fired": int(np.count_nonzero(fired)),
        "blocked": int(np.count_nonzero(blocked)),
    }


def _write_full_run_memory_csv(path, calls):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("call", "sample_index", "memory_used_mib"),
        )
        writer.writeheader()
        for call in calls:
            for index, value in enumerate(call["memory_samples_mib"]):
                writer.writerow(
                    {
                        "call": call["kind"],
                        "sample_index": index,
                        "memory_used_mib": value,
                    }
                )


def run_full_fp32(arguments):
    if jax.config.jax_enable_x64:
        raise RuntimeError("full-run is the gated JAX_ENABLE_X64=0 diagnostic")
    output = Path(arguments.output_dir).resolve()
    reports = output / "full_run"
    reports.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(arguments.checkpoint).resolve()
    with np.load(checkpoint, allow_pickle=False) as archive:
        q = np.asarray(archive["q"], dtype=np.float32)
        stored_configuration = json.loads(
            str(archive["configuration_json"].item())
        )
    if not np.allclose(q, FIXED_Q, rtol=0.0, atol=1.0e-7):
        raise RuntimeError(f"checkpoint q changed: {q.tolist()}")

    common.REMAT_CHUNK_STEPS = REMAT_CHUNK_STEPS
    problem = production._build_problem()
    original_load_checkpoint = common.load_adam_checkpoint
    original_run_compiled = common._run_compiled

    def load_fixed_q_checkpoint(path, unused_configuration):
        restored = original_load_checkpoint(path, stored_configuration)
        if not np.allclose(
            np.asarray(restored["q"]), q, rtol=0.0, atol=1.0e-7
        ):
            raise RuntimeError("fixed q changed while loading checkpoint")
        return restored

    calls = []
    live_path = reports / "full_fp32_calls.json"

    def measured_run_compiled(compiled, argument):
        result, elapsed, peak_mib, samples = _timed(
            compiled, (argument,), arguments.physical_gpu
        )
        if _is_full_production_gradient(result) and not calls:
            calls.append(
                {
                    "kind": "first_warm",
                    **_full_gradient_record(result, elapsed, peak_mib, samples),
                }
            )
            _write_json(live_path, {"calls": calls})
            steady, steady_seconds, steady_peak, steady_samples = _timed(
                compiled, (argument,), arguments.physical_gpu
            )
            calls.append(
                {
                    "kind": "steady",
                    **_full_gradient_record(
                        steady, steady_seconds, steady_peak, steady_samples
                    ),
                }
            )
            _write_json(live_path, {"calls": calls})
            return steady, steady_seconds
        return result, elapsed

    common.load_adam_checkpoint = load_fixed_q_checkpoint
    common._run_compiled = measured_run_compiled
    try:
        pipeline_summary = common.run(
            output / "production_sanity",
            None,
            n_steps=production.N_STEPS,
            n_updates=production.N_UPDATES,
            learning_rate=production.LEARNING_RATE,
            artifact_prefix="diagnostic_fp32_two_level_320",
            task_name="Diagnostic FP32 2 um two-level/320 backward",
            snapshot_updates=(),
            boundary_beta=production.BOUNDARY_BETA,
            resume_from=checkpoint,
            sanity_only=True,
            morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
            morphology_label="VGG",
            prepared_problem=problem,
            expected_bank_sha256=production.EXPECTED_BANK_SHA256,
            monitor_mask_only=False,
            cross_init_outputs=False,
            pure_vgg_outputs=False,
            resolution="2um",
            expected_shape=production.SHAPE_ZYX,
            expected_spacing_um=production.SPACING_UM,
            remat_mode="two_level",
            remat_inner_steps=32,
            remat_chunks_per_block=64,
            experiment_metadata={
                "diagnostic_only": True,
                "jax_enable_x64": False,
                "source_commit": arguments.source_commit,
                "remat_mode": "two_level",
                "remat_chunk_steps": REMAT_CHUNK_STEPS,
            },
        )
    finally:
        common.load_adam_checkpoint = original_load_checkpoint
        common._run_compiled = original_run_compiled
    if len(calls) != 2:
        raise RuntimeError(f"expected first/warm and steady calls, got {len(calls)}")
    steady = calls[-1]
    report = {
        "complete": True,
        "diagnostic_only": True,
        "source_commit": arguments.source_commit,
        "jax_enable_x64": False,
        "q": q.tolist(),
        "configuration": {
            "n_steps": production.N_STEPS,
            "shape_zyx": list(production.SHAPE_ZYX),
            "remat_mode": "two_level",
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "backward_kind": "time_only",
            "pf_integrator": "custom_vjp",
            "terminal_loss": "production VGG morphology objective",
        },
        "calls": calls,
        "historical_x64_difference": {
            "loss": steady["loss"] - HISTORICAL_FULL_LOSS,
            "gradient": (
                np.asarray(steady["gradient"]) - HISTORICAL_FULL_GRADIENT
            ).tolist(),
            "fired": steady["fired"] - HISTORICAL_FULL_FIRED,
            "blocked": steady["blocked"] - HISTORICAL_FULL_BLOCKED,
        },
        "pipeline_gate_passed": bool(pipeline_summary["pipeline_gate"]["passed"]),
    }
    _write_json(reports / "full_fp32_summary.json", report)
    _write_full_run_memory_csv(reports / "full_fp32_memory.csv", calls)
    print(json.dumps({"event": "full_fp32_complete", "report": str(reports / "full_fp32_summary.json")}), flush=True)


def run_probe(arguments):
    output = Path(arguments.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract = _contract_report()
    q_host = _load_fixed_q(arguments.checkpoint)
    q = jnp.asarray(q_host, dtype=jnp.float32)
    problem = production._build_problem()
    if tuple(problem["shape_zyx"]) != production.SHAPE_ZYX:
        raise RuntimeError("2 um production shape changed")
    if arguments.case == "full-chunk":
        primal, gradient = _full_chunk_functions(problem, arguments.steps)
        function_arguments = (q,)
    elif arguments.case == "pf-only":
        process = common.process_from_q(q)
        temperatures = _temperature_history(problem, process, arguments.steps)
        temperatures.block_until_ready()
        if temperatures.dtype != jnp.asarray(problem["initial_eta"]).dtype:
            raise RuntimeError("PF temperature history did not use eta dtype")
        primal, gradient = _pf_only_functions(problem, arguments.steps)
        function_arguments = (jnp.asarray(problem["initial_eta"]), temperatures)
    else:
        process = common.process_from_q(q)
        primal = _streaming_thermal_objective(
            problem["temperature_for_process"],
            arguments.steps,
            int(np.prod(problem["shape_zyx"])),
        )
        gradient = jax.value_and_grad(primal)
        function_arguments = (process,)

    primal_result, primal_report = _compile_and_measure(
        "primal", primal, function_arguments, arguments.physical_gpu
    )
    jax.clear_caches()
    gc.collect()
    gradient_result, gradient_report = _compile_and_measure(
        "value_and_grad", gradient, function_arguments, arguments.physical_gpu
    )
    results, loss, final_gradient = _result_summary(
        arguments.case, primal_result, gradient_result
    )
    report = {
        "complete": True,
        "case": arguments.case,
        "source_commit": arguments.source_commit,
        "steps": arguments.steps,
        "remat_mode": "two_level",
        "remat_chunk_steps": REMAT_CHUNK_STEPS,
        "q": q_host.tolist(),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "contract": contract,
        "timings": {
            "primal": primal_report,
            "value_and_grad": gradient_report,
        },
        "results": results,
        "dtypes": _dtype_report(
            problem, q_host, loss=loss, gradient=final_gradient
        ),
        "notes": {
            "terminal_objective": "mean(final_eta**2)"
            if arguments.case != "thermal-only"
            else "streaming normalized mean(T) over states 0..steps",
            "vgg_executed": False,
            "event_impl": "production hard-V2 nested step"
            if arguments.case == "full-chunk"
            else "not executed",
        },
    }
    path = output / f"{arguments.case}_x64_{int(jax.config.jax_enable_x64)}.json"
    _write_json(path, report)
    _write_memory_csv(
        output / f"{arguments.case}_x64_{int(jax.config.jax_enable_x64)}_memory.csv",
        report["timings"],
    )
    print(json.dumps({"event": "probe_complete", "report": str(path)}), flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("contract", "full-chunk", "pf-only", "thermal-only", "full-run"),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--source-commit", default="f86006b874cbaf36795a3e6360d0382964c2d148")
    parser.add_argument("--physical-gpu", type=int, choices=(0,), default=0)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    if arguments.steps <= 0:
        raise ValueError("steps must be positive")
    if arguments.case == "contract":
        report = _contract_report()
        path = Path(arguments.output_dir) / "contract.json"
        _write_json(path, report)
        print(json.dumps({"event": "contract_complete", "report": str(path)}))
        return
    if arguments.case == "full-run":
        if arguments.checkpoint is None:
            raise ValueError("full-run requires --checkpoint")
        run_full_fp32(arguments)
        return
    run_probe(arguments)


if __name__ == "__main__":
    main()
