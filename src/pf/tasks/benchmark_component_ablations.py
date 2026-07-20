"""Benchmark Allen-Cahn, anisotropy, and nucleation component costs."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp

from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.calibration.ambbench_case0 import N_STEPS, build_case0_problem
from src.pf.config import ModelConfig, ModelParameters
from src.pf.solver import initialize_state, phase_field_step


DEFAULT_PARAMETERS = ModelParameters(
    m_g=2.4e-4,
    kappa_g=2.77e-9,
    rate_scale=1e-3,
)
DEFAULT_OUT_DIR = Path("data/local_results/pf/component_ablation_benchmark")
VARIANTS = {
    "allen_cahn": (False, False),
    "allen_cahn_anisotropy": (True, False),
    "allen_cahn_nucleation": (False, True),
    "full": (True, True),
}


def make_isotropic_allen_cahn_rhs(config: ModelConfig):
    """Build the current Allen-Cahn RHS without orientation anisotropy work."""
    nz, ny, nx = config.grid_shape
    num_orientations = config.num_orientations
    hx, hy, hz = config.spacing
    material = config.material

    def rhs(eta, temperature, parameters: ModelParameters):
        temperature = np.reshape(temperature, (-1, 1))
        zeta = 0.5 * (
            1.0
            - np.tanh(
                1e2 * (temperature / material.melting_temperature - 1.0)
            )
        )

        def local_energy(values):
            sum_squares = np.sum(values**2, axis=1)
            single = np.sum(values**4 / 4.0 - values**2 / 2.0)
            interaction = np.sum(sum_squares**2) - np.sum(values**4)
            liquid = np.sum((1.0 - zeta.reshape(-1)) ** 2 * sum_squares)
            return parameters.m_g * (single + interaction + liquid)

        local_gradient = jax.grad(local_energy)(eta)
        field = np.reshape(eta, (nz, ny, nx, num_orientations))
        minus_x = np.concatenate((field[:, :, :1], field[:, :, :-1]), axis=2)
        plus_x = np.concatenate((field[:, :, 1:], field[:, :, -1:]), axis=2)
        minus_y = np.concatenate((field[:, :1], field[:, :-1]), axis=1)
        plus_y = np.concatenate((field[:, 1:], field[:, -1:]), axis=1)
        minus_z = np.concatenate((field[:1], field[:-1]), axis=0)
        plus_z = np.concatenate((field[1:], field[-1:]), axis=0)
        laplacian = np.stack(
            (
                (plus_x - 2.0 * field + minus_x) / hx**2,
                (plus_y - 2.0 * field + minus_y) / hy**2,
                (plus_z - 2.0 * field + minus_z) / hz**2,
            ),
            axis=-1,
        )
        gradient_force = -parameters.kappa_g * np.sum(laplacian, axis=-1)
        mobility = material.L0 * np.exp(
            -material.Qg / (temperature * material.gas_const)
        )
        return -mobility * (
            local_gradient + gradient_force.reshape((-1, num_orientations))
        )

    return rhs


def make_ablation_simulator(
    temperature_at_step,
    n_steps,
    config,
    chunk,
    use_anisotropy,
    use_nucleation,
):
    """Build one component-isolated simulator returning only final eta."""
    rhs = (
        make_allen_cahn_rhs(config)
        if use_anisotropy
        else make_isotropic_allen_cahn_rhs(config)
    )

    def simulate(initial_eta, process_inputs, parameters, rng_key):
        initial_temperature = temperature_at_step(0, process_inputs)
        if use_nucleation:
            initial_state = initialize_state(
                initial_eta, initial_temperature, rng_key, config
            )

            def step_fn(carry, step_id):
                return phase_field_step(
                    carry,
                    temperature_at_step(step_id + 1, process_inputs),
                    parameters,
                    config,
                    step_id + 1,
                    rhs,
                )[0]

            final_state = remat_scan(step_fn, initial_state, n_steps, chunk)
            return final_state.eta

        initial_carry = (
            initial_eta,
            np.reshape(initial_temperature, (-1,)),
        )

        def step_fn(carry, step_id):
            eta, temperature_prev = carry
            eta_next = allen_cahn_step(
                eta, temperature_prev, parameters, config, rhs=rhs
            )
            temperature_next = np.reshape(
                temperature_at_step(step_id + 1, process_inputs), (-1,)
            )
            return eta_next, temperature_next

        final_eta, _ = remat_scan(step_fn, initial_carry, n_steps, chunk)
        return final_eta

    return simulate


def parameters_from_log_scales(log_scales):
    return ModelParameters(
        m_g=DEFAULT_PARAMETERS.m_g * np.exp(log_scales[0]),
        kappa_g=DEFAULT_PARAMETERS.kappa_g * np.exp(log_scales[1]),
        rate_scale=DEFAULT_PARAMETERS.rate_scale * np.exp(log_scales[2]),
    )


def _compiled_memory_stats(compiled):
    stats = compiled.memory_analysis()
    if stats is None:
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
    return {name: int(getattr(stats, name)) for name in names}


def _timing_summary(values):
    return {
        "samples_seconds": values,
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def _time_calls(compiled, argument, repeats):
    warm_start = time.perf_counter()
    warm_output = compiled(argument)
    jax.block_until_ready(warm_output)
    warm_seconds = time.perf_counter() - warm_start
    samples = []
    output = warm_output
    for _ in range(repeats):
        start = time.perf_counter()
        output = compiled(argument)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - start)
    return output, warm_seconds, _timing_summary(samples)


def _sample_gpu(gpu_index, stop_event, samples):
    query = (
        "memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm"
    )
    command = [
        "nvidia-smi",
        f"--id={gpu_index}",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    while not stop_event.is_set():
        try:
            output = subprocess.check_output(command, text=True).strip()
            values = [float(value.strip()) for value in output.split(",")]
            if len(values) == 5:
                samples.append(
                    {
                        "time": time.time(),
                        "memory_used_mib": values[0],
                        "utilization_percent": values[1],
                        "power_watts": values[2],
                        "temperature_celsius": values[3],
                        "sm_clock_mhz": values[4],
                    }
                )
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
            return
        stop_event.wait(0.5)


def _gpu_summary(samples):
    if not samples:
        return None
    return {
        "sample_count": len(samples),
        "peak_memory_used_mib": max(row["memory_used_mib"] for row in samples),
        "mean_utilization_percent": statistics.mean(
            row["utilization_percent"] for row in samples
        ),
        "peak_utilization_percent": max(
            row["utilization_percent"] for row in samples
        ),
        "mean_power_watts": statistics.mean(row["power_watts"] for row in samples),
        "peak_power_watts": max(row["power_watts"] for row in samples),
        "peak_temperature_celsius": max(
            row["temperature_celsius"] for row in samples
        ),
        "mean_sm_clock_mhz": statistics.mean(
            row["sm_clock_mhz"] for row in samples
        ),
    }


def run_variant(
    variant,
    repeats=3,
    seed=0,
    out_dir=DEFAULT_OUT_DIR,
    gpu_index=0,
):
    out_dir = Path(out_dir)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    use_anisotropy, use_nucleation = VARIANTS[variant]
    problem = build_case0_problem(n_steps=N_STEPS, chunk=75)
    simulate = make_ablation_simulator(
        problem["temperature_at_step"],
        problem["n_steps"],
        problem["config"],
        problem["chunk"],
        use_anisotropy,
        use_nucleation,
    )
    initial_eta = problem["initial_eta"]
    process_inputs = problem["thermal_parameters"]
    rng_key = jax.random.PRNGKey(seed)
    log_scales = np.zeros((3,), dtype=np.float32)

    def forward(values):
        return simulate(
            initial_eta,
            process_inputs,
            parameters_from_log_scales(values),
            rng_key,
        )

    def loss_fn(values):
        return np.mean(forward(values) ** 2)

    stop_event = threading.Event()
    gpu_samples = []
    sampler = threading.Thread(
        target=_sample_gpu,
        args=(gpu_index, stop_event, gpu_samples),
        daemon=True,
    )
    sampler.start()
    try:
        compile_start = time.perf_counter()
        compiled_forward = jax.jit(forward).lower(log_scales).compile()
        forward_compile_seconds = time.perf_counter() - compile_start
        forward_memory = _compiled_memory_stats(compiled_forward)
        final_eta, forward_warm_seconds, forward_timing = _time_calls(
            compiled_forward, log_scales, repeats
        )

        compile_start = time.perf_counter()
        compiled_value_and_grad = (
            jax.jit(jax.value_and_grad(loss_fn)).lower(log_scales).compile()
        )
        value_and_grad_compile_seconds = time.perf_counter() - compile_start
        value_and_grad_memory = _compiled_memory_stats(compiled_value_and_grad)
        (loss, gradient), value_and_grad_warm_seconds, value_and_grad_timing = (
            _time_calls(compiled_value_and_grad, log_scales, repeats)
        )
        eta_statistics = jax.device_get(
            (
                np.mean(final_eta),
                np.mean(final_eta**2),
                np.min(final_eta),
                np.max(final_eta),
                np.all(np.isfinite(final_eta)),
            )
        )
    finally:
        stop_event.set()
        sampler.join(timeout=2.0)

    gradient_host = onp.asarray(gradient)
    backward_samples = [
        value_and_grad - forward
        for value_and_grad, forward in zip(
            value_and_grad_timing["samples_seconds"],
            forward_timing["samples_seconds"],
        )
    ]
    report = {
        "variant": variant,
        "use_anisotropy": use_anisotropy,
        "use_nucleation": use_nucleation,
        "grid_shape": list(problem["config"].grid_shape),
        "num_orientations": problem["config"].num_orientations,
        "n_steps": problem["n_steps"],
        "chunk": problem["chunk"],
        "seed": seed,
        "repeats": repeats,
        "devices": [str(device) for device in jax.devices()],
        "parameters": DEFAULT_PARAMETERS._asdict(),
        "loss_definition": "mean(final_eta ** 2)",
        "compile": {
            "forward_seconds": forward_compile_seconds,
            "value_and_grad_seconds": value_and_grad_compile_seconds,
        },
        "warmup": {
            "forward_seconds": forward_warm_seconds,
            "value_and_grad_seconds": value_and_grad_warm_seconds,
        },
        "timing": {
            "forward": forward_timing,
            "value_and_grad": value_and_grad_timing,
            "backward_derived": _timing_summary(backward_samples),
        },
        "compiled_memory": {
            "forward": forward_memory,
            "value_and_grad": value_and_grad_memory,
        },
        "gpu": _gpu_summary(gpu_samples),
        "result": {
            "loss": float(loss),
            "gradient_log_scales": gradient_host.tolist(),
            "gradient_all_finite": bool(onp.all(onp.isfinite(gradient_host))),
            "rate_gradient_zero": bool(gradient_host[2] == 0.0),
            "eta_mean": float(eta_statistics[0]),
            "eta_mean_square": float(eta_statistics[1]),
            "eta_min": float(eta_statistics[2]),
            "eta_max": float(eta_statistics[3]),
            "eta_all_finite": bool(eta_statistics[4]),
        },
    }
    if not report["result"]["gradient_all_finite"]:
        raise RuntimeError(f"{variant} produced non-finite gradients")
    if not report["result"]["eta_all_finite"] or not onp.isfinite(report["result"]["loss"]):
        raise RuntimeError(f"{variant} produced non-finite eta or loss")
    if not use_nucleation and not report["result"]["rate_gradient_zero"]:
        raise RuntimeError(f"{variant} unexpectedly depends on rate_scale")
    report_path = reports_dir / f"{variant}.json"
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


def _metric(report, name):
    return report["timing"][name]["median_seconds"]


def summarize_reports(out_dir):
    out_dir = Path(out_dir)
    reports_dir = out_dir / "reports"
    reports = {}
    for variant in VARIANTS:
        with (reports_dir / f"{variant}.json").open() as stream:
            reports[variant] = json.load(stream)

    summary = {
        "variants": {},
        "increments_seconds": {},
        "interaction_seconds": {},
    }
    for variant, report in reports.items():
        summary["variants"][variant] = {
            "forward_seconds": _metric(report, "forward"),
            "value_and_grad_seconds": _metric(report, "value_and_grad"),
            "backward_derived_seconds": _metric(report, "backward_derived"),
            "forward_ratio_vs_allen_cahn": _metric(report, "forward")
            / _metric(reports["allen_cahn"], "forward"),
            "value_and_grad_ratio_vs_allen_cahn": _metric(
                report, "value_and_grad"
            )
            / _metric(reports["allen_cahn"], "value_and_grad"),
            "speedup_vs_full_forward": _metric(reports["full"], "forward")
            / _metric(report, "forward"),
            "speedup_vs_full_value_and_grad": _metric(
                reports["full"], "value_and_grad"
            )
            / _metric(report, "value_and_grad"),
            "forward_temp_bytes": report["compiled_memory"]["forward"][
                "temp_size_in_bytes"
            ],
            "value_and_grad_temp_bytes": report["compiled_memory"][
                "value_and_grad"
            ]["temp_size_in_bytes"],
            "gpu": report["gpu"],
        }

    comparisons = {
        "anisotropy": ("allen_cahn_anisotropy", "allen_cahn"),
        "nucleation_isotropic": ("allen_cahn_nucleation", "allen_cahn"),
        "nucleation_anisotropic": ("full", "allen_cahn_anisotropy"),
    }
    for label, (upper, lower) in comparisons.items():
        summary["increments_seconds"][label] = {
            name: _metric(reports[upper], name) - _metric(reports[lower], name)
            for name in ("forward", "value_and_grad", "backward_derived")
        }
    for name in ("forward", "value_and_grad", "backward_derived"):
        summary["interaction_seconds"][name] = (
            _metric(reports["full"], name)
            - _metric(reports["allen_cahn_anisotropy"], name)
            - _metric(reports["allen_cahn_nucleation"], name)
            + _metric(reports["allen_cahn"], name)
        )

    with (reports_dir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    fieldnames = [
        "variant",
        "forward_seconds",
        "value_and_grad_seconds",
        "backward_derived_seconds",
        "forward_ratio_vs_allen_cahn",
        "value_and_grad_ratio_vs_allen_cahn",
        "speedup_vs_full_forward",
        "speedup_vs_full_value_and_grad",
        "forward_temp_bytes",
        "value_and_grad_temp_bytes",
    ]
    with (reports_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for variant, values in summary["variants"].items():
            writer.writerow(
                {"variant": variant, **{name: values[name] for name in fieldnames[1:]}}
            )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_all(repeats, seed, out_dir, gpu_index):
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    dmon_path = out_dir / "logs" / "gpu_dmon.log"
    with dmon_path.open("w") as dmon_stream:
        dmon = subprocess.Popen(
            [
                "nvidia-smi",
                "dmon",
                "-i",
                str(gpu_index),
                "-s",
                "pucvmet",
                "-d",
                "1",
                "-o",
                "DT",
            ],
            stdout=dmon_stream,
            stderr=subprocess.STDOUT,
        )
        try:
            for variant in VARIANTS:
                print(f"starting variant={variant}", flush=True)
                command = [
                    sys.executable,
                    "-m",
                    "src.pf.tasks.benchmark_component_ablations",
                    "--worker-variant",
                    variant,
                    "--repeats",
                    str(repeats),
                    "--seed",
                    str(seed),
                    "--out-dir",
                    str(out_dir),
                    "--gpu-index",
                    str(gpu_index),
                ]
                subprocess.run(command, check=True)
        finally:
            dmon.terminate()
            try:
                dmon.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                dmon.kill()
                dmon.wait()
    return summarize_reports(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--worker-variant", choices=tuple(VARIANTS))
    namespace = parser.parse_args()
    if namespace.repeats <= 0:
        parser.error("--repeats must be positive")
    if namespace.worker_variant is None:
        run_all(
            namespace.repeats,
            namespace.seed,
            namespace.out_dir,
            namespace.gpu_index,
        )
    else:
        run_variant(
            namespace.worker_variant,
            namespace.repeats,
            namespace.seed,
            namespace.out_dir,
            namespace.gpu_index,
        )


if __name__ == "__main__":
    main()
