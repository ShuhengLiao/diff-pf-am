"""Benchmark one boundary renderer on the full single-ST VGG objective."""

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import jax
import jax.numpy as np
import numpy as onp
import optax

from src.pf.calibration import boundary, data_alignment, vgg_bridge
from src.pf.calibration.vgg_rate_objective import (
    FIXED_INTERVAL_PENALTY_WEIGHT,
    interval_initial_q,
    make_interval_objective,
    project_interval_q,
)


DEFAULT_BETAS = (10.0, 20.0, 50.0, 100.0)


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


def _scalar(value):
    return float(onp.asarray(value))


def _sample_gpu(gpu_index, stop_event, samples):
    query = "memory.used,utilization.gpu,power.draw"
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
            if len(values) == 3:
                samples.append(
                    {
                        "time": time.time(),
                        "memory_used_mib": values[0],
                        "utilization_percent": values[1],
                        "power_watts": values[2],
                    }
                )
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
            return
        stop_event.wait(0.25)


def _gpu_summary(samples):
    if not samples:
        return None
    return {
        "sample_count": len(samples),
        "peak_memory_used_mib": max(row["memory_used_mib"] for row in samples),
        "peak_utilization_percent": max(
            row["utilization_percent"] for row in samples
        ),
        "peak_power_watts": max(row["power_watts"] for row in samples),
    }


def _time_compiled(compiled, q, repeats):
    start = time.perf_counter()
    output = compiled(q)
    jax.block_until_ready(output)
    warmup_seconds = time.perf_counter() - start
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = compiled(q)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - start)
    return output, {
        "warmup_seconds": warmup_seconds,
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples) if samples else None,
        "minimum_seconds": min(samples) if samples else None,
        "maximum_seconds": max(samples) if samples else None,
    }


def _boundary_only_benchmark(renderer, repeats):
    indices = np.arange(100 * 100 * 30, dtype=np.float32).reshape(100, 100, 30)
    eta = 0.03 + 0.012 * np.sin(indices * 0.017) + 0.006 * np.cos(indices * 0.011)

    def loss(values):
        soft_map, _ = boundary.solid_only_boundary_maps_from_eta(
            values,
            beta=100.0,
            solid_mask_tau=2.5e-4,
            liquid_q_max=1e-3,
            boundary_renderer=renderer,
        )
        return np.mean(soft_map**2)

    lowered = jax.jit(jax.value_and_grad(loss)).lower(eta)
    start = time.perf_counter()
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - start
    output, timing = _time_compiled(compiled, eta, repeats)
    value, gradient = output
    gradient_host = onp.asarray(gradient, dtype=onp.float64)
    result = {
        "compile_seconds": compile_seconds,
        "memory_analysis": _compiled_memory_stats(compiled),
        "timing": timing,
        "loss": _scalar(value),
        "gradient_all_finite": bool(onp.isfinite(gradient_host).all()),
        "gradient_nonzero_count": int(onp.count_nonzero(gradient_host)),
        "gradient_l2_norm": float(onp.linalg.norm(gradient_host)),
    }
    del compiled, lowered, output, gradient
    jax.clear_caches()
    return result


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=boundary.BOUNDARY_RENDERERS, required=True)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--betas", type=float, nargs="+", default=DEFAULT_BETAS)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--boundary-repeats", type=int, default=10)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--vgg-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    report_path = args.out_dir / "reports" / f"{args.renderer}.json"
    arrays_path = args.out_dir / "numpy" / f"{args.renderer}.npz"
    if not args.overwrite:
        existing = [path for path in (report_path, arrays_path) if path.exists()]
        if existing:
            raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")
    if args.timing_repeats < 1 or args.boundary_repeats < 1:
        raise ValueError("repeat counts must be positive")

    vgg_bridge.configure(
        device=args.vgg_device,
        bbox=tuple(args.bbox),
        image_size=args.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(args.n_steps, args.chunk)
    q0 = interval_initial_q()
    optimizer = optax.adam(1e-2)
    optimizer_state = optimizer.init(q0)

    gpu_samples = []
    stop_event = threading.Event()
    sampler = threading.Thread(
        target=_sample_gpu,
        args=(args.physical_gpu, stop_event, gpu_samples),
        daemon=True,
    )
    sampler.start()
    started = time.time()
    beta_rows = []
    beta100_diagnostics = None
    q1 = None
    boundary_only = _boundary_only_benchmark(
        args.renderer,
        args.boundary_repeats,
    )
    try:
        for beta in args.betas:
            functions = make_interval_objective(
                problem,
                vgg_bridge,
                target,
                rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
                seed=args.seed,
                boundary_beta=beta,
                solid_only=True,
                boundary_renderer=args.renderer,
            )
            transformed = jax.jit(
                jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
            )
            lowered = transformed.lower(q0)
            compile_start = time.perf_counter()
            compiled = lowered.compile()
            compile_seconds = time.perf_counter() - compile_start
            repeats = args.timing_repeats if beta == max(args.betas) else 1
            output, timing = _time_compiled(compiled, q0, repeats)
            (loss, aux), gradient = output
            gradient_host = onp.asarray(gradient, dtype=onp.float64)

            diagnostics_fn = jax.jit(functions["diagnostics"])
            diagnostics = diagnostics_fn(q0, jax.random.PRNGKey(args.seed))
            jax.block_until_ready(diagnostics)
            row = {
                "boundary_beta": float(beta),
                "loss": _scalar(loss),
                "objective_vgg_loss": _scalar(aux["objective_vgg_loss"]),
                "rate_penalty_loss": _scalar(aux["rate_penalty_loss"]),
                "gradient_q": gradient_host.tolist(),
                "gradient_q_norm": float(onp.linalg.norm(gradient_host)),
                "gradient_all_finite": bool(onp.isfinite(gradient_host).all()),
                "gradient_all_nonzero": bool(onp.all(gradient_host != 0.0)),
                "soft_boundary_density_native": _scalar(
                    aux["soft_boundary_density"]
                ),
                "hard_boundary_density_native": _scalar(
                    diagnostics["hard_boundary_density"]
                ),
                "soft_experimental_mse": _scalar(
                    diagnostics["soft_experimental_mse"]
                ),
                "hard_f1": _scalar(diagnostics["hard_f1"]),
                "hard_iou": _scalar(diagnostics["hard_iou"]),
                "hard_precision": _scalar(diagnostics["hard_precision"]),
                "hard_recall": _scalar(diagnostics["hard_recall"]),
                "compile_seconds": compile_seconds,
                "memory_analysis": _compiled_memory_stats(compiled),
                "timing": timing,
                "boundary_native_shape": list(
                    onp.asarray(diagnostics["soft_boundary"]).shape
                ),
            }
            beta_rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

            if beta == min(args.betas):
                updates, _ = optimizer.update(gradient, optimizer_state, q0)
                q1 = project_interval_q(optax.apply_updates(q0, updates))
            if beta == max(args.betas):
                beta100_diagnostics = {
                    name: onp.asarray(diagnostics[name])
                    for name in (
                        "soft_boundary",
                        "hard_boundary",
                        "soft_roi",
                        "hard_roi",
                        "orientation_ids",
                    )
                }

            del diagnostics, diagnostics_fn, compiled, lowered, transformed, output
            jax.clear_caches()
    finally:
        stop_event.set()
        sampler.join(timeout=2.0)

    gradients = onp.asarray([row["gradient_q"] for row in beta_rows])
    rate_gradients = onp.abs(gradients[:, 2])
    maximum_rate_gradient = float(rate_gradients.max())
    penalty_safety_ratio = float(
        FIXED_INTERVAL_PENALTY_WEIGHT / max(maximum_rate_gradient, 1e-30)
    )
    q1_host = onp.asarray(q1, dtype=onp.float64)
    q0_host = onp.asarray(q0, dtype=onp.float64)
    checks = {
        "all_beta_gradients_finite": bool(
            all(row["gradient_all_finite"] for row in beta_rows)
        ),
        "all_beta_gradient_components_nonzero": bool(
            all(row["gradient_all_nonzero"] for row in beta_rows)
        ),
        "one_adam_update_changed_q": bool(onp.any(q1_host != q0_host)),
        "boundary_only_gradient_finite": bool(
            boundary_only["gradient_all_finite"]
        ),
        "boundary_only_gradient_nonzero": bool(
            boundary_only["gradient_nonzero_count"] > 0
        ),
    }
    report = {
        "pass": bool(all(checks.values())),
        "renderer": args.renderer,
        "host": "cuhk100",
        "devices": [str(device) for device in jax.devices()],
        "config": {
            "n_steps": args.n_steps,
            "chunk": args.chunk,
            "seed": args.seed,
            "betas": list(args.betas),
            "rate_penalty_weight": FIXED_INTERVAL_PENALTY_WEIGHT,
            "solid_only_boundary": True,
            "solid_mask_gradient_detached": False,
            "image_st": False,
            "nucleation_st": True,
            "timing_repeats_at_max_beta": args.timing_repeats,
            "boundary_only_repeats": args.boundary_repeats,
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "CUDA_VISIBLE_DEVICES",
                    "XLA_PYTHON_CLIENT_PREALLOCATE",
                    "XLA_PYTHON_CLIENT_MEM_FRACTION",
                    "TF_GPU_ALLOCATOR",
                )
            },
            **vgg_bridge.config_metadata(),
        },
        "checks": checks,
        "boundary_only": boundary_only,
        "beta_rows": beta_rows,
        "one_step": {
            "beta": float(min(args.betas)),
            "q0": q0_host.tolist(),
            "q1": q1_host.tolist(),
            "delta_q": (q1_host - q0_host).tolist(),
        },
        "maximum_abs_vgg_rate_gradient": maximum_rate_gradient,
        "penalty_safety_ratio": penalty_safety_ratio,
        "penalty_margin_status": (
            "wall_may_be_insufficient"
            if penalty_safety_ratio < 1.0
            else "below_10x_margin"
            if penalty_safety_ratio < 10.0
            else "at_least_10x_margin"
        ),
        "gpu": _gpu_summary(gpu_samples),
        "elapsed_seconds": time.time() - started,
        "outputs": {"report": str(report_path), "arrays": str(arrays_path)},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    arrays_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    onp.savez(
        arrays_path,
        boundary_renderer=onp.asarray(args.renderer),
        boundary_native_shape=onp.asarray(
            beta_rows[-1]["boundary_native_shape"], dtype=onp.int64
        ),
        solid_only_boundary=onp.asarray(True),
        solid_mask_tau=onp.asarray(2.5e-4),
        solid_mask_gradient_detached=onp.asarray(False),
        image_st=onp.asarray(False),
        boundary_beta=onp.asarray(args.betas, dtype=onp.float64),
        loss=onp.asarray([row["loss"] for row in beta_rows]),
        objective_vgg_loss=onp.asarray(
            [row["objective_vgg_loss"] for row in beta_rows]
        ),
        gradient_q=gradients,
        gradient_q_norm=onp.asarray(
            [row["gradient_q_norm"] for row in beta_rows]
        ),
        soft_boundary_density_native=onp.asarray(
            [row["soft_boundary_density_native"] for row in beta_rows]
        ),
        hard_boundary_density_native=onp.asarray(
            [row["hard_boundary_density_native"] for row in beta_rows]
        ),
        hard_f1=onp.asarray([row["hard_f1"] for row in beta_rows]),
        hard_iou=onp.asarray([row["hard_iou"] for row in beta_rows]),
        q0=q0_host,
        q1=q1_host,
        experimental_roi=onp.asarray(target["real_roi_np"]),
        **beta100_diagnostics,
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
