"""Run one full Example 2 power-design value-and-gradient evaluation."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import jax
import numpy as onp

from src.pf.tasks.design_power import (
    DEFAULT_PARAMETERS,
    DT,
    N_STEPS,
    NX,
    NY,
    NZ,
    build_problem,
    build_target,
    init_mlp,
    make_loss,
)


DEFAULT_OUT_DIR = Path("data/local_results/pf/power_design_gradient")


def _gpu_memory_mib():
    command = [
        "nvidia-smi",
        "--query-compute-apps=used_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        values = subprocess.check_output(command, text=True).strip().splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return max((float(value) for value in values if value.strip()), default=0.0)


def _compiled_memory_stats(compiled):
    stats = compiled.memory_analysis()
    if stats is None:
        return None
    return {
        name: int(getattr(stats, name))
        for name in (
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
    }


def run(seed=0, out_dir=DEFAULT_OUT_DIR):
    out_dir = Path(out_dir)
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    _, initial_eta, simulate = build_problem()
    print("building full target", flush=True)
    target_start = time.time()
    target = build_target(initial_eta, simulate, seed, DEFAULT_PARAMETERS)
    target.block_until_ready()
    target_seconds = time.time() - target_start
    print(f"target complete seconds={target_seconds:.3f}", flush=True)
    loss_fn = make_loss(initial_eta, simulate, target, seed, DEFAULT_PARAMETERS)
    mlp_parameters = init_mlp(jax.random.PRNGKey(0))
    value_and_grad = jax.jit(jax.value_and_grad(loss_fn))
    memory_before = _gpu_memory_mib()
    compile_start = time.time()
    compiled = value_and_grad.lower(mlp_parameters).compile()
    compile_seconds = time.time() - compile_start
    compiled_memory_stats = _compiled_memory_stats(compiled)
    print(
        f"compile complete seconds={compile_seconds:.3f} "
        f"memory_stats={compiled_memory_stats}",
        flush=True,
    )
    start = time.time()
    try:
        loss, gradient = compiled(mlp_parameters)
    except jax.errors.JaxRuntimeError as error:
        failure_report = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "parameters_calibrated": False,
            "parameters": {
                "m_g": DEFAULT_PARAMETERS.m_g,
                "kappa_g": DEFAULT_PARAMETERS.kappa_g,
                "rate_scale": DEFAULT_PARAMETERS.rate_scale,
            },
            "grid_shape": [NZ, NY, NX],
            "n_steps": N_STEPS,
            "dt": DT,
            "seed": seed,
            "devices": [str(device) for device in jax.devices()],
            "target_seconds": target_seconds,
            "compile_seconds": compile_seconds,
            "compiled_memory_stats": compiled_memory_stats,
            "value_and_grad_seconds_before_failure": time.time() - start,
            "gpu_memory_before_mib": memory_before,
            "gpu_memory_after_failure_mib": _gpu_memory_mib(),
        }
        with (reports_dir / "power_gradient_failure.json").open("w") as stream:
            json.dump(failure_report, stream, indent=2)
        raise
    jax.block_until_ready((loss, gradient))
    elapsed = time.time() - start
    memory_after = _gpu_memory_mib()
    leaves = [onp.asarray(value) for value in jax.tree.leaves(gradient)]
    layer_norms = []
    for weights, bias in gradient:
        layer_norms.append(float(onp.sqrt(onp.sum(onp.asarray(weights) ** 2) + onp.sum(onp.asarray(bias) ** 2))))
    flat = onp.concatenate([value.reshape(-1) for value in leaves])
    report = {
        "parameters_calibrated": False,
        "parameters": {
            "m_g": DEFAULT_PARAMETERS.m_g,
            "kappa_g": DEFAULT_PARAMETERS.kappa_g,
            "rate_scale": DEFAULT_PARAMETERS.rate_scale,
        },
        "grid_shape": [NZ, NY, NX],
        "n_steps": N_STEPS,
        "dt": DT,
        "seed": seed,
        "devices": [str(device) for device in jax.devices()],
        "loss": float(loss),
        "layer_gradient_l2": layer_norms,
        "gradient_l2": float(onp.linalg.norm(flat)),
        "gradient_max_abs": float(onp.max(onp.abs(flat))),
        "gradient_all_finite": bool(onp.all(onp.isfinite(flat))),
        "gradient_nonzero": bool(onp.any(flat != 0.0)),
        "target_seconds": target_seconds,
        "compile_seconds": compile_seconds,
        "compiled_memory_stats": compiled_memory_stats,
        "value_and_grad_seconds": elapsed,
        "gpu_memory_before_mib": memory_before,
        "gpu_memory_after_mib": memory_after,
    }
    onp.savez(
        numpy_dir / "power_gradient.npz",
        loss=onp.asarray(loss),
        gradient_l2=report["gradient_l2"],
        gradient_max_abs=report["gradient_max_abs"],
        layer_gradient_l2=onp.asarray(layer_norms),
        **{f"gradient_{index}": value for index, value in enumerate(leaves)},
    )
    with (reports_dir / "power_gradient_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if not report["gradient_all_finite"] or not report["gradient_nonzero"]:
        raise RuntimeError("power gradient acceptance criteria failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    namespace = parser.parse_args()
    run(namespace.seed, namespace.out_dir)


if __name__ == "__main__":
    main()
