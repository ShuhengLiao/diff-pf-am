"""Measure full VGG calibration gradients at selected simulation horizons."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as onp

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import initial_q, make_objective


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_gradient_growth")


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    if namespace.n_steps < 1:
        raise ValueError("--n-steps must be positive")
    if namespace.chunk < 1 or namespace.n_steps % namespace.chunk != 0:
        raise ValueError("--chunk must be positive and divide --n-steps")

    report_path = namespace.out_dir / "reports" / f"steps_{namespace.n_steps}.json"
    if report_path.exists() and not namespace.overwrite:
        raise SystemExit(f"{report_path} already exists; pass --overwrite to replace it")

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
    )
    target = vgg_bridge.target_metadata()
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )

    start = time.time()
    (loss, aux), gradient = value_and_grad(initial_q())
    jax.block_until_ready((loss, aux, gradient))
    elapsed = time.time() - start
    gradient_float32 = onp.asarray(gradient)
    gradient_float64 = gradient_float32.astype(onp.float64)
    report = {
        "n_steps": namespace.n_steps,
        "chunk": namespace.chunk,
        "seed": namespace.seed,
        "loss": float(loss),
        "gradient_q": gradient_float64.tolist(),
        "gradient_q_norm_float32": float(onp.linalg.norm(gradient_float32)),
        "gradient_q_norm_float64": float(onp.linalg.norm(gradient_float64)),
        "gradient_q_max_abs": float(onp.max(onp.abs(gradient_float64))),
        "gradient_all_finite": bool(onp.all(onp.isfinite(gradient_float32))),
        "soft_boundary_density": float(aux["soft_boundary_density"]),
        "hard_nucleus_fraction": float(aux["hard_nucleus_fraction"]),
        "soft_nucleus_fraction": float(aux["soft_nucleus_fraction"]),
        "melted_fraction": float(aux["melted_fraction"]),
        "elapsed_seconds": elapsed,
        "devices": [str(device) for device in jax.devices()],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-beta", type=float, default=50.0)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
