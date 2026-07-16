"""Compare instantaneous double-ST gradients with Adam's logged steps."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import FIXED_RATE_SCALE, make_objective


ROW = re.compile(
    r"iteration=(\d+) loss=([0-9.eE+-]+) m=([0-9.eE+-]+) "
    r"k=([0-9.eE+-]+) rate=([0-9.eE+-]+) beta=([0-9.eE+-]+) "
    r"grad_norm=([0-9.eE+-]+)"
)


def cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else None


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, nargs="+", required=True)
    parser.add_argument("--boundary-beta", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--solid-mask-tau", type=float, default=2.5e-4)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected fixed rate_scale=1e-3, got {FIXED_RATE_SCALE}")
    parsed = {}
    for line in args.log_file.read_text().splitlines():
        match = ROW.search(line)
        if match:
            iteration, loss, m_scale, k_scale, rate, beta, grad_norm = match.groups()
            parsed[int(iteration)] = {
                "loss": float(loss),
                "scales": np.asarray([float(m_scale), float(k_scale)]),
                "rate": float(rate),
                "beta": float(beta),
                "logged_grad_norm": float(grad_norm),
            }
    missing = [i for i in args.iterations if i not in parsed or i + 1 not in parsed]
    if missing:
        raise ValueError(f"iterations missing current or next log row: {missing}")

    from src.pf.calibration.ambbench_case0 import build_case0_problem

    vgg_bridge.configure(
        device=args.vgg_device,
        bbox=data_alignment.DEFAULT_BBOX,
        image_size=args.image_size,
    )
    problem = build_case0_problem(args.n_steps, args.chunk)
    target = vgg_bridge.target_metadata()
    functions = make_objective(
        problem,
        vgg_bridge,
        target,
        seed=args.seed,
        boundary_beta=args.boundary_beta,
        image_st=True,
        solid_only=True,
        solid_mask_tau=args.solid_mask_tau,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    report_path = args.out_dir / "reports" / "trajectory_gradient_vs_adam.json"
    report = {
        "status": "running",
        "config": {
            "iterations": args.iterations,
            "boundary_beta": args.boundary_beta,
            "seed": args.seed,
            "rate_scale": FIXED_RATE_SCALE,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "rows": [],
    }
    write_report(report_path, report)
    start = time.time()
    for iteration in args.iterations:
        current = parsed[iteration]
        following = parsed[iteration + 1]
        q = jnp.asarray(np.log(current["scales"]), dtype=jnp.float32)
        (loss, _aux), gradient = value_and_grad(q)
        jax.block_until_ready((loss, gradient))
        gradient = np.asarray(gradient, dtype=np.float64)
        adam_step = np.log(following["scales"]) - np.log(current["scales"])
        row = {
            "iteration": iteration,
            "q": np.log(current["scales"]).tolist(),
            "scales": current["scales"].tolist(),
            "recomputed_loss": float(np.asarray(loss)),
            "logged_loss": current["loss"],
            "next_logged_loss": following["loss"],
            "actual_hard_loss_change": following["loss"] - current["loss"],
            "instantaneous_gradient_q": gradient.tolist(),
            "instantaneous_gradient_norm": float(np.linalg.norm(gradient)),
            "logged_gradient_norm": current["logged_grad_norm"],
            "adam_step_q": adam_step.tolist(),
            "adam_step_norm": float(np.linalg.norm(adam_step)),
            "cosine_adam_step_with_instantaneous_descent": cosine(adam_step, -gradient),
            "surrogate_linear_prediction": float(np.dot(gradient, adam_step)),
        }
        report["rows"].append(row)
        report["elapsed_seconds"] = time.time() - start
        write_report(report_path, report)
        print(json.dumps(row, sort_keys=True), flush=True)
    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    write_report(report_path, report)
    print(f"saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
