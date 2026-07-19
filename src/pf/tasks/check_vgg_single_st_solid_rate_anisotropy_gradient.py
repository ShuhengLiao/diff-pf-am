"""Run one full-horizon four-parameter VGG value-and-gradient preflight."""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import numpy as onp

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_rate_anisotropy_objective import (
    initial_q,
    make_objective,
    parameters_from_q,
)
from src.pf.calibration.vgg_rate_objective import FIXED_INTERVAL_PENALTY_WEIGHT


DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_single_st_solid_rate_anisotropy_preflight"
)


def run(namespace):
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    report_path = namespace.out_dir / "reports" / "preflight.json"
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
        rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
        solid_only=True,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    q0 = initial_q()
    start = time.time()
    (loss, aux), gradient = value_and_grad(q0)
    jax.block_until_ready((loss, aux, gradient))

    gradient_host = onp.asarray(gradient, dtype=onp.float64)
    parameters = parameters_from_q(q0)
    checks = {
        "loss_finite": bool(onp.isfinite(float(loss))),
        "gradient_shape_is_four": gradient_host.shape == (4,),
        "gradient_all_finite": bool(onp.isfinite(gradient_host).all()),
        "gradient_all_nonzero": bool(onp.all(gradient_host != 0.0)),
        "epsilon_gradient_nonzero": bool(gradient_host[3] != 0.0),
        "epsilon_initial_is_one": bool(
            onp.isclose(float(parameters.anisotropy_epsilon), 1.0)
        ),
        "solid_boundary_in_unit_interval": bool(
            float(aux["soft_boundary_min"]) >= -1e-6
            and float(aux["soft_boundary_max"]) <= 1.0 + 1e-6
        ),
    }
    report = {
        "pass": bool(all(checks.values())),
        "config": {
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "boundary_beta": namespace.boundary_beta,
            "solid_only_boundary": True,
            "rate_penalty_weight": FIXED_INTERVAL_PENALTY_WEIGHT,
            "optimized_parameters": [
                "m_g",
                "kappa_g",
                "rate_scale",
                "anisotropy_epsilon",
            ],
            **vgg_bridge.config_metadata(),
        },
        "checks": checks,
        "loss": float(loss),
        "gradient_q": gradient_host.tolist(),
        "gradient_q_norm": float(onp.linalg.norm(gradient_host)),
        "anisotropy_epsilon": float(aux["anisotropy_epsilon"]),
        "rate_relative": float(aux["rate_relative"]),
        "rate_penalty_loss": float(aux["rate_penalty_loss"]),
        "elapsed_seconds": time.time() - start,
        "devices": [str(device) for device in jax.devices()],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)
    if not report["pass"]:
        raise SystemExit(1)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-beta", type=float, default=10.0)
    parser.add_argument(
        "--bbox",
        type=int,
        nargs=4,
        default=data_alignment.DEFAULT_BBOX,
    )
    parser.add_argument(
        "--vgg-device",
        choices=("cpu", "cuda", "mps", "auto"),
        default="cpu",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
