"""Run a full AM-Bench soft-boundary VGG value-and-gradient preflight."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as np
import numpy as onp

from src.pf.calibration import data_alignment
from src.pf.calibration import vgg_bridge
from src.pf.calibration.vgg_soft_objective import (
    initial_q,
    make_objective,
    parameters_from_q,
    project_q,
    scales_from_q,
)


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_soft_boundary_calibration")
DIRECTION_STEPS = (0.01, 0.03, 0.1, 0.3)


def _finite_list(values):
    return [float(value) if onp.isfinite(value) else None for value in onp.asarray(values)]


def _scalar_dict(values):
    return {name: float(value) for name, value in values.items()}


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
        seed=namespace.seed,
        boundary_beta=namespace.boundary_beta,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )
    q0 = initial_q()
    start = time.time()
    (loss, aux), gradient = value_and_grad(q0)
    jax.block_until_ready((loss, aux, gradient))
    gradient_host = onp.asarray(gradient, dtype=onp.float64)
    gradient_norm = float(onp.linalg.norm(gradient_host))
    base_loss = float(loss)

    directions = []
    if onp.all(onp.isfinite(gradient_host)) and gradient_norm > 0.0:
        unit_gradient = gradient / np.asarray(gradient_norm, dtype=gradient.dtype)
        for step_size in DIRECTION_STEPS:
            q_trial = project_q(q0 - step_size * unit_gradient)
            (trial_loss, _), _ = value_and_grad(q_trial)
            trial_loss = float(trial_loss)
            directions.append(
                {
                    "step_size": step_size,
                    "loss": trial_loss,
                    "delta_loss": trial_loss - base_loss,
                    "improved": bool(onp.isfinite(trial_loss) and trial_loss < base_loss),
                }
            )

    parameters = parameters_from_q(q0)
    scales = scales_from_q(q0)
    checks = {
        "loss_finite": bool(onp.isfinite(base_loss)),
        "gradient_all_finite": bool(onp.all(onp.isfinite(gradient_host))),
        "gradient_norm_nonzero": bool(gradient_norm > 0.0),
        "soft_boundary_in_unit_interval": bool(
            float(aux["soft_boundary_min"]) >= -1e-6
            and float(aux["soft_boundary_max"]) <= 1.0 + 1e-6
        ),
        "parameter_scales_are_one": bool(onp.allclose(onp.asarray(scales), 1.0)),
        "physical_parameters_positive": bool(
            float(parameters.m_g) > 0.0
            and float(parameters.kappa_g) > 0.0
            and float(parameters.rate_scale) > 0.0
        ),
        "target_and_mask_shapes_match": bool(
            target["real_roi_np"].shape == target["mask_roi_np"].shape
        ),
        "target_mask_nonempty": bool(onp.asarray(target["mask_roi_np"]).any()),
    }
    report = {
        "pass": bool(all(checks.values())),
        "config": {
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "boundary_beta": namespace.boundary_beta,
            "bbox": list(namespace.bbox),
            **vgg_bridge.config_metadata(),
        },
        "checks": checks,
        "loss": base_loss,
        "gradient_q": _finite_list(gradient_host),
        "gradient_q_norm": gradient_norm,
        "aux": _scalar_dict(aux),
        "negative_gradient_directions": directions,
        "direction_check_is_diagnostic": True,
        "elapsed_seconds": time.time() - start,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2), flush=True)
    print(f"saved {report_path}", flush=True)
    if not report["pass"]:
        raise SystemExit(1)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-steps", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=1)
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
