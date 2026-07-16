"""Evaluate candidate optimizer directions against multi-seed hard VGG loss."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.vgg_st_hyperparameter_probe import _all_boundary_maps
from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import FIXED_RATE_SCALE, parameters_from_q


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_st_hyperparameter_probe")


def run(namespace):
    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected fixed rate_scale=1e-3, got {FIXED_RATE_SCALE}")

    from src.pf.calibration.ambbench_case0 import build_case0_problem

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=tuple(namespace.bbox),
        image_size=namespace.image_size,
    )
    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    config = problem["config"]

    def hard_losses(q, key):
        final_state = problem["simulate"](
            problem["initial_eta"],
            problem["thermal_parameters"],
            parameters_from_q(q),
            key,
        )
        maps = _all_boundary_maps(
            final_state.eta,
            config,
            namespace.boundary_beta,
            namespace.tau_mask,
        )
        return jnp.stack(
            (
                vgg_bridge.jax_forward_loss_only(maps["hard_unmasked"]),
                vgg_bridge.jax_forward_loss_only(maps["hard_masked"]),
            )
        )

    points = {
        "base": np.asarray([0.0, 0.0], dtype=np.float32),
        "adam_soft_lr0p01": np.asarray([-0.01, -0.01], dtype=np.float32),
        "adam_soft_lr0p02": np.asarray([-0.02, -0.02], dtype=np.float32),
        "adam_soft_lr0p05": np.asarray([-0.05, -0.05], dtype=np.float32),
        "adam_unmasked_double_lr0p01": np.asarray([0.01, 0.01], dtype=np.float32),
        "adam_unmasked_double_lr0p02": np.asarray([0.02, 0.02], dtype=np.float32),
        "adam_edge_lr0p02": np.asarray([0.02, -0.02], dtype=np.float32),
        "opposite_edge_lr0p02": np.asarray([-0.02, 0.02], dtype=np.float32),
    }
    hard_loss_fn = jax.jit(hard_losses)
    start = time.time()
    raw = {}
    for name, q in points.items():
        losses = []
        for seed in namespace.seeds:
            value = hard_loss_fn(jnp.asarray(q), jax.random.PRNGKey(seed))
            losses.append(np.asarray(value, dtype=np.float64))
        raw[name] = np.asarray(losses, dtype=np.float64)

    rows = {}
    for name, losses in raw.items():
        rows[name] = {
            "q": points[name].tolist(),
            "unmasked_losses": losses[:, 0].tolist(),
            "masked_losses": losses[:, 1].tolist(),
            "unmasked_mean": float(losses[:, 0].mean()),
            "unmasked_std": float(losses[:, 0].std(ddof=1)),
            "masked_mean": float(losses[:, 1].mean()),
            "masked_std": float(losses[:, 1].std(ddof=1)),
            "unmasked_change_from_base": float(
                (losses[:, 0] - raw["base"][:, 0]).mean()
            ),
            "masked_change_from_base": float(
                (losses[:, 1] - raw["base"][:, 1]).mean()
            ),
        }
    report = {
        "config": {
            "rate_scale": FIXED_RATE_SCALE,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seeds": namespace.seeds,
            "boundary_beta": namespace.boundary_beta,
            "tau_mask": namespace.tau_mask,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "points": rows,
        "elapsed_seconds": time.time() - start,
    }
    report_path = namespace.out_dir / "reports" / "hard_direction_probe.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--boundary-beta", type=float, default=100.0)
    parser.add_argument("--tau-mask", type=float, default=2.5e-4)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
