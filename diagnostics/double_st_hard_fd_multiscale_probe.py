"""Measure the multi-seed, multi-scale geometry of the true hard VGG loss."""

from __future__ import annotations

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


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs=2, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--deltas", type=float, nargs="+", default=(5e-4, 2e-3, 1e-2))
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--solid-mask-tau", type=float, default=2.5e-4)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected fixed rate_scale=1e-3, got {FIXED_RATE_SCALE}")
    from src.pf.calibration.ambbench_case0 import build_case0_problem

    vgg_bridge.configure(
        device=args.vgg_device,
        bbox=data_alignment.DEFAULT_BBOX,
        image_size=args.image_size,
    )
    problem = build_case0_problem(args.n_steps, args.chunk)
    config = problem["config"]
    q_host = np.log(np.asarray(args.scales, dtype=np.float64)).astype(np.float32)

    def hard_loss(q_value, key):
        state = problem["simulate"](
            problem["initial_eta"],
            problem["thermal_parameters"],
            parameters_from_q(q_value),
            key,
        )
        maps = _all_boundary_maps(
            state.eta, config, beta=100.0, tau_mask=args.solid_mask_tau
        )
        return vgg_bridge.jax_forward_loss_only(maps["hard_masked"])

    hard_loss_fn = jax.jit(hard_loss)
    report_path = args.out_dir / "reports" / f"{args.name}.json"
    report = {
        "status": "running",
        "config": {
            "scales": list(args.scales),
            "q": q_host.astype(float).tolist(),
            "seeds": args.seeds,
            "deltas": args.deltas,
            "rate_scale": FIXED_RATE_SCALE,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "seeds": [],
    }
    write_report(report_path, report)
    start = time.time()
    for seed in args.seeds:
        key = jax.random.PRNGKey(seed)
        base = float(np.asarray(hard_loss_fn(jnp.asarray(q_host), key)))
        seed_row = {"seed": seed, "base_loss": base, "deltas": []}
        for delta in args.deltas:
            samples = []
            gradient = []
            for axis, parameter in enumerate(("log_m_g", "log_kappa_g")):
                offset = np.zeros(2, dtype=np.float32)
                offset[axis] = delta
                minus = float(np.asarray(hard_loss_fn(jnp.asarray(q_host - offset), key)))
                plus = float(np.asarray(hard_loss_fn(jnp.asarray(q_host + offset), key)))
                samples.append(
                    {
                        "parameter": parameter,
                        "minus": minus,
                        "plus": plus,
                        "minus_change": minus - base,
                        "plus_change": plus - base,
                    }
                )
                gradient.append((plus - minus) / (2.0 * delta))
            seed_row["deltas"].append(
                {"delta_q": delta, "central_gradient": gradient, "samples": samples}
            )
            print(
                f"seed={seed} delta={delta:g} base={base:.8g} gradient={gradient}",
                flush=True,
            )
            report["elapsed_seconds"] = time.time() - start
            write_report(report_path, report)
        report["seeds"].append(seed_row)
        write_report(report_path, report)
    summaries = []
    for index, delta in enumerate(args.deltas):
        gradients = np.asarray(
            [row["deltas"][index]["central_gradient"] for row in report["seeds"]],
            dtype=np.float64,
        )
        summaries.append(
            {
                "delta_q": delta,
                "gradient_mean": gradients.mean(axis=0).tolist(),
                "gradient_std": gradients.std(axis=0, ddof=1).tolist(),
                "sign_agreement_fraction": np.mean(
                    np.sign(gradients) == np.sign(gradients.mean(axis=0)), axis=0
                ).tolist(),
            }
        )
    report["summary_by_delta"] = summaries
    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    write_report(report_path, report)
    print(f"saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
