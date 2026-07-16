"""Probe whether double-ST and Adam-like steps reduce the true hard VGG loss."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import FIXED_RATE_SCALE, make_objective


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def evaluate(pair_fn, q: jax.Array) -> dict:
    values = pair_fn(q)
    jax.block_until_ready(values)
    values = np.asarray(values, dtype=np.float64)
    return {
        "hard_vgg_loss": float(values[0]),
        "soft_vgg_loss": float(values[1]),
        "hard_boundary_density": float(values[2]),
        "soft_boundary_density": float(values[3]),
        "soft_hard_mse": float(values[4]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs=2, required=True)
    parser.add_argument("--boundary-beta", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deltas", type=float, nargs="+", default=(0.005, 0.01, 0.02))
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--solid-mask-tau", type=float, default=2.5e-4)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    namespace = parser.parse_args()

    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected fixed rate_scale=1e-3, got {FIXED_RATE_SCALE}")
    scales = np.asarray(namespace.scales, dtype=np.float64)
    if np.any(scales <= 0.0):
        raise ValueError("--scales must be positive")
    q_host = np.log(scales).astype(np.float32)
    q = jnp.asarray(q_host)
    report_path = namespace.out_dir / "reports" / f"{namespace.name}.json"
    report = {
        "name": namespace.name,
        "status": "starting",
        "config": {
            "scales": scales.tolist(),
            "q": q_host.astype(float).tolist(),
            "boundary_beta": namespace.boundary_beta,
            "seed": namespace.seed,
            "deltas": list(namespace.deltas),
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "solid_mask_tau": namespace.solid_mask_tau,
            "rate_scale": FIXED_RATE_SCALE,
            "vgg_device": namespace.vgg_device,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "candidates": [],
    }
    write_report(report_path, report)

    from src.pf.calibration.ambbench_case0 import build_case0_problem

    vgg_bridge.configure(
        device=namespace.vgg_device,
        bbox=data_alignment.DEFAULT_BBOX,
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
        image_st=True,
        solid_only=True,
        solid_mask_tau=namespace.solid_mask_tau,
    )
    value_and_grad = jax.jit(
        jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
    )

    def loss_pair(q_value):
        state = functions["state_from_q"](q_value)
        soft = functions["soft_boundary_from_eta"](state.eta)
        hard = functions["hard_boundary_from_eta"](state.eta)
        hard_loss = vgg_bridge.jax_forward_loss_only(hard)
        soft_loss = vgg_bridge.jax_forward_loss_only(soft)
        return jnp.stack(
            (
                hard_loss,
                soft_loss,
                hard.mean(),
                soft.mean(),
                jnp.mean((soft - hard) ** 2),
            )
        )

    pair_fn = jax.jit(loss_pair)
    start = time.time()
    (st_loss, aux), gradient = value_and_grad(q)
    jax.block_until_ready((st_loss, aux, gradient))
    gradient_host = np.asarray(gradient, dtype=np.float64)
    gradient_norm = float(np.linalg.norm(gradient_host))
    gradient_unit = gradient_host / max(gradient_norm, 1e-30)
    gradient_sign = np.sign(gradient_host)
    report.update(
        {
            "status": "gradient_complete",
            "double_st_loss": float(np.asarray(st_loss)),
            "double_st_gradient_q": gradient_host.tolist(),
            "double_st_gradient_norm": gradient_norm,
            "gradient_kappa_to_m_ratio": float(
                gradient_host[1] / gradient_host[0]
            ),
            "gradient_elapsed_seconds": time.time() - start,
        }
    )
    write_report(report_path, report)
    print(
        f"gradient loss={report['double_st_loss']:.8g} "
        f"gradient={gradient_host.tolist()}",
        flush=True,
    )

    candidates: list[tuple[str, np.ndarray]] = [("base", np.zeros(2))]
    axes = (("m", np.asarray([1.0, 0.0])), ("kappa", np.asarray([0.0, 1.0])))
    for delta in namespace.deltas:
        for axis_name, axis in axes:
            candidates.extend(
                (
                    (f"{axis_name}_minus_{delta:g}", -delta * axis),
                    (f"{axis_name}_plus_{delta:g}", delta * axis),
                )
            )
        candidates.extend(
            (
                (f"st_unit_descent_radius_{delta:g}", -delta * gradient_unit),
                (f"st_unit_ascent_radius_{delta:g}", delta * gradient_unit),
                (f"adam_sign_lr_{delta:g}", -delta * gradient_sign),
                (f"adam_opposite_lr_{delta:g}", delta * gradient_sign),
            )
        )

    base_hard_loss = None
    candidate_start = time.time()
    for index, (name, displacement) in enumerate(candidates):
        q_candidate_host = q_host.astype(np.float64) + displacement
        result = evaluate(pair_fn, jnp.asarray(q_candidate_host, dtype=jnp.float32))
        if name == "base":
            base_hard_loss = result["hard_vgg_loss"]
        result.update(
            {
                "name": name,
                "displacement_q": displacement.tolist(),
                "candidate_q": q_candidate_host.tolist(),
                "candidate_scales": np.exp(q_candidate_host).tolist(),
                "hard_loss_change_from_base": (
                    None if base_hard_loss is None else result["hard_vgg_loss"] - base_hard_loss
                ),
                "elapsed_seconds": time.time() - candidate_start,
            }
        )
        report["candidates"].append(result)
        report["status"] = f"candidate_{index + 1}_of_{len(candidates)}"
        write_report(report_path, report)
        print(
            f"candidate {index + 1}/{len(candidates)} {name} "
            f"hard={result['hard_vgg_loss']:.8g} "
            f"delta={result['hard_loss_change_from_base']}",
            flush=True,
        )

    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    write_report(report_path, report)
    print(f"saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
