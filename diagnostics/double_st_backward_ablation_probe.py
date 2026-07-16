"""Ablate beta and solid-gate gradient paths while preserving the hard forward map."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary, data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import FIXED_RATE_SCALE, parameters_from_q


VARIANTS = (
    ("beta100_full_gate", 100.0, "full"),
    ("beta50_full_gate", 50.0, "full"),
    ("beta20_full_gate", 20.0, "full"),
    ("beta100_detached_gate", 100.0, "detached"),
    ("beta100_hard_gate", 100.0, "hard"),
    ("beta100_no_backward_gate", 100.0, "none"),
)


def cosine(left: np.ndarray, right: np.ndarray) -> float | None:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else None


def maps_and_stats(eta, config, beta: float, gate_mode: str, tau: float):
    shape = (*config.grid_shape, config.num_orientations)
    values = jnp.reshape(eta, shape)[:, :, config.grid_shape[2] // 2, :]
    q = jnp.sum(values**2, axis=-1)
    norm = jnp.sqrt(jnp.sum(values**2, axis=-1, keepdims=True) + 1e-6)
    probabilities = jax.nn.softmax(beta * values / norm, axis=-1)
    soft_solid_raw = jax.nn.sigmoid((q - config.nucleation.liquid_q_max) / tau)
    hard_solid = q > config.nucleation.liquid_q_max
    if gate_mode == "full":
        soft_solid = soft_solid_raw
    elif gate_mode == "detached":
        soft_solid = jax.lax.stop_gradient(soft_solid_raw)
    elif gate_mode == "hard":
        soft_solid = jax.lax.stop_gradient(hard_solid.astype(values.dtype))
    elif gate_mode == "none":
        soft_solid = jnp.ones_like(soft_solid_raw)
    else:
        raise ValueError(gate_mode)

    soft_edge_y = 0.5 * jnp.sum(
        jnp.abs(probabilities[:, 1:] - probabilities[:, :-1]), axis=-1
    ) * (soft_solid[:, 1:] * soft_solid[:, :-1])
    soft_edge_z = 0.5 * jnp.sum(
        jnp.abs(probabilities[1:] - probabilities[:-1]), axis=-1
    ) * (soft_solid[1:] * soft_solid[:-1])
    ids = jnp.argmax(values, axis=-1)
    hard_edge_y = (
        (ids[:, 1:] != ids[:, :-1]) & hard_solid[:, 1:] & hard_solid[:, :-1]
    ).astype(values.dtype)
    hard_edge_z = (
        (ids[1:] != ids[:-1]) & hard_solid[1:] & hard_solid[:-1]
    ).astype(values.dtype)
    soft_map = boundary.boundary_from_edges(soft_edge_y, soft_edge_z)
    hard_map = boundary.boundary_from_edges(hard_edge_y, hard_edge_z)
    confidence = jnp.max(probabilities, axis=-1)
    stats = {
        "soft_boundary_density": soft_map.mean(),
        "hard_boundary_density": hard_map.mean(),
        "soft_hard_mse": jnp.mean((soft_map - hard_map) ** 2),
        "soft_solid_mean": soft_solid_raw.mean(),
        "soft_solid_transition_fraction": jnp.mean(
            ((soft_solid_raw > 0.05) & (soft_solid_raw < 0.95)).astype(jnp.float32)
        ),
        "orientation_confidence_mean": confidence.mean(),
        "orientation_confidence_gt_0p99": jnp.mean((confidence > 0.99).astype(jnp.float32)),
    }
    return soft_map, hard_map, stats


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs=2, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--solid-mask-tau", type=float, default=2.5e-4)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=[name for name, _beta, _gate_mode in VARIANTS],
        default=[name for name, _beta, _gate_mode in VARIANTS],
    )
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
    key = jax.random.PRNGKey(args.seed)
    q = jnp.asarray(np.log(np.asarray(args.scales)), dtype=jnp.float32)

    def state_from_q(q_value):
        return problem["simulate"](
            problem["initial_eta"],
            problem["thermal_parameters"],
            parameters_from_q(q_value),
            key,
        )

    def make_objective(beta: float, gate_mode: str):
        def objective(q_value):
            state = state_from_q(q_value)
            soft_map, hard_map, stats = maps_and_stats(
                state.eta, config, beta, gate_mode, args.solid_mask_tau
            )
            observed = boundary.image_st(hard_map, soft_map)
            return vgg_bridge.vgg_feature_loss(observed), stats
        return objective

    report_path = args.out_dir / "reports" / f"{args.name}.json"
    report = {
        "status": "running",
        "config": {
            "scales": list(args.scales),
            "q": np.asarray(q).astype(float).tolist(),
            "seed": args.seed,
            "rate_scale": FIXED_RATE_SCALE,
            "solid_mask_tau": args.solid_mask_tau,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "variants": {},
    }
    write_report(report_path, report)
    start = time.time()
    for name, beta, gate_mode in VARIANTS:
        if name not in args.variants:
            continue
        value_and_grad = jax.jit(
            jax.value_and_grad(make_objective(beta, gate_mode), has_aux=True)
        )
        variant_start = time.time()
        (loss, stats), gradient = value_and_grad(q)
        jax.block_until_ready((loss, stats, gradient))
        gradient_host = np.asarray(gradient, dtype=np.float64)
        result = {
            "beta": beta,
            "gate_mode": gate_mode,
            "loss": float(np.asarray(loss)),
            "gradient_q": gradient_host.tolist(),
            "gradient_norm": float(np.linalg.norm(gradient_host)),
            "stats": {key: float(np.asarray(value)) for key, value in stats.items()},
            "elapsed_seconds": time.time() - variant_start,
        }
        report["variants"][name] = result
        report["elapsed_seconds"] = time.time() - start
        write_report(report_path, report)
        print(f"completed {name}: {json.dumps(result, sort_keys=True)}", flush=True)
        del value_and_grad
        jax.clear_caches()
    reference = np.asarray(report["variants"]["beta100_full_gate"]["gradient_q"])
    for result in report["variants"].values():
        gradient = np.asarray(result["gradient_q"])
        result["cosine_with_beta100_full_gate"] = cosine(gradient, reference)
    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    write_report(report_path, report)
    print(f"saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
