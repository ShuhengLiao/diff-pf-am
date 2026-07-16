"""Probe soft/hard VGG-gradient alignment for nucleation relaxation parameters."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary, data_alignment, vgg_bridge
from src.pf.calibration.vgg_soft_objective import (
    FIXED_RATE_SCALE,
    initial_q,
    parameters_from_q,
)
from src.pf.nucleation.straight_through import straight_through
from src.pf.solver import make_simulator


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_st_hyperparameter_probe")
OBJECTIVES = (
    "single_unmasked",
    "double_map_unmasked",
    "single_masked",
    "double_map_masked",
    "double_edge_masked",
)


def _cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0.0 else None


def _masked_boundary_maps(eta, config, beta, tau_mask):
    shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2
    eta_slice = jnp.reshape(eta, shape)[:, :, x_slice, :]
    q = jnp.sum(eta_slice**2, axis=-1)
    norm = jnp.maximum(jnp.linalg.norm(eta_slice, axis=-1, keepdims=True), 1e-3)
    probabilities = jax.nn.softmax(beta * eta_slice / norm, axis=-1)

    soft_valid = jax.nn.sigmoid(
        (q - config.nucleation.liquid_q_max) / tau_mask
    )
    hard_valid = q > config.nucleation.liquid_q_max
    ids = jnp.argmax(eta_slice, axis=-1)

    soft_edge_y = 0.5 * jnp.sum(
        jnp.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    soft_edge_z = 0.5 * jnp.sum(
        jnp.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    soft_edge_y *= soft_valid[:, 1:] * soft_valid[:, :-1]
    soft_edge_z *= soft_valid[1:, :] * soft_valid[:-1, :]

    hard_edge_y = (
        (ids[:, 1:] != ids[:, :-1])
        & hard_valid[:, 1:]
        & hard_valid[:, :-1]
    ).astype(eta.dtype)
    hard_edge_z = (
        (ids[1:, :] != ids[:-1, :])
        & hard_valid[1:, :]
        & hard_valid[:-1, :]
    ).astype(eta.dtype)

    soft_map = boundary.boundary_from_edges(soft_edge_y, soft_edge_z)
    hard_map = boundary.boundary_from_edges(hard_edge_y, hard_edge_z)
    edge_st_map = boundary.boundary_from_edges(
        straight_through(hard_edge_y, soft_edge_y),
        straight_through(hard_edge_z, soft_edge_z),
    )
    return soft_map, hard_map, edge_st_map


def _all_boundary_maps(eta, config, beta, tau_mask):
    shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2
    unmasked_soft = boundary.soft_boundary_from_eta(
        eta,
        beta=beta,
        mode="softmax",
        x_slice=x_slice,
        shape=shape,
    )
    unmasked_hard = boundary.hard_boundary_from_eta(
        eta,
        x_slice=x_slice,
        shape=shape,
    )
    masked_soft, masked_hard, masked_edge_st = _masked_boundary_maps(
        eta, config, beta, tau_mask
    )
    return {
        "single_unmasked": unmasked_soft,
        "double_map_unmasked": boundary.image_st(unmasked_hard, unmasked_soft),
        "single_masked": masked_soft,
        "double_map_masked": boundary.image_st(masked_hard, masked_soft),
        "double_edge_masked": masked_edge_st,
        "hard_unmasked": unmasked_hard,
        "hard_masked": masked_hard,
        "soft_unmasked": unmasked_soft,
        "soft_masked": masked_soft,
    }


def _host_aux(aux):
    return {key: float(np.asarray(value)) for key, value in aux.items()}


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)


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
    nucleation = problem["config"].nucleation._replace(
        tau_q=namespace.tau_q,
        tau_temperature=namespace.tau_temperature,
        hazard_width=namespace.hazard_width,
        tau_priority=namespace.tau_priority,
        nucleus_strength=namespace.nucleus_strength,
    )
    config = problem["config"]._replace(nucleation=nucleation)
    simulate = make_simulator(
        problem["temperature_at_step"],
        namespace.n_steps,
        config,
        chunk=namespace.chunk,
    )
    key = jax.random.PRNGKey(namespace.seed)
    q_host = np.asarray(namespace.q, dtype=np.float32)
    q = jnp.asarray(q_host)
    start = time.time()
    report_path = namespace.out_dir / "reports" / f"{namespace.name}.json"
    report = {
        "name": namespace.name,
        "config": {
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "q": q_host.tolist(),
            "rate_scale": FIXED_RATE_SCALE,
            "tau_q": namespace.tau_q,
            "tau_temperature": namespace.tau_temperature,
            "hazard_width": namespace.hazard_width,
            "tau_priority": namespace.tau_priority,
            "nucleus_strength": namespace.nucleus_strength,
            "boundary_beta": namespace.boundary_beta,
            "tau_mask": namespace.tau_mask,
            "vgg_device": namespace.vgg_device,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "objectives": {},
    }
    _write_report(report_path, report)

    def state_from_q(q_value):
        return simulate(
            problem["initial_eta"],
            problem["thermal_parameters"],
            parameters_from_q(q_value),
            key,
        )

    def make_objective(name):
        def objective(q_value):
            final_state = state_from_q(q_value)
            maps = _all_boundary_maps(
                final_state.eta,
                config,
                namespace.boundary_beta,
                namespace.tau_mask,
            )
            observed = maps[name]
            hard_reference = (
                maps["hard_unmasked"]
                if name.endswith("unmasked")
                else maps["hard_masked"]
            )
            soft_reference = (
                maps["soft_unmasked"]
                if name.endswith("unmasked")
                else maps["soft_masked"]
            )
            loss = vgg_bridge.vgg_feature_loss(observed)
            aux = {
                "observed_density": observed.mean(),
                "soft_boundary_density": soft_reference.mean(),
                "hard_boundary_density": hard_reference.mean(),
                "soft_hard_boundary_mse": jnp.mean(
                    (soft_reference - hard_reference) ** 2
                ),
                "hard_nucleus_fraction": final_state.hard.nucleus_any.mean(),
                "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
                "melted_fraction": final_state.hard.melted_any.mean(),
            }
            return loss, aux

        return objective

    for name in namespace.objectives:
        objective = make_objective(name)
        value_and_grad = jax.jit(jax.value_and_grad(objective, has_aux=True))
        objective_start = time.time()
        (loss, aux), gradient = value_and_grad(q)
        jax.block_until_ready((loss, aux, gradient))
        gradient_host = np.asarray(gradient, dtype=np.float64)
        result = {
            "loss": float(np.asarray(loss)),
            "gradient_q": gradient_host.tolist(),
            "gradient_norm": float(np.linalg.norm(gradient_host)),
            "aux": _host_aux(aux),
            "elapsed_seconds": time.time() - objective_start,
        }
        report["objectives"][name] = result
        report["elapsed_seconds"] = time.time() - start
        _write_report(report_path, report)
        print(f"completed {name}: {json.dumps(result, sort_keys=True)}", flush=True)
        del value_and_grad, objective, loss, aux, gradient
        jax.clear_caches()

    if namespace.hard_finite_difference:
        def hard_losses(q_value, key_value):
            final_state = simulate(
                problem["initial_eta"],
                problem["thermal_parameters"],
                parameters_from_q(q_value),
                key_value,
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

        hard_loss_fn = jax.jit(hard_losses)
        finite_difference_reports = []
        seeds = namespace.hard_fd_seeds or [namespace.seed]
        for seed in seeds:
            finite_difference_key = jax.random.PRNGKey(seed)
            base = np.asarray(hard_loss_fn(q, finite_difference_key), dtype=np.float64)
            finite_difference = np.empty((2, 2), dtype=np.float64)
            samples = []
            for index, parameter in enumerate(("m_g", "kappa_g")):
                offset = np.zeros((2,), dtype=np.float32)
                offset[index] = namespace.delta
                minus = np.asarray(
                    hard_loss_fn(q - jnp.asarray(offset), finite_difference_key),
                    dtype=np.float64,
                )
                plus = np.asarray(
                    hard_loss_fn(q + jnp.asarray(offset), finite_difference_key),
                    dtype=np.float64,
                )
                finite_difference[:, index] = (plus - minus) / (2.0 * namespace.delta)
                samples.append(
                    {
                        "parameter": parameter,
                        "unmasked_minus": float(minus[0]),
                        "unmasked_plus": float(plus[0]),
                        "masked_minus": float(minus[1]),
                        "masked_plus": float(plus[1]),
                    }
                )
            finite_difference_reports.append(
                {
                    "seed": seed,
                    "delta_q": namespace.delta,
                    "base_loss_unmasked": float(base[0]),
                    "base_loss_masked": float(base[1]),
                    "gradient_unmasked": finite_difference[0].tolist(),
                    "gradient_masked": finite_difference[1].tolist(),
                    "samples": samples,
                }
            )
        report["hard_finite_difference"] = finite_difference_reports[0]
        if len(finite_difference_reports) > 1:
            report["hard_finite_difference_by_seed"] = finite_difference_reports
            for mode in ("unmasked", "masked"):
                gradients = np.asarray(
                    [row[f"gradient_{mode}"] for row in finite_difference_reports],
                    dtype=np.float64,
                )
                report["hard_finite_difference"][f"gradient_{mode}_mean"] = (
                    gradients.mean(axis=0).tolist()
                )
                report["hard_finite_difference"][f"gradient_{mode}_std"] = (
                    gradients.std(axis=0, ddof=1).tolist()
                )
        for name, result in report["objectives"].items():
            hard_gradient = (
                np.asarray(report["hard_finite_difference"]["gradient_unmasked"])
                if name.endswith("unmasked")
                else np.asarray(report["hard_finite_difference"]["gradient_masked"])
            )
            gradient = np.asarray(result["gradient_q"], dtype=np.float64)
            result["hard_fd_cosine"] = _cosine(gradient, hard_gradient)
            result["hard_fd_sign_agreement"] = float(
                np.mean(np.sign(gradient) == np.sign(hard_gradient))
            )

    report["elapsed_seconds"] = time.time() - start
    _write_report(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    print(f"saved {report_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--objectives", nargs="*", choices=OBJECTIVES, default=OBJECTIVES)
    parser.add_argument("--hard-finite-difference", action="store_true")
    parser.add_argument("--hard-fd-seeds", type=int, nargs="*")
    parser.add_argument("--delta", type=float, default=2e-2)
    parser.add_argument("--q", type=float, nargs=2, default=initial_q().tolist())
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau-q", type=float, default=2e-2)
    parser.add_argument("--tau-temperature", type=float, default=2.0)
    parser.add_argument("--hazard-width", type=float, default=2e-2)
    parser.add_argument("--tau-priority", type=float, default=0.1)
    parser.add_argument("--nucleus-strength", type=float, default=5.0)
    parser.add_argument("--boundary-beta", type=float, default=50.0)
    parser.add_argument("--tau-mask", type=float, default=2.5e-4)
    parser.add_argument("--bbox", type=int, nargs=4, default=data_alignment.DEFAULT_BBOX)
    parser.add_argument("--vgg-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
