"""Run fixed log-scale m_g/kappa_g points and save final cross-section data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.vgg_best_fragmentation_diagnostic import _component_statistics
from src.pf.calibration.boundary import hard_boundary_from_ids
from src.pf.calibration.vgg_soft_objective import (
    BASE_PARAMETERS,
    FIXED_RATE_SCALE,
    parameters_from_q,
)


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


def _solid_boundary(orientation_ids: np.ndarray, solid: np.ndarray) -> np.ndarray:
    edge_y = (
        (orientation_ids[:, 1:] != orientation_ids[:, :-1])
        & solid[:, 1:]
        & solid[:, :-1]
    ).astype(np.float32)
    edge_z = (
        (orientation_ids[1:] != orientation_ids[:-1])
        & solid[1:]
        & solid[:-1]
    ).astype(np.float32)
    nz, ny = orientation_ids.shape
    boundary = np.zeros((nz, ny), dtype=np.float32)
    boundary[:, :-1] = np.maximum(boundary[:, :-1], edge_y)
    boundary[:, 1:] = np.maximum(boundary[:, 1:], edge_y)
    boundary[:-1] = np.maximum(boundary[:-1], edge_z)
    boundary[1:] = np.maximum(boundary[1:], edge_z)
    return boundary


def run(namespace: argparse.Namespace) -> None:
    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected rate_scale=1e-3, got {FIXED_RATE_SCALE}")
    if not namespace.point:
        raise ValueError("at least one --point LABEL Q_M Q_K is required")
    labels = [point[0] for point in namespace.point]
    if len(labels) != len(set(labels)):
        raise ValueError("point labels must be unique")

    from src.pf.calibration.ambbench_case0 import build_case0_problem

    problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    config = problem["config"]
    shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2
    key = jax.random.PRNGKey(namespace.seed)

    def simulate_slice(q):
        state = problem["simulate"](
            problem["initial_eta"],
            problem["thermal_parameters"],
            parameters_from_q(q),
            key,
        )
        eta_slice = jnp.reshape(state.eta, shape)[:, :, x_slice, :]
        orientation_ids = jnp.argmax(eta_slice, axis=-1).astype(jnp.int16)
        order_parameter_q = jnp.sum(eta_slice**2, axis=-1)
        melted = jnp.reshape(state.hard.melted_any, config.grid_shape)[:, :, x_slice]
        nucleus = jnp.reshape(state.hard.nucleus_any, config.grid_shape)[:, :, x_slice]
        return orientation_ids, order_parameter_q, melted, nucleus

    simulate_slice = jax.jit(simulate_slice)
    report_path = namespace.out_dir / "reports" / f"{namespace.name}.json"
    numpy_path = namespace.out_dir / "numpy" / f"{namespace.name}.npz"
    report = {
        "name": namespace.name,
        "status": "starting",
        "config": {
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "rate_scale": FIXED_RATE_SCALE,
            "base_m_g": BASE_PARAMETERS.m_g,
            "base_kappa_g": BASE_PARAMETERS.kappa_g,
            "x_slice": x_slice,
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "points": [],
    }
    _write_json(report_path, report)
    arrays = {
        "orientation_colors": np.asarray(problem["poly"].unique_oris_rgb)[2],
    }
    start = time.time()

    for index, (label, q_m_text, q_k_text) in enumerate(namespace.point):
        q_host = np.asarray([float(q_m_text), float(q_k_text)], dtype=np.float32)
        point_start = time.time()
        values = simulate_slice(jnp.asarray(q_host))
        jax.block_until_ready(values)
        orientation_ids, order_parameter_q, melted, nucleus = map(
            np.asarray, jax.device_get(values)
        )
        solid = order_parameter_q > config.nucleation.liquid_q_max
        hard_boundary = np.asarray(hard_boundary_from_ids(orientation_ids))
        solid_boundary = _solid_boundary(orientation_ids, solid)
        component_stats = _component_statistics(
            orientation_ids, melted, hard_boundary
        )
        scales = np.exp(q_host.astype(np.float64))
        point_report = {
            "label": label,
            "q_m": float(q_host[0]),
            "q_kappa": float(q_host[1]),
            "m_g_scale": float(scales[0]),
            "kappa_g_scale": float(scales[1]),
            "m_g": float(BASE_PARAMETERS.m_g * scales[0]),
            "kappa_g": float(BASE_PARAMETERS.kappa_g * scales[1]),
            "melted_slice_fraction": float(melted.mean()),
            "solid_slice_fraction": float(solid.mean()),
            "nucleus_slice_fraction": float(nucleus.mean()),
            "solid_boundary_density": float(solid_boundary.mean()),
            "elapsed_seconds": time.time() - point_start,
            **component_stats,
        }
        report["points"].append(point_report)
        report["status"] = f"point_{index + 1}_of_{len(namespace.point)}"
        arrays[f"{label}__orientation_ids"] = orientation_ids
        arrays[f"{label}__order_parameter_q"] = order_parameter_q
        arrays[f"{label}__melted"] = melted
        arrays[f"{label}__solid"] = solid
        arrays[f"{label}__nucleus"] = nucleus
        arrays[f"{label}__hard_boundary"] = hard_boundary
        arrays[f"{label}__solid_boundary"] = solid_boundary
        _write_json(report_path, report)
        numpy_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(numpy_path, **arrays)
        print(
            f"point {index + 1}/{len(namespace.point)} {label} "
            f"q=({q_host[0]:+.3f},{q_host[1]:+.3f}) "
            f"scales=({scales[0]:.3f},{scales[1]:.3f}) "
            f"components={component_stats['orientation_components']} "
            f"boundary={point_report['solid_boundary_density']:.4f}",
            flush=True,
        )

    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    _write_json(report_path, report)
    print(f"saved {report_path}", flush=True)
    print(f"saved {numpy_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--point", nargs=3, action="append", metavar=("LABEL", "Q_M", "Q_K"))
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
