"""Run AM-Bench case inference at fixed baseline and calibrated m/k scales."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.vgg_best_fragmentation_diagnostic import _component_statistics
from src.allen_cahn import make_get_T
from src.pf.calibration.boundary import hard_boundary_from_ids
from src.pf.calibration.vgg_soft_objective import (
    BASE_PARAMETERS,
    FIXED_RATE_SCALE,
    parameters_from_q,
)
from src.pf.solver import make_simulator


CASES = {
    0: (285.0, 960.0),
    1: (285.0, 1200.0),
    2: (285.0, 800.0),
    3: (325.0, 960.0),
    4: (245.0, 960.0),
}


def _write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


def _mask_metrics(prediction: np.ndarray, experiment: np.ndarray) -> dict:
    prediction = prediction.astype(bool)
    experiment = experiment.astype(bool)
    intersection = np.sum(prediction & experiment)
    union = np.sum(prediction | experiment)
    return {
        "melted_iou_vs_experiment": float(intersection / max(int(union), 1)),
        "melted_precision_vs_experiment": float(
            intersection / max(int(prediction.sum()), 1)
        ),
        "melted_recall_vs_experiment": float(
            intersection / max(int(experiment.sum()), 1)
        ),
    }


def run(namespace: argparse.Namespace) -> None:
    if FIXED_RATE_SCALE != 1e-3:
        raise ValueError(f"expected rate_scale=1e-3, got {FIXED_RATE_SCALE}")
    unknown = sorted(set(namespace.cases) - CASES.keys())
    if unknown:
        raise ValueError(f"unknown cases: {unknown}")
    scales = np.asarray(namespace.scales, dtype=np.float64)
    if np.any(scales <= 0.0):
        raise ValueError("--scales must be positive")
    q_values = {
        "baseline": np.zeros((2,), dtype=np.float32),
        "calibrated": np.log(scales).astype(np.float32),
    }

    from src.pf.calibration.ambbench_case0 import (
        L,
        NX,
        NY,
        NZ,
        T_AMBIENT,
        THERMAL_PARAMETERS,
        TOTAL_TIME,
        build_case0_problem,
    )

    base_problem = build_case0_problem(namespace.n_steps, namespace.chunk)
    config = base_problem["config"]
    shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2
    key = jax.random.PRNGKey(namespace.seed)
    report_path = namespace.out_dir / "reports" / f"{namespace.name}.json"
    numpy_path = namespace.out_dir / "numpy" / f"{namespace.name}.npz"
    report = {
        "name": namespace.name,
        "status": "starting",
        "config": {
            "cases": namespace.cases,
            "n_steps": namespace.n_steps,
            "chunk": namespace.chunk,
            "seed": namespace.seed,
            "x_slice": x_slice,
            "rate_scale": FIXED_RATE_SCALE,
            "base_m_g": BASE_PARAMETERS.m_g,
            "base_kappa_g": BASE_PARAMETERS.kappa_g,
            "calibrated_scales": scales.tolist(),
            "calibrated_q": np.log(scales).tolist(),
            "jax_devices": [str(device) for device in jax.devices()],
        },
        "cases": {},
    }
    _write_json(report_path, report)
    arrays = {
        "orientation_colors": np.asarray(base_problem["poly"].unique_oris_rgb)[2],
    }
    start = time.time()

    for case_index, case_id in enumerate(namespace.cases):
        power, velocity = CASES[case_id]
        temperature_model = make_get_T(
            base_problem["centroids"],
            power,
            velocity,
            alpha=3.2,
            rho=8.19e-6,
            cp=435.0,
            total_time=TOTAL_TIME,
            t_off=TOTAL_TIME,
            dt=config.dt,
            integral_steps=50,
            z_surface=L,
            T0=T_AMBIENT,
        )

        def temperature_at_step(step, thermal_parameters):
            efficiency, phi1, phi2 = thermal_parameters
            return temperature_model(step * config.dt, efficiency, phi1, phi2)

        simulate = make_simulator(
            temperature_at_step,
            n_steps=namespace.n_steps,
            config=config,
            chunk=namespace.chunk,
        )

        def summarize(q):
            state = simulate(
                base_problem["initial_eta"],
                THERMAL_PARAMETERS,
                parameters_from_q(q),
                key,
            )
            eta_slice = jnp.reshape(state.eta, shape)[:, :, x_slice, :]
            orientation_ids = jnp.argmax(eta_slice, axis=-1).astype(jnp.int16)
            order_parameter_q = jnp.sum(eta_slice**2, axis=-1)
            melted_slice = jnp.reshape(
                state.hard.melted_any, config.grid_shape
            )[:, :, x_slice]
            nucleus_slice = jnp.reshape(
                state.hard.nucleus_any, config.grid_shape
            )[:, :, x_slice]
            return (
                orientation_ids,
                order_parameter_q,
                melted_slice,
                nucleus_slice,
                state.hard.melted_any.mean(),
                state.hard.nucleus_any.mean(),
            )

        summarize = jax.jit(summarize)
        experimental_melt = (
            np.load(f"data/ambench/melt_pool/exp{case_id}.npy") > 0.5
        )
        case_report = {
            "case_id": case_id,
            "power_W": power,
            "velocity_mm_per_s": velocity,
            "variants": {},
        }
        variant_arrays = {}
        for variant, q_host in q_values.items():
            variant_start = time.time()
            result = summarize(jnp.asarray(q_host))
            jax.block_until_ready(result)
            (
                orientation_ids,
                order_parameter_q,
                melted_slice,
                nucleus_slice,
                melted_fraction_3d,
                nucleus_fraction_3d,
            ) = map(np.asarray, jax.device_get(result))
            boundary = np.asarray(hard_boundary_from_ids(orientation_ids))
            component_stats = _component_statistics(
                orientation_ids, melted_slice, boundary
            )
            variant_report = {
                "q": q_host.astype(float).tolist(),
                "scales": np.exp(q_host.astype(np.float64)).tolist(),
                "finite_order_parameter_fraction": float(
                    np.isfinite(order_parameter_q).mean()
                ),
                "melted_fraction_3d": float(melted_fraction_3d),
                "nucleus_fraction_3d": float(nucleus_fraction_3d),
                "melted_slice_fraction": float(melted_slice.mean()),
                "nucleus_slice_fraction": float(nucleus_slice.mean()),
                "hard_boundary_density": float(boundary.mean()),
                "elapsed_seconds": time.time() - variant_start,
                **_mask_metrics(melted_slice, experimental_melt),
                **component_stats,
            }
            case_report["variants"][variant] = variant_report
            variant_arrays[variant] = {
                "orientation_ids": orientation_ids,
                "order_parameter_q": order_parameter_q,
                "melted": melted_slice,
                "nucleus": nucleus_slice,
                "hard_boundary": boundary,
            }
            for suffix, values in variant_arrays[variant].items():
                arrays[f"case{case_id}__{variant}__{suffix}"] = values
            print(
                f"case {case_id} {variant} scales="
                f"({variant_report['scales'][0]:.4f},{variant_report['scales'][1]:.4f}) "
                f"components={variant_report['orientation_components']} "
                f"melt_iou={variant_report['melted_iou_vs_experiment']:.4f}",
                flush=True,
            )

        baseline = variant_arrays["baseline"]
        calibrated = variant_arrays["calibrated"]
        comparison_mask = baseline["melted"] | calibrated["melted"]
        denominator = max(int(comparison_mask.sum()), 1)
        case_report["calibrated_vs_baseline"] = {
            "orientation_change_fraction_in_melted_union": float(
                np.sum(
                    (baseline["orientation_ids"] != calibrated["orientation_ids"])
                    & comparison_mask
                )
                / denominator
            ),
            "hard_boundary_change_fraction_in_melted_union": float(
                np.sum(
                    (baseline["hard_boundary"] != calibrated["hard_boundary"])
                    & comparison_mask
                )
                / denominator
            ),
        }
        arrays[f"case{case_id}__experimental_melt"] = experimental_melt
        report["cases"][str(case_id)] = case_report
        report["status"] = f"case_{case_index + 1}_of_{len(namespace.cases)}"
        _write_json(report_path, report)
        numpy_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(numpy_path, **arrays)

    report["status"] = "complete"
    report["elapsed_seconds"] = time.time() - start
    _write_json(report_path, report)
    print(f"saved {report_path}", flush=True)
    print(f"saved {numpy_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, nargs="+", required=True)
    parser.add_argument("--scales", type=float, nargs=2, required=True)
    parser.add_argument("--n-steps", type=int, default=7500)
    parser.add_argument("--chunk", type=int, default=75)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
