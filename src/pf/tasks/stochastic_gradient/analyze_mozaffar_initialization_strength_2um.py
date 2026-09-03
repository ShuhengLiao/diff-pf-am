"""Sweep a global strength on the verified Mozaffar initialization."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as controller_ablation,
)
from src.pf.tasks.stochastic_gradient import (
    analyze_swiglu_function_space_2um as function_space,
)
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as production,
)


NEW_ALPHAS = (0.25, 0.40, 0.55, 0.70, 0.85)
BASELINE_ALPHA = 1.0
ALL_ALPHAS = (*NEW_ALPHAS, BASELINE_ALPHA)
SEEDS = tuple(range(100))
REFERENCE_SEED = 1
LOW_BOUND_W = 50.0
HIGH_BOUND_W = 950.0
TARGET_HIGH_W = 600.0
TARGET_LOW_W = 100.0
CSV_FIELDS = (
    "alpha",
    "seed",
    "is_reference",
    "low_bound",
    "high_bound",
    *function_space.SWEEP_FIELDS[3:],
)
SUMMARY_SWEEP_FIELDS = (
    "raw_mean",
    "raw_std",
    "raw_min",
    "raw_max",
    "raw_peak_to_peak",
    "power_mean_W",
    "power_std_W",
    "power_min_W",
    "power_max_W",
    "power_peak_to_peak_W",
    "power_front_mean_W",
    "power_back_mean_W",
    "power_front_minus_back_W",
)


def alpha_key(alpha):
    return f"{float(alpha):.2f}"


def scale_mozaffar_parameters(parameters, alpha):
    """Scale every initialized Mozaffar parameter by one diagnostic strength."""
    value = np.float32(alpha)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("alpha must be finite and positive")
    expected = {"W1", "b1", "W2", "b2", "W3", "b3"}
    if set(parameters) != expected:
        raise ValueError("unexpected Mozaffar parameter tree")
    return {
        name: jnp.asarray(parameter, dtype=jnp.float32)
        * jnp.asarray(value, dtype=jnp.float32)
        for name, parameter in parameters.items()
    }


def initialize_scaled_mozaffar_parameters(seed, alpha):
    base = controller_ablation.initialize_mozaffar_repo_parameters(seed=seed)
    return scale_mozaffar_parameters(base, alpha)


def _row(alpha, seed, raw, power):
    statistics = function_space._curve_statistics(raw, power)
    return {
        "alpha": float(alpha),
        "seed": int(seed),
        "is_reference": int(seed == REFERENCE_SEED),
        "low_bound": int(statistics["power_min_W"] < LOW_BOUND_W),
        "high_bound": int(statistics["power_max_W"] > HIGH_BOUND_W),
        **statistics,
    }


def sweep_alpha(alpha, tau):
    rows = []
    raw_curves = []
    power_curves = []
    for seed in SEEDS:
        parameters = initialize_scaled_mozaffar_parameters(seed, alpha)
        forward = controller_ablation.apply_mozaffar_repo(parameters, tau)
        raw = np.asarray(forward["preactivation"], dtype=np.float32)
        power = np.asarray(forward["comparison_power_W"], dtype=np.float32)
        rows.append(_row(alpha, seed, raw, power))
        raw_curves.append(raw)
        power_curves.append(power)
    return rows, np.stack(raw_curves), np.stack(power_curves)


def _import_alpha_one_rows(baseline_arrays):
    seeds = np.asarray(baseline_arrays["mozaffar_sweep_seeds"], dtype=np.int64)
    raw = np.asarray(baseline_arrays["mozaffar_sweep_raw"], dtype=np.float32)
    power = np.asarray(baseline_arrays["mozaffar_sweep_power"], dtype=np.float32)
    if seeds.tolist() != list(SEEDS):
        raise RuntimeError("alpha=1 baseline seeds changed")
    if raw.shape != (100, 134) or power.shape != (100, 134):
        raise RuntimeError("alpha=1 baseline curve shapes changed")
    rows = [
        _row(BASELINE_ALPHA, seed, raw_curve, power_curve)
        for seed, raw_curve, power_curve in zip(seeds, raw, power, strict=True)
    ]
    return rows, raw, power


def _sweep_summary(rows):
    return {
        "count": len(rows),
        "seed_power_global_min_W": float(
            min(row["power_min_W"] for row in rows)
        ),
        "seed_power_global_max_W": float(
            max(row["power_max_W"] for row in rows)
        ),
        "low_bound_seed_count": int(sum(row["low_bound"] for row in rows)),
        "high_bound_seed_count": int(sum(row["high_bound"] for row in rows)),
        "distributions": {
            field: function_space._distribution([row[field] for row in rows])
            for field in SUMMARY_SWEEP_FIELDS
        },
    }


def _reference_summary(raw, power, jacobian_analysis):
    return {
        "seed": REFERENCE_SEED,
        "curve": function_space._curve_statistics(raw, power),
        "parameter_count": controller_ablation.MOZAFFAR_PARAMETER_COUNT,
        "jacobian_shape": list(jacobian_analysis["matrix"].shape),
        "jacobian_finite": True,
        "singular_values": jacobian_analysis["singular_values"],
        "squared_energy_fractions": jacobian_analysis["energy_fractions"],
        "participation_ratio_effective_rank": jacobian_analysis[
            "effective_rank"
        ],
        "couplings": jacobian_analysis["couplings"],
        "leading_mode_absolute_correlations": jacobian_analysis[
            "leading_mode_absolute_correlations"
        ],
    }


def _load_ab_baseline(summary_path, arrays_path):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    with np.load(Path(arrays_path), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    if summary["active_bins"] != production.ACTIVE_GRID_SIZE:
        raise RuntimeError("baseline active-bin count changed")
    mozaffar = summary["cases"]["mozaffar_repo"]
    if mozaffar["parameter_count"] != controller_ablation.MOZAFFAR_PARAMETER_COUNT:
        raise RuntimeError("baseline Mozaffar parameter count changed")
    if mozaffar["jacobian_shape"] != [134, 2801]:
        raise RuntimeError("baseline Mozaffar Jacobian shape changed")
    if not mozaffar["jacobian_finite"]:
        raise RuntimeError("baseline Mozaffar Jacobian is nonfinite")
    required = {
        "tau_active": (134,),
        "production_sweep_power": (100, 134),
        "mozaffar_reference_preactivation": (134,),
        "mozaffar_reference_power": (134,),
        "mozaffar_sweep_seeds": (100,),
        "mozaffar_sweep_raw": (100, 134),
        "mozaffar_sweep_power": (100, 134),
        "mozaffar_singular_values": (134,),
        "mozaffar_leading_left_modes": (134, 6),
    }
    for name, shape in required.items():
        if name not in arrays or arrays[name].shape != shape:
            raise RuntimeError(f"baseline array {name} shape changed")
        if not np.all(np.isfinite(arrays[name])):
            raise RuntimeError(f"baseline array {name} is nonfinite")
    return summary, arrays


def _alpha_one_reference_summary(baseline_summary):
    original = baseline_summary["cases"]["mozaffar_repo"]
    return {
        **original,
        "seed": REFERENCE_SEED,
        "source": "imported_from_controller_function_space_ablation",
    }


def _production_summary(baseline_summary, baseline_arrays):
    power = np.asarray(baseline_arrays["production_sweep_power"], dtype=np.float32)
    rows = []
    seeds = np.asarray(baseline_arrays["production_sweep_seeds"], dtype=np.int64)
    for seed, curve in zip(seeds, power, strict=True):
        placeholder_raw = np.arctanh(
            np.clip(curve / np.float32(500.0) - np.float32(1.0), -0.999999, 0.999999)
        )
        rows.append(_row(np.nan, int(seed), placeholder_raw, curve))
    return {
        "reference": baseline_summary["cases"]["production_swiglu"],
        "seed_sweep": _sweep_summary(rows),
    }


def _atomic_csv(path, rows):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination)


def run(baseline_summary_path, baseline_arrays_path, output_dir):
    started = time.perf_counter()
    baseline_summary, baseline_arrays = _load_ab_baseline(
        baseline_summary_path, baseline_arrays_path
    )
    tau_host = np.asarray(baseline_arrays["tau_active"], dtype=np.float32)
    tau = jnp.asarray(tau_host, dtype=jnp.float32)

    rows_by_alpha = {}
    raw_by_alpha = {}
    power_by_alpha = {}
    singular_values_by_alpha = {}
    leading_modes_by_alpha = {}
    references = {}

    for alpha in NEW_ALPHAS:
        rows, raw, power = sweep_alpha(alpha, tau)
        reference_index = SEEDS.index(REFERENCE_SEED)
        parameters = initialize_scaled_mozaffar_parameters(REFERENCE_SEED, alpha)
        jacobian = controller_ablation._jacobian_case(
            parameters,
            tau,
            controller_ablation.apply_mozaffar_repo_power,
            controller_ablation.MOZAFFAR_PARAMETER_COUNT,
        )
        key = alpha_key(alpha)
        rows_by_alpha[key] = rows
        raw_by_alpha[key] = raw
        power_by_alpha[key] = power
        singular_values_by_alpha[key] = jacobian["singular_values"]
        leading_modes_by_alpha[key] = jacobian["left"][:, :6]
        references[key] = _reference_summary(
            raw[reference_index], power[reference_index], jacobian
        )

    alpha_one_rows, alpha_one_raw, alpha_one_power = _import_alpha_one_rows(
        baseline_arrays
    )
    alpha_one_key = alpha_key(BASELINE_ALPHA)
    rows_by_alpha[alpha_one_key] = alpha_one_rows
    raw_by_alpha[alpha_one_key] = alpha_one_raw
    power_by_alpha[alpha_one_key] = alpha_one_power
    singular_values_by_alpha[alpha_one_key] = np.asarray(
        baseline_arrays["mozaffar_singular_values"], dtype=np.float64
    )
    leading_modes_by_alpha[alpha_one_key] = np.asarray(
        baseline_arrays["mozaffar_leading_left_modes"], dtype=np.float64
    )
    references[alpha_one_key] = _alpha_one_reference_summary(baseline_summary)

    target_power = np.asarray(
        production.high_low_target_power(
            tau, high_power_W=TARGET_HIGH_W, low_power_W=TARGET_LOW_W
        ),
        dtype=np.float32,
    )
    if not (
        np.all(target_power[:67] == TARGET_HIGH_W)
        and np.all(target_power[67:] == TARGET_LOW_W)
    ):
        raise RuntimeError("visual target must be exactly 67 bins at 600/100 W")

    summary = {
        "schema_version": 1,
        "scope": "network_only_initialization_strength_no_physics_or_loss",
        "backend": jax.default_backend(),
        "alphas": list(ALL_ALPHAS),
        "seeds": list(SEEDS),
        "reference_seed": REFERENCE_SEED,
        "parameter_count": controller_ablation.MOZAFFAR_PARAMETER_COUNT,
        "scaling": "all_initialized_parameter_leaves_times_alpha",
        "alpha_is_trainable": False,
        "low_bound_W": LOW_BOUND_W,
        "high_bound_W": HIGH_BOUND_W,
        "visual_target": {
            "high_W": TARGET_HIGH_W,
            "low_W": TARGET_LOW_W,
            "front_bins": 67,
            "back_bins": 67,
            "selection_role": "visual_reference_only",
        },
        "production_baseline": _production_summary(
            baseline_summary, baseline_arrays
        ),
        "alpha_cases": {
            alpha_key(alpha): {
                "alpha": alpha,
                "source": (
                    "imported_existing_baseline"
                    if alpha == BASELINE_ALPHA
                    else "computed"
                ),
                "seed_sweep": _sweep_summary(rows_by_alpha[alpha_key(alpha)]),
                "reference": references[alpha_key(alpha)],
            }
            for alpha in ALL_ALPHAS
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }

    output = Path(output_dir).expanduser().resolve()
    csv_path = output / "reports" / "mozaffar_alpha_seed_sweep.csv"
    summary_path = output / "reports" / "mozaffar_alpha_summary.json"
    arrays_path = output / "numpy" / "mozaffar_alpha_arrays.npz"
    all_rows = [
        row
        for alpha in ALL_ALPHAS
        for row in rows_by_alpha[alpha_key(alpha)]
    ]
    _atomic_csv(csv_path, all_rows)
    function_space._atomic_json(summary_path, summary)
    function_space._atomic_savez(
        arrays_path,
        alphas=np.asarray(ALL_ALPHAS, dtype=np.float32),
        seeds=np.asarray(SEEDS, dtype=np.int32),
        tau_active=tau_host,
        target_power=target_power,
        sweep_raw=np.stack(
            [raw_by_alpha[alpha_key(alpha)] for alpha in ALL_ALPHAS]
        ).astype(np.float32),
        sweep_power=np.stack(
            [power_by_alpha[alpha_key(alpha)] for alpha in ALL_ALPHAS]
        ).astype(np.float32),
        reference_raw=np.stack(
            [
                raw_by_alpha[alpha_key(alpha)][REFERENCE_SEED]
                for alpha in ALL_ALPHAS
            ]
        ).astype(np.float32),
        reference_power=np.stack(
            [
                power_by_alpha[alpha_key(alpha)][REFERENCE_SEED]
                for alpha in ALL_ALPHAS
            ]
        ).astype(np.float32),
        singular_values=np.stack(
            [
                singular_values_by_alpha[alpha_key(alpha)]
                for alpha in ALL_ALPHAS
            ]
        ).astype(np.float64),
        leading_left_modes=np.stack(
            [leading_modes_by_alpha[alpha_key(alpha)] for alpha in ALL_ALPHAS]
        ).astype(np.float64),
    )
    return {"csv": csv_path, "summary": summary_path, "arrays": arrays_path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-summary", required=True, type=Path)
    parser.add_argument("--baseline-arrays", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    outputs = run(
        arguments.baseline_summary,
        arguments.baseline_arrays,
        arguments.output_dir,
    )
    for name, path in outputs.items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
