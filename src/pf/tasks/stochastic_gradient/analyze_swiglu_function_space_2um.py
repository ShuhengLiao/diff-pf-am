"""Analyze the production 2 um SwiGLU controller without simulation or loss."""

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
from jax.flatten_util import ravel_pytree

from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as controller,
)


PRODUCTION_SEED = controller.CONTROLLER_INITIALIZATION_SEED
DIAGNOSTIC_SEEDS = tuple(range(99))
RANDOM_HEAD_SEEDS = tuple(range(100))
SWEEP_FIELDS = (
    "row",
    "seed",
    "is_production",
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


def diagnostic_forward(network, tau):
    """Repeat the production algebra while exposing both hidden blocks."""
    features = controller.time_features(tau)
    gate1 = features @ network["W_gate1"] + network["b_gate1"]
    value1 = features @ network["W_value1"] + network["b_value1"]
    hidden1 = jax.nn.silu(gate1) * value1
    gate2 = hidden1 @ network["W_gate2"] + network["b_gate2"]
    value2 = hidden1 @ network["W_value2"] + network["b_value2"]
    hidden2 = jax.nn.silu(gate2) * value2
    raw = jnp.squeeze(hidden2 @ network["W_out"] + network["b_out"], axis=-1)
    return {
        "features": features,
        "hidden1": hidden1,
        "hidden2": hidden2,
        "raw": raw,
    }


def mapped_power(raw):
    return controller.bounded_control(
        raw,
        controller.POWER_MIN_W,
        controller.POWER_MAX_W,
    )


def _curve_statistics(raw, power):
    raw = np.asarray(raw, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    split = controller.ACTIVE_GRID_SIZE // 2
    return {
        "raw_mean": float(np.mean(raw)),
        "raw_std": float(np.std(raw)),
        "raw_min": float(np.min(raw)),
        "raw_max": float(np.max(raw)),
        "raw_peak_to_peak": float(np.ptp(raw)),
        "power_mean_W": float(np.mean(power)),
        "power_std_W": float(np.std(power)),
        "power_min_W": float(np.min(power)),
        "power_max_W": float(np.max(power)),
        "power_peak_to_peak_W": float(np.ptp(power)),
        "power_front_mean_W": float(np.mean(power[:split])),
        "power_back_mean_W": float(np.mean(power[split:])),
        "power_front_minus_back_W": float(
            np.mean(power[:split]) - np.mean(power[split:])
        ),
    }


def kaiming_seed_sweep(tau):
    seeds = (PRODUCTION_SEED, *DIAGNOSTIC_SEEDS)
    rows = []
    raw_curves = []
    power_curves = []
    for row_index, seed in enumerate(seeds):
        parameters = controller.initialize_mlp_parameters(seed=seed)
        raw = np.asarray(controller.apply_mlp(parameters["P"], tau), dtype=np.float32)
        power = np.asarray(mapped_power(raw), dtype=np.float32)
        row = {
            "row": row_index,
            "seed": seed,
            "is_production": int(seed == PRODUCTION_SEED),
            **_curve_statistics(raw, power),
        }
        rows.append(row)
        raw_curves.append(raw)
        power_curves.append(power)
    return (
        rows,
        np.asarray(seeds, dtype=np.int64),
        np.stack(raw_curves),
        np.stack(power_curves),
    )


def _temporal_activity(values):
    array = np.asarray(values, dtype=np.float64)
    centered = array - np.mean(array, axis=0, keepdims=True)
    denominator = float(np.linalg.norm(array))
    ratio = float(np.linalg.norm(centered) / denominator) if denominator else 0.0
    return {
        "mean_by_channel": np.mean(array, axis=0),
        "std_by_channel": np.std(array, axis=0),
        "min_by_channel": np.min(array, axis=0),
        "max_by_channel": np.max(array, axis=0),
        "centered_frobenius_over_frobenius": ratio,
    }


def _scalar_temporal_activity(values):
    array = np.asarray(values, dtype=np.float64)
    centered = array - np.mean(array)
    denominator = float(np.linalg.norm(array))
    return float(np.linalg.norm(centered) / denominator) if denominator else 0.0


def output_head_probe(hidden2, production_network):
    hidden = np.asarray(hidden2, dtype=np.float64)
    production_weight = np.asarray(
        production_network["W_out"], dtype=np.float64
    ).reshape(-1)
    production_bias = float(np.asarray(production_network["b_out"]).reshape(-1)[0])
    contributions = hidden * production_weight[None, :]
    contribution_sum = np.sum(contributions, axis=1)
    production_raw = contribution_sum + production_bias
    production_power = np.asarray(mapped_power(production_raw), dtype=np.float64)

    centered = contributions - np.mean(contributions, axis=0, keepdims=True)
    summed_centered = np.sum(centered, axis=1)
    denominator = float(np.sum(np.linalg.norm(centered, axis=0)))
    cancellation_ratio = (
        float(np.linalg.norm(summed_centered) / denominator) if denominator else 0.0
    )

    sampled_weights = []
    sampled_raw = []
    sampled_power = []
    for seed in RANDOM_HEAD_SEEDS:
        rng = np.random.RandomState(seed)
        weight = rng.normal(
            0.0,
            controller.OUTPUT_WEIGHT_STD,
            size=controller.PARAMETER_SHAPES["W_out"],
        ).astype(np.float32)
        raw = hidden @ weight.astype(np.float64).reshape(-1) + production_bias
        sampled_weights.append(weight.reshape(-1))
        sampled_raw.append(raw)
        sampled_power.append(np.asarray(mapped_power(raw), dtype=np.float64))
    random_raw = np.stack(sampled_raw)
    random_power = np.stack(sampled_power)
    random_power_std = np.std(random_power, axis=1)
    random_power_peak_to_peak = np.ptp(random_power, axis=1)

    return {
        "production_weight": production_weight,
        "production_bias": production_bias,
        "contributions": contributions,
        "contribution_sum": contribution_sum,
        "production_raw": production_raw,
        "production_power": production_power,
        "cancellation_ratio": cancellation_ratio,
        "random_weights": np.stack(sampled_weights),
        "random_raw": random_raw,
        "random_power": random_power,
        "random_power_std_W": random_power_std,
        "random_power_peak_to_peak_W": random_power_peak_to_peak,
        "production_power_std_percentile": float(
            100.0 * np.mean(random_power_std <= np.std(production_power))
        ),
        "production_power_peak_to_peak_percentile": float(
            100.0
            * np.mean(random_power_peak_to_peak <= np.ptp(production_power))
        ),
    }


def pytree_jacobian(parameters, tau, apply_power):
    """Return a dense function Jacobian for one arbitrary parameter pytree."""
    flat_parameters, unravel = ravel_pytree(parameters)

    def power_from_flat(flat):
        return apply_power(unravel(flat), tau)

    jacobian = jax.jit(jax.jacrev(power_from_flat))(flat_parameters)
    return flat_parameters, unravel, power_from_flat, jacobian


def controller_jacobian(parameters, tau):
    def apply_power(network, values):
        return mapped_power(controller.apply_mlp(network, values))

    return pytree_jacobian(parameters["P"], tau, apply_power)


def _normalized_directions(tau):
    tau_host = np.asarray(tau, dtype=np.float64)
    constant = np.ones_like(tau_host)
    tilt = tau_host - np.mean(tau_host)
    high_low = np.concatenate(
        (
            np.ones(controller.ACTIVE_GRID_SIZE // 2, dtype=np.float64),
            -np.ones(controller.ACTIVE_GRID_SIZE // 2, dtype=np.float64),
        )
    )
    directions = {
        "constant": constant,
        "linear_tilt": tilt,
        "high_low": high_low,
    }
    return {name: values / np.linalg.norm(values) for name, values in directions.items()}


def analyze_jacobian(jacobian, tau, *, expected_parameter_count=689):
    matrix = np.asarray(jacobian, dtype=np.float64)
    expected_shape = (controller.ACTIVE_GRID_SIZE, int(expected_parameter_count))
    if matrix.shape != expected_shape:
        raise RuntimeError(f"unexpected controller Jacobian shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("controller Jacobian contains nonfinite values")
    left, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    for mode in range(left.shape[1]):
        pivot = int(np.argmax(np.abs(left[:, mode])))
        if left[pivot, mode] < 0.0:
            left[:, mode] *= -1.0
    energy = singular_values**2
    total_energy = float(np.sum(energy))
    energy_fractions = {
        f"top_{count}": float(np.sum(energy[:count]) / total_energy)
        for count in (1, 2, 5, 10)
    }
    effective_rank = float(total_energy**2 / np.sum(energy**2))
    directions = _normalized_directions(tau)
    couplings = {
        name: float(np.linalg.norm(matrix.T @ direction))
        for name, direction in directions.items()
    }
    couplings["linear_tilt_over_constant"] = (
        couplings["linear_tilt"] / couplings["constant"]
    )
    couplings["high_low_over_constant"] = (
        couplings["high_low"] / couplings["constant"]
    )
    mode_correlations = {
        f"mode_{mode + 1}": {
            name: float(abs(np.dot(left[:, mode], direction)))
            for name, direction in directions.items()
        }
        for mode in range(6)
    }
    return {
        "matrix": matrix,
        "left": left,
        "singular_values": singular_values,
        "energy_fractions": energy_fractions,
        "effective_rank": effective_rank,
        "directions": directions,
        "couplings": couplings,
        "leading_mode_absolute_correlations": mode_correlations,
    }


def _distribution(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "q25": float(np.percentile(array, 25.0)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "q75": float(np.percentile(array, 75.0)),
        "max": float(np.max(array)),
        "std": float(np.std(array)),
    }


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SWEEP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def run(output_dir):
    started = time.perf_counter()
    output = Path(output_dir).expanduser().resolve()
    report_dir = output / "reports"
    numpy_dir = output / "numpy"
    report_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    tau = jnp.asarray(
        controller.normalized_time_grid(controller.ACTIVE_GRID_SIZE, midpoint=True),
        dtype=jnp.float32,
    )
    production_parameters = controller.initialize_mlp_parameters()
    production_network = production_parameters["P"]
    intermediate = diagnostic_forward(production_network, tau)
    production_raw = controller.apply_mlp(production_network, tau)
    np.testing.assert_allclose(
        np.asarray(intermediate["raw"]),
        np.asarray(production_raw),
        rtol=2.0e-6,
        atol=2.0e-7,
    )
    production_power = mapped_power(production_raw)

    sweep_rows, sweep_seeds, sweep_raw, sweep_power = kaiming_seed_sweep(tau)
    head = output_head_probe(intermediate["hidden2"], production_network)
    _, _, _, jacobian = controller_jacobian(production_parameters, tau)
    jacobian_analysis = analyze_jacobian(jacobian, tau)

    input_activity = _temporal_activity(intermediate["features"])
    hidden1_activity = _temporal_activity(intermediate["hidden1"])
    hidden2_activity = _temporal_activity(intermediate["hidden2"])
    raw_activity = _scalar_temporal_activity(production_raw)
    production_stats = _curve_statistics(production_raw, production_power)
    sweep_summary = {}
    for field in (
        "power_mean_W",
        "power_std_W",
        "power_peak_to_peak_W",
        "power_front_minus_back_W",
        "raw_std",
        "raw_peak_to_peak",
    ):
        sweep_summary[field] = _distribution([row[field] for row in sweep_rows])
    sweep_summary["production_power_std_percentile"] = float(
        100.0
        * np.mean(
            np.asarray([row["power_std_W"] for row in sweep_rows])
            <= production_stats["power_std_W"]
        )
    )
    sweep_summary["production_power_peak_to_peak_percentile"] = float(
        100.0
        * np.mean(
            np.asarray([row["power_peak_to_peak_W"] for row in sweep_rows])
            <= production_stats["power_peak_to_peak_W"]
        )
    )

    parameter_count = int(jacobian_analysis["matrix"].shape[1])
    summary = {
        "schema_version": 1,
        "scope": "network_only_no_physics_no_vgg_no_loss_no_optimizer",
        "backend": jax.default_backend(),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "controller": {
            "module": controller.__name__,
            "architecture": [3, 16, 16, 1],
            "features": ["1", "tau_minus_0.5", "tau_minus_0.5_squared"],
            "active_bins": controller.ACTIVE_GRID_SIZE,
            "power_mapping": "500 * (1 + tanh(raw))",
            "power_bounds_W": [controller.POWER_MIN_W, controller.POWER_MAX_W],
            "production_seed": PRODUCTION_SEED,
            "parameter_count": parameter_count,
        },
        "production": production_stats,
        "kaiming_sweep": {
            "count": len(sweep_rows),
            "diagnostic_seeds": list(DIAGNOSTIC_SEEDS),
            **sweep_summary,
        },
        "temporal_activity": {
            "input": input_activity,
            "hidden1": hidden1_activity,
            "hidden2": hidden2_activity,
            "raw_centered_l2_over_l2": raw_activity,
        },
        "output_head": {
            "production_bias": head["production_bias"],
            "production_weight_l2": float(np.linalg.norm(head["production_weight"])),
            "cancellation_ratio": head["cancellation_ratio"],
            "production_power_std_W": float(np.std(head["production_power"])),
            "production_power_peak_to_peak_W": float(np.ptp(head["production_power"])),
            "random_head_count": len(RANDOM_HEAD_SEEDS),
            "random_head_power_std_W": _distribution(head["random_power_std_W"]),
            "random_head_power_peak_to_peak_W": _distribution(
                head["random_power_peak_to_peak_W"]
            ),
            "production_power_std_percentile": head[
                "production_power_std_percentile"
            ],
            "production_power_peak_to_peak_percentile": head[
                "production_power_peak_to_peak_percentile"
            ],
        },
        "jacobian": {
            "shape": list(jacobian_analysis["matrix"].shape),
            "finite": True,
            "singular_values": jacobian_analysis["singular_values"],
            "squared_energy_fractions": jacobian_analysis["energy_fractions"],
            "participation_ratio_effective_rank": jacobian_analysis[
                "effective_rank"
            ],
            "couplings": jacobian_analysis["couplings"],
            "leading_mode_absolute_correlations": jacobian_analysis[
                "leading_mode_absolute_correlations"
            ],
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }

    csv_path = report_dir / "kaiming_seed_sweep.csv"
    summary_path = report_dir / "swiglu_function_space_summary.json"
    arrays_path = numpy_dir / "swiglu_function_space_arrays.npz"
    _atomic_csv(csv_path, sweep_rows)
    _atomic_json(summary_path, summary)
    _atomic_savez(
        arrays_path,
        tau_active=np.asarray(tau, dtype=np.float32),
        sweep_seeds=sweep_seeds,
        sweep_is_production=np.asarray(
            [row["is_production"] for row in sweep_rows], dtype=np.int8
        ),
        sweep_raw=sweep_raw.astype(np.float32),
        sweep_power=sweep_power.astype(np.float32),
        features=np.asarray(intermediate["features"], dtype=np.float32),
        hidden1=np.asarray(intermediate["hidden1"], dtype=np.float32),
        hidden2=np.asarray(intermediate["hidden2"], dtype=np.float32),
        production_raw=np.asarray(production_raw, dtype=np.float32),
        production_power=np.asarray(production_power, dtype=np.float32),
        production_head_weights=head["production_weight"].astype(np.float32),
        production_head_bias=np.asarray(head["production_bias"], dtype=np.float32),
        output_head_contributions=head["contributions"].astype(np.float32),
        output_head_contribution_sum=head["contribution_sum"].astype(np.float32),
        random_head_seeds=np.asarray(RANDOM_HEAD_SEEDS, dtype=np.int32),
        random_head_weights=head["random_weights"].astype(np.float32),
        random_head_raw=head["random_raw"].astype(np.float32),
        random_head_power=head["random_power"].astype(np.float32),
        singular_values=jacobian_analysis["singular_values"].astype(np.float64),
        leading_left_modes=jacobian_analysis["left"][:, :6].astype(np.float64),
        direction_constant=jacobian_analysis["directions"]["constant"],
        direction_linear_tilt=jacobian_analysis["directions"]["linear_tilt"],
        direction_high_low=jacobian_analysis["directions"]["high_low"],
    )
    return {
        "csv": csv_path,
        "summary": summary_path,
        "arrays": arrays_path,
        "summary_payload": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    outputs = run(arguments.output_dir)
    for name in ("csv", "summary", "arrays"):
        print(f"{name}={outputs[name]}")
    print(
        "production_power_W="
        f"{outputs['summary_payload']['production']['power_min_W']:.6f}/"
        f"{outputs['summary_payload']['production']['power_mean_W']:.6f}/"
        f"{outputs['summary_payload']['production']['power_max_W']:.6f}"
    )
    print(
        "jacobian_shape="
        f"{tuple(outputs['summary_payload']['jacobian']['shape'])}"
    )


if __name__ == "__main__":
    main()
