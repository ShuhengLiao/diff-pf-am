"""Compare two network-only controller function spaces to a saved baseline."""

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
    analyze_swiglu_function_space_2um as function_space,
)
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as production,
)


MOZAFFAR_REPOSITORY = "https://github.com/mojtabamozaffar/differentiable-simulation-am"
MOZAFFAR_COMMIT = "a20994c4a1ed7182908fb47bcf86b2357a848ab2"
MOZAFFAR_DEMO_SEED = 1
NO_BIAS_SEEDS = (production.CONTROLLER_INITIALIZATION_SEED, *range(99))
MOZAFFAR_SEEDS = tuple(range(100))
NO_BIAS_PARAMETER_COUNT = 688
MOZAFFAR_PARAMETER_COUNT = 2801
CSV_FIELDS = (
    "case",
    "row",
    "seed",
    "is_reference",
    *function_space.SWEEP_FIELDS[3:],
)


def initialize_swiglu_no_output_bias(seed=production.CONTROLLER_INITIALIZATION_SEED):
    """Return production parameters with the output bias leaf removed."""
    network = production.initialize_mlp_parameters(seed=seed)["P"]
    return {name: value for name, value in network.items() if name != "b_out"}


def apply_swiglu_no_output_bias_raw(network, tau):
    features = production.time_features(tau)
    gate1 = features @ network["W_gate1"] + network["b_gate1"]
    value1 = features @ network["W_value1"] + network["b_value1"]
    hidden1 = jax.nn.silu(gate1) * value1
    gate2 = hidden1 @ network["W_gate2"] + network["b_gate2"]
    value2 = hidden1 @ network["W_value2"] + network["b_value2"]
    hidden2 = jax.nn.silu(gate2) * value2
    return jnp.squeeze(hidden2 @ network["W_out"], axis=-1)


def apply_swiglu_no_output_bias_power(network, tau):
    return function_space.mapped_power(apply_swiglu_no_output_bias_raw(network, tau))


def initialize_mozaffar_repo_parameters(seed=MOZAFFAR_DEMO_SEED):
    """Reproduce the notebook's row-interleaved legacy NumPy RNG sequence."""
    rng = np.random.RandomState(int(seed))
    W1 = np.empty((50, 3), dtype=np.float32)
    b1 = np.empty((50,), dtype=np.float32)
    for row in range(50):
        for column in range(3):
            W1[row, column] = (
                rng.randn() * np.sqrt(2.0 / 3.0) * 10.0
            )
        b1[row] = rng.uniform(-0.5, 0.5)

    W2 = np.empty((50, 50), dtype=np.float32)
    b2 = np.empty((50,), dtype=np.float32)
    for row in range(50):
        for column in range(50):
            W2[row, column] = (
                rng.randn() * np.sqrt(2.0 / 50.0) * 5.0
            )
        b2[row] = rng.uniform(-0.5, 0.5)

    W3 = np.empty((1, 50), dtype=np.float32)
    b3 = np.empty((1,), dtype=np.float32)
    for row in range(1):
        for column in range(50):
            W3[row, column] = (
                rng.randn() * np.sqrt(2.0 / 50.0) * 2.0
            )
        b3[row] = rng.uniform(-0.5, 0.5)

    return {
        "W1": jnp.asarray(W1),
        "b1": jnp.asarray(b1),
        "W2": jnp.asarray(W2),
        "b2": jnp.asarray(b2),
        "W3": jnp.asarray(W3),
        "b3": jnp.asarray(b3),
    }


def apply_mozaffar_repo(network, tau):
    """Return notebook preactivation, normalized factor, and comparison power."""
    values = jnp.asarray(tau, dtype=jnp.float32)
    centered = values - jnp.asarray(0.5, dtype=values.dtype)
    features = jnp.stack(
        (jnp.ones_like(centered), centered, centered**2), axis=-1
    )
    hidden1 = jnp.tanh(features @ network["W1"].T + network["b1"])
    hidden2 = jnp.tanh(hidden1 @ network["W2"].T + network["b2"])
    preactivation = jnp.squeeze(
        hidden2 @ network["W3"].T + network["b3"], axis=-1
    )
    normalized_power_factor = (
        jnp.tanh(preactivation) + jnp.asarray(1.0, dtype=values.dtype)
    ) / jnp.asarray(2.0, dtype=values.dtype)
    comparison_power_W = jnp.asarray(1000.0, dtype=values.dtype) * normalized_power_factor
    return {
        "preactivation": preactivation,
        "normalized_power_factor": normalized_power_factor,
        "comparison_power_W": comparison_power_W,
    }


def apply_mozaffar_repo_power(network, tau):
    return apply_mozaffar_repo(network, tau)["comparison_power_W"]


def _parameter_count(parameters):
    flat, _ = ravel_pytree(parameters)
    return int(flat.size)


def _sweep(case, seeds, reference_seed, initializer, raw_and_power):
    rows = []
    raw_curves = []
    power_curves = []
    for row_index, seed in enumerate(seeds):
        raw, power = raw_and_power(initializer(seed))
        raw_host = np.asarray(raw, dtype=np.float32)
        power_host = np.asarray(power, dtype=np.float32)
        rows.append(
            {
                "case": case,
                "row": row_index,
                "seed": int(seed),
                "is_reference": int(seed == reference_seed),
                **function_space._curve_statistics(raw_host, power_host),
            }
        )
        raw_curves.append(raw_host)
        power_curves.append(power_host)
    return rows, np.stack(raw_curves), np.stack(power_curves)


def _sweep_summary(rows):
    return {
        field: function_space._distribution([row[field] for row in rows])
        for field in (
            "power_mean_W",
            "power_std_W",
            "power_peak_to_peak_W",
            "power_front_minus_back_W",
        )
    }


def _baseline_sweep_rows(arrays):
    rows = []
    for row_index, (seed, raw, power) in enumerate(
        zip(
            arrays["sweep_seeds"],
            arrays["sweep_raw"],
            arrays["sweep_power"],
            strict=True,
        )
    ):
        seed_value = int(seed)
        rows.append(
            {
                "case": "production_swiglu",
                "row": row_index,
                "seed": seed_value,
                "is_reference": int(
                    seed_value == production.CONTROLLER_INITIALIZATION_SEED
                ),
                **function_space._curve_statistics(raw, power),
            }
        )
    if len(rows) != 100 or sum(row["is_reference"] for row in rows) != 1:
        raise RuntimeError("baseline seed sweep contract changed")
    return rows


def _jacobian_case(parameters, tau, apply_power, expected_parameter_count):
    _, _, _, jacobian = function_space.pytree_jacobian(
        parameters, tau, apply_power
    )
    return function_space.analyze_jacobian(
        jacobian,
        tau,
        expected_parameter_count=expected_parameter_count,
    )


def _case_summary(raw, power, jacobian_analysis):
    return {
        "curve": function_space._curve_statistics(raw, power),
        "parameter_count": int(jacobian_analysis["matrix"].shape[1]),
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


def _load_baseline(summary_path, arrays_path):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    with np.load(Path(arrays_path), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    if summary["controller"]["parameter_count"] != 689:
        raise RuntimeError("baseline must be the 689-parameter production SwiGLU")
    if summary["controller"]["active_bins"] != production.ACTIVE_GRID_SIZE:
        raise RuntimeError("baseline active-bin count changed")
    if arrays["tau_active"].shape != (production.ACTIVE_GRID_SIZE,):
        raise RuntimeError("baseline time grid shape changed")
    if arrays["singular_values"].shape != (production.ACTIVE_GRID_SIZE,):
        raise RuntimeError("baseline singular spectrum shape changed")
    if not np.all(np.isfinite(arrays["singular_values"])):
        raise RuntimeError("baseline singular spectrum is nonfinite")
    return summary, arrays


def _atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run(baseline_summary_path, baseline_arrays_path, output_dir):
    started = time.perf_counter()
    baseline_summary, baseline_arrays = _load_baseline(
        baseline_summary_path, baseline_arrays_path
    )
    tau_host = np.asarray(baseline_arrays["tau_active"], dtype=np.float32)
    tau = jnp.asarray(tau_host, dtype=jnp.float32)

    no_bias_parameters = initialize_swiglu_no_output_bias()
    if _parameter_count(no_bias_parameters) != NO_BIAS_PARAMETER_COUNT:
        raise RuntimeError("no-bias parameter count changed")
    no_bias_raw = apply_swiglu_no_output_bias_raw(no_bias_parameters, tau)
    no_bias_power = apply_swiglu_no_output_bias_power(no_bias_parameters, tau)
    no_bias_jacobian = _jacobian_case(
        no_bias_parameters,
        tau,
        apply_swiglu_no_output_bias_power,
        NO_BIAS_PARAMETER_COUNT,
    )

    mozaffar_parameters = initialize_mozaffar_repo_parameters()
    if _parameter_count(mozaffar_parameters) != MOZAFFAR_PARAMETER_COUNT:
        raise RuntimeError("Mozaffar parameter count changed")
    mozaffar_forward = apply_mozaffar_repo(mozaffar_parameters, tau)
    mozaffar_jacobian = _jacobian_case(
        mozaffar_parameters,
        tau,
        apply_mozaffar_repo_power,
        MOZAFFAR_PARAMETER_COUNT,
    )

    no_bias_rows, no_bias_sweep_raw, no_bias_sweep_power = _sweep(
        "swiglu_no_output_bias",
        NO_BIAS_SEEDS,
        production.CONTROLLER_INITIALIZATION_SEED,
        initialize_swiglu_no_output_bias,
        lambda parameters: (
            apply_swiglu_no_output_bias_raw(parameters, tau),
            apply_swiglu_no_output_bias_power(parameters, tau),
        ),
    )
    mozaffar_rows, mozaffar_sweep_raw, mozaffar_sweep_power = _sweep(
        "mozaffar_repo",
        MOZAFFAR_SEEDS,
        MOZAFFAR_DEMO_SEED,
        initialize_mozaffar_repo_parameters,
        lambda parameters: (
            apply_mozaffar_repo(parameters, tau)["preactivation"],
            apply_mozaffar_repo_power(parameters, tau),
        ),
    )
    baseline_rows = _baseline_sweep_rows(baseline_arrays)

    production_case = {
        "curve": baseline_summary["production"],
        "parameter_count": baseline_summary["controller"]["parameter_count"],
        "jacobian_shape": baseline_summary["jacobian"]["shape"],
        "jacobian_finite": baseline_summary["jacobian"]["finite"],
        "singular_values": baseline_summary["jacobian"]["singular_values"],
        "squared_energy_fractions": baseline_summary["jacobian"][
            "squared_energy_fractions"
        ],
        "participation_ratio_effective_rank": baseline_summary["jacobian"][
            "participation_ratio_effective_rank"
        ],
        "couplings": baseline_summary["jacobian"]["couplings"],
    }
    summary = {
        "schema_version": 1,
        "scope": "network_only_no_physics_no_vgg_no_loss_no_optimizer",
        "backend": jax.default_backend(),
        "active_bins": production.ACTIVE_GRID_SIZE,
        "mozaffar_repo": {
            "repository": MOZAFFAR_REPOSITORY,
            "commit": MOZAFFAR_COMMIT,
            "architecture": [3, 50, 50, 1],
            "features": ["1", "tau_minus_0.5", "tau_minus_0.5_squared"],
            "hidden_activation": "tanh",
            "output_activation": "tanh_then_unit_interval",
            "physical_comparison_mapping": "1000 * normalized_power_factor",
            "demo_seed": MOZAFFAR_DEMO_SEED,
            "rng": "legacy_numpy_randomstate_row_interleaved",
            "weight_scales": [
                "sqrt(2/3)*10",
                "sqrt(2/50)*5",
                "sqrt(2/50)*2",
            ],
            "bias_initialization": "Uniform(-0.5,0.5)",
        },
        "cases": {
            "production_swiglu": production_case,
            "swiglu_no_output_bias": _case_summary(
                no_bias_raw, no_bias_power, no_bias_jacobian
            ),
            "mozaffar_repo": _case_summary(
                mozaffar_forward["preactivation"],
                mozaffar_forward["comparison_power_W"],
                mozaffar_jacobian,
            ),
        },
        "seed_sweeps": {
            "production_swiglu": baseline_summary["kaiming_sweep"],
            "swiglu_no_output_bias": {
                "count": len(no_bias_rows),
                "seeds": list(NO_BIAS_SEEDS),
                **_sweep_summary(no_bias_rows),
            },
            "mozaffar_repo": {
                "count": len(mozaffar_rows),
                "seeds": list(MOZAFFAR_SEEDS),
                **_sweep_summary(mozaffar_rows),
            },
        },
        "runtime_seconds": float(time.perf_counter() - started),
    }

    output = Path(output_dir).expanduser().resolve()
    csv_path = output / "reports" / "controller_seed_sweeps_ab.csv"
    summary_path = output / "reports" / "controller_function_space_ab_summary.json"
    arrays_path = output / "numpy" / "controller_function_space_ab_arrays.npz"
    _atomic_csv(csv_path, [*baseline_rows, *no_bias_rows, *mozaffar_rows])
    function_space._atomic_json(summary_path, summary)
    function_space._atomic_savez(
        arrays_path,
        tau_active=tau_host,
        production_reference_power=np.asarray(
            baseline_arrays["production_power"], dtype=np.float32
        ),
        production_sweep_seeds=np.asarray(
            baseline_arrays["sweep_seeds"], dtype=np.int64
        ),
        production_sweep_is_reference=np.asarray(
            baseline_arrays["sweep_is_production"], dtype=np.int8
        ),
        production_sweep_power=np.asarray(
            baseline_arrays["sweep_power"], dtype=np.float32
        ),
        production_singular_values=np.asarray(
            baseline_arrays["singular_values"], dtype=np.float64
        ),
        production_leading_left_modes=np.asarray(
            baseline_arrays["leading_left_modes"], dtype=np.float64
        ),
        no_bias_reference_raw=np.asarray(no_bias_raw, dtype=np.float32),
        no_bias_reference_power=np.asarray(no_bias_power, dtype=np.float32),
        no_bias_sweep_seeds=np.asarray(NO_BIAS_SEEDS, dtype=np.int64),
        no_bias_sweep_is_reference=np.asarray(
            [seed == production.CONTROLLER_INITIALIZATION_SEED for seed in NO_BIAS_SEEDS],
            dtype=np.int8,
        ),
        no_bias_sweep_raw=no_bias_sweep_raw.astype(np.float32),
        no_bias_sweep_power=no_bias_sweep_power.astype(np.float32),
        no_bias_singular_values=no_bias_jacobian["singular_values"].astype(np.float64),
        no_bias_leading_left_modes=no_bias_jacobian["left"][:, :6].astype(np.float64),
        mozaffar_reference_preactivation=np.asarray(
            mozaffar_forward["preactivation"], dtype=np.float32
        ),
        mozaffar_reference_normalized=np.asarray(
            mozaffar_forward["normalized_power_factor"], dtype=np.float32
        ),
        mozaffar_reference_power=np.asarray(
            mozaffar_forward["comparison_power_W"], dtype=np.float32
        ),
        mozaffar_sweep_seeds=np.asarray(MOZAFFAR_SEEDS, dtype=np.int32),
        mozaffar_sweep_is_reference=np.asarray(
            [seed == MOZAFFAR_DEMO_SEED for seed in MOZAFFAR_SEEDS], dtype=np.int8
        ),
        mozaffar_sweep_raw=mozaffar_sweep_raw.astype(np.float32),
        mozaffar_sweep_power=mozaffar_sweep_power.astype(np.float32),
        mozaffar_singular_values=mozaffar_jacobian["singular_values"].astype(np.float64),
        mozaffar_leading_left_modes=mozaffar_jacobian["left"][:, :6].astype(np.float64),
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
