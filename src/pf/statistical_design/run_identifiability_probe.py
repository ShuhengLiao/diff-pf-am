"""Probe which final-state statistics identify active power controls."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.statistical_design.config import make_reduced_descriptor_config
from src.pf.statistical_design.descriptors import describe_statistical_volume
from src.pf.statistical_design.identifiability import (
    describe_identifiability_profiles,
    identifiability_feature_groups,
)
from src.pf.statistical_design.optimization import write_json
from src.pf.statistical_design.problem import (
    build_reduced_problem,
    differentiable_melt_coverage,
    hard_melt_roi,
    interpolate_power_controls,
    load_initial_eta,
    power_control_times,
    target_power_control_values,
)


ABLATIONS = (
    ("current", ("current",)),
    ("plus_local_scale", ("current", "local_scale")),
    (
        "plus_local_density",
        ("current", "local_scale", "local_density"),
    ),
    (
        "plus_local_cld",
        ("current", "local_scale", "local_density", "local_cld"),
    ),
)


def default_output_directory():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{stamp}_power_identifiability_probe"


def _concatenate_groups(groups, names):
    return np.concatenate([np.asarray(groups[name]).reshape(-1) for name in names])


def _svd_report(matrix):
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    relative = singular_values / largest if largest > 0.0 else np.zeros_like(singular_values)
    smallest = float(singular_values[-1]) if singular_values.size else 0.0
    condition = largest / smallest if smallest > 0.0 else float("inf")
    squared = singular_values * singular_values
    effective_dimension = (
        float(np.sum(squared) ** 2 / np.sum(squared * squared))
        if np.sum(squared * squared) > 0.0
        else 0.0
    )
    norms = np.linalg.norm(matrix, axis=0)
    normalized = matrix / np.maximum(norms[None, :], 1.0e-30)
    cosine = normalized.T @ normalized
    np.fill_diagonal(cosine, 0.0)
    maximum_correlation = float(np.max(np.abs(cosine)))
    return {
        "feature_count": int(matrix.shape[0]),
        "control_count": int(matrix.shape[1]),
        "singular_values": singular_values.tolist(),
        "relative_singular_values": relative.tolist(),
        "rank_relative_1e-2": int(np.count_nonzero(relative >= 1.0e-2)),
        "rank_relative_1e-3": int(np.count_nonzero(relative >= 1.0e-3)),
        "rank_relative_1e-6": int(np.count_nonzero(relative >= 1.0e-6)),
        "condition_number": condition,
        "effective_dimension": effective_dimension,
        "control_column_norms_per_w": norms.tolist(),
        "maximum_absolute_column_cosine": maximum_correlation,
        "least_observable_control_direction": right_vectors[-1].tolist(),
    }, singular_values, right_vectors


def _tree_to_dictionary(tree):
    return {name: np.asarray(value) for name, value in tree._asdict().items()}


def run(
    output_directory,
    *,
    seed=1,
    x_bins=8,
    finite_difference_step_w=2.0,
):
    output = Path(output_directory)
    for name in ("logs", "reports", "numpy"):
        (output / name).mkdir(parents=True, exist_ok=True)

    problem = build_reduced_problem()
    initial_eta = load_initial_eta(seed)
    target_controls = target_power_control_values(problem.time_grid)
    target_power = interpolate_power_controls(target_controls, problem.time_grid)
    roi, _ = hard_melt_roi(problem, target_power)
    config = make_reduced_descriptor_config(roi)

    def observables(control_values):
        power = interpolate_power_controls(control_values, problem.time_grid)
        final_eta = problem.simulate_one(initial_eta, power)
        melt = differentiable_melt_coverage(
            problem, power, roi, x_bins=config.x_bins
        )
        descriptor = describe_statistical_volume(
            final_eta,
            config,
            melt_coverage_by_x=melt.by_x,
            melt_coverage=melt.total,
        )
        profiles = describe_identifiability_profiles(
            final_eta, config, x_bins=int(x_bins)
        )
        return descriptor, profiles

    observable_function = jax.jit(observables)
    target_descriptor, target_profiles = observable_function(target_controls)
    target_descriptor.density.block_until_ready()
    target_validity_xz = target_descriptor.validity_xz_by_x
    target_validity_yz = target_descriptor.validity_yz_by_x

    def features(control_values):
        descriptor, profiles = observables(control_values)
        return identifiability_feature_groups(
            descriptor,
            profiles,
            target_validity_xz=target_validity_xz,
            target_validity_yz=target_validity_yz,
        )

    feature_function = jax.jit(features)
    target_features = feature_function(target_controls)
    target_features.current.block_until_ready()
    jvp_function = jax.jit(
        lambda tangent: jax.jvp(
            features, (target_controls,), (tangent,)
        )[1]
    )
    columns = []
    identity = jnp.eye(target_controls.size, dtype=target_controls.dtype)
    for index in range(target_controls.size):
        tangent_features = jvp_function(identity[index])
        tangent_features.current.block_until_ready()
        columns.append(_tree_to_dictionary(tangent_features))
        print(f"completed Jacobian column {index + 1}/{target_controls.size}")

    group_names = tuple(target_features._fields)
    group_jacobians = {
        name: np.stack([column[name].reshape(-1) for column in columns], axis=1)
        for name in group_names
    }
    ablation_reports = {}
    saved = {
        "target_control_values_w": np.asarray(target_controls),
        "control_times_s": np.asarray(power_control_times(problem.time_grid)),
        "target_power_w": np.asarray(target_power),
    }
    for name in group_names:
        saved[f"target_{name}"] = np.asarray(getattr(target_features, name))
        saved[f"jacobian_{name}"] = group_jacobians[name]

    ablation_matrices = {}
    for ablation, names in ABLATIONS:
        matrix = np.concatenate([group_jacobians[name] for name in names], axis=0)
        report, singular_values, right_vectors = _svd_report(matrix)
        report["groups"] = list(names)
        ablation_reports[ablation] = report
        ablation_matrices[ablation] = matrix
        saved[f"singular_values_{ablation}"] = singular_values
        saved[f"right_vectors_{ablation}"] = right_vectors
        print(
            f"{ablation}: rank@1e-2={report['rank_relative_1e-2']}/"
            f"{target_controls.size} condition={report['condition_number']:.6g}"
        )

    direction = np.where(np.arange(target_controls.size) % 2 == 0, 1.0, -1.0)
    direction = direction / np.linalg.norm(direction)
    step = float(finite_difference_step_w)
    plus = feature_function(target_controls + step * jnp.asarray(direction))
    minus = feature_function(target_controls - step * jnp.asarray(direction))
    plus.current.block_until_ready()
    finite_difference = {
        name: (
            np.asarray(getattr(plus, name)) - np.asarray(getattr(minus, name))
        ).reshape(-1)
        / (2.0 * step)
        for name in group_names
    }
    full_names = ABLATIONS[-1][1]
    finite_full = _concatenate_groups(finite_difference, full_names)
    predicted_full = ablation_matrices[ABLATIONS[-1][0]] @ direction
    difference = finite_full - predicted_full
    relative_error = float(
        np.linalg.norm(difference) / max(np.linalg.norm(finite_full), 1.0e-30)
    )
    cosine = float(
        np.vdot(finite_full, predicted_full)
        / max(
            np.linalg.norm(finite_full) * np.linalg.norm(predicted_full),
            1.0e-30,
        )
    )
    saved["finite_difference_direction"] = direction
    saved["finite_difference_full"] = finite_full
    saved["jvp_prediction_full"] = predicted_full
    np.savez_compressed(output / "numpy" / "identifiability.npz", **saved)

    with (output / "reports" / "control_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("control", "time_s", *group_names),
        )
        writer.writeheader()
        control_times = np.asarray(power_control_times(problem.time_grid))
        for index in range(target_controls.size):
            writer.writerow(
                {
                    "control": index + 1,
                    "time_s": float(control_times[index]),
                    **{
                        name: float(np.linalg.norm(group_jacobians[name][:, index]))
                        for name in group_names
                    },
                }
            )

    report = {
        "probe": "active_power_control_statistical_identifiability",
        "seed": int(seed),
        "roi": list(roi),
        "control_count": int(target_controls.size),
        "control_times_s": np.asarray(power_control_times(problem.time_grid)).tolist(),
        "laser_off_time_s": 5.0e-4,
        "identifiability_x_bins": int(x_bins),
        "feature_standardization": "dimensionless group RMS balance",
        "rank_thresholds_are_relative_to_largest_singular_value": True,
        "ablations": ablation_reports,
        "finite_difference_validation": {
            "central_step_w": step,
            "relative_error": relative_error,
            "cosine_similarity": cosine,
        },
    }
    write_json(output / "reports" / "report.json", report)
    print(f"finite difference relative error={relative_error:.6g} cosine={cosine:.6g}")
    print(f"Identifiability artifacts: {output}")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--x-bins", type=int, default=8)
    parser.add_argument("--finite-difference-step-w", type=float, default=2.0)
    arguments = parser.parse_args()
    run(
        arguments.output or default_output_directory(),
        seed=arguments.seed,
        x_bins=arguments.x_bins,
        finite_difference_step_w=arguments.finite_difference_step_w,
    )


if __name__ == "__main__":
    main()
