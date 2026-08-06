"""Cold-start case-by-case equiaxedness-proxy design runner."""

import argparse
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.shsh_design import config as reduced
from src.pf.statistical_design.config import (
    LEARNING_RATE_CANDIDATES,
    LEARNING_RATE_PREFLIGHT_ITERATIONS,
    make_reduced_descriptor_config,
)
from src.pf.statistical_design.optimization import (
    candidate_descriptor,
    descriptor_numpy_dict,
    make_loss_function,
    optimize,
    save_checkpoint,
    select_learning_rate,
    write_history,
    write_json,
)
from src.pf.statistical_design.descriptors import describe_xy_holdout
from src.pf.statistical_design.plotting import plot_diagnostics
from src.pf.statistical_design.problem import (
    build_reduced_problem,
    differentiable_melt_coverage,
    hard_melt_roi,
    initialize_power_controls,
    load_initial_eta,
    power_control_times,
    power_control_values,
    power_from_control_logits,
    tesr_sha256,
)
from src.pf.statistical_design.workflow import (
    evaluate_soft_and_hard,
    make_different_reference,
)


def default_output_directory():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{stamp}_statistical_different_init"


def run(output_directory, *, seed=2, learning_rate=None, iterations=5000):
    seed = int(seed)
    if seed < 1:
        raise ValueError("seed must be positive")
    output = Path(output_directory)
    for name in ("logs", "reports", "numpy", "checkpoints", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)
    problem = build_reduced_problem()
    roi, _ = hard_melt_roi(
        problem, jnp.full_like(problem.time_grid, 200.0)
    )
    descriptor_config = make_reduced_descriptor_config(roi)
    initial_eta = load_initial_eta(seed)
    initial_batch = initial_eta[None]
    baseline_power = jnp.full_like(problem.time_grid, 200.0)
    baseline_eta = jax.jit(problem.simulate_batch)(initial_batch, baseline_power)
    baseline_melt = differentiable_melt_coverage(
        problem, baseline_power, roi, x_bins=descriptor_config.x_bins
    )
    reference = jax.jit(
        lambda eta: make_different_reference(
            eta, baseline_melt, descriptor_config
        )
    )(baseline_eta)
    loss_function = make_loss_function(
        initial_batch,
        problem,
        descriptor_config,
        reference,
        include_seed_variance=False,
    )
    if learning_rate is None:
        preflight = {}
        for candidate_learning_rate in LEARNING_RATE_CANDIDATES:
            parameters = initialize_power_controls(jax.random.PRNGKey(1))
            _, preflight_history = optimize(
                parameters,
                loss_function,
                learning_rate=candidate_learning_rate,
                iterations=LEARNING_RATE_PREFLIGHT_ITERATIONS,
            )
            preflight[candidate_learning_rate] = preflight_history
            write_history(
                output / "logs" / f"lr_{candidate_learning_rate:g}.csv",
                preflight_history,
            )
        learning_rate = select_learning_rate(preflight)
    parameters = initialize_power_controls(jax.random.PRNGKey(1))
    initial_parameters = parameters
    initial_power = power_from_control_logits(
        initial_parameters, problem.time_grid
    )
    initial_controls = np.asarray(power_control_values(initial_parameters))
    best_parameters, history = optimize(
        parameters,
        loss_function,
        learning_rate=learning_rate,
        iterations=iterations,
        callback=lambda row: print(
            f"different i={row['iteration']:04d} loss={row['loss']:.6g} "
            f"aspect={row['aspect']:.6g} grad={row['gradient_norm']:.6g}"
        ),
    )
    write_history(output / "logs" / "history.csv", history)
    best_iteration = int(np.argmin([row["loss"] for row in history]))
    save_checkpoint(
        output / "checkpoints" / "best.pkl",
        best_parameters,
        iteration=best_iteration,
        loss=history[best_iteration]["loss"],
        learning_rate=learning_rate,
    )
    candidate_batch, power, candidate_eta_batch = jax.jit(
        lambda p: candidate_descriptor(p, initial_batch, problem, descriptor_config)
    )(best_parameters)
    candidate = jax.tree_util.tree_map(lambda value: value[0], candidate_batch)
    candidate_eta = candidate_eta_batch[0]
    designed_controls = np.asarray(power_control_values(best_parameters))
    control_times = np.asarray(power_control_times(problem.time_grid))
    control_indices = np.searchsorted(
        np.asarray(problem.time_grid), control_times
    ).astype(np.int32)
    control_indices = np.clip(control_indices, 0, np.asarray(power).size - 1)
    baseline_controls = np.full_like(designed_controls, 200.0)
    candidate_melt = differentiable_melt_coverage(
        problem, power, roi, x_bins=descriptor_config.x_bins
    )
    baseline_soft, baseline_hard = evaluate_soft_and_hard(
        baseline_eta[0], baseline_melt, descriptor_config
    )
    _, initial_hard = evaluate_soft_and_hard(
        initial_eta, baseline_melt, descriptor_config
    )
    candidate_soft, candidate_hard = evaluate_soft_and_hard(
        candidate_eta, candidate_melt, descriptor_config
    )
    baseline_xy = describe_xy_holdout(baseline_eta[0], descriptor_config)
    candidate_xy = describe_xy_holdout(candidate_eta, descriptor_config)
    np.savez_compressed(
        output / "numpy" / "evaluation.npz",
        power=np.asarray(power),
        initial_power=np.asarray(initial_power),
        control_times_s=control_times,
        control_indices=control_indices,
        baseline_control_values_w=baseline_controls,
        initial_control_values_w=initial_controls,
        designed_control_values_w=designed_controls,
        **descriptor_numpy_dict("initial_hard", initial_hard),
        **descriptor_numpy_dict("reference", reference.descriptor),
        **descriptor_numpy_dict("candidate", candidate),
        **descriptor_numpy_dict("baseline_soft", baseline_soft),
        **descriptor_numpy_dict("baseline_hard", baseline_hard),
        **descriptor_numpy_dict("candidate_soft", candidate_soft),
        **descriptor_numpy_dict("candidate_hard", candidate_hard),
        **{
            f"baseline_xy_{name}": np.asarray(value)
            for name, value in baseline_xy._asdict().items()
        },
        **{
            f"candidate_xy_{name}": np.asarray(value)
            for name, value in candidate_xy._asdict().items()
        },
    )
    plot_diagnostics(
        output / "figures" / "diagnostics.png",
        history,
        power,
        baseline_hard,
        candidate_hard,
        initial=initial_hard,
        initial_power=initial_power,
        comparison_power=baseline_power,
        comparison_power_label="Baseline",
        control_indices=control_indices,
        reference_control_values=baseline_controls,
        initial_control_values=initial_controls,
        candidate_control_values=designed_controls,
        power_stop_index=int(control_indices[-1]),
        reference_label="Baseline",
        candidate_label="Design",
    )
    seed_metadata = {
        "neper_seed": seed,
        "shape": [reduced.NZ, reduced.NY, reduced.NX],
        "sha256": tesr_sha256(seed),
    }
    write_json(
        output / "reports" / "report.json",
        {
            "stage": "different_init_case_by_case_equiaxedness_proxy_design",
            "cold_start_key": 1,
            "power_parameterization": "eight_laser_on_piecewise_linear_controls",
            "power_control_count": int(designed_controls.size),
            "designed_control_values_w": designed_controls.tolist(),
            "same_init_checkpoint_loaded": False,
            "candidate_seed": seed,
            "shared_power_across_seeds": False,
            "include_seed_variance": False,
            "guard_reference": "constant_200_w_same_seed",
            "iterations": int(iterations),
            "learning_rate": float(learning_rate),
            "best_iteration": best_iteration,
            "best_loss": history[best_iteration]["loss"],
            "roi": list(roi),
            "xy_validation_sections": roi[1] - roi[0],
            "reference_density": float(reference.descriptor.density),
            "candidate_density": float(candidate.density),
            "candidate_mean_abs_aspect_xz": float(
                jnp.mean(jnp.abs(candidate.aspect_xz_by_x))
            ),
            "candidate_mean_abs_aspect_yz": float(
                jnp.mean(jnp.abs(candidate.aspect_yz_by_x))
            ),
            "seed_metadata": seed_metadata,
        },
    )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args()
    output = run(
        arguments.output or default_output_directory(),
        seed=arguments.seed,
        learning_rate=arguments.learning_rate,
        iterations=arguments.iterations,
    )
    print(f"Different-init artifacts: {output}")


if __name__ == "__main__":
    main()
