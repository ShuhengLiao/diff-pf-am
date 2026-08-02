"""Cold-start same-init recovery with SciPy L-BFGS-B."""

import argparse
import csv
import pickle
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.statistical_design.config import make_reduced_descriptor_config
from src.pf.statistical_design.descriptors import describe_xy_holdout
from src.pf.statistical_design.optimization import (
    candidate_descriptor,
    descriptor_numpy_dict,
    make_loss_function,
    write_history,
    write_json,
)
from src.pf.statistical_design.plotting import plot_diagnostics
from src.pf.statistical_design.problem import (
    build_reduced_problem,
    differentiable_melt_coverage,
    eight_control_target_power,
    hard_melt_roi,
    initialize_power_controls,
    load_initial_eta,
    power_control_times,
    power_control_values,
    target_power_control_values,
)
from src.pf.statistical_design.workflow import (
    evaluate_soft_and_hard,
    make_same_reference,
)


def default_output_directory():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{stamp}_same_init_8active_lbfgs_cold"


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(output_directory, *, iterations=500):
    output = Path(output_directory)
    for name in ("logs", "reports", "numpy", "checkpoints", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)

    problem = build_reduced_problem()
    initial_eta = load_initial_eta(1)
    initial_batch = initial_eta[None]
    target_power = eight_control_target_power(problem.time_grid)
    target_controls = target_power_control_values(problem.time_grid)
    target_eta = jax.jit(problem.simulate_one)(initial_eta, target_power)
    target_eta.block_until_ready()
    roi, _ = hard_melt_roi(problem, target_power)
    descriptor_config = make_reduced_descriptor_config(roi)
    target_melt = jax.jit(
        lambda power: differentiable_melt_coverage(
            problem, power, roi, x_bins=descriptor_config.x_bins
        )
    )(target_power)
    reference = jax.jit(
        lambda eta: make_same_reference(eta, target_melt, descriptor_config)
    )(target_eta)
    initial_parameters = initialize_power_controls(jax.random.PRNGKey(0))
    initial_controls = np.asarray(power_control_values(initial_parameters))
    loss_function = make_loss_function(
        initial_batch,
        problem,
        descriptor_config,
        reference,
        include_seed_variance=False,
    )
    loss_with_aux = jax.jit(loss_function)
    value_and_gradient = jax.jit(
        jax.value_and_grad(loss_function, has_aux=True)
    )
    line_search = optax.scale_by_zoom_linesearch(
        max_linesearch_steps=8,
        tol=0.0,
        initial_guess_strategy="one",
    )
    optimizer = optax.lbfgs(
        memory_size=8,
        scale_init_precond=True,
        linesearch=line_search,
    )

    def objective_value(parameters):
        return loss_function(parameters)[0]

    @jax.jit
    def optimizer_step(parameters, optimizer_state, value, gradient):
        updates, optimizer_state = optimizer.update(
            gradient,
            optimizer_state,
            parameters,
            value=value,
            grad=gradient,
            value_fn=objective_value,
        )
        return optax.apply_updates(parameters, updates), optimizer_state

    def history_row(
        iteration,
        loss,
        components,
        power,
        gradient,
        *,
        learning_rate=0.0,
        line_search_steps=0,
        decrease_error=0.0,
        curvature_error=0.0,
    ):
        return {
            "iteration": int(iteration),
            "loss": float(loss),
            "base": float(components.base),
            "aspect": float(components.aspect),
            "scale": float(components.scale),
            "density": float(components.density),
            "melt": float(components.melt),
            "validity": float(components.validity),
            "quality": float(components.quality),
            "seed_variance": float(components.seed_variance),
            "gradient_norm": float(jnp.linalg.norm(gradient)),
            "power_saturation_fraction": float(
                jnp.mean((power <= 100.5) | (power >= 299.5))
            ),
            "learning_rate": float(learning_rate),
            "line_search_steps": int(line_search_steps),
            "decrease_error": float(decrease_error),
            "curvature_error": float(curvature_error),
        }

    parameters = jnp.asarray(initial_parameters)
    optimizer_state = optimizer.init(parameters)
    (loss, (components, power)), gradient = value_and_gradient(parameters)
    loss.block_until_ready()
    accepted = [history_row(0, loss, components, power, gradient)]
    accepted_parameters = [np.asarray(parameters)]
    total_line_search_steps = 0

    for iteration in range(1, int(iterations) + 1):
        parameters, optimizer_state = optimizer_step(
            parameters, optimizer_state, loss, gradient
        )
        parameters.block_until_ready()
        line_search_state = optimizer_state[-1]
        total_line_search_steps += int(
            line_search_state.info.num_linesearch_steps
        )
        loss, gradient = line_search_state.value, line_search_state.grad
        checked_loss, (components, power) = loss_with_aux(parameters)
        checked_loss.block_until_ready()
        loss = checked_loss
        row = history_row(
            iteration,
            loss,
            components,
            power,
            gradient,
            learning_rate=line_search_state.learning_rate,
            line_search_steps=line_search_state.info.num_linesearch_steps,
            decrease_error=line_search_state.info.decrease_error,
            curvature_error=line_search_state.info.curvature_error,
        )
        accepted.append(row)
        accepted_parameters.append(np.asarray(parameters))
        print(
            f"lbfgs i={iteration:04d}/{iterations:04d} "
            f"ls={row['line_search_steps']:02d} loss={row['loss']:.6g} "
            f"aspect={row['aspect']:.6g} grad={row['gradient_norm']:.6g}",
            flush=True,
        )

    write_history(output / "logs" / "history.csv", accepted)
    _write_csv(output / "logs" / "evaluations.csv", accepted)
    best_iteration = int(np.argmin([row["loss"] for row in accepted]))
    best_parameters = accepted_parameters[best_iteration]
    best_loss = accepted[best_iteration]["loss"]
    with (output / "checkpoints" / "best.pkl").open("wb") as stream:
        pickle.dump(
            {
                "parameters": best_parameters,
                "iteration": best_iteration,
                "loss": best_loss,
                "optimizer": "optax_L-BFGS_fixed_iterations",
            },
            stream,
        )

    descriptor_batch, recovered_power, final_eta_batch = jax.jit(
        lambda p: candidate_descriptor(p, initial_batch, problem, descriptor_config)
    )(jnp.asarray(best_parameters))
    candidate_melt = differentiable_melt_coverage(
        problem, recovered_power, roi, x_bins=descriptor_config.x_bins
    )
    _, initial_power, initial_eta_batch = jax.jit(
        lambda p: candidate_descriptor(p, initial_batch, problem, descriptor_config)
    )(initial_parameters)
    initial_melt = differentiable_melt_coverage(
        problem, initial_power, roi, x_bins=descriptor_config.x_bins
    )
    target_soft, target_hard = evaluate_soft_and_hard(
        target_eta, target_melt, descriptor_config
    )
    _, initial_hard = evaluate_soft_and_hard(
        initial_eta_batch[0], initial_melt, descriptor_config
    )
    candidate_soft, candidate_hard = evaluate_soft_and_hard(
        final_eta_batch[0], candidate_melt, descriptor_config
    )
    target_xy = describe_xy_holdout(target_eta, descriptor_config)
    candidate_xy = describe_xy_holdout(final_eta_batch[0], descriptor_config)

    recovered_controls = np.asarray(
        power_control_values(jnp.asarray(best_parameters))
    )
    control_times = np.asarray(power_control_times(problem.time_grid))
    power_target = np.asarray(target_power)
    power_initial = np.asarray(initial_power)
    power_candidate = np.asarray(recovered_power)
    original_target_power = np.asarray(problem.ground_truth_power)
    control_indices = np.searchsorted(
        np.asarray(problem.time_grid), control_times
    ).astype(np.int32)
    control_indices = np.clip(control_indices, 0, power_candidate.size - 1)
    active = np.arange(power_candidate.size) <= int(control_indices[-1])
    power_rmse = float(
        np.sqrt(np.mean((power_candidate[active] - power_target[active]) ** 2))
    )
    initial_power_rmse = float(
        np.sqrt(np.mean((power_initial[active] - power_target[active]) ** 2))
    )
    power_correlation = float(
        np.corrcoef(power_candidate[active], power_target[active])[0, 1]
    )
    initial_power_correlation = float(
        np.corrcoef(power_initial[active], power_target[active])[0, 1]
    )
    control_rmse = float(
        np.sqrt(np.mean((recovered_controls - np.asarray(target_controls)) ** 2))
    )
    initial_control_rmse = float(
        np.sqrt(np.mean((initial_controls - np.asarray(target_controls)) ** 2))
    )
    projection_rmse = float(
        np.sqrt(
            np.mean(
                (power_target[active] - original_target_power[active]) ** 2
            )
        )
    )

    np.savez_compressed(
        output / "numpy" / "evaluation.npz",
        original_ground_truth_power=original_target_power,
        target_power=power_target,
        initial_power=power_initial,
        recovered_power=power_candidate,
        control_times_s=control_times,
        control_indices=control_indices,
        target_control_values_w=np.asarray(target_controls),
        initial_control_values_w=initial_controls,
        recovered_control_values_w=recovered_controls,
        **descriptor_numpy_dict("initial_hard", initial_hard),
        **descriptor_numpy_dict("target_soft", target_soft),
        **descriptor_numpy_dict("target_hard", target_hard),
        **descriptor_numpy_dict("candidate_soft", candidate_soft),
        **descriptor_numpy_dict("candidate_hard", candidate_hard),
        **{
            f"target_xy_{name}": np.asarray(value)
            for name, value in target_xy._asdict().items()
        },
        **{
            f"candidate_xy_{name}": np.asarray(value)
            for name, value in candidate_xy._asdict().items()
        },
    )
    plot_diagnostics(
        output / "figures" / "diagnostics.png",
        accepted,
        power_candidate,
        target_hard,
        candidate_hard,
        initial=initial_hard,
        initial_power=power_initial,
        comparison_power=power_target,
        control_indices=control_indices,
        reference_control_values=target_controls,
        initial_control_values=initial_controls,
        candidate_control_values=recovered_controls,
        power_stop_index=int(control_indices[-1]),
        reference_label="Target",
        candidate_label="Recovered",
    )
    write_json(
        output / "reports" / "report.json",
        {
            "stage": "same_init_8active_lbfgs_cold",
            "seed": 1,
            "initialization": "cold_start_key0",
            "optimizer": "optax.L-BFGS_fixed_iterations",
            "requested_max_iterations": int(iterations),
            "accepted_iterations": int(iterations),
            "line_search_steps_total": total_line_search_steps,
            "max_line_search_steps_per_iteration": 8,
            "gradient_evaluations": 1 + total_line_search_steps,
            "forward_only_descriptor_evaluations": int(iterations),
            "function_evaluations": 1
            + total_line_search_steps
            + int(iterations),
            "optimizer_success": bool(
                np.all(np.isfinite([row["loss"] for row in accepted]))
            ),
            "optimizer_status": 0,
            "optimizer_message": "completed_fixed_iteration_budget",
            "best_iteration": best_iteration,
            "best_loss": best_loss,
            "initial_loss": accepted[0]["loss"],
            "initial_aspect_loss": accepted[0]["aspect"],
            "best_aspect_loss": accepted[best_iteration]["aspect"],
            "power_parameterization": "eight_laser_on_piecewise_linear_controls",
            "power_metric_interval_s": [0.0, float(control_times[-1])],
            "target_control_values_w": np.asarray(target_controls).tolist(),
            "initial_control_values_w": initial_controls.tolist(),
            "recovered_control_values_w": recovered_controls.tolist(),
            "initial_control_rmse_w": initial_control_rmse,
            "control_rmse_w": control_rmse,
            "initial_power_rmse_w": initial_power_rmse,
            "power_rmse_w": power_rmse,
            "initial_power_correlation": initial_power_correlation,
            "power_correlation": power_correlation,
            "original_target_projection_rmse_w": projection_rmse,
            "roi": list(roi),
            "training_beta": descriptor_config.beta,
            "evaluation_beta": 100.0,
            "target_hard_density": float(target_hard.density),
            "candidate_hard_density": float(candidate_hard.density),
            "target_hard_agi_zxy_um": np.asarray(target_hard.agi_zxy).tolist(),
            "candidate_hard_agi_zxy_um": np.asarray(candidate_hard.agi_zxy).tolist(),
            "target_melt_coverage": float(target_melt.total),
            "candidate_melt_coverage": float(candidate_melt.total),
        },
    )
    print(f"L-BFGS artifacts: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=500)
    arguments = parser.parse_args()
    run(arguments.output or default_output_directory(), iterations=arguments.iterations)


if __name__ == "__main__":
    main()
