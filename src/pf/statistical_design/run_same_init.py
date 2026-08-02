"""Independent same-init statistical target-matching runner."""

import argparse
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.statistical_design.config import (
    LEARNING_RATE_CANDIDATES,
    LEARNING_RATE_PREFLIGHT_ITERATIONS,
    SAME_INIT_ITERATIONS,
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
    eight_control_target_power,
    hard_melt_roi,
    initialize_power_controls,
    load_initial_eta,
    power_control_logits,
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
    return Path("data/local_results") / f"{stamp}_statistical_same_init"


def run(
    output_directory,
    *,
    iterations=SAME_INIT_ITERATIONS,
    initial_control_values=None,
    initialization_name="cold_start_key0",
    stage_name="same_init_eight_control_target_matching",
):
    output = Path(output_directory)
    for name in ("logs", "reports", "numpy", "checkpoints", "figures"):
        (output / name).mkdir(parents=True, exist_ok=True)
    problem = build_reduced_problem()
    initial_eta = load_initial_eta(1)
    target_power = eight_control_target_power(problem.time_grid)
    target_controls = target_power_control_values(problem.time_grid)
    target_eta = jax.jit(problem.simulate_one)(
        initial_eta, target_power
    )
    target_eta.block_until_ready()
    roi, _ = hard_melt_roi(problem, target_power)
    descriptor_config = make_reduced_descriptor_config(roi)
    target_melt = jax.jit(
        lambda power: differentiable_melt_coverage(
            problem, power, roi, x_bins=descriptor_config.x_bins
        )
    )(target_power)
    target_reference = jax.jit(
        lambda eta: make_same_reference(eta, target_melt, descriptor_config)
    )(target_eta)
    initial_batch = initial_eta[None]
    if initial_control_values is None:
        initial_parameters = initialize_power_controls(jax.random.PRNGKey(0))
    else:
        initial_parameters = power_control_logits(
            jnp.asarray(initial_control_values, dtype=jnp.float32)
        )
    initial_controls = np.asarray(power_control_values(initial_parameters))

    preflight = {}
    for learning_rate in LEARNING_RATE_CANDIDATES:
        parameters = initial_parameters
        loss_function = make_loss_function(
            initial_batch,
            problem,
            descriptor_config,
            target_reference,
            include_seed_variance=False,
        )
        _, history = optimize(
            parameters,
            loss_function,
            learning_rate=learning_rate,
            iterations=LEARNING_RATE_PREFLIGHT_ITERATIONS,
        )
        preflight[learning_rate] = history
        write_history(output / "logs" / f"lr_{learning_rate:g}.csv", history)
    learning_rate = select_learning_rate(preflight)

    parameters = initial_parameters
    loss_function = make_loss_function(
        initial_batch,
        problem,
        descriptor_config,
        target_reference,
        include_seed_variance=False,
    )
    best_parameters, history = optimize(
        parameters,
        loss_function,
        learning_rate=learning_rate,
        iterations=iterations,
        callback=lambda row: print(
            f"same i={row['iteration']:04d} loss={row['loss']:.6g} "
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

    descriptor_batch, recovered_power, final_eta_batch = jax.jit(
        lambda p: candidate_descriptor(p, initial_batch, problem, descriptor_config)
    )(best_parameters)
    candidate_melt = differentiable_melt_coverage(
        problem, recovered_power, roi, x_bins=descriptor_config.x_bins
    )
    target_soft, target_hard = evaluate_soft_and_hard(
        target_eta, target_melt, descriptor_config
    )
    _, initial_power, initial_eta_batch = jax.jit(
        lambda p: candidate_descriptor(p, initial_batch, problem, descriptor_config)
    )(initial_parameters)
    initial_melt = differentiable_melt_coverage(
        problem, initial_power, roi, x_bins=descriptor_config.x_bins
    )
    _, initial_hard = evaluate_soft_and_hard(
        initial_eta_batch[0], initial_melt, descriptor_config
    )
    candidate_soft, candidate_hard = evaluate_soft_and_hard(
        final_eta_batch[0], candidate_melt, descriptor_config
    )
    target_xy = describe_xy_holdout(target_eta, descriptor_config)
    candidate_xy = describe_xy_holdout(final_eta_batch[0], descriptor_config)
    recovered_controls = np.asarray(power_control_values(best_parameters))
    control_times = np.asarray(power_control_times(problem.time_grid))
    power_target = np.asarray(target_power)
    original_target_power = np.asarray(problem.ground_truth_power)
    power_candidate = np.asarray(recovered_power)
    power_initial = np.asarray(initial_power)
    control_indices = np.searchsorted(
        np.asarray(problem.time_grid), control_times
    ).astype(np.int32)
    control_indices = np.clip(control_indices, 0, power_candidate.size - 1)
    active = np.arange(power_candidate.size) <= int(control_indices[-1])
    power_rmse = float(
        np.sqrt(np.mean((power_candidate[active] - power_target[active]) ** 2))
    )
    power_correlation = float(
        np.corrcoef(power_candidate[active], power_target[active])[0, 1]
    )
    initial_power_rmse = float(
        np.sqrt(np.mean((power_initial[active] - power_target[active]) ** 2))
    )
    initial_power_correlation = float(
        np.corrcoef(power_initial[active], power_target[active])[0, 1]
    )
    control_rmse = float(
        np.sqrt(np.mean((recovered_controls - np.asarray(target_controls)) ** 2))
    )
    original_projection_rmse = float(
        np.sqrt(
            np.mean(
                (power_target[active] - original_target_power[active]) ** 2
            )
        )
    )
    arrays = {
        "original_ground_truth_power": original_target_power,
        "target_power": power_target,
        "initial_power": np.asarray(initial_power),
        "recovered_power": power_candidate,
        "control_times_s": control_times,
        "control_indices": control_indices,
        "target_control_values_w": np.asarray(target_controls),
        "initial_control_values_w": initial_controls,
        "recovered_control_values_w": recovered_controls,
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
    }
    np.savez_compressed(output / "numpy" / "evaluation.npz", **arrays)
    plot_diagnostics(
        output / "figures" / "diagnostics.png",
        history,
        power_candidate,
        target_hard,
        candidate_hard,
        initial=initial_hard,
        initial_power=initial_power,
        comparison_power=power_target,
        control_indices=control_indices,
        reference_control_values=target_controls,
        candidate_control_values=recovered_controls,
        initial_control_values=initial_controls,
        power_stop_index=int(control_indices[-1]),
        reference_label="Target",
        candidate_label="Recovered",
    )
    write_json(
        output / "reports" / "report.json",
        {
            "stage": stage_name,
            "seed": 1,
            "initialization": initialization_name,
            "power_parameterization": "eight_laser_on_piecewise_linear_controls",
            "power_control_count": int(target_controls.size),
            "target_source": "original_target_sampled_at_control_times",
            "target_control_values_w": np.asarray(target_controls).tolist(),
            "initial_control_values_w": initial_controls.tolist(),
            "recovered_control_values_w": recovered_controls.tolist(),
            "initial_control_rmse_w": float(
                np.sqrt(np.mean((initial_controls - np.asarray(target_controls)) ** 2))
            ),
            "control_rmse_w": control_rmse,
            "original_target_projection_rmse_w": original_projection_rmse,
            "iterations": int(iterations),
            "learning_rate": learning_rate,
            "best_iteration": best_iteration,
            "best_loss": history[best_iteration]["loss"],
            "initial_aspect_loss": history[0]["aspect"],
            "best_aspect_loss": history[best_iteration]["aspect"],
            "power_rmse_w": power_rmse,
            "power_correlation": power_correlation,
            "power_metric_interval_s": [0.0, float(control_times[-1])],
            "initial_power_rmse_w": initial_power_rmse,
            "initial_power_correlation": initial_power_correlation,
            "roi": list(roi),
            "xz_sections": 32,
            "yz_sections": list(descriptor_config.yz_x_indices),
            "xy_validation_sections": roi[1] - roi[0],
            "training_beta": descriptor_config.beta,
            "evaluation_beta": 100.0,
            "target_soft_density": float(target_soft.density),
            "candidate_soft_density": float(candidate_soft.density),
            "target_hard_density": float(target_hard.density),
            "candidate_hard_density": float(candidate_hard.density),
            "target_soft_agi_zxy_um": np.asarray(target_soft.agi_zxy).tolist(),
            "candidate_soft_agi_zxy_um": np.asarray(candidate_soft.agi_zxy).tolist(),
            "target_hard_agi_zxy_um": np.asarray(target_hard.agi_zxy).tolist(),
            "candidate_hard_agi_zxy_um": np.asarray(candidate_hard.agi_zxy).tolist(),
            "target_melt_coverage": float(target_melt.total),
            "candidate_melt_coverage": float(candidate_melt.total),
            "different_init_started": False,
        },
    )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=SAME_INIT_ITERATIONS)
    arguments = parser.parse_args()
    output = run(arguments.output or default_output_directory(), iterations=arguments.iterations)
    print(f"Same-init artifacts: {output}")
    print("Different-init was not started; inspect Stage 1 before proceeding.")


if __name__ == "__main__":
    main()
