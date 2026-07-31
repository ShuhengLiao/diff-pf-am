"""Shared target preparation, optimization, metrics, and data persistence."""

import csv
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp
import optax

from src.pf.shsh_design import config as problem_config
from src.pf.shsh_design.optimize import save_checkpoint
from src.pf.shsh_design.problem import (
    build_forward_problem,
    initialize_mlp,
    mlp_power,
    target_melt_roi,
)
from src.pf.vgg_design import boundaries, config, vgg_bridge


class PreparedTarget(NamedTuple):
    problem: object
    eta: jax.Array
    roi: tuple
    melted: onp.ndarray
    hard_boundaries: jax.Array


RESULT_FILE_CONTRACT = (
    "checkpoints/best.pkl",
    "checkpoints/latest.pkl",
    "checkpoints/final.pkl",
    "reports/report.json",
    "reports/loss_history.csv",
    "numpy/power.npz",
    "numpy/boundaries.npz",
    "numpy/per_slice_vgg.npz",
    "numpy/per_slice_metrics.npz",
    "numpy/target_melt_projection.npy",
)

POWER_KEYS = ("time", "target", "initial", "best", "final")
BOUNDARY_KEYS = (
    "target_hard",
    "initial_soft_objective",
    "initial_soft_beta100",
    "initial_hard",
    "best_soft_objective",
    "best_soft_beta100",
    "best_hard",
    "final_soft_beta100",
    "final_hard",
    "roi_zx",
    "y_indices",
    "initial_objective_beta",
    "best_objective_beta",
    "final_beta",
)
PER_SLICE_METRIC_NAMES = (
    "f1",
    "iou",
    "precision",
    "recall",
    "candidate_density",
    "target_density",
    "soft_hard_mse_objective",
    "soft_hard_mse_beta100",
)


def assert_output_available(path):
    """Require a new or empty result directory."""
    output = Path(path)
    if output.exists() and not output.is_dir():
        raise ValueError(f"output path is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")


def create_output_tree(path):
    output = Path(path)
    directories = {
        "root": output,
        "checkpoints": output / "checkpoints",
        "numpy": output / "numpy",
        "reports": output / "reports",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def validate_result_directory(path):
    """Validate required files, array keys, and the fixed slice contract."""
    root = Path(path)
    missing = [
        relative
        for relative in RESULT_FILE_CONTRACT
        if not (root / relative).is_file()
    ]
    if missing:
        raise ValueError(f"result directory is missing files: {missing}")

    with (root / "reports/report.json").open(
        "r",
        encoding="utf-8",
    ) as stream:
        report = json.load(stream)
    required_report = {
        "stage",
        "target_seed",
        "candidate_seed",
        "iterations",
        "roi_zx",
        "native_boundary_shape",
        "best_beta",
        "vgg",
        "optimizer",
    }
    missing_report = sorted(required_report - set(report))
    if missing_report:
        raise ValueError(
            f"report.json is missing keys: {missing_report}"
        )

    with onp.load(root / "numpy/power.npz") as values:
        missing_power = sorted(set(POWER_KEYS) - set(values.files))
        if missing_power:
            raise ValueError(
                f"power.npz is missing keys: {missing_power}"
            )
    with onp.load(root / "numpy/boundaries.npz") as values:
        missing_boundaries = sorted(
            set(BOUNDARY_KEYS) - set(values.files)
        )
        if missing_boundaries:
            raise ValueError(
                "boundaries.npz is missing keys: "
                f"{missing_boundaries}"
            )
        boundary_shape = tuple(values["target_hard"].shape)
        if boundary_shape != tuple(report["native_boundary_shape"]):
            raise ValueError(
                f"boundary shape {boundary_shape} does not match report "
                f"{tuple(report['native_boundary_shape'])}"
            )
        if boundary_shape[0] != problem_config.NY:
            raise ValueError(
                f"expected {problem_config.NY} XZ slices, "
                f"got {boundary_shape[0]}"
            )
        for key in BOUNDARY_KEYS[:9]:
            if tuple(values[key].shape) != boundary_shape:
                raise ValueError(
                    f"{key} has shape {values[key].shape}, "
                    f"expected {boundary_shape}"
                )

    expected_vgg_keys = {
        f"{state}_{component}"
        for state in (
            "target_hard",
            "initial_soft_objective",
            "initial_soft_beta100",
            "initial_hard",
            "best_soft_objective",
            "best_soft_beta100",
            "best_hard",
            "final_soft_beta100",
            "final_hard",
        )
        for component in ("total", "style", "content")
    }
    with onp.load(root / "numpy/per_slice_vgg.npz") as values:
        missing_vgg = sorted(expected_vgg_keys - set(values.files))
        if missing_vgg:
            raise ValueError(
                f"per_slice_vgg.npz is missing keys: {missing_vgg}"
            )
        if any(values[key].shape != (problem_config.NY,) for key in values):
            raise ValueError(
                "all per-slice VGG arrays must have shape "
                f"({problem_config.NY},)"
            )

    expected_metric_keys = {
        f"{state}_{name}"
        for state in ("initial", "best", "final")
        for name in PER_SLICE_METRIC_NAMES
    }
    with onp.load(root / "numpy/per_slice_metrics.npz") as values:
        missing_metrics = sorted(
            expected_metric_keys - set(values.files)
        )
        if missing_metrics:
            raise ValueError(
                "per_slice_metrics.npz is missing keys: "
                f"{missing_metrics}"
            )
        if any(values[key].shape != (problem_config.NY,) for key in values):
            raise ValueError(
                "all per-slice metric arrays must have shape "
                f"({problem_config.NY},)"
            )
    return report


def prepare_target():
    """Simulate the fixed seed-1 target and reuse the SHSH ROI construction."""
    problem = build_forward_problem(1)
    print(
        f"target forward: {problem_config.NX}x{problem_config.NY}x"
        f"{problem_config.NZ}, {problem_config.NUM_STEPS} steps",
        flush=True,
    )
    eta = jax.jit(problem.simulate)(problem.ground_truth_power)
    eta.block_until_ready()
    roi, melted = target_melt_roi(problem)
    hard_boundaries = jax.jit(
        lambda values: boundaries.hard_xz_boundaries(values, roi)
    )(eta)
    hard_boundaries.block_until_ready()
    print(
        f"target ROI z=[{roi[0]},{roi[1]}) x=[{roi[2]},{roi[3]}), "
        f"edge_shape={tuple(hard_boundaries.shape)}",
        flush=True,
    )
    return PreparedTarget(
        problem=problem,
        eta=eta,
        roi=roi,
        melted=melted,
        hard_boundaries=hard_boundaries,
    )


def beta_for_iteration(iteration, iterations):
    """Split an explicit iteration budget into four near-equal beta stages."""
    iterations = int(iterations)
    iteration = int(iteration)
    if iterations < len(config.BETA_LEVELS):
        raise ValueError(
            f"iterations must be at least {len(config.BETA_LEVELS)}"
        )
    if not (0 <= iteration < iterations):
        raise ValueError(
            f"iteration {iteration} is outside [0, {iterations})"
        )
    stage = min(
        len(config.BETA_LEVELS) - 1,
        len(config.BETA_LEVELS) * iteration // iterations,
    )
    return config.BETA_LEVELS[stage]


def make_loss_function(candidate_problem, roi):
    """Build the pure VGG objective for one fixed candidate initial structure."""

    def loss_function(parameters, beta):
        power = mlp_power(parameters, candidate_problem.time_grid)
        eta = candidate_problem.simulate(power)
        soft_boundaries = boundaries.soft_xz_boundaries(
            eta,
            roi,
            beta,
        )
        total, (style, content) = vgg_bridge.vgg_loss_with_aux(
            soft_boundaries
        )
        return total, (style, content)

    return loss_function


def make_learning_rate_schedule(iterations):
    """Return the production warmup-cosine learning-rate schedule."""
    warmup_steps = max(1, min(50, int(iterations) // 4))
    return optax.warmup_cosine_decay_schedule(
        init_value=3.0e-3,
        peak_value=problem_config.DEFAULT_LEARNING_RATE,
        warmup_steps=warmup_steps,
        decay_steps=int(iterations),
        end_value=5.0e-4,
    )


def make_optimizer(iterations):
    """Reproduce the current SHSH warmup-cosine Adam schedule."""
    return optax.adam(make_learning_rate_schedule(iterations))


def make_fixed_optimizer(learning_rate):
    """Create Adam with one positive learning rate and no schedule."""
    learning_rate = float(learning_rate)
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    return optax.adam(learning_rate)


def initialize_training_state(iterations):
    """Create one PRNG-0 MLP and an independent fresh Adam state."""
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    optimizer = make_optimizer(iterations)
    return parameters, optimizer, optimizer.init(parameters)


def initialize_fixed_training_state(learning_rate):
    """Create the PRNG-0 MLP and fixed-rate Adam state."""
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    optimizer = make_fixed_optimizer(learning_rate)
    return parameters, optimizer, optimizer.init(parameters)


def host_tree_l2_norm(tree):
    """Compute a scale-safe L2 norm in host float64."""
    arrays = [
        onp.asarray(jax.device_get(value), dtype=onp.float64)
        for value in jax.tree_util.tree_leaves(tree)
    ]
    if not arrays:
        return 0.0
    scale = max(
        (float(onp.max(onp.abs(values))) if values.size else 0.0)
        for values in arrays
    )
    if scale == 0.0:
        return 0.0
    squared = sum(
        float(onp.sum((values / scale) ** 2, dtype=onp.float64))
        for values in arrays
    )
    return scale * float(onp.sqrt(squared))


def tree_is_finite(tree):
    return all(
        bool(onp.all(onp.isfinite(onp.asarray(jax.device_get(value)))))
        for value in jax.tree_util.tree_leaves(tree)
    )


def _write_history(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _component_summary(values):
    return {
        "total": float(values["total"]),
        "style": float(values["style"]),
        "content": float(values["content"]),
    }


def _power_metrics(candidate, target):
    candidate = onp.asarray(candidate, dtype=onp.float64)
    target = onp.asarray(target, dtype=onp.float64)
    nrmse = float(
        onp.sqrt(onp.mean((candidate - target) ** 2))
        / problem_config.POWER_RANGE
    )
    if onp.std(candidate) > 0.0 and onp.std(target) > 0.0:
        correlation = float(onp.corrcoef(candidate, target)[0, 1])
    else:
        correlation = 0.0
    return {
        "nrmse_over_200_w": nrmse,
        "pearson_correlation": correlation,
    }


def _hard_boundary_metrics(candidate, target):
    candidate_binary = onp.asarray(candidate) > 0.5
    target_binary = onp.asarray(target) > 0.5
    axes = (1, 2)
    true_positive = onp.sum(
        candidate_binary & target_binary,
        axis=axes,
        dtype=onp.int64,
    )
    false_positive = onp.sum(
        candidate_binary & ~target_binary,
        axis=axes,
        dtype=onp.int64,
    )
    false_negative = onp.sum(
        ~candidate_binary & target_binary,
        axis=axes,
        dtype=onp.int64,
    )
    true_negative = onp.sum(
        ~candidate_binary & ~target_binary,
        axis=axes,
        dtype=onp.int64,
    )
    precision = true_positive / onp.maximum(
        true_positive + false_positive,
        1,
    )
    recall = true_positive / onp.maximum(
        true_positive + false_negative,
        1,
    )
    f1 = 2.0 * precision * recall / onp.maximum(
        precision + recall,
        1.0e-12,
    )
    iou = true_positive / onp.maximum(
        true_positive + false_positive + false_negative,
        1,
    )
    candidate_density = onp.mean(candidate_binary, axis=axes)
    target_density = onp.mean(target_binary, axis=axes)

    total_tp = int(true_positive.sum())
    total_fp = int(false_positive.sum())
    total_fn = int(false_negative.sum())
    total_tn = int(true_negative.sum())
    aggregate_precision = total_tp / max(total_tp + total_fp, 1)
    aggregate_recall = total_tp / max(total_tp + total_fn, 1)
    aggregate_f1 = (
        2.0
        * aggregate_precision
        * aggregate_recall
        / max(aggregate_precision + aggregate_recall, 1.0e-12)
    )
    aggregate_iou = total_tp / max(total_tp + total_fp + total_fn, 1)
    aggregate = {
        "f1": aggregate_f1,
        "iou": aggregate_iou,
        "precision": aggregate_precision,
        "recall": aggregate_recall,
        "candidate_density": float(onp.mean(candidate_density)),
        "target_density": float(onp.mean(target_density)),
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "true_negative": total_tn,
    }
    per_slice = {
        "f1": f1.astype(onp.float64),
        "iou": iou.astype(onp.float64),
        "precision": precision.astype(onp.float64),
        "recall": recall.astype(onp.float64),
        "candidate_density": candidate_density.astype(onp.float64),
        "target_density": target_density.astype(onp.float64),
    }
    return aggregate, per_slice


def _make_state_evaluator(candidate_problem, roi):
    def simulate_state(current):
        power = mlp_power(current, candidate_problem.time_grid)
        return power, candidate_problem.simulate(power)

    simulate = jax.jit(simulate_state)
    render_soft = jax.jit(
        lambda values, beta: boundaries.soft_xz_boundaries(
            values,
            roi,
            beta,
        )
    )
    render_hard = jax.jit(
        lambda values: boundaries.hard_xz_boundaries(values, roi)
    )

    def evaluate(parameters):
        power, eta = simulate(parameters)
        eta.block_until_ready()
        hard = render_hard(eta)
        hard.block_until_ready()
        return {
            "power": onp.asarray(power),
            "eta": eta,
            "hard": onp.asarray(hard),
            "render_soft": lambda beta: onp.asarray(
                render_soft(
                    eta,
                    jnp.asarray(beta, dtype=eta.dtype),
                )
            ),
        }

    return evaluate


def _collect_state_diagnostics(
    *,
    state,
    target_boundaries,
    objective_beta,
):
    soft_objective = state["render_soft"](objective_beta)
    soft_beta100 = state["render_soft"](config.BETA_LEVELS[-1])
    hard = state["hard"]
    soft_objective_vgg = vgg_bridge.components_np(soft_objective)
    soft_beta100_vgg = vgg_bridge.components_np(soft_beta100)
    hard_vgg = vgg_bridge.components_np(hard)
    aggregate_hard, per_slice_hard = _hard_boundary_metrics(
        hard,
        target_boundaries,
    )
    soft_hard_mse_objective = onp.mean(
        (soft_objective - hard) ** 2,
        axis=(1, 2),
    )
    soft_hard_mse_beta100 = onp.mean(
        (soft_beta100 - hard) ** 2,
        axis=(1, 2),
    )
    return {
        "soft_objective": soft_objective,
        "soft_beta100": soft_beta100,
        "hard": hard,
        "soft_objective_vgg": soft_objective_vgg,
        "soft_beta100_vgg": soft_beta100_vgg,
        "hard_vgg": hard_vgg,
        "aggregate_hard": aggregate_hard,
        "per_slice_hard": per_slice_hard,
        "soft_hard_mse_objective": soft_hard_mse_objective,
        "soft_hard_mse_beta100": soft_hard_mse_beta100,
    }


def _per_slice_vgg_arrays(prefix, components):
    return {
        f"{prefix}_total": onp.asarray(components["per_slice_total"]),
        f"{prefix}_style": onp.asarray(components["per_slice_style"]),
        f"{prefix}_content": onp.asarray(
            components["per_slice_content"]
        ),
    }


def run_stage(
    *,
    stage_name,
    target,
    candidate_problem,
    output_directory,
    iterations,
    vgg_device="cuda",
    microbatch=config.DEFAULT_MICROBATCH,
):
    """Optimize one cold-start candidate and save data-only diagnostics."""
    iterations = int(iterations)
    if iterations < len(config.BETA_LEVELS):
        raise ValueError(
            f"iterations must be at least {len(config.BETA_LEVELS)}"
        )
    assert_output_available(output_directory)
    directories = create_output_tree(output_directory)

    target_boundaries = onp.asarray(target.hard_boundaries)
    expected_shape = (
        problem_config.NY,
        *boundaries.edge_centered_roi_shape(target.roi),
    )
    if target_boundaries.shape != expected_shape:
        raise ValueError(
            f"target boundaries have shape {target_boundaries.shape}, "
            f"expected {expected_shape}"
        )
    vgg_bridge.configure(
        target_boundaries,
        device=vgg_device,
        microbatch=microbatch,
    )

    initial_parameters, optimizer, optimizer_state = (
        initialize_training_state(iterations)
    )
    parameters = initial_parameters
    loss_function = make_loss_function(candidate_problem, target.roi)
    value_and_gradient = jax.jit(
        jax.value_and_grad(
            loss_function,
            argnums=0,
            has_aux=True,
        )
    )

    history = []
    best_loss = float("inf")
    best_iteration = -1
    best_beta = None
    best_parameters = parameters
    start_time = time.time()
    for iteration in range(iterations):
        iteration_start = time.time()
        beta = beta_for_iteration(iteration, iterations)
        (loss_and_aux, gradients) = value_and_gradient(
            parameters,
            jnp.asarray(beta, dtype=jnp.float32),
        )
        loss_value, (style_value, content_value) = loss_and_aux
        loss_host = float(loss_value)
        style_host = float(style_value)
        content_host = float(content_value)
        gradient_norm = host_tree_l2_norm(gradients)
        if (
            not onp.isfinite(loss_host)
            or not onp.isfinite(style_host)
            or not onp.isfinite(content_host)
            or not onp.isfinite(gradient_norm)
            or not tree_is_finite(gradients)
        ):
            raise FloatingPointError(
                "non-finite VGG loss or MLP gradient at "
                f"iteration {iteration}"
            )
        if loss_host < best_loss:
            best_loss = loss_host
            best_iteration = iteration
            best_beta = beta
            best_parameters = parameters
            save_checkpoint(
                directories["checkpoints"] / "best.pkl",
                best_parameters,
                best_iteration,
                best_loss,
                optimizer_state,
            )

        elapsed = time.time() - start_time
        step_seconds = time.time() - iteration_start
        history.append(
            {
                "iteration": iteration,
                "beta": beta,
                "total": loss_host,
                "style": style_host,
                "content": content_host,
                "gradient_norm": gradient_norm,
                "step_seconds": step_seconds,
                "elapsed_seconds": elapsed,
            }
        )
        if (
            iteration % config.CHECKPOINT_INTERVAL == 0
            or iteration == iterations - 1
        ):
            print(
                f"{stage_name} iter={iteration:04d} beta={beta:g} "
                f"L={loss_host:.6e} style={style_host:.6e} "
                f"content={content_host:.6e} "
                f"|g|={gradient_norm:.6e} elapsed={elapsed:.1f}s",
                flush=True,
            )
            save_checkpoint(
                directories["checkpoints"] / "latest.pkl",
                parameters,
                iteration,
                loss_host,
                optimizer_state,
            )
        updates, optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            parameters,
        )
        parameters = optax.apply_updates(parameters, updates)

    final_beta = config.BETA_LEVELS[-1]
    final_loss_and_aux = jax.jit(loss_function)(
        parameters,
        jnp.asarray(final_beta, dtype=jnp.float32),
    )
    final_loss_value, (final_style_value, final_content_value) = (
        final_loss_and_aux
    )
    final_loss = float(final_loss_value)
    if final_loss < best_loss:
        best_loss = final_loss
        best_iteration = iterations
        best_beta = final_beta
        best_parameters = parameters
        save_checkpoint(
            directories["checkpoints"] / "best.pkl",
            best_parameters,
            best_iteration,
            best_loss,
            optimizer_state,
        )
    save_checkpoint(
        directories["checkpoints"] / "latest.pkl",
        parameters,
        iterations,
        final_loss,
        optimizer_state,
    )
    save_checkpoint(
        directories["checkpoints"] / "final.pkl",
        parameters,
        iterations,
        final_loss,
        optimizer_state,
    )

    evaluate = _make_state_evaluator(candidate_problem, target.roi)
    initial_state = evaluate(initial_parameters)
    best_state = evaluate(best_parameters)
    final_state = evaluate(parameters)
    initial_diagnostics = _collect_state_diagnostics(
        state=initial_state,
        target_boundaries=target_boundaries,
        objective_beta=config.BETA_LEVELS[0],
    )
    best_diagnostics = _collect_state_diagnostics(
        state=best_state,
        target_boundaries=target_boundaries,
        objective_beta=best_beta,
    )
    final_diagnostics = _collect_state_diagnostics(
        state=final_state,
        target_boundaries=target_boundaries,
        objective_beta=final_beta,
    )
    target_vgg = vgg_bridge.components_np(target_boundaries)

    target_power = onp.asarray(target.problem.ground_truth_power)
    initial_power_metrics = _power_metrics(
        initial_state["power"],
        target_power,
    )
    best_power_metrics = _power_metrics(
        best_state["power"],
        target_power,
    )
    final_power_metrics = _power_metrics(
        final_state["power"],
        target_power,
    )
    initial_loss = history[0]["total"]
    loss_reduction = (
        1.0 - best_loss / initial_loss if initial_loss > 0.0 else 0.0
    )

    report = {
        "stage": stage_name,
        "target_seed": target.problem.seed,
        "candidate_seed": candidate_problem.seed,
        "same_initial_structure": (
            target.problem.seed == candidate_problem.seed
        ),
        "model": "reduced_isotropic_allen_cahn_without_anisotropy_or_nucleation",
        "objective": "mean_per_slice_vgg_style_plus_0.05_content",
        "descriptor_computed": False,
        "image_st": False,
        "target_observation": (
            "argmax_orientation_ids_original_edge_centered_values"
        ),
        "candidate_observation": "softmax_edge_centered",
        "pixel_melt_mask": False,
        "roi_method": "target_melt_roi",
        "xz_slice_indices": list(range(problem_config.NY)),
        "all_xz_slices_equally_weighted": True,
        "target_renderer_values": [0.0, 0.75, 1.0],
        "candidate_eta_normalization_epsilon": (
            config.BOUNDARY_EPSILON
        ),
        "grid_nx_ny_nz": [
            problem_config.NX,
            problem_config.NY,
            problem_config.NZ,
        ],
        "num_steps": problem_config.NUM_STEPS,
        "forward_configuration": {
            "domain_length": problem_config.DOMAIN_LENGTH,
            "domain_width": problem_config.DOMAIN_WIDTH,
            "domain_height": problem_config.DOMAIN_HEIGHT,
            "num_grains": problem_config.NUM_GRAINS,
            "num_orientations": problem_config.NUM_ORIENTATIONS,
            "dt": problem_config.DT,
            "total_time": problem_config.TOTAL_TIME,
            "power_off_time": problem_config.T_OFF,
            "velocity": problem_config.VELOCITY,
            "x_start": problem_config.X_START,
            "goldak_axes": list(problem_config.GOLDAK_AXES),
            "power_fraction": problem_config.POWER_FRACTION,
            "alpha": problem_config.ALPHA,
            "rho": problem_config.RHO,
            "cp": problem_config.CP,
            "melt_temperature": problem_config.T_MELT,
            "ambient_temperature": problem_config.T_AMBIENT,
            "L0": problem_config.L0,
            "Qg": problem_config.QG,
            "gas_constant": problem_config.GAS_CONSTANT,
            "M_g": problem_config.M_G,
            "kappa_g": problem_config.KAPPA_G,
            "integral_steps": problem_config.INTEGRAL_STEPS,
            "checkpoint_chunk": problem_config.CHECKPOINT_CHUNK,
        },
        "power_parameterization": {
            "mlp_layers": [1, 50, 50, 1],
            "minimum_watts": problem_config.POWER_MIN,
            "maximum_watts": problem_config.POWER_MAX,
        },
        "iterations": iterations,
        "beta_levels": list(config.BETA_LEVELS),
        "beta_partition": "floor(4 * iteration / iterations)",
        "roi_zx": list(target.roi),
        "native_boundary_shape": list(target_boundaries.shape),
        "initial_loss": initial_loss,
        "best_loss": best_loss,
        "best_iteration": best_iteration,
        "best_beta": best_beta,
        "final_loss": final_loss,
        "final_style": float(final_style_value),
        "final_content": float(final_content_value),
        "loss_reduction_fraction": loss_reduction,
        "power_metrics": {
            "initial": initial_power_metrics,
            "best": best_power_metrics,
            "final": final_power_metrics,
        },
        "vgg_metrics": {
            "target_hard": _component_summary(target_vgg),
            "initial_soft_objective": _component_summary(
                initial_diagnostics["soft_objective_vgg"]
            ),
            "initial_soft_beta100": _component_summary(
                initial_diagnostics["soft_beta100_vgg"]
            ),
            "initial_hard": _component_summary(
                initial_diagnostics["hard_vgg"]
            ),
            "best_soft_objective": _component_summary(
                best_diagnostics["soft_objective_vgg"]
            ),
            "best_soft_beta100": _component_summary(
                best_diagnostics["soft_beta100_vgg"]
            ),
            "best_hard": _component_summary(
                best_diagnostics["hard_vgg"]
            ),
            "final_soft_beta100": _component_summary(
                final_diagnostics["soft_beta100_vgg"]
            ),
            "final_hard": _component_summary(
                final_diagnostics["hard_vgg"]
            ),
        },
        "hard_boundary_metrics": {
            "initial": initial_diagnostics["aggregate_hard"],
            "best": best_diagnostics["aggregate_hard"],
            "final": final_diagnostics["aggregate_hard"],
        },
        "mean_soft_hard_mse": {
            "initial_objective": float(
                onp.mean(
                    initial_diagnostics[
                        "soft_hard_mse_objective"
                    ]
                )
            ),
            "initial_beta100": float(
                onp.mean(
                    initial_diagnostics[
                        "soft_hard_mse_beta100"
                    ]
                )
            ),
            "best_objective": float(
                onp.mean(
                    best_diagnostics["soft_hard_mse_objective"]
                )
            ),
            "best_beta100": float(
                onp.mean(
                    best_diagnostics["soft_hard_mse_beta100"]
                )
            ),
            "final_beta100": float(
                onp.mean(
                    final_diagnostics["soft_hard_mse_beta100"]
                )
            ),
        },
        "vgg": vgg_bridge.metadata(),
        "optimizer": {
            "name": "adam",
            "schedule": "warmup_cosine_decay",
            "init_learning_rate": 3.0e-3,
            "peak_learning_rate": problem_config.DEFAULT_LEARNING_RATE,
            "end_learning_rate": 5.0e-4,
            "warmup_steps": max(1, min(50, iterations // 4)),
            "state_reset_between_beta_stages": False,
        },
        "cold_start_key": 0,
        "fresh_adam_state": True,
        "success_threshold_registered": False,
        "conclusion": "diagnostic_only",
        "elapsed_seconds": time.time() - start_time,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "checkpoint_files": {
            "best": "checkpoints/best.pkl",
            "latest": "checkpoints/latest.pkl",
            "final": "checkpoints/final.pkl",
        },
        "figures_generated_remotely": False,
    }

    _write_history(
        directories["reports"] / "loss_history.csv",
        history,
    )
    with (directories["reports"] / "report.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(
        directories["numpy"] / "power.npz",
        time=onp.asarray(candidate_problem.time_grid),
        target=target_power,
        initial=initial_state["power"],
        best=best_state["power"],
        final=final_state["power"],
    )
    onp.savez_compressed(
        directories["numpy"] / "boundaries.npz",
        target_hard=target_boundaries,
        initial_soft_objective=initial_diagnostics["soft_objective"],
        initial_soft_beta100=initial_diagnostics["soft_beta100"],
        initial_hard=initial_diagnostics["hard"],
        best_soft_objective=best_diagnostics["soft_objective"],
        best_soft_beta100=best_diagnostics["soft_beta100"],
        best_hard=best_diagnostics["hard"],
        final_soft_beta100=final_diagnostics["soft_beta100"],
        final_hard=final_diagnostics["hard"],
        roi_zx=onp.asarray(target.roi, dtype=onp.int64),
        y_indices=onp.arange(problem_config.NY, dtype=onp.int64),
        initial_objective_beta=onp.asarray(config.BETA_LEVELS[0]),
        best_objective_beta=onp.asarray(best_beta),
        final_beta=onp.asarray(final_beta),
    )

    per_slice_vgg = {}
    for prefix, values in (
        ("target_hard", target_vgg),
        (
            "initial_soft_objective",
            initial_diagnostics["soft_objective_vgg"],
        ),
        (
            "initial_soft_beta100",
            initial_diagnostics["soft_beta100_vgg"],
        ),
        ("initial_hard", initial_diagnostics["hard_vgg"]),
        (
            "best_soft_objective",
            best_diagnostics["soft_objective_vgg"],
        ),
        (
            "best_soft_beta100",
            best_diagnostics["soft_beta100_vgg"],
        ),
        ("best_hard", best_diagnostics["hard_vgg"]),
        (
            "final_soft_beta100",
            final_diagnostics["soft_beta100_vgg"],
        ),
        ("final_hard", final_diagnostics["hard_vgg"]),
    ):
        per_slice_vgg.update(_per_slice_vgg_arrays(prefix, values))
    onp.savez_compressed(
        directories["numpy"] / "per_slice_vgg.npz",
        **per_slice_vgg,
    )

    per_slice_metrics = {}
    for state_name, diagnostics in (
        ("initial", initial_diagnostics),
        ("best", best_diagnostics),
        ("final", final_diagnostics),
    ):
        for name, values in diagnostics["per_slice_hard"].items():
            per_slice_metrics[f"{state_name}_{name}"] = values
        per_slice_metrics[f"{state_name}_soft_hard_mse_objective"] = (
            diagnostics["soft_hard_mse_objective"]
        )
        per_slice_metrics[f"{state_name}_soft_hard_mse_beta100"] = (
            diagnostics["soft_hard_mse_beta100"]
        )
    onp.savez_compressed(
        directories["numpy"] / "per_slice_metrics.npz",
        **per_slice_metrics,
    )
    onp.save(
        directories["numpy"] / "target_melt_projection.npy",
        onp.any(target.melted, axis=1),
    )

    validate_result_directory(directories["root"])
    print(json.dumps(report, indent=2), flush=True)
    return {
        "parameters": best_parameters,
        "final_parameters": parameters,
        "report": report,
    }
