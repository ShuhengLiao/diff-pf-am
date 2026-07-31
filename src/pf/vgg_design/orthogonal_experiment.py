"""Independent three-plane VGG power-design experiment and diagnostics."""

import csv
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.shsh_design import config as problem_config
from src.pf.shsh_design.descriptors_3d import PLANE_NAMES
from src.pf.shsh_design.optimize import save_checkpoint
from src.pf.shsh_design.problem import (
    build_forward_problem,
    mlp_power,
    target_melt_roi,
)
from src.pf.vgg_design import config, experiment, vgg_bridge
from src.pf.vgg_design import orthogonal_vgg_bridge as orthogonal_bridge
from src.pf.vgg_design.orthogonal_boundaries import (
    PlaneBoundaries,
    VGG_INPUT_SHAPES,
    expected_boundary_shapes,
    hard_orthogonal_boundaries,
    selected_slice_indices,
    soft_orthogonal_boundaries,
)


OBSERVATIONS = ("xz", "orthogonal")
BETA_MODES = ("scheduled", "fixed100")


class PreparedOrthogonalTarget(NamedTuple):
    problem: object
    eta: jax.Array
    roi: tuple
    melted: onp.ndarray
    slice_indices: object
    hard_boundaries: PlaneBoundaries


def validated_stage_name(stage_name, candidate_seed):
    candidate_seed = int(candidate_seed)
    if candidate_seed not in (1, 2):
        raise ValueError(
            f"candidate seed must be 1 or 2, got {candidate_seed}"
        )
    expected = "same_init" if candidate_seed == 1 else "different_init"
    if stage_name != expected:
        raise ValueError(
            f"stage_name {stage_name!r} does not match candidate "
            f"seed {candidate_seed}"
        )
    return expected


def prepare_target(*, full_slices=False):
    """Simulate the seed-1 laser target and render three plane families."""
    problem = build_forward_problem(1)
    print(
        f"target forward: {problem_config.NX}x{problem_config.NY}x"
        f"{problem_config.NZ}, {problem_config.NUM_STEPS} steps",
        flush=True,
    )
    eta = jax.jit(problem.simulate)(problem.ground_truth_power)
    eta.block_until_ready()
    roi, melted = target_melt_roi(problem)
    indices = selected_slice_indices(roi, full=full_slices)
    hard = jax.jit(
        lambda values: hard_orthogonal_boundaries(
            values,
            roi,
            indices,
        )
    )(eta)
    jax.block_until_ready(hard)
    shapes = expected_boundary_shapes(roi, indices)
    print(
        "orthogonal target: "
        + " ".join(
            f"{plane}={shapes[plane]}"
            for plane in PLANE_NAMES
        ),
        flush=True,
    )
    return PreparedOrthogonalTarget(
        problem=problem,
        eta=eta,
        roi=roi,
        melted=melted,
        slice_indices=indices,
        hard_boundaries=hard,
    )


def beta_for_iteration(iteration, iterations, beta_mode):
    if beta_mode == "fixed100":
        return config.BETA_LEVELS[-1]
    if beta_mode != "scheduled":
        raise ValueError(f"unknown beta mode {beta_mode!r}")
    return experiment.beta_for_iteration(iteration, iterations)


def configure_training_bridge(
    target_boundaries,
    observation,
    *,
    device,
    microbatch,
):
    if observation == "xz":
        vgg_bridge.configure(
            target_boundaries.xz,
            device=device,
            microbatch=microbatch,
        )
    elif observation == "orthogonal":
        orthogonal_bridge.configure(
            target_boundaries,
            device=device,
            microbatch=microbatch,
        )
    else:
        raise ValueError(f"unknown observation {observation!r}")


def make_loss_function(candidate_problem, roi, slice_indices, observation):
    """Build either the XZ control or equal-plane orthogonal objective."""

    def loss_function(parameters, beta):
        power = mlp_power(parameters, candidate_problem.time_grid)
        eta = candidate_problem.simulate(power)
        rendered = soft_orthogonal_boundaries(
            eta,
            roi,
            slice_indices,
            beta,
        )
        if observation == "xz":
            total, (style, content) = vgg_bridge.vgg_loss_with_aux(
                rendered.xz
            )
            plane_components = jnp.stack(
                (total, style, content)
            )[None, :]
        else:
            total, components = orthogonal_bridge.vgg_loss_with_aux(
                *rendered
            )
            return total, components
        return total, (style, content, plane_components)

    return loss_function


def _state_evaluator(problem, roi, slice_indices):
    def simulate_from_parameters(parameters):
        power = mlp_power(parameters, problem.time_grid)
        return power, problem.simulate(power)

    simulate = jax.jit(
        simulate_from_parameters
    )
    render_hard = jax.jit(
        lambda eta: hard_orthogonal_boundaries(
            eta,
            roi,
            slice_indices,
        )
    )
    render_soft = jax.jit(
        lambda eta, beta: soft_orthogonal_boundaries(
            eta,
            roi,
            slice_indices,
            beta,
        )
    )

    def evaluate(parameters):
        power, eta = simulate(parameters)
        eta.block_until_ready()
        hard = render_hard(eta)
        jax.block_until_ready(hard)
        return {
            "power": onp.asarray(power),
            "eta": eta,
            "hard": PlaneBoundaries(
                **{
                    plane: onp.asarray(getattr(hard, plane))
                    for plane in PLANE_NAMES
                }
            ),
            "soft_beta100": PlaneBoundaries(
                **{
                    plane: onp.asarray(value)
                    for plane, value in zip(
                        PLANE_NAMES,
                        render_soft(
                            eta,
                            jnp.asarray(
                                config.BETA_LEVELS[-1],
                                dtype=eta.dtype,
                            ),
                        ),
                    )
                }
            ),
        }

    return evaluate


def _component_summary(values, component_names):
    return {
        **{
            component: float(values[component])
            for component in component_names
        },
        "planes": {
            plane: {
                component: float(
                    values["planes"][plane][component]
                )
                for component in component_names
            }
            for plane in PLANE_NAMES
        },
    }


def _hard_diagnostics(candidate, target):
    plane_metrics = {}
    per_slice = {}
    for plane in PLANE_NAMES:
        aggregate, sections = experiment._hard_boundary_metrics(
            getattr(candidate, plane),
            getattr(target, plane),
        )
        plane_metrics[plane] = aggregate
        per_slice[plane] = sections
    return {
        "planes": plane_metrics,
        "macro_plane_mean": {
            key: float(
                onp.mean(
                    [
                        plane_metrics[plane][key]
                        for plane in PLANE_NAMES
                    ]
                )
            )
            for key in (
                "f1",
                "iou",
                "precision",
                "recall",
                "candidate_density",
                "target_density",
            )
        },
    }, per_slice


def _sigmoid_sensitivity(power):
    values = onp.asarray(power, dtype=onp.float64)
    unit = (values - problem_config.POWER_MIN) / problem_config.POWER_RANGE
    derivative = problem_config.POWER_RANGE * unit * (1.0 - unit)
    return {
        "fraction_at_or_below_101_w": float(onp.mean(values <= 101.0)),
        "fraction_at_or_below_105_w": float(onp.mean(values <= 105.0)),
        "fraction_at_or_above_295_w": float(onp.mean(values >= 295.0)),
        "fraction_at_or_above_299_w": float(onp.mean(values >= 299.0)),
        "mean_dpower_dlogit": float(onp.mean(derivative)),
        "median_dpower_dlogit": float(onp.median(derivative)),
    }


def _melt_metrics(problem, power, *, stride=20):
    temperature_at_step = jax.jit(
        lambda step: problem.get_temperature(step, power)[:, 0]
    )
    melted = onp.zeros(
        problem_config.NZ * problem_config.NY * problem_config.NX,
        dtype=onp.bool_,
    )
    for step in range(0, problem_config.NUM_STEPS + 1, stride):
        temperature = onp.asarray(
            temperature_at_step(jnp.asarray(step, dtype=jnp.int32))
        )
        melted |= temperature >= problem_config.T_MELT
    volume = melted.reshape(
        problem_config.NZ,
        problem_config.NY,
        problem_config.NX,
    )
    y_indices = onp.flatnonzero(onp.any(volume, axis=(0, 2)))
    return {
        "stride": stride,
        "melted_cells": int(melted.sum()),
        "melted_fraction": float(melted.mean()),
        "melt_y_indices": [int(value) for value in y_indices],
    }


def _save_plane_boundaries(path, target, states, roi, slice_indices):
    arrays = {
        "roi_zx": onp.asarray(roi, dtype=onp.int64),
    }
    for plane in PLANE_NAMES:
        arrays[f"{plane}_indices_local"] = onp.asarray(
            getattr(slice_indices, plane),
            dtype=onp.int64,
        )
        arrays[f"target_hard_{plane}"] = onp.asarray(
            getattr(target, plane)
        )
        for state_name, state in states.items():
            arrays[f"{state_name}_soft_beta100_{plane}"] = onp.asarray(
                getattr(state["soft_beta100"], plane)
            )
            arrays[f"{state_name}_hard_{plane}"] = onp.asarray(
                getattr(state["hard"], plane)
            )
    onp.savez_compressed(path, **arrays)


def run_stage(
    *,
    output_directory,
    iterations,
    observation,
    beta_mode,
    stage_name="same_init",
    candidate_problem=None,
    vgg_device="cuda",
    microbatch=config.DEFAULT_MICROBATCH,
    prepared_target=None,
):
    """Run one cold-start same- or different-init orthogonal experiment."""
    iterations = int(iterations)
    if iterations < len(config.BETA_LEVELS):
        raise ValueError("iterations must be at least 4")
    if observation not in OBSERVATIONS:
        raise ValueError(f"unknown observation {observation!r}")
    if beta_mode not in BETA_MODES:
        raise ValueError(f"unknown beta mode {beta_mode!r}")
    experiment.assert_output_available(output_directory)
    target = prepared_target or prepare_target()
    candidate = (
        target.problem
        if candidate_problem is None
        else candidate_problem
    )
    stage_name = validated_stage_name(stage_name, candidate.seed)
    directories = experiment.create_output_tree(output_directory)
    configure_training_bridge(
        target.hard_boundaries,
        observation,
        device=vgg_device,
        microbatch=microbatch,
    )

    if observation == "orthogonal":
        initial_parameters, optimizer, optimizer_state = (
            experiment.initialize_fixed_training_state(
                config.HYBRID_ADAM_LEARNING_RATE
            )
        )
    else:
        initial_parameters, optimizer, optimizer_state = (
            experiment.initialize_training_state(iterations)
        )
    parameters = initial_parameters
    loss_function = make_loss_function(
        candidate,
        target.roi,
        target.slice_indices,
        observation,
    )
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
    history_planes = ("xz",) if observation == "xz" else PLANE_NAMES
    component_names = (
        ("total", "style", "content")
        if observation == "xz"
        else orthogonal_bridge.COMPONENT_NAMES
    )
    for iteration in range(iterations):
        beta = beta_for_iteration(iteration, iterations, beta_mode)
        iteration_start = time.time()
        (loss_and_aux, gradients) = value_and_gradient(
            parameters,
            jnp.asarray(beta, dtype=jnp.float32),
        )
        loss, component_aux = loss_and_aux
        plane_components = component_aux[-1]
        components = {
            "total": loss,
            **{
                name: value
                for name, value in zip(
                    component_names[1:],
                    component_aux[:-1],
                )
            },
        }
        loss_host = float(loss)
        gradient_norm = experiment.host_tree_l2_norm(gradients)
        plane_host = onp.asarray(plane_components, dtype=onp.float64)
        if (
            not onp.isfinite(loss_host)
            or not all(
                onp.isfinite(float(components[name]))
                for name in component_names[1:]
            )
            or not onp.isfinite(gradient_norm)
            or not onp.all(onp.isfinite(plane_host))
            or not experiment.tree_is_finite(gradients)
        ):
            raise FloatingPointError(
                f"non-finite loss or gradient at iteration {iteration}"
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
        row = {
            "iteration": iteration,
            "beta": beta,
            **{
                name: float(components[name])
                for name in component_names
            },
            "gradient_norm": gradient_norm,
            "step_seconds": time.time() - iteration_start,
            "elapsed_seconds": time.time() - start_time,
        }
        for plane_index, plane in enumerate(history_planes):
            for component_index, component in enumerate(
                component_names
            ):
                row[f"{plane}_{component}"] = float(
                    plane_host[plane_index, component_index]
                )
        history.append(row)
        if (
            iteration % config.CHECKPOINT_INTERVAL == 0
            or iteration == iterations - 1
        ):
            plane_text = " ".join(
                f"{plane}={row[f'{plane}_total']:.6e}"
                for plane in history_planes
            )
            print(
                f"{observation}_{beta_mode} iter={iteration:04d} "
                f"beta={beta:g} L={loss_host:.6e} {plane_text} "
                f"|g|={gradient_norm:.6e} "
                f"elapsed={row['elapsed_seconds']:.1f}s",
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
        parameters = jax.tree_util.tree_map(
            lambda value, update: value + update,
            parameters,
            updates,
        )

    final_beta = config.BETA_LEVELS[-1]
    final_loss_and_aux = jax.jit(loss_function)(
        parameters,
        jnp.asarray(final_beta, dtype=jnp.float32),
    )
    final_loss, final_component_aux = final_loss_and_aux
    final_components = {
        "total": final_loss,
        **{
            name: value
            for name, value in zip(
                component_names[1:],
                final_component_aux[:-1],
            )
        },
    }
    final_loss_host = float(final_loss)
    if final_loss_host < best_loss:
        best_loss = final_loss_host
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
        final_loss_host,
        optimizer_state,
    )
    save_checkpoint(
        directories["checkpoints"] / "final.pkl",
        parameters,
        iterations,
        final_loss_host,
        optimizer_state,
    )

    evaluate = _state_evaluator(
        candidate,
        target.roi,
        target.slice_indices,
    )
    states = {
        "initial": evaluate(initial_parameters),
        "best": evaluate(best_parameters),
        "final": evaluate(parameters),
    }
    vgg_bridge.clear_runtime_cache()
    orthogonal_bridge.configure(
        target.hard_boundaries,
        device=vgg_device,
        microbatch=microbatch,
    )
    diagnostics = {}
    for name, state in states.items():
        vgg_values = orthogonal_bridge.components_np(
            state["soft_beta100"]
        )
        hard_vgg = orthogonal_bridge.components_np(state["hard"])
        hard_metrics, per_slice_hard = _hard_diagnostics(
            state["hard"],
            target.hard_boundaries,
        )
        diagnostics[name] = {
            "soft_beta100_vgg": vgg_values,
            "hard_vgg": hard_vgg,
            "hard_metrics": hard_metrics,
            "per_slice_hard": per_slice_hard,
        }
    target_vgg = orthogonal_bridge.components_np(
        target.hard_boundaries
    )

    target_power = onp.asarray(target.problem.ground_truth_power)
    power_metrics = {
        name: {
            **experiment._power_metrics(state["power"], target_power),
            **_sigmoid_sensitivity(state["power"]),
        }
        for name, state in states.items()
    }
    melt_metrics = {
        "target": _melt_metrics(target.problem, target_power),
        **{
            name: _melt_metrics(candidate, state["power"])
            for name, state in states.items()
        },
    }
    report = {
        "experiment": "orthogonal_vgg_design",
        "stage": stage_name,
        "training_observation": observation,
        "beta_mode": beta_mode,
        "iterations": iterations,
        "target_seed": 1,
        "candidate_seed": int(candidate.seed),
        "same_initial_structure": int(candidate.seed) == 1,
        "roi_zx": list(target.roi),
        "slice_indices_local": {
            plane: list(getattr(target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "slice_counts": {
            plane: len(getattr(target.slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "native_boundary_shapes": {
            plane: list(shape)
            for plane, shape in expected_boundary_shapes(
                target.roi,
                target.slice_indices,
            ).items()
        },
        "vgg_input_shapes": {
            plane: list(VGG_INPUT_SHAPES[plane])
            for plane in PLANE_NAMES
        },
        "plane_aggregation": "mean_of_three_plane_means",
        "descriptor_computed": False,
        "pixel_melt_mask": False,
        "image_st": False,
        "num_steps": problem_config.NUM_STEPS,
        "training_initial_loss": history[0]["total"],
        "training_best_loss": best_loss,
        "training_best_iteration": best_iteration,
        "training_best_beta": best_beta,
        "training_final_loss_at_beta100": final_loss_host,
        "training_final_components_at_beta100": {
            name: float(final_components[name])
            for name in component_names
        },
        "loss_component_names": list(component_names),
        "common_beta100_vgg": {
            "target_hard": _component_summary(
                target_vgg,
                orthogonal_bridge.COMPONENT_NAMES,
            ),
            **{
                f"{name}_soft": _component_summary(
                    diagnostics[name]["soft_beta100_vgg"],
                    orthogonal_bridge.COMPONENT_NAMES,
                )
                for name in states
            },
            **{
                f"{name}_hard": _component_summary(
                    diagnostics[name]["hard_vgg"],
                    orthogonal_bridge.COMPONENT_NAMES,
                )
                for name in states
            },
        },
        "hard_boundary_metrics": {
            name: diagnostics[name]["hard_metrics"]
            for name in states
        },
        "power_metrics": power_metrics,
        "melt_metrics": melt_metrics,
        "vgg": orthogonal_bridge.metadata(),
        "optimizer": (
            {
                "name": "adam",
                "schedule": "fixed",
                "learning_rate": config.HYBRID_ADAM_LEARNING_RATE,
                "state_reset_between_beta_stages": False,
            }
            if observation == "orthogonal"
            else {
                "name": "adam",
                "schedule": "warmup_cosine_decay",
                "init_learning_rate": 3.0e-3,
                "peak_learning_rate": (
                    problem_config.DEFAULT_LEARNING_RATE
                ),
                "end_learning_rate": 5.0e-4,
                "warmup_steps": max(1, min(50, iterations // 4)),
                "state_reset_between_beta_stages": False,
            }
        ),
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

    experiment._write_history(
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
        time=onp.asarray(target.problem.time_grid),
        target=target_power,
        **{
            name: state["power"]
            for name, state in states.items()
        },
    )
    _save_plane_boundaries(
        directories["numpy"] / "boundaries.npz",
        target.hard_boundaries,
        states,
        target.roi,
        target.slice_indices,
    )
    per_slice_vgg = {}
    for state_name, state_values in (
        ("target_hard", target_vgg),
        *[
            (
                f"{name}_soft_beta100",
                diagnostics[name]["soft_beta100_vgg"],
            )
            for name in states
        ],
        *[
            (
                f"{name}_hard",
                diagnostics[name]["hard_vgg"],
            )
            for name in states
        ],
    ):
        for plane in PLANE_NAMES:
            for component in orthogonal_bridge.COMPONENT_NAMES:
                per_slice_vgg[
                    f"{state_name}_{plane}_{component}"
                ] = state_values["planes"][plane][
                    f"per_slice_{component}"
                ]
    onp.savez_compressed(
        directories["numpy"] / "per_slice_vgg.npz",
        **per_slice_vgg,
    )
    per_slice_metrics = {}
    for state_name in states:
        for plane in PLANE_NAMES:
            for metric, values in diagnostics[state_name][
                "per_slice_hard"
            ][plane].items():
                per_slice_metrics[
                    f"{state_name}_{plane}_{metric}"
                ] = values
    onp.savez_compressed(
        directories["numpy"] / "per_slice_metrics.npz",
        **per_slice_metrics,
    )
    onp.save(
        directories["numpy"] / "target_melt_projection.npy",
        onp.any(target.melted, axis=1),
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def validate_result_directory(path):
    root = Path(path)
    required = (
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
    missing = [
        relative
        for relative in required
        if not (root / relative).is_file()
    ]
    if missing:
        raise ValueError(f"result directory is missing files: {missing}")
    report = json.loads(
        (root / "reports/report.json").read_text(encoding="utf-8")
    )
    expected_shapes = {
        plane: tuple(report["native_boundary_shapes"][plane])
        for plane in PLANE_NAMES
    }
    with onp.load(root / "numpy/boundaries.npz") as values:
        for plane in PLANE_NAMES:
            for prefix in (
                "target_hard",
                "initial_soft_beta100",
                "initial_hard",
                "best_soft_beta100",
                "best_hard",
                "final_soft_beta100",
                "final_hard",
            ):
                key = f"{prefix}_{plane}"
                if key not in values:
                    raise ValueError(f"boundaries.npz is missing {key}")
                if tuple(values[key].shape) != expected_shapes[plane]:
                    raise ValueError(
                        f"{key} has shape {values[key].shape}, "
                        f"expected {expected_shapes[plane]}"
                    )
    return report
