"""Three-orthogonal-plane SHSH optimization and artifact persistence."""

import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp
import optax

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors_3d import (
    COMPONENT_NAMES,
    PLANE_NAMES,
    aggregate_orthogonal_descriptors,
    orthogonal_raw_components,
)
from src.pf.shsh_design.optimize import (
    LOSS_NORMALIZATION_EPSILON,
    normalize_loss_components,
    save_checkpoint,
)


def _write_history(path, history):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def _component_mapping(values):
    array = onp.asarray(values)
    return {
        plane: {
            component: float(array[plane_index, component_index])
            for component_index, component in enumerate(COMPONENT_NAMES)
        }
        for plane_index, plane in enumerate(PLANE_NAMES)
    }


def _visualization_sections(eta, roi):
    z_start, z_stop, x_start, x_stop = roi
    eta_grid = eta.reshape(
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    orientation_ids = jnp.argmax(eta_grid, axis=-1)
    y_center = config.NY // 2
    x_center = (x_start + x_stop) // 2
    z_center = (z_start + z_stop) // 2
    return {
        "xz": onp.asarray(
            orientation_ids[z_start:z_stop, y_center, x_start:x_stop]
        ),
        "yz": onp.asarray(
            orientation_ids[z_start:z_stop, :, x_center]
        ),
        "xy": onp.asarray(
            orientation_ids[z_center, :, x_start:x_stop]
        ),
    }


def _save_descriptors(
    path,
    target_descriptor,
    designed_descriptor,
    normalization_scales,
    best_raw_components,
    best_normalized_components,
):
    arrays = {
        "normalization_scales": onp.asarray(normalization_scales),
        "best_raw_components": onp.asarray(best_raw_components),
        "best_normalized_components": onp.asarray(
            best_normalized_components
        ),
    }
    for plane in PLANE_NAMES:
        target_plane = getattr(target_descriptor, plane)
        designed_plane = getattr(designed_descriptor, plane)
        for component in COMPONENT_NAMES:
            arrays[f"target_{plane}_{component}"] = onp.asarray(
                getattr(target_plane, component)
            )
            arrays[f"designed_{plane}_{component}"] = onp.asarray(
                getattr(designed_plane, component)
            )
    onp.savez_compressed(path, **arrays)


def run_stage_3d(
    *,
    stage_name,
    target_problem,
    candidate_problem,
    parameters,
    output_directory,
    iterations,
    roi,
    slice_indices,
    target_eta,
    target_descriptor,
    warm_start_source=None,
    fixed_normalization_scales=None,
    reference_initial_loss=None,
    initial_optimizer_state=None,
):
    """Optimize one MLP against nine independently normalized losses."""
    from src.pf.shsh_design.problem import mlp_power

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    output_directory = Path(output_directory)
    checkpoint_directory = output_directory / "checkpoints"
    numpy_directory = output_directory / "numpy"
    report_directory = output_directory / "reports"
    for directory in (
        checkpoint_directory,
        numpy_directory,
        report_directory,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )

    def descriptor_from_eta(eta):
        return aggregate_orthogonal_descriptors(
            eta,
            candidate_problem.basis,
            shape,
            roi,
            slice_indices,
        )

    def raw_loss_components(current_parameters):
        power = mlp_power(current_parameters, candidate_problem.time_grid)
        eta = candidate_problem.simulate(power)
        candidate_descriptor = descriptor_from_eta(eta)
        return orthogonal_raw_components(
            candidate_descriptor,
            target_descriptor,
        )

    initial_raw_components = jax.jit(raw_loss_components)(parameters)
    initial_raw_components.block_until_ready()
    scale_source = (
        initial_raw_components
        if fixed_normalization_scales is None
        else jnp.asarray(fixed_normalization_scales)
    )
    _, _, normalization_scales = normalize_loss_components(
        initial_raw_components,
        scale_source,
    )

    def loss_function(current_parameters):
        raw_components = raw_loss_components(current_parameters)
        total, normalized_components, _ = normalize_loss_components(
            raw_components,
            normalization_scales,
        )
        return total, (raw_components, normalized_components)

    value_and_gradient = jax.jit(
        jax.value_and_grad(loss_function, has_aux=True)
    )
    if iterations < 4:
        schedule = config.DEFAULT_LEARNING_RATE
    else:
        warmup_steps = max(1, min(50, iterations // 4))
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=3.0e-3,
            peak_value=config.DEFAULT_LEARNING_RATE,
            warmup_steps=warmup_steps,
            decay_steps=iterations,
            end_value=5.0e-4,
        )
    optimizer = optax.adam(schedule)
    optimizer_state = (
        optimizer.init(parameters)
        if initial_optimizer_state is None
        else initial_optimizer_state
    )
    optimizer_state_restored = initial_optimizer_state is not None

    history = []
    best_loss = float("inf")
    best_iteration = -1
    best_parameters = parameters
    start_time = time.time()
    for iteration in range(iterations):
        (loss_value, components), gradients = value_and_gradient(parameters)
        loss_host = float(loss_value)
        raw_host = onp.asarray(components[0])
        normalized_host = onp.asarray(components[1])
        if loss_host < best_loss:
            best_loss = loss_host
            best_iteration = iteration
            best_parameters = parameters
            save_checkpoint(
                checkpoint_directory / "best.pkl",
                best_parameters,
                best_iteration,
                best_loss,
                optimizer_state,
            )

        row = {
            "iteration": iteration,
            "total": loss_host,
        }
        for plane_index, plane in enumerate(PLANE_NAMES):
            for component_index, component in enumerate(COMPONENT_NAMES):
                row[f"{plane}_{component}"] = float(
                    normalized_host[plane_index, component_index]
                )
                row[f"raw_{plane}_{component}"] = float(
                    raw_host[plane_index, component_index]
                )
        row["elapsed_seconds"] = time.time() - start_time
        history.append(row)

        if iteration % 20 == 0 or iteration == iterations - 1:
            plane_totals = onp.mean(normalized_host, axis=1)
            print(
                f"{stage_name} iter={iteration:04d} "
                f"L={loss_host:.6e} "
                f"nXZ={plane_totals[0]:.6e} "
                f"nYZ={plane_totals[1]:.6e} "
                f"nXY={plane_totals[2]:.6e} "
                f"elapsed={row['elapsed_seconds']:.1f}s",
                flush=True,
            )
            save_checkpoint(
                checkpoint_directory / "latest.pkl",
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

    final_loss, _ = jax.jit(loss_function)(parameters)
    final_loss_host = float(final_loss)
    if final_loss_host < best_loss:
        best_loss = final_loss_host
        best_iteration = iterations
        best_parameters = parameters
        save_checkpoint(
            checkpoint_directory / "best.pkl",
            best_parameters,
            best_iteration,
            best_loss,
            optimizer_state,
        )
    save_checkpoint(
        checkpoint_directory / "latest.pkl",
        parameters,
        iterations,
        final_loss_host,
        optimizer_state,
    )
    save_checkpoint(
        checkpoint_directory / "final.pkl",
        parameters,
        iterations,
        final_loss_host,
        optimizer_state,
    )

    best_power = mlp_power(best_parameters, candidate_problem.time_grid)
    designed_eta = jax.jit(candidate_problem.simulate)(best_power)
    designed_eta.block_until_ready()
    designed_descriptor = jax.jit(descriptor_from_eta)(designed_eta)
    best_raw_components = orthogonal_raw_components(
        designed_descriptor,
        target_descriptor,
    )
    best_loss_array, best_normalized_components, _ = (
        normalize_loss_components(
            best_raw_components,
            normalization_scales,
        )
    )
    best_loss = float(best_loss_array)

    direct_raw = orthogonal_raw_components(
        target_descriptor,
        target_descriptor,
    )
    direct_loss, _, _ = normalize_loss_components(
        direct_raw,
        normalization_scales,
    )
    segment_initial_loss = history[0]["total"]
    reference_initial_loss = (
        segment_initial_loss
        if reference_initial_loss is None
        else float(reference_initial_loss)
    )
    segment_reduction = 1.0 - best_loss / segment_initial_loss
    reduction = 1.0 - best_loss / reference_initial_loss

    target_power = onp.asarray(target_problem.ground_truth_power)
    best_power_host = onp.asarray(best_power)
    power_nrmse = float(
        onp.sqrt(onp.mean((best_power_host - target_power) ** 2))
        / config.POWER_RANGE
    )
    if onp.std(best_power_host) > 0.0 and onp.std(target_power) > 0.0:
        power_correlation = float(
            onp.corrcoef(best_power_host, target_power)[0, 1]
        )
    else:
        power_correlation = 0.0

    same_initial = target_problem.seed == candidate_problem.seed
    descriptor_success = reduction >= (0.95 if same_initial else 0.90)
    power_success = power_nrmse <= 0.10 and power_correlation >= 0.95
    if same_initial and descriptor_success and not power_success:
        conclusion = "morphology_controllable_but_power_nonidentifiable"
    elif descriptor_success and (power_success or not same_initial):
        conclusion = "scientific_success"
    else:
        conclusion = "threshold_not_reached"

    report = {
        "stage": stage_name,
        "target_seed": target_problem.seed,
        "candidate_seed": candidate_problem.seed,
        "same_initial_structure": same_initial,
        "model": "isotropic_allen_cahn_without_anisotropy_or_nucleation",
        "loss": "mean over xz/yz/xy and S/gamma3/V normalized MSEs",
        "loss_normalization_epsilon": LOSS_NORMALIZATION_EPSILON,
        "loss_normalization_scales": _component_mapping(
            normalization_scales
        ),
        "grid": [config.NX, config.NY, config.NZ],
        "num_grains": config.NUM_GRAINS,
        "num_orientations": config.NUM_ORIENTATIONS,
        "num_steps": config.NUM_STEPS,
        "iterations": iterations,
        "roi_zx": list(roi),
        "slice_indices_local": {
            plane: list(getattr(slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "slice_counts": {
            plane: len(getattr(slice_indices, plane))
            for plane in PLANE_NAMES
        },
        "initial_loss": segment_initial_loss,
        "reference_initial_loss": reference_initial_loss,
        "best_loss": best_loss,
        "best_iteration": best_iteration,
        "best_normalized_components": _component_mapping(
            best_normalized_components
        ),
        "best_raw_components": _component_mapping(best_raw_components),
        "segment_loss_reduction_fraction": segment_reduction,
        "loss_reduction_fraction": reduction,
        "direct_target_loss": float(direct_loss),
        "power_nrmse_over_200_w": power_nrmse,
        "power_pearson_correlation": power_correlation,
        "descriptor_success": descriptor_success,
        "power_success": power_success,
        "conclusion": conclusion,
        "elapsed_seconds": time.time() - start_time,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "warm_start_source": (
            str(warm_start_source) if warm_start_source is not None else None
        ),
        "optimizer_state_restored": optimizer_state_restored,
        "checkpoint_includes_optimizer_state": True,
        "checkpoint_files": {
            "best": "checkpoints/best.pkl",
            "latest": "checkpoints/latest.pkl",
            "final": "checkpoints/final.pkl",
        },
        "figures_generated_remotely": False,
    }

    _write_history(report_directory / "loss_history.csv", history)
    with (report_directory / "report.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(report, stream, indent=2)

    onp.savez_compressed(
        numpy_directory / "power.npz",
        time=onp.asarray(candidate_problem.time_grid),
        target=target_power,
        designed=best_power_host,
    )
    initial_sections = _visualization_sections(
        candidate_problem.initial_eta,
        roi,
    )
    target_sections = _visualization_sections(target_eta, roi)
    designed_sections = _visualization_sections(designed_eta, roi)
    visualization_arrays = {
        "quaternions": onp.asarray(candidate_problem.quaternions),
        "roi_zx": onp.asarray(roi),
    }
    for plane in PLANE_NAMES:
        visualization_arrays[f"initial_{plane}"] = initial_sections[plane]
        visualization_arrays[f"target_{plane}"] = target_sections[plane]
        visualization_arrays[f"designed_{plane}"] = designed_sections[plane]
    onp.savez_compressed(
        numpy_directory / "visualization_3d.npz",
        **visualization_arrays,
    )
    _save_descriptors(
        numpy_directory / "descriptors_3d.npz",
        target_descriptor,
        designed_descriptor,
        normalization_scales,
        best_raw_components,
        best_normalized_components,
    )

    print(json.dumps(report, indent=2), flush=True)
    return {
        "parameters": best_parameters,
        "target_eta": target_eta,
        "target_descriptor": target_descriptor,
        "designed_eta": designed_eta,
        "report": report,
    }
