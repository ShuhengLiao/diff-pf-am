"""Two-stage optimization and artifact persistence."""

import csv
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp
import optax

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors import (
    aggregate_xz_descriptors,
    descriptor_loss,
)
from src.pf.shsh_design.shsh import eta_to_shsh


LOSS_NORMALIZATION_EPSILON = 1.0e-12


def normalize_loss_components(
    components,
    initial_components,
    epsilon=LOSS_NORMALIZATION_EPSILON,
):
    """Normalize three raw descriptor MSEs by their fixed initial values."""
    components = jnp.asarray(components)
    scales = jax.lax.stop_gradient(
        jnp.maximum(jnp.asarray(initial_components), epsilon)
    )
    normalized = components / scales
    return jnp.mean(normalized), normalized, scales


def _host_tree(tree):
    return jax.tree_util.tree_map(
        lambda value: onp.asarray(jax.device_get(value)), tree
    )


def save_checkpoint(
    path,
    parameters,
    iteration,
    loss,
    optimizer_state=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "checkpoint_version": 2,
        "parameters": _host_tree(parameters),
        "iteration": int(iteration),
        "loss": float(loss),
    }
    if optimizer_state is not None:
        checkpoint["optimizer_state"] = _host_tree(optimizer_state)
    with path.open("wb") as stream:
        pickle.dump(checkpoint, stream)


def load_training_checkpoint(path):
    with Path(path).open("rb") as stream:
        checkpoint = pickle.load(stream)
    parameters = jax.tree_util.tree_map(
        jnp.asarray,
        checkpoint["parameters"],
    )
    optimizer_state = checkpoint.get("optimizer_state")
    if optimizer_state is not None:
        optimizer_state = jax.tree_util.tree_map(
            jnp.asarray,
            optimizer_state,
        )
    metadata = {
        "checkpoint_version": int(checkpoint.get("checkpoint_version", 1)),
        "iteration": int(checkpoint["iteration"]),
        "loss": float(checkpoint["loss"]),
        "optimizer_state_available": optimizer_state is not None,
    }
    return parameters, optimizer_state, metadata


def load_checkpoint(path):
    parameters, _, _ = load_training_checkpoint(path)
    return parameters


def _write_history(path, history):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def _visualization_summary(eta, basis, roi):
    z_start, z_stop, x_start, x_stop = roi
    eta_grid = eta.reshape(
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    orientation_ids = jnp.argmax(eta_grid, axis=-1)[
        z_start:z_stop,
        config.NY // 2,
        x_start:x_stop,
    ]
    mean_shsh = jnp.mean(
        eta_to_shsh(eta_grid, basis)[
            z_start:z_stop, :, x_start:x_stop, :
        ],
        axis=1,
    )
    return onp.asarray(orientation_ids), onp.asarray(mean_shsh)


def run_stage(
    *,
    stage_name,
    target_problem,
    candidate_problem,
    parameters,
    output_directory,
    iterations,
    roi,
    target_eta,
    target_descriptor,
    warm_start_source=None,
    fixed_normalization_scales=None,
    reference_initial_loss=None,
    initial_optimizer_state=None,
):
    from src.pf.shsh_design.problem import mlp_power

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    output_directory = Path(output_directory)
    checkpoints = output_directory / "checkpoints"
    numpy_directory = output_directory / "numpy"
    report_directory = output_directory / "reports"
    for directory in (
        checkpoints,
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

    def raw_loss_components(current_parameters):
        power = mlp_power(current_parameters, candidate_problem.time_grid)
        eta = candidate_problem.simulate(power)
        candidate_descriptor = aggregate_xz_descriptors(
            eta, candidate_problem.basis, shape, roi
        )
        terms = descriptor_loss(candidate_descriptor, target_descriptor)
        return jnp.stack(
            (
                terms.correlations,
                terms.variogram,
                terms.variation,
            )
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
        raw_host = tuple(float(value) for value in components[0])
        normalized_host = tuple(float(value) for value in components[1])
        legacy_weighted_total = (
            raw_host[0] + 10.0 * raw_host[1] + 100.0 * raw_host[2]
        )
        if loss_host < best_loss:
            best_loss = loss_host
            best_iteration = iteration
            best_parameters = parameters
            save_checkpoint(
                checkpoints / "best.pkl",
                best_parameters,
                best_iteration,
                best_loss,
                optimizer_state,
            )
        elapsed = time.time() - start_time
        row = {
            "iteration": iteration,
            "total": loss_host,
            "correlations": normalized_host[0],
            "variogram": normalized_host[1],
            "variation": normalized_host[2],
            "raw_correlations": raw_host[0],
            "raw_variogram": raw_host[1],
            "raw_variation": raw_host[2],
            "legacy_weighted_total": legacy_weighted_total,
            "elapsed_seconds": elapsed,
        }
        history.append(row)
        if iteration % 20 == 0 or iteration == iterations - 1:
            print(
                f"{stage_name} iter={iteration:04d} "
                f"L={loss_host:.6e} nS={normalized_host[0]:.6e} "
                f"nGamma3={normalized_host[1]:.6e} "
                f"nV={normalized_host[2]:.6e} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            save_checkpoint(
                checkpoints / "latest.pkl",
                parameters,
                iteration,
                loss_host,
                optimizer_state,
            )
        updates, optimizer_state = optimizer.update(
            gradients, optimizer_state, parameters
        )
        parameters = optax.apply_updates(parameters, updates)

    final_loss, _ = jax.jit(loss_function)(parameters)
    final_loss_host = float(final_loss)
    if final_loss_host < best_loss:
        best_loss = final_loss_host
        best_iteration = iterations
        best_parameters = parameters
        save_checkpoint(
            checkpoints / "best.pkl",
            best_parameters,
            best_iteration,
            best_loss,
            optimizer_state,
        )
    save_checkpoint(
        checkpoints / "latest.pkl",
        parameters,
        iterations,
        final_loss_host,
        optimizer_state,
    )
    save_checkpoint(
        checkpoints / "final.pkl",
        parameters,
        iterations,
        final_loss_host,
        optimizer_state,
    )

    best_power = mlp_power(best_parameters, candidate_problem.time_grid)
    designed_eta = jax.jit(candidate_problem.simulate)(best_power)
    designed_eta.block_until_ready()
    designed_descriptor = jax.jit(
        lambda eta: aggregate_xz_descriptors(
            eta, candidate_problem.basis, shape, roi
        )
    )(designed_eta)

    best_raw_terms = descriptor_loss(designed_descriptor, target_descriptor)
    best_raw_components = jnp.stack(
        (
            best_raw_terms.correlations,
            best_raw_terms.variogram,
            best_raw_terms.variation,
        )
    )
    best_normalized_loss, best_normalized_components, _ = (
        normalize_loss_components(
            best_raw_components,
            normalization_scales,
        )
    )
    best_loss = float(best_normalized_loss)
    best_raw_host = tuple(float(value) for value in best_raw_components)
    best_normalized_host = tuple(
        float(value) for value in best_normalized_components
    )
    best_legacy_weighted_loss = (
        best_raw_host[0]
        + 10.0 * best_raw_host[1]
        + 100.0 * best_raw_host[2]
    )
    direct_loss = descriptor_loss(target_descriptor, target_descriptor)
    segment_initial_loss = history[0]["total"]
    reference_initial_loss = (
        segment_initial_loss
        if reference_initial_loss is None
        else float(reference_initial_loss)
    )
    segment_reduction = (
        1.0 - best_loss / segment_initial_loss
        if segment_initial_loss > 0.0
        else 0.0
    )
    reduction = (
        1.0 - best_loss / reference_initial_loss
        if reference_initial_loss > 0.0
        else 0.0
    )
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
        "loss": "mean(L_S/L_S0, L_gamma3/L_gamma30, L_V/L_V0)",
        "loss_normalization_epsilon": LOSS_NORMALIZATION_EPSILON,
        "loss_normalization_scales": {
            "correlations": float(normalization_scales[0]),
            "variogram": float(normalization_scales[1]),
            "variation": float(normalization_scales[2]),
        },
        "grid": [config.NX, config.NY, config.NZ],
        "num_grains": config.NUM_GRAINS,
        "num_orientations": config.NUM_ORIENTATIONS,
        "num_steps": config.NUM_STEPS,
        "iterations": iterations,
        "roi_zx": list(roi),
        "initial_loss": segment_initial_loss,
        "reference_initial_loss": reference_initial_loss,
        "best_loss": best_loss,
        "best_iteration": best_iteration,
        "best_normalized_components": {
            "correlations": best_normalized_host[0],
            "variogram": best_normalized_host[1],
            "variation": best_normalized_host[2],
        },
        "best_raw_components": {
            "correlations": best_raw_host[0],
            "variogram": best_raw_host[1],
            "variation": best_raw_host[2],
        },
        "best_legacy_weighted_loss": best_legacy_weighted_loss,
        "segment_loss_reduction_fraction": segment_reduction,
        "loss_reduction_fraction": reduction,
        "direct_target_loss": float(direct_loss.total),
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
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    onp.savez_compressed(
        numpy_directory / "power.npz",
        time=onp.asarray(candidate_problem.time_grid),
        target=target_power,
        designed=best_power_host,
    )
    initial_ids, _ = _visualization_summary(
        candidate_problem.initial_eta, candidate_problem.basis, roi
    )
    target_ids, target_shsh = _visualization_summary(
        target_eta, candidate_problem.basis, roi
    )
    designed_ids, designed_shsh = _visualization_summary(
        designed_eta, candidate_problem.basis, roi
    )
    onp.savez_compressed(
        numpy_directory / "visualization.npz",
        initial_orientation_ids=initial_ids,
        target_orientation_ids=target_ids,
        designed_orientation_ids=designed_ids,
        target_mean_shsh=target_shsh,
        designed_mean_shsh=designed_shsh,
        quaternions=onp.asarray(candidate_problem.quaternions),
        roi_zx=onp.asarray(roi),
    )
    descriptor_path = numpy_directory / "descriptors.npz"
    target_arrays = {
        "target_correlations": onp.asarray(target_descriptor.correlations),
        "target_variogram": onp.asarray(target_descriptor.variogram),
        "target_variation": onp.asarray(target_descriptor.variation),
        "designed_correlations": onp.asarray(
            designed_descriptor.correlations
        ),
        "designed_variogram": onp.asarray(designed_descriptor.variogram),
        "designed_variation": onp.asarray(designed_descriptor.variation),
        "normalization_scales": onp.asarray(normalization_scales),
        "best_raw_components": onp.asarray(best_raw_components),
        "best_normalized_components": onp.asarray(
            best_normalized_components
        ),
    }
    onp.savez_compressed(descriptor_path, **target_arrays)

    print(json.dumps(report, indent=2), flush=True)
    return {
        "parameters": best_parameters,
        "target_eta": target_eta,
        "target_descriptor": target_descriptor,
        "designed_eta": designed_eta,
        "report": report,
    }
