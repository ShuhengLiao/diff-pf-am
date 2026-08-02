"""Optimization and machine-readable artifacts for statistical design."""

import csv
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as onp
import optax

from src.pf.statistical_design.descriptors import describe_statistical_batch
from src.pf.statistical_design.losses import statistical_morphology_loss
from src.pf.statistical_design.problem import (
    differentiable_melt_coverage,
    power_from_control_logits,
)


def candidate_descriptor(
    parameters,
    initial_eta_batch,
    problem,
    descriptor_config,
):
    power = power_from_control_logits(parameters, problem.time_grid)
    final_eta = problem.simulate_batch(initial_eta_batch, power)
    melt = differentiable_melt_coverage(
        problem,
        power,
        descriptor_config.roi,
        x_bins=descriptor_config.x_bins,
    )
    descriptor = describe_statistical_batch(
        final_eta,
        descriptor_config,
        melt_coverage_by_x=melt.by_x,
        melt_coverage=melt.total,
    )
    return descriptor, power, final_eta


def make_loss_function(
    initial_eta_batch,
    problem,
    descriptor_config,
    reference,
    *,
    include_seed_variance,
):
    def loss_function(parameters):
        descriptor, power, _ = candidate_descriptor(
            parameters,
            initial_eta_batch,
            problem,
            descriptor_config,
        )
        components = statistical_morphology_loss(
            descriptor,
            reference,
            include_seed_variance=include_seed_variance,
        )
        return components.total, (components, power)

    return loss_function


def _tree_norm(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))


def _host_tree(tree):
    return jax.tree_util.tree_map(
        lambda value: onp.asarray(jax.device_get(value)), tree
    )


def optimize(
    parameters,
    loss_function,
    *,
    learning_rate,
    iterations,
    callback=None,
):
    """Run fresh Adam and return best parameters plus scalar history."""
    optimizer = optax.adam(float(learning_rate))
    optimizer_state = optimizer.init(parameters)
    value_and_gradient = jax.jit(
        jax.value_and_grad(loss_function, has_aux=True)
    )
    history = []
    best_loss = float("inf")
    best_parameters = parameters
    for iteration in range(int(iterations) + 1):
        (loss, (components, power)), gradient = value_and_gradient(parameters)
        loss.block_until_ready()
        gradient_norm = _tree_norm(gradient)
        saturation = jnp.mean((power <= 100.5) | (power >= 299.5))
        row = {
            "iteration": iteration,
            "loss": float(loss),
            "base": float(components.base),
            "aspect": float(components.aspect),
            "scale": float(components.scale),
            "density": float(components.density),
            "melt": float(components.melt),
            "validity": float(components.validity),
            "quality": float(components.quality),
            "seed_variance": float(components.seed_variance),
            "gradient_norm": float(gradient_norm),
            "power_saturation_fraction": float(saturation),
        }
        history.append(row)
        if onp.isfinite(row["loss"]) and row["loss"] < best_loss:
            best_loss = row["loss"]
            best_parameters = _host_tree(parameters)
        if callback is not None:
            callback(row)
        if iteration == int(iterations):
            break
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, parameters
        )
        parameters = optax.apply_updates(parameters, updates)
    return jax.tree_util.tree_map(jnp.asarray, best_parameters), history


def select_learning_rate(results):
    """Apply the finite/descent/saturation gates and choose the best decrease."""
    accepted = []
    for learning_rate, history in results.items():
        initial, final = history[0], history[-1]
        finite = all(
            onp.isfinite(row["loss"]) and onp.isfinite(row["gradient_norm"])
            for row in history
        )
        if not finite:
            continue
        if max(row["gradient_norm"] for row in history) <= 1.0e-12:
            continue
        if final["power_saturation_fraction"] > 0.05:
            continue
        decrease = initial["loss"] - final["loss"]
        if decrease <= 0.0:
            continue
        accepted.append((float(learning_rate), decrease))
    if not accepted:
        raise RuntimeError("no learning rate passed the statistical-loss preflight")
    best_decrease = max(decrease for _, decrease in accepted)
    close = [
        learning_rate
        for learning_rate, decrease in accepted
        if decrease >= 0.95 * best_decrease
    ]
    return min(close)


def save_checkpoint(path, parameters, *, iteration, loss, learning_rate):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "parameters": _host_tree(parameters),
        "iteration": int(iteration),
        "loss": float(loss),
        "learning_rate": float(learning_rate),
    }
    with path.open("wb") as stream:
        pickle.dump(payload, stream)


def write_history(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)


def descriptor_numpy_dict(prefix, descriptor):
    return {
        f"{prefix}_{name}": onp.asarray(value)
        for name, value in descriptor._asdict().items()
    }
