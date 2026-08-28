"""Small continuous MLP controls and lightweight trajectory persistence."""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM


MLP_ARCHITECTURE = (3, 16, 16, 1)
MLP_INITIALIZATION_SEED = 1
ACTIVE_GRID_SIZE = 134
VISUAL_GRID_SIZE = 257
BASE_POWER_W = 190.0
BASE_VELOCITY_MM_PER_S = 700.0
POWER_MIN_W = 50.0
POWER_MAX_W = 500.0
VELOCITY_MIN_MM_PER_S = 100.0
VELOCITY_MAX_MM_PER_S = 2000.0
NETWORK_NAMES = ("P", "v")
PARAMETER_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
PARAMETER_SHAPES = {
    "W1": (3, 16),
    "b1": (16,),
    "W2": (16, 16),
    "b2": (16,),
    "W3": (16, 1),
    "b3": (1,),
}


def normalized_time_grid(size, *, midpoint):
    """Return one fixed normalized-time grid as host float32 values."""
    count = int(size)
    if count <= 0:
        raise ValueError("time-grid size must be positive")
    if midpoint:
        return (
            (np.arange(count, dtype=np.float32) + np.float32(0.5))
            / np.float32(count)
        )
    return np.linspace(0.0, 1.0, count, dtype=np.float32)


def initialize_mlp_parameters(seed=MLP_INITIALIZATION_SEED):
    """Initialize independent P/v networks with exact 190/700 controls."""
    rng = np.random.RandomState(int(seed))

    def initial_bias(target, lower, upper):
        target = np.float32(target)
        lower = np.float32(lower)
        span = np.float32(np.float32(upper) - lower)
        fraction = np.float32((target - lower) / span)
        centered = np.float32(np.float32(2.0) * fraction - np.float32(1.0))
        return np.asarray((np.arctanh(centered),), dtype=np.float32)

    def one_network(output_bias):
        W1 = (
            rng.standard_normal(PARAMETER_SHAPES["W1"])
            * (0.1 / np.sqrt(3.0))
        ).astype(np.float32)
        W2 = (
            rng.standard_normal(PARAMETER_SHAPES["W2"])
            * (0.1 / np.sqrt(16.0))
        ).astype(np.float32)
        return {
            "W1": jnp.asarray(W1),
            "b1": jnp.zeros(PARAMETER_SHAPES["b1"], dtype=jnp.float32),
            "W2": jnp.asarray(W2),
            "b2": jnp.zeros(PARAMETER_SHAPES["b2"], dtype=jnp.float32),
            "W3": jnp.zeros(PARAMETER_SHAPES["W3"], dtype=jnp.float32),
            "b3": jnp.asarray(output_bias, dtype=jnp.float32),
        }

    parameters = {
        "P": one_network(
            initial_bias(BASE_POWER_W, POWER_MIN_W, POWER_MAX_W)
        ),
        "v": one_network(
            initial_bias(
                BASE_VELOCITY_MM_PER_S,
                VELOCITY_MIN_MM_PER_S,
                VELOCITY_MAX_MM_PER_S,
            )
        ),
    }
    validate_mlp_parameters(parameters)
    tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
    tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
    curves = control_curves(parameters, tau_active, tau_visual)
    exact_controls = (
        np.array_equal(
            np.asarray(curves["P_active"]),
            np.full(ACTIVE_GRID_SIZE, BASE_POWER_W, dtype=np.float32),
        ),
        np.array_equal(
            np.asarray(curves["v_active"]),
            np.full(
                ACTIVE_GRID_SIZE,
                BASE_VELOCITY_MM_PER_S,
                dtype=np.float32,
            ),
        ),
        np.array_equal(
            np.asarray(curves["P_query"]),
            np.full(VISUAL_GRID_SIZE, BASE_POWER_W, dtype=np.float32),
        ),
        np.array_equal(
            np.asarray(curves["v_query"]),
            np.full(
                VISUAL_GRID_SIZE,
                BASE_VELOCITY_MM_PER_S,
                dtype=np.float32,
            ),
        ),
    )
    if not all(exact_controls):
        raise RuntimeError("bounded MLP biases must recover exact 190/700 controls")
    return parameters


def validate_mlp_parameters(parameters):
    """Validate the fixed two-network parameter tree."""
    if set(parameters) != set(NETWORK_NAMES):
        raise ValueError("MLP parameter tree must contain P and v networks")
    for network_name in NETWORK_NAMES:
        network = parameters[network_name]
        if set(network) != set(PARAMETER_NAMES):
            raise ValueError(f"MLP_{network_name} parameter names changed")
        for name, expected_shape in PARAMETER_SHAPES.items():
            value = jnp.asarray(network[name])
            if value.shape != expected_shape or value.dtype != jnp.float32:
                raise ValueError(
                    f"MLP_{network_name}.{name} must be float32 {expected_shape}"
                )


def time_features(tau):
    """Return Mozaffar-style ``[1, tau_c, tau_c**2]`` features."""
    values = jnp.asarray(tau)
    centered = values - jnp.asarray(0.5, dtype=values.dtype)
    return jnp.stack(
        (jnp.ones_like(centered), centered, centered**2), axis=-1
    )


def apply_mlp(network, tau):
    """Evaluate one 3-16-16-1 tanh network."""
    features = time_features(tau)
    hidden1 = jnp.tanh(features @ network["W1"] + network["b1"])
    hidden2 = jnp.tanh(hidden1 @ network["W2"] + network["b2"])
    return jnp.squeeze(hidden2 @ network["W3"] + network["b3"], axis=-1)


def bounded_control(raw_output, lower, upper):
    """Map one finite MLP output into a fixed closed process range."""
    values = jnp.asarray(raw_output)
    lower = jnp.asarray(lower, dtype=values.dtype)
    span = jnp.asarray(upper - lower, dtype=values.dtype)
    unit = (jnp.tanh(values) + jnp.asarray(1.0, dtype=values.dtype)) / jnp.asarray(
        2.0, dtype=values.dtype
    )
    return lower + span * unit


def control_curves(parameters, tau_active, tau_query):
    """Evaluate bounded active/query controls and the physical scan time."""
    active = jnp.asarray(tau_active, dtype=jnp.float32)
    query = jnp.asarray(tau_query, dtype=jnp.float32)
    P_active = bounded_control(
        apply_mlp(parameters["P"], active), POWER_MIN_W, POWER_MAX_W
    )
    v_active = bounded_control(
        apply_mlp(parameters["v"], active),
        VELOCITY_MIN_MM_PER_S,
        VELOCITY_MAX_MM_PER_S,
    )
    P_query = bounded_control(
        apply_mlp(parameters["P"], query), POWER_MIN_W, POWER_MAX_W
    )
    v_query = bounded_control(
        apply_mlp(parameters["v"], query),
        VELOCITY_MIN_MM_PER_S,
        VELOCITY_MAX_MM_PER_S,
    )
    P_mean = jnp.mean(P_active)
    v_mean = jnp.mean(v_active)
    T_scan = jnp.asarray(TRACK_LENGTH_MM, dtype=jnp.float32) / v_mean
    return {
        "P_active": P_active,
        "v_active": v_active,
        "P_query": P_query,
        "v_query": v_query,
        "P_mean": P_mean,
        "v_mean": v_mean,
        "T_scan": T_scan,
    }


def active_process_schedule(parameters, tau_active):
    """Return the thermal ``(134, 2)`` schedule."""
    curves = control_curves(parameters, tau_active, tau_active)
    return jnp.stack((curves["P_active"], curves["v_active"]), axis=-1)


def network_gradient_norm(gradient, network_name):
    """Return the global L2 norm over all six leaves of one MLP."""
    leaves = jax.tree_util.tree_leaves(gradient[network_name])
    return jnp.sqrt(
        sum(jnp.sum(jnp.asarray(leaf) ** 2) for leaf in leaves)
    )


def parameters_to_host(parameters):
    """Copy a validated parameter tree to independent host float32 arrays."""
    validate_mlp_parameters(parameters)
    return {
        network: {
            name: np.asarray(parameters[network][name], dtype=np.float32).copy()
            for name in PARAMETER_NAMES
        }
        for network in NETWORK_NAMES
    }


def parameters_from_host(arrays):
    """Create a device parameter tree from host arrays."""
    parameters = {
        network: {
            name: jnp.asarray(arrays[network][name], dtype=jnp.float32)
            for name in PARAMETER_NAMES
        }
        for network in NETWORK_NAMES
    }
    validate_mlp_parameters(parameters)
    return parameters


def _atomic_savez(path, *, compressed=True, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        writer = np.savez_compressed if compressed else np.savez
        writer(stream, **arrays)
    os.replace(temporary, path)


def save_parameter_history(path, history):
    """Save every available u-state with update as the leading dimension."""
    if not history:
        raise ValueError("parameter history cannot be empty")
    arrays = {"updates": np.arange(len(history), dtype=np.int32)}
    for network in NETWORK_NAMES:
        for name in PARAMETER_NAMES:
            arrays[f"MLP_{network}_{name}"] = np.stack(
                [np.asarray(state[network][name], dtype=np.float32) for state in history],
                axis=0,
            )
    _atomic_savez(path, **arrays)


def save_control_history(
    path,
    tau_visual,
    tau_active,
    P_history,
    v_history,
    P_active_history,
    v_active_history,
    T_scan_history,
    P_mean_history,
    v_mean_history,
):
    """Save expanded controls for every available u-state."""
    state_count = len(P_history)
    if state_count == 0 or any(
        len(values) != state_count
        for values in (
            v_history,
            P_active_history,
            v_active_history,
            T_scan_history,
            P_mean_history,
            v_mean_history,
        )
    ):
        raise ValueError("control histories must be nonempty and aligned")
    _atomic_savez(
        path,
        updates=np.arange(state_count, dtype=np.int32),
        tau_visual=np.asarray(tau_visual, dtype=np.float32),
        tau_active=np.asarray(tau_active, dtype=np.float32),
        P_history=np.stack(P_history).astype(np.float32),
        v_history=np.stack(v_history).astype(np.float32),
        P_active_history=np.stack(P_active_history).astype(np.float32),
        v_active_history=np.stack(v_active_history).astype(np.float32),
        T_scan_history=np.asarray(T_scan_history, dtype=np.float32),
        P_mean_history=np.asarray(P_mean_history, dtype=np.float32),
        v_mean_history=np.asarray(v_mean_history, dtype=np.float32),
    )


def _checkpoint_tree_arrays(prefix, tree):
    return {
        f"{prefix}_{network}_{name}": np.asarray(
            tree[network][name], dtype=np.float32
        )
        for network in NETWORK_NAMES
        for name in PARAMETER_NAMES
    }


def save_optimizer_checkpoint(path, parameters, optimizer_state, update, *, loss):
    """Save one resumable MLP/Adam state without trajectory duplication."""
    import optax

    adam, empty = optimizer_state
    if not isinstance(adam, optax.ScaleByAdamState) or not isinstance(
        empty, optax.EmptyState
    ):
        raise TypeError("checkpoint supports the fixed Optax Adam chain only")
    arrays = {
        "schema_version": np.asarray(1, dtype=np.int32),
        "update": np.asarray(int(update), dtype=np.int32),
        "loss": np.asarray(float(loss), dtype=np.float64),
        "adam_count": np.asarray(adam.count, dtype=np.int32),
        **_checkpoint_tree_arrays("param", parameters),
        **_checkpoint_tree_arrays("adam_mu", adam.mu),
        **_checkpoint_tree_arrays("adam_nu", adam.nu),
    }
    _atomic_savez(path, **arrays)


def load_optimizer_checkpoint(path):
    """Load and validate one resumable MLP/Adam state."""
    import optax

    with np.load(Path(path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported MLP checkpoint schema")

        def tree(prefix):
            return {
                network: {
                    name: jnp.asarray(
                        archive[f"{prefix}_{network}_{name}"],
                        dtype=jnp.float32,
                    )
                    for name in PARAMETER_NAMES
                }
                for network in NETWORK_NAMES
            }

        parameters = tree("param")
        mu = tree("adam_mu")
        nu = tree("adam_nu")
        update = int(archive["update"])
        count = jnp.asarray(archive["adam_count"], dtype=jnp.int32)
        loss = float(archive["loss"])
    validate_mlp_parameters(parameters)
    if int(np.asarray(count)) != update:
        raise RuntimeError("Adam count and checkpoint update differ")
    optimizer_state = (
        optax.ScaleByAdamState(count=count, mu=mu, nu=nu),
        optax.EmptyState(),
    )
    return {
        "parameters": parameters,
        "optimizer_state": optimizer_state,
        "update": update,
        "loss": loss,
    }
