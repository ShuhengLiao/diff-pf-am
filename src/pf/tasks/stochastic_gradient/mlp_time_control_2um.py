"""Bounded power-only MLP control and lightweight trajectory persistence."""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

MLP_ARCHITECTURE = (3, 16, 16, 1)
MLP_INITIALIZATION_SEED = 1
MLP_INITIALIZATION_KIND = "glorot_uniform"
ACTIVE_GRID_SIZE = 134
VISUAL_GRID_SIZE = 257
POWER_MIN_W = 50.0
POWER_MAX_W = 500.0
FIXED_VELOCITY_MM_PER_S = 700.0
TARGET_POWER_MEAN_W = 300.0
TARGET_POWER_AMPLITUDE_W = 100.0
NETWORK_NAMES = ("P",)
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


def mlp_network_seeds(seed=MLP_INITIALIZATION_SEED):
    """Return the deterministic power-network child seed."""
    master = np.random.RandomState(int(seed))
    child_seeds = master.randint(
        0,
        np.iinfo(np.int32).max,
        size=len(NETWORK_NAMES),
        dtype=np.int32,
    )
    return {
        network: int(child_seed)
        for network, child_seed in zip(
            NETWORK_NAMES, child_seeds, strict=True
        )
    }


def initialize_mlp_parameters(seed=MLP_INITIALIZATION_SEED):
    """Initialize the power network with Glorot-uniform weights."""
    child_seeds = mlp_network_seeds(seed)

    def one_network(child_seed):
        rng = np.random.RandomState(int(child_seed))

        def weight(name, fan_in, fan_out):
            limit = np.sqrt(6.0 / float(fan_in + fan_out))
            return rng.uniform(
                -limit,
                limit,
                size=PARAMETER_SHAPES[name],
            ).astype(np.float32)

        return {
            "W1": jnp.asarray(weight("W1", 3, 16)),
            "b1": jnp.zeros(PARAMETER_SHAPES["b1"], dtype=jnp.float32),
            "W2": jnp.asarray(weight("W2", 16, 16)),
            "b2": jnp.zeros(PARAMETER_SHAPES["b2"], dtype=jnp.float32),
            "W3": jnp.asarray(weight("W3", 16, 1)),
            "b3": jnp.zeros(PARAMETER_SHAPES["b3"], dtype=jnp.float32),
        }

    parameters = {
        network: one_network(child_seeds[network]) for network in NETWORK_NAMES
    }
    validate_mlp_parameters(parameters)
    return parameters


def validate_mlp_parameters(parameters):
    """Validate the fixed power-only parameter tree."""
    if set(parameters) != set(NETWORK_NAMES):
        raise ValueError("MLP parameter tree must contain only the P network")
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
    """Evaluate bounded active/query power controls."""
    active = jnp.asarray(tau_active, dtype=jnp.float32)
    query = jnp.asarray(tau_query, dtype=jnp.float32)
    P_active = bounded_control(
        apply_mlp(parameters["P"], active), POWER_MIN_W, POWER_MAX_W
    )
    P_query = bounded_control(
        apply_mlp(parameters["P"], query), POWER_MIN_W, POWER_MAX_W
    )
    return {
        "P_active": P_active,
        "P_query": P_query,
        "P_min": jnp.min(P_active),
        "P_mean": jnp.mean(P_active),
        "P_max": jnp.max(P_active),
    }


def active_power_schedule(parameters, tau_active):
    """Return the 134 midpoint powers for the fixed-velocity thermal path."""
    curves = control_curves(parameters, tau_active, tau_active)
    return curves["P_active"]


def cosine_target_power(tau):
    """Return the frozen in-design-space cosine target power history."""
    values = jnp.asarray(tau, dtype=jnp.float32)
    return TARGET_POWER_MEAN_W + TARGET_POWER_AMPLITUDE_W * jnp.cos(
        jnp.asarray(2.0, dtype=values.dtype)
        * jnp.asarray(jnp.pi, dtype=values.dtype)
        * values
    )


def network_gradient_norm(gradient):
    """Return the global L2 norm over all six power-network leaves."""
    leaves = jax.tree_util.tree_leaves(gradient["P"])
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
    P_active_history,
    P_min_history,
    P_mean_history,
    P_max_history,
    *,
    target_P_visual=None,
    target_P_active=None,
    initial_P_visual=None,
    initial_P_active=None,
):
    """Save expanded power controls for every available u-state."""
    state_count = len(P_history)
    if state_count == 0 or any(
        len(values) != state_count
        for values in (
            P_active_history,
            P_min_history,
            P_mean_history,
            P_max_history,
        )
    ):
        raise ValueError("control histories must be nonempty and aligned")
    arrays = {
        "updates": np.arange(state_count, dtype=np.int32),
        "tau_visual": np.asarray(tau_visual, dtype=np.float32),
        "tau_active": np.asarray(tau_active, dtype=np.float32),
        "P_history": np.stack(P_history).astype(np.float32),
        "P_active_history": np.stack(P_active_history).astype(np.float32),
        "P_min_history": np.asarray(P_min_history, dtype=np.float32),
        "P_mean_history": np.asarray(P_mean_history, dtype=np.float32),
        "P_max_history": np.asarray(P_max_history, dtype=np.float32),
        "fixed_velocity_mm_per_s": np.asarray(
            FIXED_VELOCITY_MM_PER_S, dtype=np.float32
        ),
    }
    optional_controls = {
        "target_P_visual": target_P_visual,
        "target_P_active": target_P_active,
        "initial_P_visual": initial_P_visual,
        "initial_P_active": initial_P_active,
    }
    supplied = {
        name: value is not None for name, value in optional_controls.items()
    }
    if any(supplied.values()) and not all(supplied.values()):
        raise ValueError("target and initial controls must be supplied together")
    if all(supplied.values()):
        arrays.update(
            {
                name: np.asarray(value, dtype=np.float32)
                for name, value in optional_controls.items()
            }
        )
    _atomic_savez(path, **arrays)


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
