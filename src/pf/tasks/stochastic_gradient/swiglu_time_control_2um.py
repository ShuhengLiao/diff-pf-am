"""Kaiming-initialized two-layer SwiGLU power control for the 2 um run."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
    ACTIVE_GRID_SIZE,
    FIXED_VELOCITY_MM_PER_S,
    POWER_MAX_W,
    POWER_MIN_W,
    VISUAL_GRID_SIZE,
    _atomic_savez,
    bounded_control,
    normalized_time_grid,
)


CONTROLLER_NAME = "kaiming_swiglu"
CONTROLLER_INITIALIZATION_SEED = 20260901
CONTROLLER_INITIALIZATION_KIND = "kaiming_fan_in"
OUTPUT_WEIGHT_STD = 0.02
OUTPUT_BIAS_RAW = float(np.arctanh((300.0 - 275.0) / 225.0))
NETWORK_NAMES = ("P",)
PARAMETER_NAMES = (
    "W_gate1",
    "b_gate1",
    "W_value1",
    "b_value1",
    "W_gate2",
    "b_gate2",
    "W_value2",
    "b_value2",
    "W_out",
    "b_out",
)
PARAMETER_SHAPES = {
    "W_gate1": (3, 16),
    "b_gate1": (16,),
    "W_value1": (3, 16),
    "b_value1": (16,),
    "W_gate2": (16, 16),
    "b_gate2": (16,),
    "W_value2": (16, 16),
    "b_value2": (16,),
    "W_out": (16, 1),
    "b_out": (1,),
}
STARTUP_PARAMETER_PREFIX = "CONTROLLER_P"
PARAMETER_HISTORY_FILENAME = "controller_params_history.npz"
PARAMETER_HISTORY_OUTPUT_KEY = "controller_params_history"
GRADIENT_NORM_FIELD = "controller_gradient_norm"


def time_features(tau):
    values = jnp.asarray(tau)
    centered = values - jnp.asarray(0.5, dtype=values.dtype)
    return jnp.stack(
        (jnp.ones_like(centered), centered, centered**2), axis=-1
    )


def initialize_mlp_parameters(seed=CONTROLLER_INITIALIZATION_SEED):
    """Initialize independent gate/value matrices with Kaiming fan-in."""
    rng = np.random.RandomState(int(seed))

    def normal(shape, std):
        return jnp.asarray(
            rng.normal(0.0, float(std), size=shape).astype(np.float32)
        )

    network = {
        "W_gate1": normal(PARAMETER_SHAPES["W_gate1"], np.sqrt(2.0 / 3.0)),
        "b_gate1": jnp.zeros(PARAMETER_SHAPES["b_gate1"], dtype=jnp.float32),
        "W_value1": normal(PARAMETER_SHAPES["W_value1"], np.sqrt(2.0 / 3.0)),
        "b_value1": jnp.zeros(PARAMETER_SHAPES["b_value1"], dtype=jnp.float32),
        "W_gate2": normal(PARAMETER_SHAPES["W_gate2"], np.sqrt(2.0 / 16.0)),
        "b_gate2": jnp.zeros(PARAMETER_SHAPES["b_gate2"], dtype=jnp.float32),
        "W_value2": normal(PARAMETER_SHAPES["W_value2"], np.sqrt(2.0 / 16.0)),
        "b_value2": jnp.zeros(PARAMETER_SHAPES["b_value2"], dtype=jnp.float32),
        "W_out": normal(PARAMETER_SHAPES["W_out"], OUTPUT_WEIGHT_STD),
        "b_out": jnp.asarray((OUTPUT_BIAS_RAW,), dtype=jnp.float32),
    }
    parameters = {"P": network}
    validate_mlp_parameters(parameters)
    return parameters


def validate_mlp_parameters(parameters):
    if set(parameters) != {"P"}:
        raise ValueError("SwiGLU parameter tree must contain only P")
    network = parameters["P"]
    if set(network) != set(PARAMETER_NAMES):
        raise ValueError("SwiGLU parameter names changed")
    for name, expected_shape in PARAMETER_SHAPES.items():
        value = jnp.asarray(network[name])
        if value.shape != expected_shape or value.dtype != jnp.float32:
            raise ValueError(f"P.{name} must be float32 {expected_shape}")


def apply_mlp(network, tau):
    features = time_features(tau)
    gate1 = features @ network["W_gate1"] + network["b_gate1"]
    value1 = features @ network["W_value1"] + network["b_value1"]
    hidden1 = jax.nn.silu(gate1) * value1
    gate2 = hidden1 @ network["W_gate2"] + network["b_gate2"]
    value2 = hidden1 @ network["W_value2"] + network["b_value2"]
    hidden2 = jax.nn.silu(gate2) * value2
    return jnp.squeeze(
        hidden2 @ network["W_out"] + network["b_out"], axis=-1
    )


def control_curves(parameters, tau_active, tau_query):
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
    return control_curves(parameters, tau_active, tau_active)["P_active"]


def high_low_target_power(tau, high_power_W=500.0, low_power_W=100.0):
    """Evaluate the production half-time High-to-Low step profile."""
    values = jnp.asarray(tau, dtype=jnp.float32)
    high = jnp.asarray(high_power_W, dtype=jnp.float32)
    low = jnp.asarray(low_power_W, dtype=jnp.float32)
    return jnp.where(values < 0.5, high, low).astype(jnp.float32)


def network_gradient_norm(gradient):
    leaves = jax.tree_util.tree_leaves(gradient["P"])
    return jnp.sqrt(sum(jnp.sum(jnp.asarray(leaf) ** 2) for leaf in leaves))


def parameters_to_host(parameters):
    validate_mlp_parameters(parameters)
    return {
        "P": {
            name: np.asarray(parameters["P"][name], dtype=np.float32).copy()
            for name in PARAMETER_NAMES
        }
    }


def parameters_from_host(arrays):
    parameters = {
        "P": {
            name: jnp.asarray(arrays["P"][name], dtype=jnp.float32)
            for name in PARAMETER_NAMES
        }
    }
    validate_mlp_parameters(parameters)
    return parameters


def save_parameter_history(path, history):
    if not history:
        raise ValueError("parameter history cannot be empty")
    arrays = {"updates": np.arange(len(history), dtype=np.int32)}
    for name in PARAMETER_NAMES:
        arrays[f"CONTROLLER_P_{name}"] = np.stack(
            [np.asarray(state["P"][name], dtype=np.float32) for state in history]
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
    optional = {
        "target_P_visual": target_P_visual,
        "target_P_active": target_P_active,
        "initial_P_visual": initial_P_visual,
        "initial_P_active": initial_P_active,
    }
    supplied = [value is not None for value in optional.values()]
    if any(supplied) and not all(supplied):
        raise ValueError("target and initial controls must be supplied together")
    if all(supplied):
        arrays.update(
            {
                name: np.asarray(value, dtype=np.float32)
                for name, value in optional.items()
            }
        )
    _atomic_savez(path, **arrays)


def _checkpoint_tree_arrays(prefix, tree):
    return {
        f"{prefix}_P_{name}": np.asarray(tree["P"][name], dtype=np.float32)
        for name in PARAMETER_NAMES
    }


def save_optimizer_checkpoint(path, parameters, optimizer_state, update, *, loss):
    import optax

    adam, empty = optimizer_state
    if not isinstance(adam, optax.ScaleByAdamState) or not isinstance(
        empty, optax.EmptyState
    ):
        raise TypeError("checkpoint supports the fixed Optax Adam chain only")
    _atomic_savez(
        path,
        schema_version=np.asarray(1, dtype=np.int32),
        update=np.asarray(int(update), dtype=np.int32),
        loss=np.asarray(float(loss), dtype=np.float64),
        adam_count=np.asarray(adam.count, dtype=np.int32),
        **_checkpoint_tree_arrays("param", parameters),
        **_checkpoint_tree_arrays("adam_mu", adam.mu),
        **_checkpoint_tree_arrays("adam_nu", adam.nu),
    )


def load_optimizer_checkpoint(path):
    import optax

    with np.load(Path(path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported SwiGLU checkpoint schema")

        def tree(prefix):
            return {
                "P": {
                    name: jnp.asarray(
                        archive[f"{prefix}_P_{name}"], dtype=jnp.float32
                    )
                    for name in PARAMETER_NAMES
                }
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
    return {
        "parameters": parameters,
        "optimizer_state": (
            optax.ScaleByAdamState(count=count, mu=mu, nu=nu),
            optax.EmptyState(),
        ),
        "update": update,
        "loss": loss,
    }


def controller_configuration():
    return {
        "controller": "two_layer_swiglu",
        "controller_architecture": [3, 16, 16, 1],
        "activation": "silu_gate_times_value",
        "time_features": ["1", "tau_c", "tau_c^2"],
        "tau_c": "tau - 0.5",
        "controller_initialization": {
            "kind": CONTROLLER_INITIALIZATION_KIND,
            "master_seed": CONTROLLER_INITIALIZATION_SEED,
            "hidden_weight_rule": "Normal(0, sqrt(2/fan_in)^2)",
            "output_weight_rule": "Normal(0, 0.02^2)",
            "hidden_biases": "all_zero",
            "output_bias_raw": OUTPUT_BIAS_RAW,
        },
        "initial_design": "kaiming_swiglu_u0",
    }
