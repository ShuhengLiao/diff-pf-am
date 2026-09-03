"""Mozaffar-repository controller with one fixed initialization strength."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as mozaffar,
)
from src.pf.tasks.stochastic_gradient import (
    analyze_mozaffar_initialization_strength_2um as strength,
)
from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um as history
from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
    ACTIVE_GRID_SIZE,
    FIXED_VELOCITY_MM_PER_S,
    VISUAL_GRID_SIZE,
    _atomic_savez,
    normalized_time_grid,
)


POWER_MIN_W = 0.0
POWER_MAX_W = 700.0
MAPPING_BOUNDED_TANH = "bounded_tanh"
MAPPING_DIRECT_RELU = "direct_relu"
POWER_MAPPINGS = (MAPPING_BOUNDED_TANH, MAPPING_DIRECT_RELU)
NN_INITIALIZATION_SEED = 1
PARAMETER_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
PARAMETER_SHAPES = {
    "W1": (50, 3),
    "b1": (50,),
    "W2": (50, 50),
    "b2": (50,),
    "W3": (1, 50),
    "b3": (1,),
}


def validate_parameters(parameters):
    if set(parameters) != {"P"}:
        raise ValueError("Mozaffar parameter tree must contain only P")
    network = parameters["P"]
    if set(network) != set(PARAMETER_NAMES):
        raise ValueError("Mozaffar parameter names changed")
    for name, expected_shape in PARAMETER_SHAPES.items():
        value = jnp.asarray(network[name])
        if value.shape != expected_shape or value.dtype != jnp.float32:
            raise ValueError(f"P.{name} must be float32 {expected_shape}")


def _mapped_power(raw, mapping=MAPPING_BOUNDED_TANH):
    values = jnp.asarray(raw, dtype=jnp.float32)
    if mapping == MAPPING_BOUNDED_TANH:
        return jnp.asarray(350.0, dtype=values.dtype) * (
            jnp.asarray(1.0, dtype=values.dtype) + jnp.tanh(values)
        )
    if mapping == MAPPING_DIRECT_RELU:
        return jnp.asarray(700.0, dtype=values.dtype) * jax.nn.relu(values)
    raise ValueError(f"unknown Mozaffar power mapping {mapping!r}")


def make_controller(alpha, mapping=MAPPING_BOUNDED_TANH):
    alpha_value = float(alpha)
    if alpha_value not in (0.25, 1.0):
        raise ValueError("alpha must be exactly 0.25 or 1.0")
    if mapping not in POWER_MAPPINGS:
        raise ValueError(f"mapping must be one of {POWER_MAPPINGS}")
    power_max = POWER_MAX_W if mapping == MAPPING_BOUNDED_TANH else None

    def initialize_mlp_parameters(seed=NN_INITIALIZATION_SEED):
        parameters = {
            "P": strength.initialize_scaled_mozaffar_parameters(
                int(seed), alpha_value
            )
        }
        validate_parameters(parameters)
        return parameters

    def apply_mlp(network, tau):
        return mozaffar.apply_mozaffar_repo(network, tau)["preactivation"]

    def control_curves(parameters, tau_active, tau_query):
        active = jnp.asarray(tau_active, dtype=jnp.float32)
        query = jnp.asarray(tau_query, dtype=jnp.float32)
        raw_active = apply_mlp(parameters["P"], active)
        raw_query = apply_mlp(parameters["P"], query)
        P_active = _mapped_power(raw_active, mapping)
        P_query = _mapped_power(raw_query, mapping)
        return {
            "raw_active": raw_active,
            "raw_query": raw_query,
            "P_active": P_active,
            "P_query": P_query,
            "P_min": jnp.min(P_active),
            "P_mean": jnp.mean(P_active),
            "P_max": jnp.max(P_active),
        }

    def active_power_schedule(parameters, tau_active):
        active = jnp.asarray(tau_active, dtype=jnp.float32)
        raw_active = apply_mlp(parameters["P"], active)
        return _mapped_power(raw_active, mapping)

    def control_record_fields(controls):
        raw = np.asarray(controls["raw_active"], dtype=np.float32)
        power = np.asarray(controls["P_active"], dtype=np.float32)
        return {
            "raw_min": float(np.min(raw)),
            "raw_mean": float(np.mean(raw)),
            "raw_max": float(np.max(raw)),
            "raw_negative_bin_count": int(np.count_nonzero(raw < 0.0)),
            "P_zero_bin_count": int(np.count_nonzero(power == 0.0)),
        }

    def network_gradient_norm(gradient):
        leaves = jax.tree_util.tree_leaves(gradient["P"])
        return jnp.sqrt(
            sum(jnp.sum(jnp.asarray(leaf) ** 2) for leaf in leaves)
        )

    def parameters_to_host(parameters):
        validate_parameters(parameters)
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
        validate_parameters(parameters)
        return parameters

    def save_parameter_history(path, parameter_history):
        if not parameter_history:
            raise ValueError("parameter history cannot be empty")
        arrays = {"updates": np.arange(len(parameter_history), dtype=np.int32)}
        for name in PARAMETER_NAMES:
            arrays[f"MOZAFFAR_P_{name}"] = np.stack(
                [
                    np.asarray(state["P"][name], dtype=np.float32)
                    for state in parameter_history
                ]
            )
        tau_active = normalized_time_grid(ACTIVE_GRID_SIZE, midpoint=True)
        tau_visual = normalized_time_grid(VISUAL_GRID_SIZE, midpoint=False)
        arrays["raw_active_history"] = np.stack(
            [
                np.asarray(apply_mlp(state["P"], tau_active), dtype=np.float32)
                for state in parameter_history
            ]
        )
        arrays["raw_visual_history"] = np.stack(
            [
                np.asarray(apply_mlp(state["P"], tau_visual), dtype=np.float32)
                for state in parameter_history
            ]
        )
        _atomic_savez(path, **arrays)

    def checkpoint_tree_arrays(prefix, tree):
        return {
            f"{prefix}_P_{name}": np.asarray(
                tree["P"][name], dtype=np.float32
            )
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
            Path(path),
            schema_version=np.asarray(1, dtype=np.int32),
            update=np.asarray(int(update), dtype=np.int32),
            loss=np.asarray(float(loss), dtype=np.float64),
            alpha=np.asarray(alpha_value, dtype=np.float32),
            adam_count=np.asarray(adam.count, dtype=np.int32),
            **checkpoint_tree_arrays("param", parameters),
            **checkpoint_tree_arrays("adam_mu", adam.mu),
            **checkpoint_tree_arrays("adam_nu", adam.nu),
        )

    def controller_configuration():
        if mapping == MAPPING_BOUNDED_TANH:
            physical_mapping = "P=350*(1+tanh(raw)) W"
            comparison_role = (
                "strong-initialization stress test under the current "
                "physics, loss, and Adam lr=0.1"
                if alpha_value == 1.0
                else "moderate-initialization comparison"
            )
        else:
            physical_mapping = (
                "P=700*ReLU(raw) W; 700 W is a scale, not an upper bound"
            )
            comparison_role = "direct-ReLU mapping diagnostic"
        return {
            "controller": "mozaffar_repository_network",
            "controller_architecture": [3, 50, 50, 1],
            "activation": (
                "tanh_hidden_and_output"
                if mapping == MAPPING_BOUNDED_TANH
                else "tanh_hidden_and_relu_output"
            ),
            "time_features": ["1", "tau_c", "tau_c^2"],
            "tau_c": "tau - 0.5",
            "controller_initialization": {
                "repository_commit": mozaffar.MOZAFFAR_COMMIT,
                "master_seed": NN_INITIALIZATION_SEED,
                "legacy_rng": "numpy.RandomState row-interleaved",
                "base_weight_scales": [10.0, 5.0, 2.0],
                "base_bias_rule": "Uniform(-0.5,0.5)",
                "global_strength_alpha": alpha_value,
                "scaled_leaves": list(PARAMETER_NAMES),
            },
            "physical_mapping": physical_mapping,
            "comparison_role": comparison_role,
            "initial_design": f"mozaffar_seed1_alpha_{alpha_value:g}",
        }

    def mapped_power(raw):
        return _mapped_power(raw, mapping)

    return SimpleNamespace(
        POWER_MIN_W=POWER_MIN_W,
        POWER_MAX_W=power_max,
        POWER_SCALE_W=700.0 if mapping == MAPPING_DIRECT_RELU else 350.0,
        CONTROL_PARAMETERIZATION=mapping,
        EXTRA_CSV_FIELDS=(
            "raw_min",
            "raw_mean",
            "raw_max",
            "raw_negative_bin_count",
            "P_zero_bin_count",
        ),
        ACTIVE_GRID_SIZE=ACTIVE_GRID_SIZE,
        VISUAL_GRID_SIZE=VISUAL_GRID_SIZE,
        FIXED_VELOCITY_MM_PER_S=FIXED_VELOCITY_MM_PER_S,
        CONTROLLER_NAME=f"mozaffar_alpha_{alpha_value:g}_{mapping}",
        PARAMETER_NAMES=PARAMETER_NAMES,
        PARAMETER_SHAPES=PARAMETER_SHAPES,
        STARTUP_PARAMETER_PREFIX="MOZAFFAR_P",
        PARAMETER_HISTORY_FILENAME="controller_params_history.npz",
        PARAMETER_HISTORY_OUTPUT_KEY="controller_params_history",
        GRADIENT_NORM_FIELD="controller_gradient_norm",
        NN_INITIALIZATION_SEED=NN_INITIALIZATION_SEED,
        ALPHA=alpha_value,
        normalized_time_grid=normalized_time_grid,
        initialize_mlp_parameters=initialize_mlp_parameters,
        validate_mlp_parameters=validate_parameters,
        apply_mlp=apply_mlp,
        mapped_power=mapped_power,
        control_curves=control_curves,
        active_power_schedule=active_power_schedule,
        control_record_fields=control_record_fields,
        network_gradient_norm=network_gradient_norm,
        parameters_to_host=parameters_to_host,
        parameters_from_host=parameters_from_host,
        save_parameter_history=save_parameter_history,
        save_control_history=history.save_control_history,
        save_optimizer_checkpoint=save_optimizer_checkpoint,
        controller_configuration=controller_configuration,
    )
