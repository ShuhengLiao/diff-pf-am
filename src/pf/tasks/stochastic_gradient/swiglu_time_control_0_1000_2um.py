"""Production Kaiming-SwiGLU power control with expanded 0--1000 W bounds."""

from __future__ import annotations

import jax.numpy as jnp

from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um as production


POWER_MIN_W = 0.0
POWER_MAX_W = 1000.0

ACTIVE_GRID_SIZE = production.ACTIVE_GRID_SIZE
VISUAL_GRID_SIZE = production.VISUAL_GRID_SIZE
FIXED_VELOCITY_MM_PER_S = production.FIXED_VELOCITY_MM_PER_S
CONTROLLER_NAME = "kaiming_swiglu_0_1000"
CONTROLLER_INITIALIZATION_SEED = production.CONTROLLER_INITIALIZATION_SEED
CONTROLLER_INITIALIZATION_KIND = production.CONTROLLER_INITIALIZATION_KIND
OUTPUT_WEIGHT_STD = production.OUTPUT_WEIGHT_STD
OUTPUT_BIAS_RAW = production.OUTPUT_BIAS_RAW
NETWORK_NAMES = production.NETWORK_NAMES
PARAMETER_NAMES = production.PARAMETER_NAMES
PARAMETER_SHAPES = production.PARAMETER_SHAPES
STARTUP_PARAMETER_PREFIX = production.STARTUP_PARAMETER_PREFIX
PARAMETER_HISTORY_FILENAME = production.PARAMETER_HISTORY_FILENAME
PARAMETER_HISTORY_OUTPUT_KEY = production.PARAMETER_HISTORY_OUTPUT_KEY
GRADIENT_NORM_FIELD = production.GRADIENT_NORM_FIELD

normalized_time_grid = production.normalized_time_grid
time_features = production.time_features
initialize_mlp_parameters = production.initialize_mlp_parameters
validate_mlp_parameters = production.validate_mlp_parameters
apply_mlp = production.apply_mlp
bounded_control = production.bounded_control
high_low_target_power = production.high_low_target_power
network_gradient_norm = production.network_gradient_norm
parameters_to_host = production.parameters_to_host
parameters_from_host = production.parameters_from_host
save_parameter_history = production.save_parameter_history
save_control_history = production.save_control_history
save_optimizer_checkpoint = production.save_optimizer_checkpoint
load_optimizer_checkpoint = production.load_optimizer_checkpoint


def control_curves(parameters, tau_active, tau_query):
    """Evaluate the unchanged production raw network through 0--1000 W tanh."""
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


def controller_configuration():
    configuration = dict(production.controller_configuration())
    configuration["controller_variant"] = "production_kaiming_expanded_bounds"
    return configuration
