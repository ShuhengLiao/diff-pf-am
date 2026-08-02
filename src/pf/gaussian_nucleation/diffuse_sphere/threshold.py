"""Shifted Gaussian one-time event lifecycle."""
import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.common import smooth_or
from src.pf.gaussian_nucleation.diffuse_sphere.state import (
    DiffuseSphereHardLifecycleState,
    DiffuseSphereSoftLifecycleState,
    DiffuseSphereThresholdDiagnostics,
)


def compact_centered_smoothstep(value, threshold, half_width):
    coordinate = jnp.clip(
        0.5 + 0.5 * (value - threshold) / half_width,
        0.0,
        1.0,
    )
    return coordinate**2 * (3.0 - 2.0 * coordinate)


def compact_increasing_gate(value, lower, width):
    coordinate = jnp.clip((value - lower) / width, 0.0, 1.0)
    return coordinate**2 * (3.0 - 2.0 * coordinate)


def compact_decreasing_gate(value, upper, width):
    coordinate = jnp.clip((upper - value) / width, 0.0, 1.0)
    return coordinate**2 * (3.0 - 2.0 * coordinate)


def initialize_lifecycle(stencil, dtype):
    false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    zeros = jnp.zeros((stencil.num_padded_sites,), dtype=dtype)
    return (
        DiffuseSphereHardLifecycleState(false, false, false),
        DiffuseSphereSoftLifecycleState(zeros, zeros),
    )


def diffuse_sphere_event_step(
    eta_ac,
    temperature_previous,
    temperature,
    hard_state,
    soft_state,
    stencil,
    model_config,
    sphere_config,
):
    """Advance arm/capture/implant state using pre-implantation fields."""
    site_indices = stencil.site_linear_indices
    site_valid = stencil.site_valid
    temperature_previous = jnp.reshape(temperature_previous, (-1,))
    temperature = jnp.reshape(temperature, (-1,))
    q_dense = jnp.sum(eta_ac**2, axis=1)
    q_site = q_dense[site_indices]
    previous_site = temperature_previous[site_indices]
    current_site = temperature[site_indices]

    molten_now = (
        site_valid
        & (current_site > model_config.nucleation.liquidus_temperature)
        & (q_site < model_config.nucleation.q_arm_max)
    )
    armed = hard_state.armed | molten_now
    available = (
        site_valid
        & armed
        & (~hard_state.implanted)
        & (~hard_state.captured)
    )
    cooling = current_site < previous_site
    undercooling = (
        model_config.nucleation.liquidus_temperature - current_site
    )
    previous_undercooling = (
        model_config.nucleation.liquidus_temperature - previous_site
    )
    raw_threshold = stencil.raw_thresholds
    shifted_threshold = (
        raw_threshold + sphere_config.closure_undercooling_K
    )
    candidate = (
        available
        & cooling
        & (q_site < sphere_config.q_nucleation_max)
    )
    raw_trigger = (
        candidate
        & (previous_undercooling < raw_threshold)
        & (undercooling >= raw_threshold)
    )
    event_hard = candidate & (undercooling >= shifted_threshold)
    captured_now = (
        available
        & (~event_hard)
        & (q_site >= sphere_config.q_capture_min)
    )

    captured_soft_instant = (
        site_valid.astype(eta_ac.dtype)
        * armed.astype(eta_ac.dtype)
        * (~hard_state.implanted).astype(eta_ac.dtype)
        * compact_increasing_gate(
            q_site,
            sphere_config.q_capture_min,
            sphere_config.q_tau,
        )
    )
    captured_soft = smooth_or(
        soft_state.captured_soft, captured_soft_instant
    )
    threshold_soft = compact_centered_smoothstep(
        undercooling,
        shifted_threshold,
        sphere_config.activation_tau_K,
    )
    liquid_soft = compact_decreasing_gate(
        q_site,
        sphere_config.q_nucleation_max,
        sphere_config.q_tau,
    )
    discrete_available = (
        site_valid
        & armed
        & (~hard_state.implanted)
        & (~hard_state.captured)
        & cooling
    ).astype(eta_ac.dtype)
    target_soft = (
        discrete_available
        * liquid_soft
        * threshold_soft
        * (1.0 - jax.lax.stop_gradient(captured_soft))
    )
    activation = jnp.maximum(
        soft_state.activation_prev, target_soft
    )
    event_soft = jnp.maximum(
        activation - soft_state.activation_prev, 0.0
    )

    hard_next = DiffuseSphereHardLifecycleState(
        armed=armed,
        implanted=hard_state.implanted | event_hard,
        captured=hard_state.captured | captured_now,
    )
    soft_next = DiffuseSphereSoftLifecycleState(
        activation_prev=activation,
        captured_soft=captured_soft,
    )
    diagnostics = DiffuseSphereThresholdDiagnostics(
        armed_hard=armed,
        candidate_hard=candidate,
        raw_gaussian_trigger=raw_trigger,
        implant_event_hard=event_hard,
        implant_event_soft=event_soft,
        captured_now=captured_now,
    )
    return hard_next, soft_next, q_dense, diagnostics
