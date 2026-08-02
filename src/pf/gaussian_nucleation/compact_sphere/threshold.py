"""One-shot hard lifecycle with an independent continuous backward path."""
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri

from src.pf.gaussian_nucleation.common import smooth_or
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSphereHardState,
    CompactSphereSoftState,
    CompactSphereThresholdDiagnostics,
)


def compact_centered_gate(value, threshold, half_width):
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


def truncated_gaussian_undercooling(
    threshold_uniform, mean_undercooling_K, std_undercooling_K
):
    """Map fixed uniforms to a normal distribution truncated at zero."""
    dtype = threshold_uniform.dtype
    mean = jnp.asarray(mean_undercooling_K, dtype=dtype)
    std = jnp.asarray(std_undercooling_K, dtype=dtype)
    lower_cdf = ndtr(-mean / std)
    probability = lower_cdf + threshold_uniform * (1.0 - lower_cdf)
    epsilon = jnp.finfo(dtype).eps
    probability = jnp.clip(probability, epsilon, 1.0 - epsilon)
    return mean + std * ndtri(probability)


def initialize_lifecycle(stencil, dtype):
    false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    zeros = jnp.zeros((stencil.num_padded_sites,), dtype=dtype)
    return (
        CompactSphereHardState(false, false, false),
        CompactSphereSoftState(zeros, zeros, zeros),
    )


def compact_sphere_event_step(
    eta_ac,
    temperature_previous,
    temperature,
    hard_state,
    soft_state,
    critical_undercooling,
    stencil,
    model_config,
    sphere_config,
):
    site_indices = stencil.site_linear_indices
    valid = stencil.site_valid
    temperature_previous = jnp.reshape(temperature_previous, (-1,))
    temperature = jnp.reshape(temperature, (-1,))
    q_dense = jnp.sum(eta_ac**2, axis=1)
    q_site = q_dense[site_indices]
    previous_site = temperature_previous[site_indices]
    current_site = temperature[site_indices]

    molten = (
        valid
        & (current_site > model_config.nucleation.liquidus_temperature)
        & (q_site < sphere_config.q_arm_max)
    )
    armed = hard_state.armed | molten
    available = valid & armed & (~hard_state.fired) & (~hard_state.captured)
    cooling = current_site < previous_site
    effective_undercooling = (
        model_config.material.melting_temperature - current_site
    )
    candidate = (
        available
        & cooling
        & (q_site < sphere_config.q_nucleation_max)
    )
    event_hard = candidate & (
        effective_undercooling >= critical_undercooling
    )
    captured_now = (
        available
        & (~event_hard)
        & (q_site >= sphere_config.q_capture_min)
    )

    dtype = eta_ac.dtype
    previous_site_soft = previous_site.astype(dtype)
    current_site_soft = current_site.astype(dtype)
    critical_undercooling_soft = critical_undercooling.astype(dtype)
    melting_temperature_soft = jnp.asarray(
        model_config.material.melting_temperature, dtype=dtype
    )
    arm_instant = (
        valid.astype(dtype)
        * compact_increasing_gate(
            current_site_soft,
            model_config.nucleation.liquidus_temperature,
            sphere_config.activation_tau_K,
        )
        * compact_decreasing_gate(
            q_site,
            sphere_config.q_arm_max,
            sphere_config.q_tau,
        )
    )
    armed_soft = smooth_or(soft_state.armed, arm_instant)
    capture_instant = (
        armed_soft
        * (1.0 - soft_state.activation)
        * compact_increasing_gate(
            q_site,
            sphere_config.q_capture_min,
            sphere_config.q_tau,
        )
    )
    captured_soft = smooth_or(soft_state.captured, capture_instant)
    cooling_soft = compact_increasing_gate(
        previous_site_soft - current_site_soft,
        0.0,
        sphere_config.activation_tau_K,
    )
    liquid_soft = compact_decreasing_gate(
        q_site,
        sphere_config.q_nucleation_max,
        sphere_config.q_tau,
    )
    threshold_soft = compact_centered_gate(
        melting_temperature_soft - current_site_soft,
        critical_undercooling_soft,
        sphere_config.activation_tau_K,
    )
    target_soft = (
        valid.astype(dtype)
        * armed_soft
        * (1.0 - captured_soft)
        * cooling_soft
        * liquid_soft
        * threshold_soft
    )
    activation_soft = jnp.maximum(soft_state.activation, target_soft)
    event_soft = jnp.maximum(
        activation_soft - soft_state.activation, 0.0
    )

    hard_next = CompactSphereHardState(
        armed=armed,
        fired=hard_state.fired | event_hard,
        captured=hard_state.captured | captured_now,
    )
    soft_next = CompactSphereSoftState(
        armed=armed_soft,
        activation=activation_soft,
        captured=captured_soft,
    )
    diagnostics = CompactSphereThresholdDiagnostics(
        q=q_dense,
        critical_undercooling=critical_undercooling,
        candidate_hard=candidate,
        event_hard=event_hard,
        event_soft=event_soft,
        captured_now=captured_now,
    )
    return hard_next, soft_next, diagnostics
