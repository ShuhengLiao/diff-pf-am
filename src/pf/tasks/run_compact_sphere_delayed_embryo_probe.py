"""Independent hard-forward delayed-embryo compact-sphere probe."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)


class DelayedEmbryoState(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    armed: jax.Array
    activated: jax.Array
    implanted: jax.Array
    captured: jax.Array
    preempted: jax.Array


class DelayedEmbryoDiagnostics(NamedTuple):
    q: jax.Array
    critical_undercooling: jax.Array
    activation_candidate: jax.Array
    activated_now: jax.Array
    crossed_implant_temperature: jax.Array
    implanted_now: jax.Array
    captured_now: jax.Array
    preempted_now: jax.Array
    support_write_hard: jax.Array
    support_event_weight: jax.Array


def delayed_embryo_event_step(
    eta_ac,
    temperature_previous,
    temperature,
    state,
    critical_undercooling,
    stencil,
    model_config,
    sphere_config,
):
    site_indices = stencil.site_linear_indices
    valid = stencil.site_valid
    previous = jnp.reshape(temperature_previous, (-1,))
    current = jnp.reshape(temperature, (-1,))
    q_dense = jnp.sum(eta_ac**2, axis=1)
    q_site = q_dense[site_indices]
    previous_site = previous[site_indices]
    current_site = current[site_indices]
    liquidus = model_config.nucleation.liquidus_temperature
    solidus = model_config.nucleation.solidus_temperature

    molten = valid & (current_site > liquidus) & (q_site < sphere_config.q_arm_max)
    armed = state.armed | molten
    terminal = state.implanted | state.captured | state.preempted
    activation_available = valid & armed & (~state.activated) & (~terminal)
    cooling = current_site < previous_site
    mushy = (current_site >= solidus) & (current_site < liquidus)
    activation_candidate = (
        activation_available
        & cooling
        & mushy
        & (q_site < sphere_config.q_nucleation_max)
    )
    activated_now = activation_candidate & (
        liquidus - current_site >= critical_undercooling
    )
    activated = state.activated | activated_now
    pending = valid & activated & (~terminal)
    crossed = (previous_site > solidus) & (current_site <= solidus) & cooling
    captured_now = (
        pending & crossed & (q_site >= sphere_config.q_capture_min)
    )
    preempted_now = (
        pending
        & (~captured_now)
        & crossed
        & (q_site >= sphere_config.q_nucleation_max)
    )
    implanted_now = (
        pending
        & (~captured_now)
        & crossed
        & (q_site < sphere_config.q_nucleation_max)
    )
    return (
        armed,
        activated,
        implanted_now,
        captured_now,
        preempted_now,
        q_dense,
        activation_candidate,
        crossed,
    )


def make_delayed_embryo_stepper(model_config, bank, sphere_config):
    stencil = build_compact_sphere_stencil(model_config, bank, sphere_config)
    integrate = make_subcycled_ac_integrator(model_config, sphere_config)
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        12.0,
        6.0,
    )

    def initialize(initial_eta, initial_temperature):
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        return DelayedEmbryoState(
            eta=initial_eta,
            temperature_prev=jnp.reshape(initial_temperature, (-1,)),
            armed=false,
            activated=false,
            implanted=false,
            captured=false,
            preempted=false,
        )

    def step(state, temperature_next, parameters):
        eta_ac = integrate(
            state.eta,
            state.temperature_prev,
            temperature_next,
            parameters,
        )
        (
            armed,
            activated,
            implanted_now,
            captured_now,
            preempted_now,
            q_dense,
            activation_candidate,
            crossed,
        ) = delayed_embryo_event_step(
            eta_ac,
            state.temperature_prev,
            temperature_next,
            state,
            critical,
            stencil,
            model_config,
            sphere_config,
        )
        zeros = jnp.zeros_like(implanted_now, dtype=eta_ac.dtype)
        eta_hard, _, implantation = apply_compact_spheres(
            eta_ac,
            implanted_now,
            zeros,
            stencil,
            sphere_config,
        )
        next_state = DelayedEmbryoState(
            eta=eta_hard,
            temperature_prev=jnp.reshape(temperature_next, (-1,)),
            armed=armed,
            activated=activated,
            implanted=state.implanted | implanted_now,
            captured=state.captured | captured_now,
            preempted=state.preempted | preempted_now,
        )
        diagnostics = DelayedEmbryoDiagnostics(
            q=q_dense,
            critical_undercooling=critical,
            activation_candidate=activation_candidate,
            activated_now=activated & (~state.activated),
            crossed_implant_temperature=crossed,
            implanted_now=implanted_now,
            captured_now=captured_now,
            preempted_now=preempted_now,
            support_write_hard=implantation.write_hard,
            support_event_weight=implantation.event_weight,
        )
        return next_state, diagnostics

    return initialize, step, stencil
