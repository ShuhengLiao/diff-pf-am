"""Independent compact-sphere phase-field time integration."""
import jax
import jax.numpy as jnp

from src.checkpoint import remat_scan
from src.pf.gaussian_nucleation.compact_sphere.config import (
    validate_compact_sphere_config,
)
from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSpherePFState,
    CompactSphereStepDiagnostics,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.config import validate_gaussian_config


def _initialize_state(initial_eta, initial_temperature, stencil):
    initial_temperature = jnp.reshape(initial_temperature, (-1,))
    if initial_eta.shape != (stencil.num_cells, stencil.num_orientations):
        raise ValueError(
            "initial_eta must have shape (num_cells, num_orientations)"
        )
    if initial_temperature.shape != (stencil.num_cells,):
        raise ValueError("initial_temperature cell count does not match stencil")
    hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
    return CompactSpherePFState(
        eta=initial_eta,
        temperature_prev=initial_temperature,
        hard=hard,
        soft=soft,
    )


def _phase_field_step(
    state,
    temperature_next,
    parameters,
    critical_undercooling,
    model_config,
    sphere_config,
    stencil,
    integrate_ac,
    fused_scatter=False,
):
    eta_ac = integrate_ac(
        state.eta,
        state.temperature_prev,
        temperature_next,
        parameters,
    )
    hard, soft, threshold_diagnostics = compact_sphere_event_step(
        eta_ac,
        state.temperature_prev,
        temperature_next,
        state.hard,
        state.soft,
        critical_undercooling,
        stencil,
        model_config,
        sphere_config,
    )
    eta_hard, eta_soft, implantation_diagnostics = apply_compact_spheres(
        eta_ac,
        threshold_diagnostics.event_hard,
        threshold_diagnostics.event_soft,
        stencil,
        sphere_config,
        fused_scatter=fused_scatter,
    )
    eta_next = eta_soft + jax.lax.stop_gradient(eta_hard - eta_soft)
    return (
        CompactSpherePFState(
            eta=eta_next,
            temperature_prev=jnp.reshape(temperature_next, (-1,)),
            hard=hard,
            soft=soft,
        ),
        CompactSphereStepDiagnostics(
            threshold=threshold_diagnostics,
            implantation=implantation_diagnostics,
        ),
    )


def _critical_undercooling(stencil, parameters):
    return truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        parameters.mean_undercooling_K,
        parameters.std_undercooling_K,
    )


def make_compact_sphere_stepper(
    model_config, bank, sphere_config, *, fused_scatter=False
):
    validate_gaussian_config(model_config)
    validate_compact_sphere_config(sphere_config)
    stencil = build_compact_sphere_stencil(
        model_config, bank, sphere_config
    )
    integrate_ac = make_subcycled_ac_integrator(model_config, sphere_config)

    def initialize(initial_eta, initial_temperature):
        return _initialize_state(initial_eta, initial_temperature, stencil)

    def step(state, temperature_next, parameters):
        return _phase_field_step(
            state,
            temperature_next,
            parameters,
            _critical_undercooling(stencil, parameters),
            model_config,
            sphere_config,
            stencil,
            integrate_ac,
            fused_scatter=fused_scatter,
        )

    return initialize, step


def make_compact_sphere_simulator(
    temperature_at_step,
    n_steps,
    model_config,
    bank,
    sphere_config,
    chunk=None,
):
    validate_gaussian_config(model_config)
    validate_compact_sphere_config(sphere_config)
    n_steps = int(n_steps)
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if chunk is None:
        chunk = next(
            value
            for value in range(int(n_steps**0.5), 0, -1)
            if n_steps % value == 0
        )
    chunk = int(chunk)
    if chunk <= 0 or n_steps % chunk != 0:
        raise ValueError("chunk must be positive and divide n_steps")
    stencil = build_compact_sphere_stencil(
        model_config, bank, sphere_config
    )
    integrate_ac = make_subcycled_ac_integrator(model_config, sphere_config)

    def simulate(initial_eta, process_inputs, parameters):
        initial_temperature = temperature_at_step(0, process_inputs)
        state = _initialize_state(initial_eta, initial_temperature, stencil)
        critical_undercooling = _critical_undercooling(stencil, parameters)

        def step_fn(carry, step_id):
            state_next, _ = _phase_field_step(
                carry,
                temperature_at_step(step_id + 1, process_inputs),
                parameters,
                critical_undercooling,
                model_config,
                sphere_config,
                stencil,
                integrate_ac,
                fused_scatter=False,
            )
            return state_next

        return remat_scan(step_fn, state, n_steps, chunk)

    return simulate
