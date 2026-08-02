"""Independent phase-field solver for Gaussian diffuse spheres."""
import jax.numpy as jnp

from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.gaussian_nucleation.config import validate_gaussian_config
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
    validate_diffuse_sphere_config,
)
from src.pf.gaussian_nucleation.diffuse_sphere.implantation import (
    apply_diffuse_sphere,
)
from src.pf.gaussian_nucleation.diffuse_sphere.state import (
    DiffuseSpherePFState,
    DiffuseSphereStepDiagnostics,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.diffuse_sphere.threshold import (
    diffuse_sphere_event_step,
    initialize_lifecycle,
)


def _initialize_state(initial_eta, initial_temperature, stencil):
    initial_temperature = jnp.reshape(initial_temperature, (-1,))
    if initial_eta.ndim != 2:
        raise ValueError("initial_eta must have shape (cells, orientations)")
    if initial_eta.shape[0] != stencil.num_cells:
        raise ValueError("initial_eta cell count does not match stencil")
    if initial_eta.shape[1] != stencil.num_orientations:
        raise ValueError("initial_eta orientation count does not match stencil")
    if initial_temperature.shape != (stencil.num_cells,):
        raise ValueError("initial_temperature cell count does not match stencil")
    hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
    return DiffuseSpherePFState(
        eta=initial_eta,
        temperature_prev=initial_temperature,
        hard=hard,
        soft=soft,
    )


def _phase_field_step(
    state,
    temperature_next,
    parameters,
    model_config,
    sphere_config,
    stencil,
    rhs,
):
    eta_ac = allen_cahn_step(
        state.eta,
        state.temperature_prev,
        parameters,
        model_config,
        rhs=rhs,
    )
    hard_next, soft_next, q_before, threshold_diagnostics = (
        diffuse_sphere_event_step(
            eta_ac,
            state.temperature_prev,
            temperature_next,
            state.hard,
            state.soft,
            stencil,
            model_config,
            sphere_config,
        )
    )
    eta_next, implantation_diagnostics = apply_diffuse_sphere(
        eta_ac,
        threshold_diagnostics.implant_event_hard,
        threshold_diagnostics.implant_event_soft,
        stencil,
        sphere_config,
    )
    next_state = DiffuseSpherePFState(
        eta=eta_next,
        temperature_prev=jnp.reshape(temperature_next, (-1,)),
        hard=hard_next,
        soft=soft_next,
    )
    return next_state, DiffuseSphereStepDiagnostics(
        q_before=q_before,
        threshold=threshold_diagnostics,
        implantation=implantation_diagnostics,
    )


def make_gaussian_diffuse_sphere_stepper(
    config,
    bank,
    sphere_config=GaussianDiffuseSphereConfig(),
):
    validate_gaussian_config(config)
    validate_diffuse_sphere_config(sphere_config)
    stencil = build_diffuse_sphere_stencil(config, bank, sphere_config)
    rhs = make_allen_cahn_rhs(config)

    def initialize(initial_eta, initial_temperature):
        return _initialize_state(initial_eta, initial_temperature, stencil)

    def step(state, temperature_next, parameters):
        return _phase_field_step(
            state,
            temperature_next,
            parameters,
            config,
            sphere_config,
            stencil,
            rhs,
        )

    return initialize, step


def make_gaussian_diffuse_sphere_simulator(
    temperature_at_step,
    n_steps,
    config,
    bank,
    sphere_config=GaussianDiffuseSphereConfig(),
    chunk=None,
):
    validate_gaussian_config(config)
    validate_diffuse_sphere_config(sphere_config)
    stencil = build_diffuse_sphere_stencil(config, bank, sphere_config)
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
    rhs = make_allen_cahn_rhs(config)

    def simulate(initial_eta, process_inputs, parameters):
        state = _initialize_state(
            initial_eta,
            temperature_at_step(0, process_inputs),
            stencil,
        )

        def step_fn(carry, step_id):
            state_next, _ = _phase_field_step(
                carry,
                temperature_at_step(step_id + 1, process_inputs),
                parameters,
                config,
                sphere_config,
                stencil,
                rhs,
            )
            return state_next

        return remat_scan(step_fn, state, n_steps, chunk)

    return simulate
