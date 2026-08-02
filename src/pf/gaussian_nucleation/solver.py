"""Independent Gaussian-threshold phase-field integration path."""
from math import prod

import jax.numpy as np

from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.gaussian_nucleation.common import (
    gaussian_event_step,
    initialize_lifecycle,
)
from src.pf.gaussian_nucleation.config import validate_gaussian_config
from src.pf.gaussian_nucleation.state import (
    GaussianNucleationDiagnostics,
    GaussianPFState,
)


def _resolve_implantation(implantation):
    if implantation == "single_cell":
        from src.pf.gaussian_nucleation import single_cell

        return single_cell.initialize_state, single_cell.apply
    if implantation == "cube27":
        from src.pf.gaussian_nucleation import cube27

        return cube27.initialize_state, cube27.apply
    raise ValueError("implantation must be 'single_cell' or 'cube27'")


def _validate_bank(bank, config):
    cells = int(prod(int(value) for value in config.grid_shape))
    for name in (
        "site_mask",
        "threshold_noise",
        "orientation_draw",
        "priority_draw",
    ):
        if getattr(bank, name).shape != (cells,):
            raise ValueError(f"bank.{name} must have shape ({cells},)")


def _initialize_state(
    initial_eta,
    initial_temperature,
    bank,
    config,
    initialize_implantation,
):
    initial_temperature = np.reshape(initial_temperature, (-1,))
    cells = initial_eta.shape[0]
    if initial_eta.ndim != 2:
        raise ValueError("initial_eta must have shape (cells, orientations)")
    if cells != initial_temperature.shape[0]:
        raise ValueError(
            "initial_eta and initial_temperature must have the same cell count"
        )
    if initial_eta.shape[1] != int(config.num_orientations):
        raise ValueError(
            "initial_eta orientation count must equal config.num_orientations"
        )
    hard, soft = initialize_lifecycle(initial_eta)
    implantation_state = initialize_implantation(cells, initial_eta.dtype)
    return GaussianPFState(
        eta=initial_eta,
        temperature_prev=initial_temperature,
        hard=hard,
        soft=soft,
        implantation=implantation_state,
    )


def _phase_field_step(
    state,
    temperature_next,
    parameters,
    config,
    bank,
    apply_implantation,
    rhs,
):
    eta_ac = allen_cahn_step(
        state.eta,
        state.temperature_prev,
        parameters,
        config,
        rhs=rhs,
    )
    (
        hard_next,
        soft_next,
        q,
        candidate_hard,
        event_hard,
        event_soft,
        captured_now,
    ) = gaussian_event_step(
        eta_ac,
        state.temperature_prev,
        temperature_next,
        state.hard,
        state.soft,
        bank,
        config,
    )
    (
        eta_next,
        implantation_next,
        seed_hard,
        seed_soft,
        nucleus_hard,
        nucleus_soft,
        truncated,
    ) = apply_implantation(
        eta_ac,
        q,
        event_hard,
        event_soft,
        bank,
        state.implantation,
        config,
    )
    next_state = GaussianPFState(
        eta=eta_next,
        temperature_prev=np.reshape(temperature_next, (-1,)),
        hard=hard_next,
        soft=soft_next,
        implantation=implantation_next,
    )
    diagnostics = GaussianNucleationDiagnostics(
        q=q,
        armed_hard=hard_next.armed,
        candidate_hard=candidate_hard,
        event_hard=event_hard,
        event_soft=event_soft,
        captured_now=captured_now,
        seed_hard=seed_hard,
        seed_soft=seed_soft,
        nucleus_hard=nucleus_hard,
        nucleus_soft=nucleus_soft,
        truncated_seed_hard=truncated,
    )
    return next_state, diagnostics


def make_gaussian_stepper(
    config,
    bank,
    implantation="single_cell",
    diffuse_sphere_config=None,
):
    """Return initialization and one-step functions for diagnostics/tests."""
    if implantation == "diffuse_sphere":
        from src.pf.gaussian_nucleation.diffuse_sphere import (
            GaussianDiffuseSphereConfig,
            make_gaussian_diffuse_sphere_stepper,
        )

        if diffuse_sphere_config is None:
            diffuse_sphere_config = GaussianDiffuseSphereConfig()
        return make_gaussian_diffuse_sphere_stepper(
            config, bank, diffuse_sphere_config
        )
    validate_gaussian_config(config)
    _validate_bank(bank, config)
    initialize_implantation, apply_implantation = _resolve_implantation(
        implantation
    )
    rhs = make_allen_cahn_rhs(config)

    def initialize(initial_eta, initial_temperature):
        return _initialize_state(
            initial_eta,
            initial_temperature,
            bank,
            config,
            initialize_implantation,
        )

    def step(state, temperature_next, parameters):
        return _phase_field_step(
            state,
            temperature_next,
            parameters,
            config,
            bank,
            apply_implantation,
            rhs,
        )

    return initialize, step


def make_gaussian_simulator(
    temperature_at_step,
    n_steps,
    config,
    bank,
    implantation="single_cell",
    chunk=None,
    diffuse_sphere_config=None,
):
    """Build ``simulate(initial_eta, process_inputs, parameters)``."""
    if implantation == "diffuse_sphere":
        from src.pf.gaussian_nucleation.diffuse_sphere import (
            GaussianDiffuseSphereConfig,
            make_gaussian_diffuse_sphere_simulator,
        )

        if diffuse_sphere_config is None:
            diffuse_sphere_config = GaussianDiffuseSphereConfig()
        return make_gaussian_diffuse_sphere_simulator(
            temperature_at_step,
            n_steps,
            config,
            bank,
            diffuse_sphere_config,
            chunk=chunk,
        )
    validate_gaussian_config(config)
    _validate_bank(bank, config)
    initialize_implantation, apply_implantation = _resolve_implantation(
        implantation
    )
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
            bank,
            config,
            initialize_implantation,
        )

        def step_fn(carry, step_id):
            state_next, _ = _phase_field_step(
                carry,
                temperature_at_step(step_id + 1, process_inputs),
                parameters,
                config,
                bank,
                apply_implantation,
                rhs,
            )
            return state_next

        return remat_scan(step_fn, state, n_steps, chunk)

    return simulate
