"""Single phase-field time integration path shared by all tasks."""
import jax
import jax.numpy as np

from src.checkpoint import remat_scan
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.nucleation.common import hazard_activation, liquid_fields
from src.pf.nucleation.straight_through import apply_nucleation_st
from src.pf.state import HardNucleationState, PFState, SoftNucleationState


def initialize_state(initial_eta, initial_temperature, rng_key, config):
    initial_temperature = np.reshape(initial_temperature, (-1,))
    cells = initial_eta.shape[0]
    if cells != initial_temperature.shape[0]:
        raise ValueError("initial_eta and initial_temperature must have the same cell count")
    q, liquid_hard, liquid_soft = liquid_fields(initial_eta, config)
    del q
    zeros = np.zeros((cells,), dtype=initial_eta.dtype)
    false = np.zeros((cells,), dtype=bool)
    initial_key = jax.random.fold_in(rng_key, np.uint32(0))
    threshold_key, orientation_key, priority_key = jax.random.split(initial_key, 3)
    threshold = jax.random.exponential(threshold_key, (cells,), dtype=initial_eta.dtype)
    orientation = jax.random.randint(
        orientation_key,
        (cells,),
        0,
        config.num_orientations - 1,
        dtype=np.int32,
    )
    priority = jax.random.uniform(priority_key, (cells,), dtype=initial_eta.dtype)
    hard = HardNucleationState(
        episode_ready=false,
        liquid_prev=liquid_hard,
        event_threshold=threshold,
        orientation_draw=orientation,
        priority=priority,
        hazard=zeros,
        melted_any=liquid_hard,
        seed_any=false,
        nucleus_any=false,
        truncated_seed_any=false,
    )
    soft = SoftNucleationState(
        hazard=zeros,
        activation_prev=hazard_activation(-threshold, config),
        liquid_occupancy=liquid_soft,
        melted_occupancy=liquid_soft,
        nucleus_occupancy=zeros,
    )
    return PFState(initial_eta, initial_temperature, rng_key, hard, soft)


def phase_field_step(state, temperature_next, parameters, config, step, rhs=None):
    eta_ac = allen_cahn_step(
        state.eta, state.temperature_prev, parameters, config, rhs=rhs
    )
    eta_next, hard_state, soft_state, diagnostics = apply_nucleation_st(
        state, eta_ac, temperature_next, parameters, config, step
    )
    next_state = PFState(
        eta=eta_next,
        temperature_prev=np.reshape(temperature_next, (-1,)),
        rng_key=state.rng_key,
        hard=hard_state,
        soft=soft_state,
    )
    return next_state, diagnostics


def make_simulator(temperature_at_step, n_steps, config, chunk=None):
    n_steps = int(n_steps)
    if chunk is None:
        chunk = next(
            value for value in range(int(n_steps**0.5), 0, -1)
            if n_steps % value == 0
        )
    chunk = int(chunk)
    rhs = make_allen_cahn_rhs(config)

    def simulate(initial_eta, process_inputs, parameters, rng_key):
        state = initialize_state(
            initial_eta, temperature_at_step(0, process_inputs), rng_key, config
        )

        def step_fn(carry, step_id):
            return phase_field_step(
                carry,
                temperature_at_step(step_id + 1, process_inputs),
                parameters,
                config,
                step_id + 1,
                rhs,
            )[0]

        return remat_scan(step_fn, state, n_steps, chunk)

    return simulate
