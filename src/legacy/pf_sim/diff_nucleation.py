"""Hard-forward, soft-backward nucleation for differentiable phase-field runs."""
from typing import NamedTuple

import jax
import jax.numpy as np

from src.checkpoint import remat_scan
from src.legacy.pf_sim.nucleation import (
    BOLTZMANN,
    CONFLICT_OFFSETS,
    GAS_CONST,
    KERNEL_OFFSETS,
    PLANCK,
    expand_seed_kernels,
    suppress_overlapping_seeds,
)


class DiffNucleationConfig(NamedTuple):
    tau_cool: float = 1.0
    tau_window: float = 2.0
    tau_melt: float = 2.0
    hazard_activation: str = "compact"
    hazard_width: float = 0.02
    tau_priority: float = 0.1
    nucleus_strength: float = 5.0
    tau_phys: float = 1.0
    tau_log_cap: float = 1.0
    max_log_events: float = 80.0
    eps_uniform: float = 1e-6
    eps_probability: float = 1e-8
    eps_orientation: float = 1e-8
    eps_temperature: float = 1e-6


DEFAULT_DIFF_NUCLEATION_CONFIG = DiffNucleationConfig()


class DiffNucleationNoise(NamedTuple):
    event_threshold: jax.Array
    priority: jax.Array
    orientation_ids: jax.Array
    orientation_onehot: jax.Array


class DiffNucleationCarry(NamedTuple):
    eta: jax.Array
    T_prev: jax.Array
    hazard_hard: jax.Array
    hazard_soft: jax.Array
    activation_hard_prev: jax.Array
    activation_soft_prev: jax.Array
    melted_hard: jax.Array
    melted_soft: jax.Array
    seed_any_hard: jax.Array
    nucleus_any_hard: jax.Array
    nucleus_occupancy_soft: jax.Array


class DiffNucleationDiagnostics(NamedTuple):
    candidate_hard: jax.Array
    candidate_soft: jax.Array
    seed_hard: jax.Array
    seed_soft: jax.Array
    nucleus_hard: jax.Array
    nucleus_soft: jax.Array
    intensity_hard: jax.Array
    intensity_soft: jax.Array
    eta_hard: jax.Array
    eta_soft: jax.Array


def _validate_config(config):
    for name in (
        "tau_cool",
        "tau_window",
        "tau_melt",
        "hazard_width",
        "tau_priority",
        "nucleus_strength",
        "tau_phys",
        "tau_log_cap",
        "eps_probability",
        "eps_orientation",
        "eps_temperature",
    ):
        if float(getattr(config, name)) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if not 0.0 < float(config.eps_uniform) < 1.0:
        raise ValueError("eps_uniform must lie strictly between zero and one")
    if config.hazard_activation not in ("compact", "sigmoid"):
        raise ValueError("hazard_activation must be 'compact' or 'sigmoid'")
    return config


def smooth_max(values, lower, tau):
    return lower + tau * jax.nn.softplus((values - lower) / tau)


def smooth_min(values, upper, tau):
    return upper - tau * jax.nn.softplus((upper - values) / tau)


def smooth_or(previous, current):
    return 1.0 - (1.0 - previous) * (1.0 - current)


def compact_smoothstep(z):
    z_clip = np.clip(z, -1.0, 1.0)
    return 0.5 + 0.75 * z_clip - 0.25 * z_clip**3


def hazard_activation(margin, config):
    scaled_margin = margin / config.hazard_width
    if config.hazard_activation == "sigmoid":
        return jax.nn.sigmoid(scaled_margin)
    return compact_smoothstep(scaled_margin)


def _shift_no_wrap(values, offset, fill_value):
    """Shift the first three axes of a grid with constant, non-periodic padding."""
    dz, dy, dx = offset
    nz, ny, nx = values.shape[:3]
    padding = ((2, 2), (2, 2), (2, 2)) + ((0, 0),) * (values.ndim - 3)
    padded = np.pad(values, padding, constant_values=fill_value)
    trailing = (slice(None),) * (values.ndim - 3)
    return padded[
        (slice(2 - dz, 2 - dz + nz),
         slice(2 - dy, 2 - dy + ny),
         slice(2 - dx, 2 - dx + nx)) + trailing
    ]


def _log_rate(T_eff, undercooling, nc_args):
    theta = (nc_args["theta"] / 180.0) * np.pi
    f_theta = 0.25 * (2.0 + np.cos(theta)) * (1.0 - np.cos(theta))**2
    barrier_scale = (
        16.0
        * np.pi
        * nc_args["sigma_p"]**3
        * nc_args["Tl"]**2
        * f_theta
        / (3.0 * nc_args["Lm"]**2 * BOLTZMANN)
    )
    barrier = barrier_scale / (T_eff * undercooling**2)
    log_a = (
        np.log(BOLTZMANN)
        + np.log(T_eff)
        + np.log(nc_args["N_atom"])
        - np.log(PLANCK)
        - nc_args["Qd"] / (GAS_CONST * T_eff)
    )
    return log_a - barrier


def nucleation_log_rate(T, nc_args, config=DEFAULT_DIFF_NUCLEATION_CONFIG):
    """Return the exact hard and smoothed soft classical log-rate fields."""
    T = np.asarray(T)
    T_hard = np.minimum(np.maximum(T, 1.0), 2000.0)
    undercooling_hard = np.maximum(nc_args["Tl"] - T_hard, 1e-12)
    log_j_hard = _log_rate(T_hard, undercooling_hard, nc_args)

    T_soft = smooth_min(
        smooth_max(T, 1.0, config.tau_phys),
        2000.0,
        config.tau_phys,
    )
    undercooling_soft = (
        config.eps_temperature
        + config.tau_phys * jax.nn.softplus((nc_args["Tl"] - T_soft) / config.tau_phys)
    )
    log_j_soft = _log_rate(T_soft, undercooling_soft, nc_args)
    return log_j_hard, log_j_soft


def nucleation_intensity(T, nc_args, config=DEFAULT_DIFF_NUCLEATION_CONFIG):
    """Return paired hard/soft Poisson intensities per cell and time step."""
    log_j_hard, log_j_soft = nucleation_log_rate(T, nc_args, config)
    log_measure = np.log(nc_args["dt"]) + 3.0 * np.log(nc_args["dx"])
    hard_log_events = np.minimum(log_j_hard + log_measure, config.max_log_events)
    soft_log_events = smooth_min(
        log_j_soft + log_measure,
        config.max_log_events,
        config.tau_log_cap,
    )
    return np.exp(hard_log_events), np.exp(soft_log_events)


def nucleation_probability(T, nc_args, config=DEFAULT_DIFF_NUCLEATION_CONFIG):
    """Return paired hard/soft probabilities corresponding to the intensities."""
    intensity_hard, intensity_soft = nucleation_intensity(T, nc_args, config)
    return -np.expm1(-intensity_hard), -np.expm1(-intensity_soft)


def make_diff_nucleation_noise(
    seed,
    y0,
    num_oris,
    config=DEFAULT_DIFF_NUCLEATION_CONFIG,
):
    """Create fixed base randomness and orientations for an entire simulation."""
    _validate_config(config)
    if y0.ndim != 2:
        raise ValueError("y0 must have shape (num_cells, num_oris)")
    if int(num_oris) != int(y0.shape[1]):
        raise ValueError("num_oris must equal y0.shape[1]")
    if int(num_oris) < 2:
        raise ValueError("differentiable nucleation requires at least two orientations")

    key_event, key_priority, key_orientation = jax.random.split(jax.random.PRNGKey(seed), 3)
    shape = (y0.shape[0],)
    uniform = jax.random.uniform(
        key_event,
        shape,
        dtype=y0.dtype,
        minval=config.eps_uniform,
        maxval=1.0,
    )
    event_threshold = -np.log(uniform)
    priority = jax.random.uniform(key_priority, shape, dtype=y0.dtype)
    initial_orientation = np.argmax(y0, axis=1).astype(np.int32)
    raw_orientation = jax.random.randint(
        key_orientation,
        shape,
        0,
        int(num_oris) - 1,
        dtype=np.int32,
    )
    orientation_ids = raw_orientation + (raw_orientation >= initial_orientation).astype(np.int32)
    orientation_onehot = jax.nn.one_hot(orientation_ids, int(num_oris), dtype=y0.dtype)
    return DiffNucleationNoise(event_threshold, priority, orientation_ids, orientation_onehot)


def initial_diff_nucleation_carry(
    y0,
    T_init,
    noise,
    nc_args,
    config=DEFAULT_DIFF_NUCLEATION_CONFIG,
):
    """Construct the hard/soft state at the initial temperature."""
    T0 = np.reshape(T_init, (-1,))
    cells = y0.shape[0]
    if T0.shape[0] != cells or noise.event_threshold.shape[0] != cells:
        raise ValueError("temperature, noise, and eta must have the same number of cells")
    zeros = np.zeros((cells,), dtype=y0.dtype)
    false = np.zeros((cells,), dtype=bool)
    melted_hard = T0 >= nc_args["Tl"]
    melted_soft = jax.nn.sigmoid((T0 - nc_args["Tl"]) / config.tau_melt)
    activation_soft = hazard_activation(-noise.event_threshold, config)
    return DiffNucleationCarry(
        eta=y0,
        T_prev=T0,
        hazard_hard=zeros,
        hazard_soft=zeros,
        activation_hard_prev=false,
        activation_soft_prev=activation_soft,
        melted_hard=melted_hard,
        melted_soft=melted_soft,
        seed_any_hard=false,
        nucleus_any_hard=false,
        nucleus_occupancy_soft=zeros,
    )


def hard_candidate_gate(T_prev, T_crt, melted_hard, nucleus_any_hard, nc_args):
    undercooling = nc_args["Tl"] - T_crt
    return (
        (T_crt < T_prev)
        & (undercooling > 0.0)
        & (undercooling <= nc_args["max_undercooling"])
        & melted_hard
        & (~nucleus_any_hard)
    )


def soft_candidate_gate(
    T_prev,
    T_crt,
    melted_soft,
    nucleus_occupancy_soft,
    nc_args,
    config,
):
    undercooling = nc_args["Tl"] - T_crt
    cooling = jax.nn.sigmoid((T_prev - T_crt) / config.tau_cool)
    lower = jax.nn.sigmoid(undercooling / config.tau_window)
    upper = jax.nn.sigmoid(
        (nc_args["max_undercooling"] - undercooling) / config.tau_window
    )
    return cooling * lower * upper * melted_soft * (1.0 - nucleus_occupancy_soft)


def suppress_soft_seeds(seed_event_soft, priority, grid_shape, config):
    """Continuously allocate conflicting event mass using fixed priorities."""
    event_grid = np.reshape(seed_event_soft, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    score_grid = event_grid * np.exp(priority_grid / config.tau_priority)
    score_sum = np.zeros(grid_shape, dtype=score_grid.dtype)
    for offset in CONFLICT_OFFSETS:
        score_sum = score_sum + _shift_no_wrap(score_grid, offset, 0.0)
    keep_weight = score_grid / (score_sum + config.eps_probability)
    return np.reshape(event_grid * keep_weight, (-1,))


def expand_soft_nuclei(
    seed_soft,
    orientation_onehot,
    melted_soft,
    nucleus_occupancy_soft,
    grid_shape,
    config,
):
    """Expand soft seed mass into the same center-plus-six-neighbour kernel."""
    num_oris = orientation_onehot.shape[1]
    seed_oriented = np.reshape(
        seed_soft[:, None] * orientation_onehot,
        tuple(grid_shape) + (num_oris,),
    )
    contribution = np.zeros_like(seed_oriented)
    for offset in KERNEL_OFFSETS:
        contribution = contribution + _shift_no_wrap(seed_oriented, offset, 0.0)

    eligible = np.reshape(
        melted_soft * (1.0 - nucleus_occupancy_soft),
        tuple(grid_shape),
    )
    contribution = contribution * eligible[..., None]
    contribution = np.reshape(contribution, (-1, num_oris))
    contribution_sum = np.sum(contribution, axis=1)
    nucleus_soft = -np.expm1(-config.nucleus_strength * contribution_sum)
    orientation_soft = contribution / (contribution_sum[:, None] + config.eps_orientation)
    return nucleus_soft, orientation_soft


def apply_diff_nucleation(
    eta_ac,
    T_prev,
    T_crt,
    carry,
    noise,
    nc_args,
    num_oris,
    grid_shape,
    config=DEFAULT_DIFF_NUCLEATION_CONFIG,
):
    """Apply one paired hard/soft nucleation update and straight-through projection."""
    T_prev = np.reshape(T_prev, (-1,))
    T_crt = np.reshape(T_crt, (-1,))

    melted_hard = carry.melted_hard | (T_crt >= nc_args["Tl"])
    melted_instant_soft = jax.nn.sigmoid((T_crt - nc_args["Tl"]) / config.tau_melt)
    melted_soft = smooth_or(carry.melted_soft, melted_instant_soft)
    intensity_hard, intensity_soft = nucleation_intensity(T_crt, nc_args, config)
    intensity_hard = jax.lax.stop_gradient(intensity_hard)

    candidate_hard = hard_candidate_gate(
        T_prev,
        T_crt,
        melted_hard,
        carry.nucleus_any_hard,
        nc_args,
    )
    candidate_soft = soft_candidate_gate(
        T_prev,
        T_crt,
        melted_soft,
        carry.nucleus_occupancy_soft,
        nc_args,
        config,
    )

    hazard_hard = jax.lax.stop_gradient(
        carry.hazard_hard + candidate_hard.astype(eta_ac.dtype) * intensity_hard
    )
    activation_hard = hazard_hard >= noise.event_threshold
    proposed_seed_hard = activation_hard & (~carry.activation_hard_prev)
    seed_hard = suppress_overlapping_seeds(
        proposed_seed_hard,
        noise.priority,
        grid_shape,
    )

    hazard_soft = carry.hazard_soft + candidate_soft * intensity_soft
    activation_soft = hazard_activation(hazard_soft - noise.event_threshold, config)
    seed_event_soft = np.maximum(activation_soft - carry.activation_soft_prev, 0.0)
    seed_soft = suppress_soft_seeds(seed_event_soft, noise.priority, grid_shape, config)

    eta_hard, nucleus_hard, _ = expand_seed_kernels(
        eta_ac,
        seed_hard,
        noise.orientation_ids,
        melted_hard,
        carry.nucleus_any_hard,
        grid_shape,
    )
    eta_hard = jax.lax.stop_gradient(eta_hard)
    nucleus_any_hard = carry.nucleus_any_hard | nucleus_hard
    seed_any_hard = carry.seed_any_hard | seed_hard

    nucleus_soft, orientation_soft = expand_soft_nuclei(
        seed_soft,
        noise.orientation_onehot,
        melted_soft,
        carry.nucleus_occupancy_soft,
        grid_shape,
        config,
    )
    eta_soft = (
        (1.0 - nucleus_soft[:, None]) * eta_ac
        + nucleus_soft[:, None] * orientation_soft
    )
    eta_next = eta_soft + jax.lax.stop_gradient(eta_hard - eta_soft)
    nucleus_occupancy_soft = smooth_or(carry.nucleus_occupancy_soft, nucleus_soft)

    carry_next = DiffNucleationCarry(
        eta=eta_next,
        T_prev=T_crt,
        hazard_hard=hazard_hard,
        hazard_soft=hazard_soft,
        activation_hard_prev=activation_hard,
        activation_soft_prev=activation_soft,
        melted_hard=melted_hard,
        melted_soft=melted_soft,
        seed_any_hard=seed_any_hard,
        nucleus_any_hard=nucleus_any_hard,
        nucleus_occupancy_soft=nucleus_occupancy_soft,
    )
    diagnostics = DiffNucleationDiagnostics(
        candidate_hard=candidate_hard,
        candidate_soft=candidate_soft,
        seed_hard=seed_hard,
        seed_soft=seed_soft,
        nucleus_hard=nucleus_hard,
        nucleus_soft=nucleus_soft,
        intensity_hard=intensity_hard,
        intensity_soft=intensity_soft,
        eta_hard=eta_hard,
        eta_soft=eta_soft,
    )
    return carry_next, diagnostics


def make_diff_nucleation_advance(
    get_T_step,
    rhs_with_T,
    inputs,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    noise,
    config=DEFAULT_DIFF_NUCLEATION_CONFIG,
):
    def advance(carry, step):
        T_crt = np.reshape(get_T_step(step + 1, inputs), (-1,))
        eta_ac = carry.eta + dt * rhs_with_T(carry.eta, carry.T_prev[:, None], inputs)
        return apply_diff_nucleation(
            eta_ac,
            carry.T_prev,
            T_crt,
            carry,
            noise,
            nc_args,
            num_oris,
            grid_shape,
            config,
        )

    return advance


def _sqrt_chunk(n_steps):
    return next((c for c in range(int(n_steps**0.5), 0, -1) if n_steps % c == 0), 1)


def make_differentiable_nucleation_forward(
    y0,
    get_T_step,
    rhs_with_T,
    n_steps,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    noise,
    chunk=None,
    config=DEFAULT_DIFF_NUCLEATION_CONFIG,
):
    """Build ``simulate(inputs) -> eta_final`` with checkpointed reverse mode."""
    _validate_config(config)
    n_steps = int(n_steps)
    chunk = _sqrt_chunk(n_steps) if chunk is None else int(chunk)

    def simulate(inputs):
        carry0 = initial_diff_nucleation_carry(
            y0,
            get_T_step(0, inputs),
            noise,
            nc_args,
            config,
        )
        advance = make_diff_nucleation_advance(
            get_T_step,
            rhs_with_T,
            inputs,
            dt,
            nc_args,
            num_oris,
            grid_shape,
            noise,
            config,
        )

        def step(carry, step_id):
            carry_next, _ = advance(carry, step_id)
            return carry_next

        return remat_scan(step, carry0, n_steps, chunk).eta

    return simulate
