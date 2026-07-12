"""Fully soft nucleation for differentiable phase-field simulations."""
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
)


class SoftNucleationConfig(NamedTuple):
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


DEFAULT_SOFT_NUCLEATION_CONFIG = SoftNucleationConfig()


class SoftNucleationNoise(NamedTuple):
    event_threshold: jax.Array
    priority: jax.Array
    orientation_ids: jax.Array
    orientation_onehot: jax.Array


class SoftNucleationCarry(NamedTuple):
    eta: jax.Array
    T_prev: jax.Array
    hazard: jax.Array
    activation_prev: jax.Array
    melted: jax.Array
    nucleus_occupancy: jax.Array


class SoftNucleationDiagnostics(NamedTuple):
    candidate: jax.Array
    intensity: jax.Array
    hazard: jax.Array
    threshold_margin: jax.Array
    activation: jax.Array
    seed_event: jax.Array
    seed: jax.Array
    nucleus: jax.Array
    nucleus_orientation: jax.Array
    nucleus_occupancy: jax.Array
    eta_ac: jax.Array
    eta_next: jax.Array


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


def soft_nucleation_log_rate(T, nc_args, config=DEFAULT_SOFT_NUCLEATION_CONFIG):
    T = np.asarray(T)
    T_eff = smooth_min(
        smooth_max(T, 1.0, config.tau_phys),
        2000.0,
        config.tau_phys,
    )
    undercooling = (
        config.eps_temperature
        + config.tau_phys * jax.nn.softplus((nc_args["Tl"] - T_eff) / config.tau_phys)
    )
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


def soft_nucleation_intensity(T, nc_args, config=DEFAULT_SOFT_NUCLEATION_CONFIG):
    log_j = soft_nucleation_log_rate(T, nc_args, config)
    log_events = log_j + np.log(nc_args["dt"]) + 3.0 * np.log(nc_args["dx"])
    log_events = smooth_min(log_events, config.max_log_events, config.tau_log_cap)
    return np.exp(log_events)


def make_soft_nucleation_noise(
    seed,
    y0,
    num_oris,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    _validate_config(config)
    if y0.ndim != 2:
        raise ValueError("y0 must have shape (num_cells, num_oris)")
    if int(num_oris) != int(y0.shape[1]):
        raise ValueError("num_oris must equal y0.shape[1]")
    if int(num_oris) < 2:
        raise ValueError("soft nucleation requires at least two orientations")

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
    return SoftNucleationNoise(event_threshold, priority, orientation_ids, orientation_onehot)


def initial_soft_nucleation_carry(
    y0,
    T_init,
    noise,
    nc_args,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    T0 = np.reshape(T_init, (-1,))
    cells = y0.shape[0]
    if T0.shape[0] != cells or noise.event_threshold.shape[0] != cells:
        raise ValueError("temperature, noise, and eta must have the same number of cells")
    zeros = np.zeros((cells,), dtype=y0.dtype)
    melted = jax.nn.sigmoid((T0 - nc_args["Tl"]) / config.tau_melt)
    activation = hazard_activation(-noise.event_threshold, config)
    return SoftNucleationCarry(y0, T0, zeros, activation, melted, zeros)


def soft_candidate_gate(
    T_prev,
    T_crt,
    melted,
    nucleus_occupancy,
    nc_args,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    undercooling = nc_args["Tl"] - T_crt
    cooling = jax.nn.sigmoid((T_prev - T_crt) / config.tau_cool)
    lower = jax.nn.sigmoid(undercooling / config.tau_window)
    upper = jax.nn.sigmoid(
        (nc_args["max_undercooling"] - undercooling) / config.tau_window
    )
    return cooling * lower * upper * melted * (1.0 - nucleus_occupancy)


def allocate_soft_seeds(
    seed_event,
    priority,
    grid_shape,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    event_grid = np.reshape(seed_event, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    score_grid = event_grid * np.exp(priority_grid / config.tau_priority)
    score_sum = np.zeros(grid_shape, dtype=score_grid.dtype)
    for offset in CONFLICT_OFFSETS:
        score_sum = score_sum + _shift_no_wrap(score_grid, offset, 0.0)
    keep_weight = score_grid / (score_sum + config.eps_probability)
    return np.reshape(event_grid * keep_weight, (-1,))


def expand_soft_nuclei(
    seed,
    orientation_onehot,
    melted,
    nucleus_occupancy,
    grid_shape,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    num_oris = orientation_onehot.shape[1]
    seed_oriented = np.reshape(
        seed[:, None] * orientation_onehot,
        tuple(grid_shape) + (num_oris,),
    )
    contribution = np.zeros_like(seed_oriented)
    for offset in KERNEL_OFFSETS:
        contribution = contribution + _shift_no_wrap(seed_oriented, offset, 0.0)
    eligible = np.reshape(melted * (1.0 - nucleus_occupancy), tuple(grid_shape))
    contribution = contribution * eligible[..., None]
    contribution = np.reshape(contribution, (-1, num_oris))
    contribution_sum = np.sum(contribution, axis=1)
    nucleus = -np.expm1(-config.nucleus_strength * contribution_sum)
    orientation = contribution / (contribution_sum[:, None] + config.eps_orientation)
    return nucleus, orientation


def apply_soft_nucleation(
    eta_ac,
    T_prev,
    T_crt,
    carry,
    noise,
    nc_args,
    grid_shape,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    T_prev = np.reshape(T_prev, (-1,))
    T_crt = np.reshape(T_crt, (-1,))
    melted_instant = jax.nn.sigmoid((T_crt - nc_args["Tl"]) / config.tau_melt)
    melted = smooth_or(carry.melted, melted_instant)
    intensity = soft_nucleation_intensity(T_crt, nc_args, config)
    candidate = soft_candidate_gate(
        T_prev,
        T_crt,
        melted,
        carry.nucleus_occupancy,
        nc_args,
        config,
    )
    hazard = carry.hazard + candidate * intensity
    threshold_margin = hazard - noise.event_threshold
    activation = hazard_activation(threshold_margin, config)
    seed_event = activation - carry.activation_prev
    seed = allocate_soft_seeds(seed_event, noise.priority, grid_shape, config)
    nucleus, nucleus_orientation = expand_soft_nuclei(
        seed,
        noise.orientation_onehot,
        melted,
        carry.nucleus_occupancy,
        grid_shape,
        config,
    )
    eta_next = (
        (1.0 - nucleus[:, None]) * eta_ac
        + nucleus[:, None] * nucleus_orientation
    )
    nucleus_occupancy = smooth_or(carry.nucleus_occupancy, nucleus)
    carry_next = SoftNucleationCarry(
        eta_next,
        T_crt,
        hazard,
        activation,
        melted,
        nucleus_occupancy,
    )
    diagnostics = SoftNucleationDiagnostics(
        candidate,
        intensity,
        hazard,
        threshold_margin,
        activation,
        seed_event,
        seed,
        nucleus,
        nucleus_orientation,
        nucleus_occupancy,
        eta_ac,
        eta_next,
    )
    return carry_next, diagnostics


def make_soft_nucleation_advance(
    get_T_step,
    rhs_with_T,
    inputs,
    dt,
    nc_args,
    grid_shape,
    noise,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    def advance(carry, step):
        T_crt = np.reshape(get_T_step(step + 1, inputs), (-1,))
        eta_ac = carry.eta + dt * rhs_with_T(carry.eta, carry.T_prev[:, None], inputs)
        return apply_soft_nucleation(
            eta_ac,
            carry.T_prev,
            T_crt,
            carry,
            noise,
            nc_args,
            grid_shape,
            config,
        )

    return advance


def _sqrt_chunk(n_steps):
    return next((c for c in range(int(n_steps**0.5), 0, -1) if n_steps % c == 0), 1)


def make_soft_nucleation_forward(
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
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    _validate_config(config)
    if int(num_oris) != int(y0.shape[1]):
        raise ValueError("num_oris must equal y0.shape[1]")
    n_steps = int(n_steps)
    chunk = _sqrt_chunk(n_steps) if chunk is None else int(chunk)

    def simulate(inputs):
        carry0 = initial_soft_nucleation_carry(
            y0,
            get_T_step(0, inputs),
            noise,
            nc_args,
            config,
        )
        advance = make_soft_nucleation_advance(
            get_T_step,
            rhs_with_T,
            inputs,
            dt,
            nc_args,
            grid_shape,
            noise,
            config,
        )

        def step(carry, step_id):
            carry_next, _ = advance(carry, step_id)
            return carry_next

        return remat_scan(step, carry0, n_steps, chunk).eta

    return simulate


def make_soft_nucleation_diagnostic_forward(
    y0,
    get_T_step,
    rhs_with_T,
    n_steps,
    dt,
    nc_args,
    num_oris,
    grid_shape,
    noise,
    diagnostic_stride=50,
    config=DEFAULT_SOFT_NUCLEATION_CONFIG,
):
    _validate_config(config)
    n_steps = int(n_steps)
    diagnostic_stride = int(diagnostic_stride)
    if int(num_oris) != int(y0.shape[1]):
        raise ValueError("num_oris must equal y0.shape[1]")
    if diagnostic_stride <= 0 or n_steps % diagnostic_stride != 0:
        raise ValueError("diagnostic_stride must be positive and divide n_steps")

    def simulate(inputs):
        carry0 = initial_soft_nucleation_carry(
            y0,
            get_T_step(0, inputs),
            noise,
            nc_args,
            config,
        )
        advance = make_soft_nucleation_advance(
            get_T_step,
            rhs_with_T,
            inputs,
            dt,
            nc_args,
            grid_shape,
            noise,
            config,
        )

        def block(carry, start):
            def intermediate(carry, step_id):
                carry_next, _ = advance(carry, step_id)
                return carry_next, None

            carry, _ = jax.lax.scan(
                intermediate,
                carry,
                start + np.arange(diagnostic_stride - 1),
            )
            return advance(carry, start + diagnostic_stride - 1)

        carry, history = jax.lax.scan(
            block,
            carry0,
            np.arange(0, n_steps, diagnostic_stride),
        )
        return carry.eta, history

    return simulate
