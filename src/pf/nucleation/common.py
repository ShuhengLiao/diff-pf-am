"""Shared geometry, rate law, random draws, and smooth functions for nucleation."""
import itertools

import jax
import jax.numpy as np

from src.pf.config import ModelConfig, ModelParameters


BOLTZMANN = 1.380649e-23
PLANCK = 6.62607015e-34
GAS_CONST = 8.31446261815324
CUBE27_OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
CONFLICT_OFFSETS = tuple(sorted({
    tuple(left[axis] - right[axis] for axis in range(3))
    for left in CUBE27_OFFSETS
    for right in CUBE27_OFFSETS
}))


def shift_no_wrap(values, offset, fill_value):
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


def compact_smoothstep(values):
    clipped = np.clip(values, -1.0, 1.0)
    return 0.5 + 0.75 * clipped - 0.25 * clipped**3


def hazard_activation(margin, config):
    return compact_smoothstep(margin / config.nucleation.hazard_width)


def smooth_or(previous, current):
    return 1.0 - (1.0 - previous) * (1.0 - current)


def liquid_fields(eta, config):
    q = np.sum(eta**2, axis=1)
    hard = q <= config.nucleation.liquid_q_max
    soft = jax.nn.sigmoid(
        (config.nucleation.liquid_q_max - q) / config.nucleation.tau_q
    )
    return q, hard, soft


def candidate_fields(q, episode_ready, temperature, config):
    nc = config.nucleation
    interface_hard = (q > nc.interface_eps) & (q < 1.0 - nc.interface_eps)
    hard = interface_hard & (temperature < config.material.melting_temperature) & episode_ready
    interface_soft = (
        jax.nn.sigmoid((q - nc.interface_eps) / nc.tau_q)
        * jax.nn.sigmoid((1.0 - nc.interface_eps - q) / nc.tau_q)
    )
    soft = (
        interface_soft
        * jax.nn.sigmoid(
            (config.material.melting_temperature - temperature) / nc.tau_temperature
        )
        * episode_ready.astype(q.dtype)
    )
    return hard, soft


def _liquidus_temperature(config):
    liquidus = config.nucleation.liquidus_temperature
    if liquidus is None:
        return config.material.melting_temperature
    return liquidus


def _log_rate(temperature, undercooling, config):
    nc = config.nucleation
    liquidus_temperature = _liquidus_temperature(config)
    theta = np.deg2rad(nc.theta_degrees)
    wetting = 0.25 * (2.0 + np.cos(theta)) * (1.0 - np.cos(theta)) ** 2
    barrier_scale = (
        16.0 * np.pi * nc.sigma_p**3
        * liquidus_temperature**2 * wetting
        / (3.0 * nc.latent_heat**2 * BOLTZMANN)
    )
    prefactor = (
        np.log(BOLTZMANN) + np.log(temperature)
        + np.log(nc.effective_site_prefactor) - np.log(PLANCK)
        - nc.Qd / (GAS_CONST * temperature)
    )
    return prefactor - barrier_scale / (temperature * undercooling**2)


def nucleation_intensity(temperature, parameters: ModelParameters, config: ModelConfig):
    nc = config.nucleation
    liquidus_temperature = _liquidus_temperature(config)
    temperature = np.asarray(temperature)
    hard_temperature = np.clip(temperature, 1.0, 2000.0)
    hard_undercooling = np.maximum(
        liquidus_temperature - hard_temperature, 1e-12
    )
    hard_log_rate = _log_rate(hard_temperature, hard_undercooling, config)
    soft_temperature = 1.0 + nc.tau_phys * jax.nn.softplus(
        (temperature - 1.0) / nc.tau_phys
    )
    soft_temperature = 2000.0 - nc.tau_phys * jax.nn.softplus(
        (2000.0 - soft_temperature) / nc.tau_phys
    )
    soft_undercooling = nc.eps_temperature + nc.tau_phys * jax.nn.softplus(
        (liquidus_temperature - soft_temperature) / nc.tau_phys
    )
    soft_log_rate = _log_rate(soft_temperature, soft_undercooling, config)
    # Phase-field domain lengths are stored in mm; the CNT rate law uses SI units.
    spacing_m = np.asarray(config.spacing) * 1e-3
    log_measure = np.log(config.dt) + np.sum(np.log(spacing_m))
    log_scale = np.log(np.asarray(parameters.rate_scale))
    hard_log_events = np.minimum(
        hard_log_rate + log_measure + log_scale, nc.max_log_events
    )
    soft_raw = soft_log_rate + log_measure + log_scale
    soft_log_events = nc.max_log_events - nc.tau_log_cap * jax.nn.softplus(
        (nc.max_log_events - soft_raw) / nc.tau_log_cap
    )
    return np.exp(hard_log_events), np.exp(soft_log_events)


def episode_draws(rng_key, step, shape, num_orientations, dtype):
    step_key = jax.random.fold_in(rng_key, np.asarray(step, dtype=np.uint32))
    threshold_key, orientation_key, priority_key = jax.random.split(step_key, 3)
    threshold = jax.random.exponential(threshold_key, shape, dtype=dtype)
    orientation = jax.random.randint(
        orientation_key, shape, 0, int(num_orientations) - 1, dtype=np.int32
    )
    priority = jax.random.uniform(priority_key, shape, dtype=dtype)
    return threshold, orientation, priority
