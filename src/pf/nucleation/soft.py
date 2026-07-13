"""Continuous cube27 surrogate used by the backward pass."""
import jax
import jax.numpy as np

from src.pf.nucleation.common import (
    CONFLICT_OFFSETS,
    hazard_activation,
    shift_no_wrap,
    smooth_or,
)
from src.pf.state import SoftNucleationState


def allocate_soft_seeds(seed_event, priority, grid_shape, config):
    event_grid = np.reshape(seed_event, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    score_grid = event_grid * np.exp(priority_grid / config.nucleation.tau_priority)
    score_sum = np.zeros(grid_shape, dtype=score_grid.dtype)
    for offset in CONFLICT_OFFSETS:
        score_sum += shift_no_wrap(score_grid, offset, 0.0)
    keep_weight = score_grid / (score_sum + config.nucleation.eps_probability)
    return np.reshape(event_grid * keep_weight, (-1,))


def expand_soft_cubes(seed, orientation_onehot, eligible, nucleus_occupancy, grid_shape, config):
    num_orientations = orientation_onehot.shape[1]
    seed_oriented = np.reshape(
        seed[:, None] * orientation_onehot, tuple(grid_shape) + (num_orientations,)
    )
    contribution = seed_oriented
    for axis in range(3):
        padding = [(0, 0)] * contribution.ndim
        padding[axis] = (1, 1)
        padded = np.pad(contribution, tuple(padding))
        lower = [slice(None)] * contribution.ndim
        center = [slice(None)] * contribution.ndim
        upper = [slice(None)] * contribution.ndim
        size = contribution.shape[axis]
        lower[axis] = slice(0, size)
        center[axis] = slice(1, size + 1)
        upper[axis] = slice(2, size + 2)
        contribution = (
            padded[tuple(lower)]
            + padded[tuple(center)]
            + padded[tuple(upper)]
        )
    available = np.reshape(eligible * (1.0 - nucleus_occupancy), grid_shape)
    contribution = np.reshape(
        contribution * available[..., None], (-1, num_orientations)
    )
    total = np.sum(contribution, axis=1)
    nucleus = -np.expm1(-config.nucleation.nucleus_strength * total)
    orientation = contribution / (total[:, None] + config.nucleation.eps_orientation)
    return nucleus, orientation


def step(
    eta_ac,
    state: SoftNucleationState,
    episode_ready,
    new_episode,
    liquid_occupancy,
    q,
    temperature,
    threshold,
    priority,
    orientation_onehot,
    intensity,
    config,
):
    # Accumulated occupancy is a forward-only history control between PF steps.
    nucleus_occupancy_previous = jax.lax.stop_gradient(state.nucleus_occupancy)
    hazard_previous = np.where(new_episode, 0.0, state.hazard)
    activation_previous = np.where(
        new_episode, hazard_activation(-threshold, config), state.activation_prev
    )
    interface = (
        jax.nn.sigmoid((q - config.nucleation.interface_eps) / config.nucleation.tau_q)
        * jax.nn.sigmoid(
            (1.0 - config.nucleation.interface_eps - q) / config.nucleation.tau_q
        )
    )
    candidate = (
        interface
        * jax.nn.sigmoid(
            (config.material.melting_temperature - temperature)
            / config.nucleation.tau_temperature
        )
        * episode_ready.astype(eta_ac.dtype)
        * (1.0 - nucleus_occupancy_previous)
    )
    hazard = hazard_previous + candidate * intensity
    activation = np.where(
        episode_ready,
        hazard_activation(hazard - threshold, config),
        activation_previous,
    )
    seed_event = np.maximum(activation - activation_previous, 0.0)
    seed = allocate_soft_seeds(seed_event, priority, config.grid_shape, config)
    melted_occupancy = smooth_or(state.melted_occupancy, liquid_occupancy)
    nucleus, nucleus_orientation = expand_soft_cubes(
        seed,
        orientation_onehot,
        melted_occupancy,
        nucleus_occupancy_previous,
        config.grid_shape,
        config,
    )
    eta_soft = (
        (1.0 - nucleus[:, None]) * eta_ac
        + nucleus[:, None] * nucleus_orientation
    )
    next_state = SoftNucleationState(
        hazard=hazard,
        activation_prev=activation,
        melted_occupancy=melted_occupancy,
        nucleus_occupancy=smooth_or(nucleus_occupancy_previous, nucleus),
    )
    return eta_soft, next_state, (candidate, seed, nucleus, nucleus_orientation)
