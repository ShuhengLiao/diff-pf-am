"""Discrete cube27 nucleation used by the forward pass."""
import jax
import jax.numpy as np

from src.pf.nucleation.common import CUBE27_OFFSETS, shift_no_wrap
from src.pf.state import HardNucleationState


def suppress_overlapping_seeds(proposed, priority, grid_shape):
    proposed_grid = np.reshape(proposed, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    linear_index = np.reshape(np.arange(proposed.size, dtype=np.int32), grid_shape)
    active_priority = np.where(proposed_grid, priority_grid, -np.inf)
    active_index = np.where(proposed_grid, linear_index, -np.ones_like(linear_index))

    def pair_max(left, right):
        left_priority, left_index = left
        right_priority, right_index = right
        right_wins = (right_priority > left_priority) | (
            (right_priority == left_priority) & (right_index > left_index)
        )
        return (
            np.where(right_wins, right_priority, left_priority),
            np.where(right_wins, right_index, left_index),
        )

    max_priority, max_index = jax.lax.reduce_window(
        (active_priority, active_index),
        (np.asarray(-np.inf, priority.dtype), np.asarray(-1, linear_index.dtype)),
        pair_max,
        window_dimensions=(5, 5, 5),
        window_strides=(1, 1, 1),
        padding="SAME",
    )
    survives = (
        proposed_grid
        & (priority_grid == max_priority)
        & (linear_index == max_index)
    )
    return np.reshape(survives, (-1,))


def expand_seed_cubes(eta, seed, orientation, eligible, nucleus_any, grid_shape):
    seed_grid = np.reshape(seed, grid_shape)
    orientation_grid = np.reshape(orientation, grid_shape)
    eligible_grid = np.reshape(eligible & (~nucleus_any), grid_shape)
    assigned_orientation = np.reshape(np.argmax(eta, axis=1), grid_shape)
    nucleus_grid = np.zeros(grid_shape, dtype=bool)
    kernel_size_at_seed = np.zeros(grid_shape, dtype=np.int32)
    for offset in CUBE27_OFFSETS:
        shifted_seed = shift_no_wrap(seed_grid, offset, False)
        shifted_orientation = shift_no_wrap(orientation_grid, offset, 0)
        assigned = shifted_seed & eligible_grid
        nucleus_grid |= assigned
        assigned_orientation = np.where(assigned, shifted_orientation, assigned_orientation)
        kernel_size_at_seed += shift_no_wrap(
            assigned.astype(np.int32), tuple(-x for x in offset), 0
        )
    truncated = seed_grid & (kernel_size_at_seed < len(CUBE27_OFFSETS))
    nucleus = np.reshape(nucleus_grid, (-1,))
    eta_nucleus = jax.nn.one_hot(
        np.reshape(assigned_orientation, (-1,)), eta.shape[1], dtype=eta.dtype
    )
    eta_next = np.where(nucleus[:, None], eta_nucleus, eta)
    return eta_next, nucleus, np.reshape(truncated, (-1,))


def step(
    eta_ac,
    state: HardNucleationState,
    new_episode,
    liquid,
    q,
    temperature,
    threshold_draw,
    orientation_draw,
    priority_draw,
    intensity,
    config,
):
    threshold = np.where(new_episode, threshold_draw, state.event_threshold)
    raw_orientation = np.where(new_episode, orientation_draw, state.orientation_draw)
    priority = np.where(new_episode, priority_draw, state.priority)
    episode_ready = np.where(new_episode, True, state.episode_ready)
    hazard_previous = np.where(new_episode, 0.0, state.hazard)
    local_orientation = np.argmax(eta_ac, axis=1).astype(np.int32)
    seed_orientation = raw_orientation + (raw_orientation >= local_orientation).astype(np.int32)
    interface = (
        (q > config.nucleation.interface_eps)
        & (q < 1.0 - config.nucleation.interface_eps)
    )
    candidate = (
        interface
        & (temperature < config.material.melting_temperature)
        & episode_ready
        & (~state.nucleus_any)
    )
    hazard = jax.lax.stop_gradient(
        hazard_previous + candidate.astype(eta_ac.dtype) * intensity
    )
    proposed = candidate & (hazard_previous < threshold) & (hazard >= threshold)
    seed = suppress_overlapping_seeds(proposed, priority, config.grid_shape)
    melted_any = state.melted_any | liquid
    eta_hard, nucleus, truncated = expand_seed_cubes(
        eta_ac, seed, seed_orientation, melted_any, state.nucleus_any, config.grid_shape
    )
    solidified = q >= config.nucleation.solid_q_min
    next_state = HardNucleationState(
        episode_ready=episode_ready & (~proposed) & (~solidified),
        liquid_prev=liquid,
        event_threshold=threshold,
        orientation_draw=raw_orientation,
        priority=priority,
        hazard=hazard,
        melted_any=melted_any,
        nucleus_any=state.nucleus_any | nucleus,
    )
    diagnostics = (candidate, proposed, seed, nucleus, truncated, seed_orientation)
    return jax.lax.stop_gradient(eta_hard), next_state, diagnostics
