"""Cube27 implantation with hard and soft overlap allocation."""
import jax
import jax.numpy as np

from src.pf.gaussian_nucleation.common import (
    CONFLICT_OFFSETS,
    CUBE27_OFFSETS,
    shift_no_wrap,
    smooth_or,
    straight_through,
)
from src.pf.gaussian_nucleation.state import Cube27ImplantationState


def initialize_state(cells, dtype):
    return Cube27ImplantationState(
        nucleus_any=np.zeros((cells,), dtype=bool),
        nucleus_occupancy=np.zeros((cells,), dtype=dtype),
    )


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


def allocate_soft_seeds(event_soft, priority, grid_shape, config):
    event_grid = np.reshape(event_soft, grid_shape)
    priority_grid = np.reshape(priority, grid_shape)
    score_grid = event_grid * np.exp(
        priority_grid / config.nucleation.tau_priority
    )
    score_sum = np.zeros(grid_shape, dtype=score_grid.dtype)
    for offset in CONFLICT_OFFSETS:
        score_sum = score_sum + shift_no_wrap(score_grid, offset, 0.0)
    keep_weight = score_grid / (
        score_sum + config.nucleation.eps_probability
    )
    return np.reshape(event_grid * keep_weight, (-1,))


def expand_hard_cubes(
    eta,
    seed,
    orientation,
    eligible,
    nucleus_any,
    grid_shape,
):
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
        nucleus_grid = nucleus_grid | assigned
        assigned_orientation = np.where(
            assigned, shifted_orientation, assigned_orientation
        )
        kernel_size_at_seed = kernel_size_at_seed + shift_no_wrap(
            assigned.astype(np.int32),
            tuple(-value for value in offset),
            0,
        )
    truncated = seed_grid & (kernel_size_at_seed < len(CUBE27_OFFSETS))
    nucleus = np.reshape(nucleus_grid, (-1,))
    eta_nucleus = jax.nn.one_hot(
        np.reshape(assigned_orientation, (-1,)),
        eta.shape[1],
        dtype=eta.dtype,
    )
    eta_next = np.where(nucleus[:, None], eta_nucleus, eta)
    return eta_next, nucleus, np.reshape(truncated, (-1,))


def expand_soft_cubes(
    seed,
    orientation_onehot,
    eligible,
    nucleus_occupancy,
    grid_shape,
    config,
):
    num_orientations = orientation_onehot.shape[1]
    contribution = np.reshape(
        seed[:, None] * orientation_onehot,
        tuple(grid_shape) + (num_orientations,),
    )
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
    available = np.reshape(
        eligible * (1.0 - nucleus_occupancy), grid_shape
    )
    contribution = np.reshape(
        contribution * available[..., None],
        (-1, num_orientations),
    )
    total = np.sum(contribution, axis=1)
    nucleus = -np.expm1(-config.nucleation.nucleus_strength * total)
    orientation = contribution / (
        total[:, None] + config.nucleation.eps_orientation
    )
    return nucleus, orientation


def apply(
    eta_ac,
    q,
    event_hard,
    event_soft,
    bank,
    state,
    config,
):
    seed_hard = suppress_overlapping_seeds(
        event_hard, bank.priority_draw, config.grid_shape
    )
    hard_eligible = q < config.nucleation.q_nucleation_max
    eta_hard, nucleus_hard, truncated = expand_hard_cubes(
        eta_ac,
        seed_hard,
        bank.orientation_draw,
        hard_eligible,
        state.nucleus_any,
        config.grid_shape,
    )

    seed_soft = allocate_soft_seeds(
        event_soft, bank.priority_draw, config.grid_shape, config
    )
    orientation_onehot = jax.nn.one_hot(
        bank.orientation_draw, eta_ac.shape[1], dtype=eta_ac.dtype
    )
    nucleus_occupancy_previous = jax.lax.stop_gradient(
        state.nucleus_occupancy
    )
    soft_eligible = jax.nn.sigmoid(
        (config.nucleation.q_nucleation_max - q)
        / config.nucleation.tau_q
    )
    nucleus_soft, orientation_soft = expand_soft_cubes(
        seed_soft,
        orientation_onehot,
        soft_eligible,
        nucleus_occupancy_previous,
        config.grid_shape,
        config,
    )
    eta_soft = (
        (1.0 - nucleus_soft[:, None]) * eta_ac
        + nucleus_soft[:, None] * orientation_soft
    )
    eta_next = straight_through(
        jax.lax.stop_gradient(eta_hard),
        eta_soft,
    )
    next_state = Cube27ImplantationState(
        nucleus_any=state.nucleus_any | nucleus_hard,
        nucleus_occupancy=smooth_or(
            nucleus_occupancy_previous, nucleus_soft
        ),
    )
    return (
        eta_next,
        next_state,
        seed_hard,
        seed_soft,
        nucleus_hard,
        nucleus_soft,
        truncated,
    )
