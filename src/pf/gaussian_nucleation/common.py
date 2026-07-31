"""Shared Gaussian threshold event lifecycle."""
import itertools

import jax
import jax.numpy as np

from src.pf.gaussian_nucleation.bank import critical_undercooling
from src.pf.gaussian_nucleation.state import (
    GaussianHardLifecycleState,
    GaussianSoftLifecycleState,
)


CUBE27_OFFSETS = tuple(itertools.product((-1, 0, 1), repeat=3))
CONFLICT_OFFSETS = tuple(sorted({
    tuple(left[axis] - right[axis] for axis in range(3))
    for left in CUBE27_OFFSETS
    for right in CUBE27_OFFSETS
}))


def shift_no_wrap(values, offset, fill_value, radius=2):
    dz, dy, dx = offset
    nz, ny, nx = values.shape[:3]
    padding = ((radius, radius),) * 3 + ((0, 0),) * (values.ndim - 3)
    padded = np.pad(values, padding, constant_values=fill_value)
    trailing = (slice(None),) * (values.ndim - 3)
    return padded[
        (
            slice(radius - dz, radius - dz + nz),
            slice(radius - dy, radius - dy + ny),
            slice(radius - dx, radius - dx + nx),
        )
        + trailing
    ]


def straight_through(hard_value, soft_value):
    return soft_value + jax.lax.stop_gradient(hard_value - soft_value)


def smooth_or(previous, current):
    return 1.0 - (1.0 - previous) * (1.0 - current)


def initialize_lifecycle(initial_eta):
    cells = initial_eta.shape[0]
    false = np.zeros((cells,), dtype=bool)
    zeros = np.zeros((cells,), dtype=initial_eta.dtype)
    return (
        GaussianHardLifecycleState(false, false, false),
        GaussianSoftLifecycleState(zeros, zeros),
    )


def gaussian_event_step(
    eta_ac,
    temperature_previous,
    temperature,
    hard_state,
    soft_state,
    bank,
    config,
):
    """Advance the common arm/activate/capture lifecycle by one PF step."""
    nc = config.nucleation
    temperature_previous = np.reshape(temperature_previous, (-1,))
    temperature = np.reshape(temperature, (-1,))
    q = np.sum(eta_ac**2, axis=1)
    sites = bank.site_mask

    molten_hard = (
        sites
        & (temperature > nc.liquidus_temperature)
        & (q < nc.q_arm_max)
    )
    armed_hard = hard_state.armed | molten_hard
    available_before = sites & armed_hard & (~hard_state.activated) & (~hard_state.captured)
    cooling_hard = temperature < temperature_previous
    candidate_hard = (
        available_before
        & cooling_hard
        & (q < nc.q_nucleation_max)
    )
    undercooling = nc.liquidus_temperature - temperature
    threshold = critical_undercooling(bank, config)
    event_hard = candidate_hard & (undercooling >= threshold)
    captured_now = (
        sites
        & armed_hard
        & (~hard_state.activated)
        & (~hard_state.captured)
        & (~event_hard)
        & (q >= nc.q_capture_min)
    )

    arm_instant_soft = (
        sites.astype(eta_ac.dtype)
        * jax.nn.sigmoid(
            (temperature - nc.liquidus_temperature) / nc.activation_tau
        )
        * jax.nn.sigmoid((nc.q_arm_max - q) / nc.tau_q)
    )
    armed_soft = np.maximum(soft_state.armed_occupancy, arm_instant_soft)
    cooling_soft = jax.nn.sigmoid(
        (temperature_previous - temperature) / nc.activation_tau
    )
    liquid_soft = jax.nn.sigmoid((nc.q_nucleation_max - q) / nc.tau_q)
    threshold_soft = jax.nn.sigmoid(
        (undercooling - threshold) / nc.activation_tau
    )
    target_soft = (
        armed_soft
        * armed_hard.astype(eta_ac.dtype)
        * available_before.astype(eta_ac.dtype)
        * cooling_soft
        * liquid_soft
        * threshold_soft
    )
    activation_soft = np.maximum(soft_state.activation_prev, target_soft)
    event_soft = np.maximum(activation_soft - soft_state.activation_prev, 0.0)

    hard_next = GaussianHardLifecycleState(
        armed=armed_hard,
        activated=hard_state.activated | event_hard,
        captured=hard_state.captured | captured_now,
    )
    soft_next = GaussianSoftLifecycleState(
        armed_occupancy=armed_soft,
        activation_prev=activation_soft,
    )
    return (
        hard_next,
        soft_next,
        q,
        candidate_hard,
        event_hard,
        event_soft,
        captured_now,
    )
