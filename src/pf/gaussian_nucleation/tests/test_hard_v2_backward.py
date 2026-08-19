"""Three local contracts for hard-V2 ST and local-FD backward rules."""

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward import (
    LOCAL_FD_EPS,
    embed_hypothetical_event,
    hard_fire_from_local_input,
    hard_fire_local_fd_amplitude,
    hard_fire_st_amplitude,
)
from src.pf.gaussian_nucleation.hard_v2.event import (
    exact_crossing_fraction,
    should_resolve_raw,
)


Q_OCC_MAX = jnp.asarray(0.1, dtype=jnp.float32)
UNRESOLVED = jnp.asarray(False)


def _gradients(x):
    st = jax.grad(
        lambda values: hard_fire_st_amplitude(
            values, UNRESOLVED, Q_OCC_MAX
        )
    )(x)
    local_fd = jax.grad(
        lambda values: hard_fire_local_fd_amplitude(
            values,
            UNRESOLVED,
            Q_OCC_MAX,
            jnp.asarray(LOCAL_FD_EPS, dtype=values.dtype),
        )
    )(x)
    return np.asarray(st), np.asarray(local_fd)


def test_exact_fire_has_finite_backward_and_differentiable_tau():
    x = jnp.asarray((0.5, -0.5, 0.5, 0.05), dtype=jnp.float32)
    st, local_fd = _gradients(x)
    np.testing.assert_array_equal(
        np.asarray(hard_fire_from_local_input(x, UNRESOLVED, Q_OCC_MAX)),
        1.0,
    )
    assert np.all(np.isfinite(st)) and np.linalg.norm(st) > 0.0
    assert np.all(np.isfinite(local_fd)) and np.linalg.norm(local_fd) > 0.0

    tau_gradient = jax.grad(
        lambda margins: exact_crossing_fraction(margins[0], margins[1])
    )(x[1:3])
    assert np.all(np.isfinite(np.asarray(tau_gradient)))
    assert np.all(np.asarray(tau_gradient) != 0.0)

    eta_base = jnp.asarray((0.1, 0.2), dtype=jnp.float32)
    eta_hypothetical = jnp.asarray((0.7, 0.8), dtype=jnp.float32)
    eta_after, fraction_after = embed_hypothetical_event(
        eta_base, eta_hypothetical, 0.5, 0.6, 1.0
    )
    np.testing.assert_allclose(np.asarray(eta_after), eta_hypothetical)
    np.testing.assert_allclose(np.asarray(fraction_after), 0.6)


def test_near_threshold_event_appearance_has_signal_without_primal_fire():
    x = jnp.asarray((-0.5, -0.5, 0.5, 0.05), dtype=jnp.float32)
    st, local_fd = _gradients(x)
    np.testing.assert_array_equal(
        np.asarray(hard_fire_from_local_input(x, UNRESOLVED, Q_OCC_MAX)),
        0.0,
    )
    plus = x.at[0].add(1.0)
    minus = x.at[0].add(-1.0)
    np.testing.assert_array_equal(
        np.asarray(hard_fire_from_local_input(plus, UNRESOLVED, Q_OCC_MAX)),
        1.0,
    )
    np.testing.assert_array_equal(
        np.asarray(hard_fire_from_local_input(minus, UNRESOLVED, Q_OCC_MAX)),
        0.0,
    )
    assert np.linalg.norm(st) > 0.0
    assert local_fd[0] > 0.0

    eta_base = jnp.asarray((0.1, 0.2), dtype=jnp.float32)
    eta_after, fraction_after = embed_hypothetical_event(
        eta_base,
        jnp.asarray((0.7, 0.8), dtype=jnp.float32),
        0.5,
        0.6,
        0.0,
    )
    np.testing.assert_array_equal(np.asarray(eta_after), np.asarray(eta_base))
    np.testing.assert_array_equal(np.asarray(fraction_after), 0.5)


def test_near_occupancy_boundary_block_has_both_backward_signals():
    x = jnp.asarray((0.5, -0.5, 0.5, 0.105), dtype=jnp.float32)
    st, local_fd = _gradients(x)
    np.testing.assert_array_equal(
        np.asarray(hard_fire_from_local_input(x, UNRESOLVED, Q_OCC_MAX)),
        0.0,
    )
    np.testing.assert_array_equal(
        np.asarray(
            should_resolve_raw(
                x[0], x[1], x[2], already_resolved=UNRESOLVED
            )
        ),
        True,
    )
    assert np.all(np.isfinite(st)) and st[3] != 0.0
    assert np.all(np.isfinite(local_fd)) and local_fd[3] < 0.0
