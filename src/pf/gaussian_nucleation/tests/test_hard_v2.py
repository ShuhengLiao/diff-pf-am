"""Minimal behavioral contract for simplified continuous hard nucleation."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.event import (
    advance_continuous_event,
    exact_crossing_fraction,
    full_support_q,
    hard_fire_raw,
    implant_nucleus,
    should_resolve_raw,
)
from src.pf.gaussian_nucleation.hard_v2.state import HardNucleationState


class _Stencil(NamedTuple):
    target_cell_indices: jax.Array
    target_valid: jax.Array
    kernel_weights: jax.Array
    orientations: jax.Array


STENCIL = _Stencil(
    target_cell_indices=jnp.asarray(((0, 1),), dtype=jnp.int32),
    target_valid=jnp.asarray(((True, True),)),
    kernel_weights=jnp.asarray(((1.0, 0.5),), dtype=jnp.float32),
    orientations=jnp.asarray((2,), dtype=jnp.int32),
)
G0_K = jnp.asarray(-0.6, dtype=jnp.float32)
G1_K = jnp.asarray(0.4, dtype=jnp.float32)
TAU = jnp.asarray(0.6, dtype=jnp.float32)


def _state(melt_peak_margin_K=1.0, resolved=False, fired=False):
    return HardNucleationState(
        melt_peak_margin_K=jnp.asarray(
            (melt_peak_margin_K,), dtype=jnp.float32
        ),
        resolved=jnp.asarray((resolved,)),
        fired=jnp.asarray((fired,)),
    )


def _identity_integrator(
    eta,
    temperature_previous,
    temperature_next,
    parameters,
    fraction_start,
    fraction_end,
):
    del temperature_previous, temperature_next, parameters
    del fraction_start, fraction_end
    return eta


def _fractional_test_integrator(
    eta,
    temperature_previous,
    temperature_next,
    parameters,
    fraction_start,
    fraction_end,
):
    del temperature_previous, temperature_next, parameters
    start = jnp.asarray(fraction_start, dtype=eta.dtype)
    end = jnp.asarray(fraction_end, dtype=eta.dtype)

    def body(index, values):
        lower = jnp.asarray(index, dtype=eta.dtype) / 4.0
        upper = jnp.asarray(index + 1, dtype=eta.dtype) / 4.0
        segment_start = jnp.maximum(start, lower)
        segment_end = jnp.minimum(end, upper)
        duration = jnp.maximum(segment_end - segment_start, 0.0)

        def advance(current):
            return current + duration * (0.02 + 0.1 * current)

        return jax.lax.cond(duration > 0.0, advance, lambda x: x, values)

    return jax.lax.fori_loop(0, 4, body, eta)


def _advance(eta, state, integrate):
    return advance_continuous_event(
        eta,
        jnp.asarray(0.0, dtype=eta.dtype),
        state,
        jnp.asarray((False,)),
        jnp.asarray(0, dtype=jnp.int32),
        TAU,
        G0_K,
        G1_K,
        jnp.zeros((2,), dtype=eta.dtype),
        jnp.zeros((2,), dtype=eta.dtype),
        integrate,
        None,
        STENCIL,
        q_occ_max=jnp.asarray(0.1, dtype=eta.dtype),
        ac_substeps=4,
    )


def test_empty_crossing_fires_and_implants_correct_orientation():
    eta = jnp.zeros((2, 3), dtype=jnp.float32)
    result = _advance(eta, _state(), _identity_integrator)
    eta_next, fraction, state, blocked, resolved, fired, q_support = result

    np.testing.assert_array_equal(np.asarray(fired), True)
    np.testing.assert_array_equal(np.asarray(resolved), True)
    np.testing.assert_array_equal(np.asarray(state.fired), (True,))
    np.testing.assert_array_equal(np.asarray(state.resolved), (True,))
    np.testing.assert_array_equal(np.asarray(blocked), (False,))
    np.testing.assert_allclose(np.asarray(fraction), 0.6, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(q_support), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        np.asarray(eta_next),
        np.asarray(((0.0, 0.0, 1.0), (0.0, 0.0, 0.5))),
        rtol=0.0,
        atol=0.0,
    )


def test_occupied_crossing_blocks_and_resolves():
    eta = jnp.asarray(((0.4, 0.0, 0.0), (0.0, 0.0, 0.0)))
    result = _advance(eta, _state(), _identity_integrator)
    eta_next, fraction, state, blocked, resolved, fired, q_support = result

    np.testing.assert_array_equal(np.asarray(fired), False)
    np.testing.assert_array_equal(np.asarray(resolved), True)
    np.testing.assert_array_equal(np.asarray(state.fired), (False,))
    np.testing.assert_array_equal(np.asarray(state.resolved), (True,))
    np.testing.assert_array_equal(np.asarray(blocked), (True,))
    np.testing.assert_allclose(np.asarray(eta_next), np.asarray(eta))
    np.testing.assert_allclose(np.asarray(fraction), 0.5, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(q_support), 0.16, rtol=1e-6)


def test_no_event_and_blocked_probe_do_not_pollute_pf_trajectory():
    cases = (
        (
            jnp.zeros((2, 3), dtype=jnp.float32),
            _state(melt_peak_margin_K=-1.0),
        ),
        (
            jnp.asarray(((0.4, 0.0, 0.0), (0.0, 0.0, 0.0))),
            _state(),
        ),
    )
    for eta, state in cases:
        result = _advance(eta, state, _fractional_test_integrator)
        eta_after_event, fraction_after_event = result[:2]
        eta_end = _fractional_test_integrator(
            eta_after_event,
            jnp.zeros((2,)),
            jnp.zeros((2,)),
            None,
            fraction_after_event,
            jnp.asarray(1.0, dtype=eta.dtype),
        )
        eta_direct = _fractional_test_integrator(
            eta,
            jnp.zeros((2,)),
            jnp.zeros((2,)),
            None,
            jnp.asarray(0.0, dtype=eta.dtype),
            jnp.asarray(1.0, dtype=eta.dtype),
        )
        np.testing.assert_allclose(
            np.asarray(eta_end),
            np.asarray(eta_direct),
            rtol=1e-6,
            atol=1e-7,
        )


def test_single_event_matches_manual_continuous_tau_and_implant():
    eta = jnp.zeros((2, 3), dtype=jnp.float32)
    result = _advance(eta, _state(), _fractional_test_integrator)
    eta_after_event, fraction_after_event = result[:2]
    eta_end = _fractional_test_integrator(
        eta_after_event,
        jnp.zeros((2,)),
        jnp.zeros((2,)),
        None,
        fraction_after_event,
        jnp.asarray(1.0, dtype=eta.dtype),
    )

    eta_base = _fractional_test_integrator(
        eta, jnp.zeros((2,)), jnp.zeros((2,)), None, 0.0, 0.5
    )
    eta_probe = _fractional_test_integrator(
        eta_base, jnp.zeros((2,)), jnp.zeros((2,)), None, 0.5, TAU
    )
    eta_manual = implant_nucleus(eta_probe, 0, STENCIL)
    eta_manual = _fractional_test_integrator(
        eta_manual, jnp.zeros((2,)), jnp.zeros((2,)), None, TAU, 1.0
    )

    np.testing.assert_allclose(
        np.asarray(exact_crossing_fraction(G0_K, G1_K)),
        np.asarray(TAU),
        rtol=0.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(eta_end), np.asarray(eta_manual), rtol=1e-6, atol=1e-7
    )


def test_resolved_candidate_cannot_repeat():
    q_support = full_support_q(
        jnp.zeros((2, 3), dtype=jnp.float32), 0, STENCIL
    )
    fire = hard_fire_raw(
        jnp.asarray(1.0),
        G0_K,
        G1_K,
        q_support,
        already_resolved=jnp.asarray(True),
        q_occ_max=jnp.asarray(0.1),
    )
    resolve = should_resolve_raw(
        jnp.asarray(1.0),
        G0_K,
        G1_K,
        already_resolved=jnp.asarray(True),
    )
    np.testing.assert_array_equal(np.asarray(fire), 0.0)
    np.testing.assert_array_equal(np.asarray(resolve), False)

    eta = jnp.zeros((2, 3), dtype=jnp.float32)
    result = _advance(
        eta,
        _state(resolved=True, fired=True),
        _fractional_test_integrator,
    )
    np.testing.assert_array_equal(np.asarray(result[4]), False)
    np.testing.assert_array_equal(np.asarray(result[5]), False)
