"""Contracts for the fixed hard-loss radius profile."""

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_direction_radius_probe_5um import (
    NONZERO_FACTORS,
    PROFILE_FACTORS,
    _descent_direction,
    _q_for_factor,
    _select_radius_verdict,
)


def _row(factor, delta_loss):
    return {
        "radius_factor": float(factor),
        "delta_loss": float(delta_loss),
        "absolute_delta_loss": abs(float(delta_loss)),
        "fired_id_symmetric_difference_count": int(factor != 0.0),
        "blocked_id_symmetric_difference_count": 0,
    }


def test_factor_grid_and_log_q_direction_are_fixed():
    assert PROFILE_FACTORS == (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
    assert NONZERO_FACTORS == (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0)
    direction = _descent_direction((3.0, 4.0))
    np.testing.assert_allclose(direction, (-0.6, -0.8))
    np.testing.assert_allclose(
        _q_for_factor(0.25, direction),
        np.asarray((-0.0009375, -0.00125)),
    )


def test_radius_verdict_prefers_any_positive_descent():
    rows = [_row(factor, 0.1) for factor in PROFILE_FACTORS]
    rows[PROFILE_FACTORS.index(0.0)] = _row(0.0, 0.0)
    rows[PROFILE_FACTORS.index(0.5)] = _row(0.5, -1.0e-4)
    rows[PROFILE_FACTORS.index(1.0)] = _row(1.0, -2.0e-4)
    decision = _select_radius_verdict(rows)
    assert decision["verdict"] == "event-time-direction-usable"
    assert decision["first_positive_descent"]["radius_factor"] == 0.5
    assert decision["best_descent_or_tested_point"]["radius_factor"] == 1.0


def test_radius_verdict_distinguishes_wrong_direction_and_barrier():
    wrong = [_row(factor, 0.1) for factor in PROFILE_FACTORS]
    wrong[PROFILE_FACTORS.index(0.0)] = _row(0.0, 0.0)
    wrong[PROFILE_FACTORS.index(-0.25)] = _row(-0.25, -1.0e-12)
    assert (
        _select_radius_verdict(wrong)["verdict"]
        == "event-time-direction-wrong"
    )

    barrier = [_row(factor, 0.1) for factor in PROFILE_FACTORS]
    barrier[PROFILE_FACTORS.index(0.0)] = _row(0.0, 0.0)
    barrier[PROFILE_FACTORS.index(0.25)] = _row(0.25, 0.0)
    assert _select_radius_verdict(barrier)["verdict"] == "finite-radius-barrier"
