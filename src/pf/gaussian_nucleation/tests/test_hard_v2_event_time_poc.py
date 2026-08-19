"""Small contracts for repeated event-time hard-forward step selection."""

import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    MAX_ACCEPTED_UPDATES,
    STEP_FACTORS,
    _candidate_q,
    _gradient_runtime_summary,
    _quantitative_status,
    _select_candidate,
    _strictly_accept,
    _validate_accepted_losses,
)


def test_fixed_radius_grid_and_candidate_direction():
    assert STEP_FACTORS == (0.25, 0.5, 1.0, 2.0)
    q = _candidate_q((0.1, -0.2), (3.0, 4.0), 0.5)
    np.testing.assert_allclose(q, (0.098125, -0.2025))


def test_candidate_selection_uses_loss_then_smaller_radius():
    candidates = [
        {"radius_factor": 0.25, "loss": 2.0},
        {"radius_factor": 0.5, "loss": 1.0},
        {"radius_factor": 1.0, "loss": 1.0},
        {"radius_factor": 2.0, "loss": 3.0},
    ]
    assert _select_candidate(candidates)["radius_factor"] == 0.5


def test_accept_is_strict_and_zero_is_a_stall():
    assert _strictly_accept(1.0, 0.999)
    assert not _strictly_accept(1.0, 1.0)
    assert not _strictly_accept(1.0, 1.001)


def test_update_cap_status_and_strong_pass_gate():
    assert _quantitative_status(2, 1.0, 0.5) == "fail-stall"
    assert _quantitative_status(3, 1.0, 0.99) == "pass-candidate"
    assert (
        _quantitative_status(MAX_ACCEPTED_UPDATES, 1.0, 0.9000001)
        == "pass-candidate"
    )
    assert (
        _quantitative_status(MAX_ACCEPTED_UPDATES, 1.0, 0.9)
        == "strong-pass-candidate"
    )


def test_accepted_history_is_strictly_monotone_and_capped():
    _validate_accepted_losses((1.0, 0.9, 0.8))
    with pytest.raises(ValueError, match="strictly decreasing"):
        _validate_accepted_losses((1.0, 0.9, 0.9))
    with pytest.raises(ValueError, match="15-update cap"):
        _validate_accepted_losses(np.linspace(1.0, 0.0, MAX_ACCEPTED_UPDATES + 2))


def test_gradient_runtime_summary_records_median_min_and_max():
    assert _gradient_runtime_summary((4.0, 2.0, 3.0)) == {
        "gradient_runtime_median_seconds": 3.0,
        "gradient_runtime_min_seconds": 2.0,
        "gradient_runtime_max_seconds": 4.0,
    }
