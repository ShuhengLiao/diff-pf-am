"""Focused bookkeeping contracts for the 50-step event-time Adam Recover."""

import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_adam_recover_50step_5um import (
    ADAM_OPPORTUNITY_CAPACITY,
    N_UPDATES,
    TARGET_Q,
    _distance_to_target,
    _history_row,
    _last_ten_trajectory,
    _maximum_observed_opportunities,
    _updated_best,
    _validate_complete_history,
)


def _record(loss, q=(0.0, 0.0)):
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray((250.0, 500.0), dtype=np.float64),
        "loss": float(loss),
        "fired_count": 12,
        "blocked_count": 3,
        "maximum_opportunities": 8,
        "distance_to_target": _distance_to_target(q),
    }


def _final_record(loss):
    record = _record(loss)
    record["maximum_opportunities"] = None
    return record


def test_fixed_update_count_and_strict_best_tracking():
    assert N_UPDATES == 50
    assert ADAM_OPPORTUNITY_CAPACITY == 16
    best, refreshed = _updated_best(None, _record(1.0), 0)
    assert refreshed
    unchanged, refreshed = _updated_best(best, _record(1.0), 1)
    assert not refreshed
    assert unchanged == best
    improved, refreshed = _updated_best(best, _record(0.9), 2)
    assert refreshed
    assert improved["update"] == 2
    assert improved["loss"] == 0.9


def test_distance_to_target_is_zero_at_frozen_target():
    assert _distance_to_target(TARGET_Q) == pytest.approx(0.0)


def test_complete_history_has_51_states_and_empty_final_gradient():
    best = {"loss": 1.0, "update": 0}
    rows = []
    for update in range(N_UPDATES):
        rows.append(
            _history_row(
                update,
                _record(1.0 + update),
                best,
                np.asarray((0.1, -0.2)),
                2.0,
            )
        )
    rows.append(_history_row(N_UPDATES, _final_record(2.0), best, None, None))
    _validate_complete_history(rows)
    assert len(rows) == 51
    assert rows[-1]["gradient_qP"] == ""
    assert rows[-1]["gradient_qv"] == ""
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""
    assert rows[-1]["maximum_opportunities"] == ""


def test_complete_history_rejects_missing_state_or_final_gradient():
    best = {"loss": 1.0, "update": 0}
    rows = [
        _history_row(
            update,
            _record(1.0),
            best,
            np.asarray((0.1, -0.2)),
            1.0,
        )
        for update in range(N_UPDATES)
    ]
    with pytest.raises(RuntimeError, match="51 Adam states"):
        _validate_complete_history(rows)
    rows.append(
        _history_row(
            N_UPDATES,
            _record(1.0),
            best,
            np.asarray((0.1, -0.2)),
            1.0,
        )
    )
    with pytest.raises(RuntimeError, match="must not contain gradient"):
        _validate_complete_history(rows)


def test_last_ten_trajectory_returns_updates_41_through_50():
    rows = [
        {
            "update": update,
            "hard_total_loss": 1.0 - 0.001 * update,
            "best_so_far_loss": 1.0 - 0.001 * update,
            "maximum_opportunities": 7 + (update % 3),
            "distance_to_target": 0.5,
        }
        for update in range(N_UPDATES + 1)
    ]
    selected = _last_ten_trajectory(rows)
    assert [row["update"] for row in selected] == list(range(41, 51))
    assert _maximum_observed_opportunities(rows) == 9
