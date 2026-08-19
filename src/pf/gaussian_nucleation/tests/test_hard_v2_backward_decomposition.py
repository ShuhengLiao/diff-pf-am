"""Small contracts for the V2-2B topology audit and verdict."""

from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_decomposition_5um import (
    _event_topology_record,
    _select_verdict,
)


def _result(fired, blocked, step, fraction):
    return {
        "state": SimpleNamespace(fired=np.asarray(fired, dtype=bool)),
        "blocked": np.asarray(blocked, dtype=bool),
        "resolution_step": np.asarray(step, dtype=np.int32),
        "resolution_fraction": np.asarray(fraction, dtype=np.float32),
    }


def test_topology_record_separates_identity_and_common_event_time_changes():
    center = _result(
        fired=(True, True, False),
        blocked=(False, False, True),
        step=(2, 4, 3),
        fraction=(0.25, 0.75, 0.5),
    )
    perturbed = _result(
        fired=(True, False, True),
        blocked=(False, True, False),
        step=(2, 4, 3),
        fraction=(0.5, 0.75, 0.5),
    )
    record = _event_topology_record(center, perturbed)
    assert record["fired_id_symmetric_difference_count"] == 2
    assert record["blocked_id_symmetric_difference_count"] == 2
    assert record["common_fired_count"] == 1
    assert record["common_fired_median_signed_event_time_shift_steps"] == 0.25
    assert record["identity_changed"]


def test_verdict_prioritizes_full_fd_validity_then_time_then_topology():
    assert (
        _select_verdict(
            delta_loss_full=0.0,
            cosine_time_vs_full=1.0,
            delta_loss_time=-1.0,
            topology_changed=True,
        )
        == "full-FD-reference-invalid"
    )
    assert (
        _select_verdict(
            delta_loss_full=-1.0,
            cosine_time_vs_full=0.9,
            delta_loss_time=-1.0,
            topology_changed=True,
        )
        == "event-time-only"
    )
    assert (
        _select_verdict(
            delta_loss_full=-1.0,
            cosine_time_vs_full=0.5,
            delta_loss_time=1.0,
            topology_changed=True,
        )
        == "topology-correction-needed"
    )
