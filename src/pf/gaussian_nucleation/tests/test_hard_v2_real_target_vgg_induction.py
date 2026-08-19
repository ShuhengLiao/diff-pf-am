"""Focused contracts for the hard-V2 real-target VGG induction POC."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    CAPACITY,
    INITIAL_PROCESS,
    MELT_GUARD_ZERO_TOLERANCE,
    N_UPDATES,
    _history_row,
    common_fixed_roi,
    half_morphology_fractions,
    melt_guard_from_boundary_maximum,
    process_from_q,
    split_roi_halves,
    updated_best,
    validate_complete_history,
)


def _record(loss=1.0, guard=0.0, software_valid=True):
    return {
        "q": np.asarray((0.0, 0.0)),
        "process": np.asarray(INITIAL_PROCESS),
        "total_loss": float(loss + guard),
        "vgg_loss": float(loss),
        "melt_guard": float(guard),
        "gradient": np.asarray((0.1, -0.2)),
        "gradient_runtime_seconds": 1.0,
        "fired_count": 12,
        "blocked_count": 3,
        "maximum_opportunities": 8,
        "software_valid": bool(software_valid),
        "melt_length_um": 10.0,
        "melt_width_um": 20.0,
        "melt_depth_um": 30.0,
        "through_thickness": False,
        "first_half_equiaxed_fraction": 0.2,
        "first_half_columnar_fraction": 0.8,
        "second_half_equiaxed_fraction": 0.6,
        "second_half_columnar_fraction": 0.4,
    }


def test_frozen_capacity_updates_and_log_process_mapping():
    assert CAPACITY == 16
    assert N_UPDATES == 20
    np.testing.assert_allclose(process_from_q(jnp.zeros(2)), INITIAL_PROCESS)
    q = jnp.log(jnp.asarray((0.5, 2.0)))
    np.testing.assert_allclose(process_from_q(q), (155.0, 1400.0), rtol=1e-6)


def test_common_roi_requires_all_four_track_conditions():
    initial_melted = np.asarray([[1, 1, 0], [1, 1, 1]], dtype=bool)
    initial_solid = np.asarray([[1, 1, 1], [1, 0, 1]], dtype=bool)
    target_melted = np.asarray([[1, 0, 1], [1, 1, 1]], dtype=bool)
    target_solid = np.asarray([[1, 1, 1], [1, 1, 0]], dtype=bool)
    roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    np.testing.assert_array_equal(
        roi, np.asarray([[1, 0, 0], [1, 0, 0]], dtype=bool)
    )
    with pytest.raises(ValueError, match="empty"):
        common_fixed_roi(
            np.zeros((2, 2), dtype=bool),
            np.ones((2, 2), dtype=bool),
            np.ones((2, 2), dtype=bool),
            np.ones((2, 2), dtype=bool),
        )


def test_soft_boundary_requires_two_roi_cells_and_has_no_roi_outline():
    ids = jnp.asarray([[0, 1], [0, 1]], dtype=jnp.int32)
    eta = jax.nn.one_hot(ids, 2, dtype=jnp.float32)
    full = np.asarray(
        roi_soft_boundary(eta, jnp.ones((2, 2)), (0, 2, 0, 2))
    )
    one_sided = np.asarray(
        roi_soft_boundary(
            eta,
            jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
            (0, 2, 0, 2),
        )
    )
    assert np.max(full) > 0.9
    np.testing.assert_array_equal(one_sided, np.zeros_like(one_sided))


def test_melt_guard_zero_below_liquidus_and_positive_above():
    below = jnp.asarray((1600.0, 1723.0))
    above = jnp.asarray((1723.0, 1733.0))
    assert float(melt_guard_from_boundary_maximum(below)) == 0.0
    assert float(melt_guard_from_boundary_maximum(above)) == pytest.approx(5.0)
    gradient = jax.grad(
        lambda temperature: melt_guard_from_boundary_maximum(
            jnp.asarray((1723.0, temperature))
        )
    )(jnp.asarray(1733.0))
    assert np.isfinite(float(gradient))
    assert float(gradient) > 0.0


def test_roi_halves_and_monitor_fractions_use_only_track_solid_cells():
    roi = np.ones((2, 4), dtype=bool)
    first, second, midpoint = split_roi_halves(roi, (0, 2, 0, 4))
    assert midpoint == 2
    np.testing.assert_array_equal(first, [[1, 1, 0, 0], [1, 1, 0, 0]])
    np.testing.assert_array_equal(second, [[0, 0, 1, 1], [0, 0, 1, 1]])
    track = np.asarray([[1, 1, 1, 1], [1, 0, 0, 1]], dtype=bool)
    equiaxed = np.asarray([[1, 0, 1, 1], [0, 0, 0, 0]], dtype=bool)
    columnar = track & ~equiaxed
    result = half_morphology_fractions(
        equiaxed, columnar, track, first, second
    )
    assert result["first_half_track_solid_cells"] == 3
    assert result["first_half_equiaxed_fraction"] == pytest.approx(1.0 / 3.0)
    assert result["first_half_columnar_fraction"] == pytest.approx(2.0 / 3.0)
    assert result["second_half_track_solid_cells"] == 3
    assert result["second_half_equiaxed_fraction"] == pytest.approx(2.0 / 3.0)
    assert result["second_half_columnar_fraction"] == pytest.approx(1.0 / 3.0)


def test_best_selection_requires_valid_guard_zero_and_strict_improvement():
    best, refreshed = updated_best(None, _record(loss=1.0), 0)
    assert refreshed
    unchanged, refreshed = updated_best(best, _record(loss=1.0), 1)
    assert not refreshed
    assert unchanged == best
    unchanged, refreshed = updated_best(
        best,
        _record(loss=0.5, guard=2.0 * MELT_GUARD_ZERO_TOLERANCE),
        2,
    )
    assert not refreshed
    assert unchanged == best
    improved, refreshed = updated_best(best, _record(loss=0.8), 3)
    assert refreshed
    assert improved["update"] == 3


def test_complete_history_has_20_gradients_and_empty_final_fields():
    best, _ = updated_best(None, _record(), 0)
    rows = [_history_row(update, _record(), best) for update in range(N_UPDATES)]
    final_record = _record()
    final_record["gradient"] = None
    final_record["gradient_runtime_seconds"] = None
    rows.append(_history_row(N_UPDATES, final_record, best))
    validate_complete_history(rows)
    assert len(rows) == 21
    assert rows[-1]["gradient_qP"] == ""
    assert rows[-1]["gradient_qv"] == ""
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""

    rows[-1]["gradient_qP"] = 0.1
    with pytest.raises(RuntimeError, match="must not contain gradient"):
        validate_complete_history(rows)
