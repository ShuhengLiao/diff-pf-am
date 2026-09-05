"""Small nonphysical tests for the independent first-step diagnostic."""

import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient.diagnose_normalized_bspline_first_step_2um import (
    contractions,
    event_changes,
    save_arrays,
    scaled_point,
)


def test_power_scaling_uses_curve_not_control_norm():
    basis = np.array([[1, 0], [0.25, 0.75], [0, 1]], dtype=np.float32)
    power = lambda q: 700 * (basis @ q)
    q0 = np.array([190 / 700, 190 / 700], np.float32)
    for radius in (7.0, -7.0, 0.7, -0.7):
        point = scaled_point(q0, np.array([0.4, -0.1]), radius, power)
        delta = power(point) - power(q0)
        np.testing.assert_allclose(np.max(np.abs(delta)), abs(radius), atol=3e-5)
        assert np.sign(delta[0]) == np.sign(radius)
        assert point.dtype == np.float32
    with pytest.raises(ValueError, match="projection"):
        scaled_point(q0, np.array([1.0, 0.0]), 700, power)


def test_event_counts_do_not_establish_same_branch():
    center = {"resolved": np.array([True, True, False]),
              "fired": np.array([True, False, False]),
              "blocked": np.array([False, True, False]),
              "resolution_step": np.array([1, 1, -1], np.int32),
              "resolution_fraction": np.array([0.2, 0.3, np.nan], np.float32)}
    point = {k: v.copy() for k, v in center.items()}
    assert event_changes(center, point)["same_recorded_event_branch"]
    point["fired"] = np.array([False, True, False])
    assert point["fired"].sum() == center["fired"].sum()
    assert event_changes(center, point)["fired_id_changes"] == 2
    point = {k: v.copy() for k, v in center.items()}
    point["resolution_fraction"][:2] = [0.4, 0.1]
    diff = event_changes(center, point)
    assert diff["common_event_order_positions_changed"] == 2
    assert diff["substep_interval_changes"] == 2
    assert not diff["same_recorded_event_branch"]


def test_finite_response_residuals_telescope():
    values = contractions(np.array([0.1]), np.array([-2.0]),
                          np.array([0.3, -0.2]), np.array([0.4, 0.7]),
                          np.array([0.2]), np.array([0.5]), 0.04)
    assert values["predicted_delta_loss"] == pytest.approx(-0.2)
    assert values["eta_linear_delta"] == pytest.approx(-0.02)
    assert values["boundary_linear_delta"] == pytest.approx(0.1)
    residual = sum(values[k] for k in ("physics_residual", "boundary_residual", "vgg_residual"))
    assert residual == pytest.approx(values["actual_delta_loss"] - values["predicted_delta_loss"])


def test_small_archive_preserves_dtype_and_unresolved_nan(tmp_path):
    arrays = {"eta_xz": np.ones((2, 3, 4), np.float32),
              "resolution_step": np.array([2, -1], np.int32),
              "resolution_fraction": np.array([0.3, np.nan], np.float32),
              "resolved": np.array([True, False]),
              "role": np.array("u0")}
    path = tmp_path / "state.npz"
    save_arrays(path, arrays)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["eta_xz"].dtype == np.float32
        assert archive["resolution_step"].dtype == np.int32
        assert np.isnan(archive["resolution_fraction"][1])
