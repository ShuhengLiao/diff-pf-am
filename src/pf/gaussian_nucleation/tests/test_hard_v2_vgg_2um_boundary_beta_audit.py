"""Focused contracts for the 2 um soft-boundary beta audit."""

import json

import numpy as np
import pytest

from src.pf.ss316l_design.roi_vgg_design import BOUNDARY_BETA
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_2um_boundary_beta_audit import (
    BETAS,
    FLOAT32_TINY,
    PROBE_EPS_Q,
    PROBE_FACTORS,
    _load_cache,
    _save_cache,
    beta_numeric_candidate,
    hard_probe_points,
    largest_numeric_beta,
    probe_verdict,
    terminal_gradient_is_normal,
)


def _row(beta, *, normal=True, finite=True, loss_gate=True):
    return {
        "beta": float(beta),
        "terminal_gradient_normal_float32": bool(normal),
        "terminal_gradient_finite": bool(finite),
        "vgg_loss_gate": bool(loss_gate),
    }


def test_frozen_beta_grid_and_default_renderer_beta():
    assert BETAS == (100.0, 50.0, 25.0, 10.0)
    assert BOUNDARY_BETA == 100.0


def test_normal_float32_gate_rejects_subnormal_and_nonfinite_values():
    assert not terminal_gradient_is_normal(0.0)
    assert not terminal_gradient_is_normal(FLOAT32_TINY)
    assert terminal_gradient_is_normal(np.nextafter(FLOAT32_TINY, np.inf))
    assert not terminal_gradient_is_normal(np.inf)
    assert not terminal_gradient_is_normal(1.0, finite=False)


def test_largest_numeric_beta_uses_all_three_gates():
    rows = [
        _row(100.0, normal=False),
        _row(50.0, loss_gate=False),
        _row(25.0),
        _row(10.0),
    ]
    assert not beta_numeric_candidate(rows[0])
    assert largest_numeric_beta(rows) == 25.0
    assert largest_numeric_beta([_row(10.0, finite=False)]) is None


def test_hard_probe_grid_has_fixed_radius_and_descent_direction():
    points = hard_probe_points(np.asarray((3.0, 4.0)))
    assert [point["factor"] for point in points] == list(PROBE_FACTORS)
    for point, factor in zip(points, PROBE_FACTORS):
        np.testing.assert_allclose(
            point["q"], factor * PROBE_EPS_Q * np.asarray((-0.6, -0.8))
        )
    with pytest.raises(ValueError, match="normal float32"):
        hard_probe_points(np.asarray((0.0, 0.0)))


def test_probe_verdict_requires_strict_valid_descent():
    assert probe_verdict([{"software_valid": True, "delta_vgg_loss": 0.0}]) == (
        "q-gradient-restored-no-hard-descent"
    )
    assert probe_verdict([{"software_valid": False, "delta_vgg_loss": -1.0}]) == (
        "q-gradient-restored-no-hard-descent"
    )
    assert probe_verdict([{"software_valid": True, "delta_vgg_loss": -1.0e-12}]) == (
        "2um-vgg-gradient-rescued"
    )


def test_nonpickle_endpoint_cache_validates_configuration(tmp_path):
    configuration = {"resolution": "2um", "n_steps": 14167}
    path = tmp_path / "endpoints.npz"
    _save_cache(
        path,
        configuration=configuration,
        initial_eta=np.ones((2, 3), dtype=np.float32),
        target_eta=np.zeros((2, 3), dtype=np.float32),
        fixed_roi=np.asarray([[True, False]]),
        bounding_box=(0, 1, 0, 2),
    )
    restored = _load_cache(path, configuration)
    np.testing.assert_array_equal(restored["initial_eta"], 1.0)
    assert restored["bounding_box"] == (0, 1, 0, 2)
    with pytest.raises(RuntimeError, match="configuration mismatch"):
        _load_cache(path, {"resolution": "5um"})
    with np.load(path, allow_pickle=False) as stored:
        assert json.loads(str(stored["configuration_json"])) == configuration
