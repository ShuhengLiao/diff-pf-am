from __future__ import annotations

import ast
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.pf.tasks.stochastic_gradient import (
    evaluate_bspline_hard_target_reachability_2um as diagnostic,
)

EXPECTED_COEFFICIENTS_W = np.asarray(
    [
        598.284272370523,
        605.426579939995,
        590.391296835456,
        613.217142710527,
        571.965177571379,
        700.0,
        0.0,
        128.034822428622,
        86.782857289472,
        109.608703164543,
        94.573420060006,
        101.715727629478,
    ],
    dtype=np.float64,
)


def _hard_target():
    return np.concatenate(
        (
            np.full(67, 600.0, dtype=np.float32),
            np.full(67, 100.0, dtype=np.float32),
        )
    )


def _small_reachability_archive(path):
    tau, knots, basis, greville = diagnostic._build_basis()
    fit = diagnostic.fit_hard_target(_hard_target())
    shape = (2, 1, 3)
    dominant_target = np.asarray([[0, 1, 1], [0, 0, 1]], dtype=np.int32)
    dominant_fit = np.asarray([[1, 1, 0], [1, 0, 0]], dtype=np.int32)
    eta = np.zeros((2, int(np.prod(shape)), 2), dtype=np.float32)
    eta[0, np.arange(6), dominant_target.reshape(-1)] = 1.0
    eta[1, np.arange(6), dominant_fit.reshape(-1)] = 1.0
    diagnostic._atomic_savez(
        path,
        schema_version=np.asarray(diagnostic.SCHEMA_VERSION, dtype=np.int32),
        labels=np.asarray(("Target", "B-spline fit")),
        state_roles=np.asarray(("target", "bspline_fit")),
        eta=eta,
        maximum_temperature=np.asarray(
            (
                np.zeros(6, dtype=np.float32),
                np.full(6, 2.0, dtype=np.float32),
            )
        ),
        colors=np.asarray(((0.2, 0.4, 0.8), (0.9, 0.4, 0.2)), dtype=np.float32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1.0, dtype=np.float64),
        fixed_observation_bbox=np.asarray((0, 2, 0, 3), dtype=np.int32),
        state_seeds=np.asarray((1, 2), dtype=np.int32),
        power_schedules_W=np.stack(
            (_hard_target(), fit["power_fit_W"].astype(np.float32)), axis=0
        ),
        basis_tau=tau,
        knots=knots,
        basis_matrix=basis,
        greville=greville,
        coefficients_W=fit["coefficients_W"],
        power_fit_float64_W=fit["power_fit_W"],
        soft_boundaries=np.zeros(
            (2, *diagnostic.EXPECTED_BOUNDARY_SHAPE), dtype=np.float32
        ),
        baseline_boundary=np.zeros(
            diagnostic.EXPECTED_BOUNDARY_SHAPE, dtype=np.float32
        ),
        S0=np.asarray(diagnostic.EXPECTED_S0, dtype=np.float64),
        C0=np.asarray(diagnostic.EXPECTED_C0, dtype=np.float64),
    )
    return eta


def test_bounded_bspline_fit_matches_reference():
    target = _hard_target()
    assert diagnostic._target_schedule_checks(target) == {
        "shape": True,
        "front_67_bins_600_W": True,
        "back_67_bins_100_W": True,
    }
    fit = diagnostic.fit_hard_target(target)
    np.testing.assert_allclose(
        fit["coefficients_W"], EXPECTED_COEFFICIENTS_W, rtol=0.0, atol=2.0e-9
    )
    assert fit["basis"].shape == (134, 12)
    assert np.min(fit["coefficients_W"]) >= 0.0
    assert np.max(fit["coefficients_W"]) <= 700.0
    assert fit["metrics"]["maximum_absolute_error_bins_1based"] == [67, 68]
    assert fit["metrics"]["coefficient_range_overshoot"] is False
    assert fit["metrics"]["target_plateau_overshoot"] is True
    np.testing.assert_allclose(
        fit["metrics"]["mse_W2"], 2504.120851035908, rtol=0.0, atol=1.0e-9
    )
    np.testing.assert_allclose(
        fit["metrics"]["rmse_W"], 50.041191542926995, rtol=0.0, atol=1.0e-10
    )


def test_native_vgg_loss_uses_frozen_weights_and_scales():
    result = diagnostic.compose_native_vgg_loss(
        diagnostic.EXPECTED_S0,
        diagnostic.EXPECTED_C0,
        diagnostic.EXPECTED_S0,
        diagnostic.EXPECTED_C0,
    )
    assert result == {
        "style_raw": diagnostic.EXPECTED_S0,
        "content_raw": diagnostic.EXPECTED_C0,
        "weighted_style": 0.5,
        "weighted_content": 1.5,
        "weighted_total": 2.0,
    }


def test_archive_round_trip_and_offline_render_do_not_run_forward(
    tmp_path, monkeypatch
):
    archive_path = tmp_path / "states.npz"
    expected_eta = _small_reachability_archive(archive_path)
    states = diagnostic.load_reachability_archive(archive_path)
    assert states["eta"].dtype == expected_eta.dtype
    np.testing.assert_array_equal(states["eta"], expected_eta)

    def forbidden_forward(*args, **kwargs):
        raise AssertionError("offline plotting must not run a hard forward")

    monkeypatch.setattr(diagnostic, "_run_candidate_forward", forbidden_forward)
    figures = diagnostic.render_figures_from_archive(archive_path, tmp_path / "figures")
    assert figures["power"].is_file()
    assert figures["morphology"].is_file()
    assert not list((tmp_path / "figures").glob("*.svg"))
    assert not list((tmp_path / "figures").glob("*.pdf"))
    assert not list((tmp_path / "figures").glob("*.tif*"))

    fields = diagnostic._morphology_fields(
        states["eta"][0], states["maximum_temperature"][0], states
    )
    assert not np.any(fields["melted_xz"])
    assert np.max(fields["boundary_rgba"][..., 3]) > 0.0
    assert np.all(fields["orientation_rgb"] == 1.0)


def test_entrypoint_contains_no_optimizer_or_derivative_path():
    source_path = Path(diagnostic.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported = []
    called_attributes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called_attributes.append(node.func.attr)
    assert not any("backward_solver" in name for name in imported)
    assert "optax" not in imported
    assert not {"grad", "value_and_grad", "vjp", "jvp"}.intersection(
        called_attributes
    )
