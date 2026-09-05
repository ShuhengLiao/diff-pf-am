"""Nonphysical correctness checks for the fixed ten-update experiment."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient import (
    diagnose_bspline_loss_geometry_first_step_2um as geometry,
    run_bspline_vgg_robustness_10step_2um as runner,
    run_normalized_bspline_roi_design_50step_2um as normalized,
)


def test_checkpoint_restores_moments_and_next_projected_adam_update(tmp_path):
    optimizer = optax.adam(0.01, b1=0.9, b2=0.999, eps=1e-8)
    q = jnp.asarray([0.002, 0.998] * 6, jnp.float32)
    gradient = jnp.asarray([1.0, -2.0] * 6, jnp.float32)
    delta, state = optimizer.update(gradient, optimizer.init(q), q)
    q = jnp.clip(optax.apply_updates(q, delta), 0, 1)
    path = tmp_path / "checkpoint.npz"
    normalized._save_checkpoint(path, q, state, 1, 2.0)
    saved = geometry.read_arrays(path)
    assert saved["schema_version"] == 2
    for field in ("q", "adam_mu", "adam_nu"):
        assert saved[field].shape == (12,) and saved[field].dtype == np.float32
    restored_q = jnp.asarray(saved["q"])
    template = optimizer.init(restored_q)
    restored = (template[0]._replace(count=jnp.asarray(saved["adam_count"]),
                                    mu=jnp.asarray(saved["adam_mu"]), nu=jnp.asarray(saved["adam_nu"])), *template[1:])
    next_gradient = gradient[::-1] * 0.4
    fresh_delta, fresh_state = optimizer.update(next_gradient, state, q)
    restored_delta, restored_state = optimizer.update(next_gradient, restored, restored_q)
    for expected, actual in zip(jax.tree_util.tree_leaves((fresh_delta, fresh_state)),
                                jax.tree_util.tree_leaves((restored_delta, restored_state)), strict=True):
        np.testing.assert_array_equal(expected, actual)
        assert expected.dtype == actual.dtype
    np.testing.assert_array_equal(jnp.clip(q + fresh_delta, 0, 1), jnp.clip(restored_q + restored_delta, 0, 1))


def test_morphology_archive_uses_explicit_final_update_and_preserves_dtype(tmp_path):
    shape = (1, 2, 3)
    experiment = {"shape": shape, "best_update": 3,
                  "problem": {"config": SimpleNamespace(spacing=(.002,) * 3,
                                   nucleation=SimpleNamespace(liquidus_temperature=1723.)), "xz_index": 0},
                  "target": {"P_active": np.full(134, 100, np.float32), "colors": np.ones((2, 3), np.float32), "sha256": "b" * 64},
                  "baseline": {"sha256": "c" * 64}, "normalizers": {"sha256": "d" * 64}, "candidate_sha256": "a" * 64,
                  "basis_tau_host": np.linspace(0, 1, 134), "basis_host": np.ones((134, 12)) / 12,
                  "knots_host": np.linspace(0, 1, 16), "greville_host": np.linspace(0, 1, 12)}
    state = {"eta": np.ones((6, 2), np.float32), "maximum_temperature": np.full(6, 1700, np.float32)}
    panels = [(role.title(), role, state) for role in ("initial", "best", "final", "target")]
    qs = np.full((3, 12), 190 / 700, np.float32)
    for final_update in (10, 50):
        path = tmp_path / f"archive_{final_update}.npz"
        kwargs = {} if final_update == 50 else {"final_update": final_update}
        normalized.save_morphology_archive(path, experiment, panels, qs, **kwargs)
        loaded = normalized.load_morphology_archive(path)
        np.testing.assert_array_equal(loaded["candidate_updates"], [0, 3, final_update])
        for key in ("eta", "maximum_temperature", "candidate_q", "power_schedules_W"):
            assert loaded[key].dtype == np.float32
        np.testing.assert_array_equal(loaded["eta"], np.stack([state["eta"]] * 4))


def test_endpoint_forward_deduplication_never_repeats_u0():
    assert runner.endpoint_updates(0) == (10,)
    assert runner.endpoint_updates(10) == (10,)
    assert runner.endpoint_updates(3) == (3, 10)


def test_startup_checks_physics_independently_of_changed_vgg_loss():
    eta = np.full((50, 260, 2), 0.5, np.float32)
    reference = {"eta_xz": eta, "q": np.full(12, 190 / 700, np.float32),
                 "power_W": np.full(134, 190, np.float32), "fired": np.array([True, False]),
                 "blocked": np.array([False, True]), "maximum_temperature_xz": np.full((50, 260), 1700, np.float32)}
    score = {"total": 0.25, "style": 2.0, "content": 3.0}
    state = {k: np.array(v, copy=True) for k, v in reference.items() if k != "eta_xz"}
    state.update(boundary=runner.boundary_from_xz(eta, (0, 50, 4, 253), 10),
                 total_loss=np.asarray(0.25, np.float32), style_raw=np.asarray(2, np.float32), content_raw=np.asarray(3, np.float32))
    runner.validate_small_state(state, (2,))
    assert runner.startup_gate(state, reference, score, (0, 50, 4, 253), 10)["passed"]
    state["boundary"] = state["boundary"].copy()
    state["boundary"][0, 0] += .01
    assert not runner.startup_gate(state, reference, score, (0, 50, 4, 253), 10)["passed"]
    state["boundary"] = runner.boundary_from_xz(eta, (0, 50, 4, 253), 10)
    state["fired"][0] = False
    assert not runner.startup_gate(state, reference, score, (0, 50, 4, 253), 10)["passed"]
    state["q"] = state["q"].astype(np.float64)
    with pytest.raises(RuntimeError, match="invalid saved state field q"):
        runner.validate_small_state(state, (2,))


def test_rejected_output_never_overwrites_existing_summary(tmp_path, monkeypatch):
    summary = tmp_path / "reports/summary.json"
    summary.parent.mkdir()
    original = '{"complete": true, "evidence": "keep"}\n'
    summary.write_text(original)
    monkeypatch.setattr("sys.argv", ["runner", "--ab-root", str(tmp_path), "--diagnostic-root", str(tmp_path),
                        "--preflight-scores", "unused", "--output-dir", str(tmp_path),
                        "--variant", "gaussian", "--source-commit", "test"])
    with pytest.raises(FileExistsError):
        runner.main()
    assert summary.read_text() == original
