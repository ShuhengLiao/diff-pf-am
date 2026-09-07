"""Numerical geometry and resume checks; no physics or gradient execution."""
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient.scan_hard_forward_pca_landscape_2um import (
    forbid_differentiation, load_or_create, make_plane, save_npz,
)
from src.pf.tasks.stochastic_gradient.plot_hard_forward_pca_landscape_2um import (
    feasible_polygon, point_height, surface_path, valid_cells,
)


def trajectory():
    t = np.linspace(0, 1, 21)
    q = np.full((21, 12), .5, np.float32)
    q[:, 0], q[:, 1], q[:, 2] = t, .1 + .8*t*t, .5+.08*np.sin(7*t)
    return q, np.linspace(2, 1, 21, dtype=np.float32)


def test_pca_keeps_exact_affine_coordinates_and_feasibility():
    q, losses = trajectory()
    d = make_plane(q, losses, 21)
    pcs = np.stack((d["pc1"], d["pc2"]))
    np.testing.assert_allclose(pcs @ pcs.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(d["q_ref"], q.astype(float).mean(0))
    a, b = np.meshgrid(d["alpha_grid"], d["beta_grid"])
    plane = d["q_ref"] + a[..., None]*d["pc1"] + b[..., None]*d["pc2"]
    np.testing.assert_array_equal(d["valid_mask"], np.all((plane >= 0) & (plane <= 1), axis=-1))
    assert d["valid_mask"].any() and (~d["valid_mask"]).any()
    assert np.isnan(d["loss_grid"]).all()
    residual = q - d["q_ref"] - np.column_stack((d["trajectory_alpha"], d["trajectory_beta"])) @ pcs
    np.testing.assert_allclose(residual @ pcs.T, 0, atol=1e-14)
    polygon = feasible_polygon(d)
    pq = d["q_ref"] + polygon @ pcs
    assert pq.min() >= -1e-14 and pq.max() <= 1+1e-14


def test_resume_preserves_completed_points_and_rejects_mismatched_source(tmp_path):
    q, losses = trajectory()
    expected = make_plane(q, losses, 21)
    path = tmp_path / "landscape.npz"
    d = load_or_create(path, expected, False)
    j, i = np.argwhere(d["valid_mask"])[0]
    d["loss_grid"][j, i], d["completed_mask"][j, i] = 1.234, True
    save_npz(path, d)
    restored = load_or_create(path, make_plane(q, losses, 21), True)
    assert restored["loss_grid"][j, i] == 1.234 and restored["completed_mask"].sum() == 1
    wrong = make_plane(q, losses + .1, 21)
    with pytest.raises(AssertionError):
        load_or_create(path, wrong, True)
    d["loss_grid"][~d["valid_mask"]] = 0
    save_npz(path, d)
    with pytest.raises(ValueError):
        load_or_create(path, expected, True)


def test_surface_path_never_crosses_invalid_cells():
    valid = np.ones((3, 5), bool)
    valid[:, 2] = False
    a, b = np.meshgrid(np.arange(5.), np.arange(3.))
    loss = 2*a + 3*b
    loss[~valid] = np.nan
    d = dict(alpha_grid=a[0], beta_grid=b[:, 0], loss_grid=loss,
             valid_mask=valid, completed_mask=valid.copy(),
             trajectory_alpha=np.array([.25, 3.75]), trajectory_beta=np.array([.5, 1.5]))
    segments = surface_path(d)
    assert len(segments) >= 2
    for points in segments:
        assert points[:, 0].max() <= 1 or points[:, 0].min() >= 3
        np.testing.assert_allclose(points[:, 2], 2*points[:, 0]+3*points[:, 1])
    assert np.isnan(point_height(d, [2., 1.]))
    assert point_height(d, [.5, .5]) == 2.5
    assert valid_cells(valid).sum() == 4


def test_constant_trajectory_is_rejected():
    with pytest.raises(ValueError):
        make_plane(np.full((5, 12), .5, np.float32), np.ones(5), 21)


def test_only_existing_physics_energy_gradient_is_allowed(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake_jax = SimpleNamespace(grad=lambda f: "physical derivative")
    fake_optax = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "optax", fake_optax)
    counts = forbid_differentiation()

    def local_energy(x):
        return x

    with pytest.raises(RuntimeError):
        fake_jax.grad(local_energy)
    local_energy.__module__ = "src.pf.allen_cahn"
    local_energy.__qualname__ = "make_allen_cahn_rhs.<locals>.rhs.<locals>.local_energy"
    assert fake_jax.grad(local_energy) == "physical derivative"
    assert counts["physics_local_energy_grad_traces"] == 1
    with pytest.raises(RuntimeError):
        fake_jax.value_and_grad(local_energy)
    with pytest.raises(RuntimeError):
        fake_optax.adam(.1)
