"""Targeted nonphysical checks for regional statistics and actual-state archives."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from src.pf.vgg_design.dists_region_loss import VisualLoss, region_slices, regional_statistics
from src.pf.tasks.stochastic_gradient import (
    run_bspline_dists_region_vgg_10step_2um as runner,
    run_normalized_bspline_roi_design_50step_2um as normalized,
    diagnose_bspline_loss_geometry_first_step_2um as geometry,
)


def test_regions_use_corresponding_coordinates_and_region_position_counts():
    image = torch.arange(3 * 7 * 15, dtype=torch.float32).reshape(1, 3, 7, 15) / 50
    features = {name: image for name in ("conv2_1", "conv3_1", "conv5_2")}
    grams, means = regional_statistics(torch, features)
    expected_bounds = [(z0, z1, x0, x1) for z0, z1 in ((0, 5), (2, 7))
                       for x0, x1 in ((0, 5), (2, 9), (6, 13), (10, 15))]
    assert [(z.start, z.stop, x.start, x.stop) for z, x in region_slices(7, 15)] == expected_bounds
    for i, (z0, z1, x0, x1) in enumerate(expected_bounds):
        pixels = image.numpy()[0, :, z0:z1, x0:x1].reshape(3, -1)
        count = (z1 - z0) * (x1 - x0)
        expected_gram = np.einsum('ci,di->cd', pixels, pixels) / count
        for name in ("conv2_1", "conv3_1"):
            np.testing.assert_allclose(grams[name][i, 0], expected_gram, rtol=2e-6)
        np.testing.assert_allclose(means["conv5_2"][i, 0], pixels.mean(axis=1), rtol=2e-6)


def test_regional_loss_averages_regions_and_layers_and_uses_channel_means():
    target = torch.arange(2 * 7 * 15, dtype=torch.float32).reshape(1, 2, 7, 15) / 100
    candidate = torch.flip(target, (3,)) + .2
    target_stats = regional_statistics(torch, {n: target for n in ("conv2_1", "conv3_1", "conv5_2")})
    candidate_features = {"conv2_1": candidate, "conv3_1": candidate * 2, "conv5_2": candidate}
    visual = object.__new__(VisualLoss)
    visual.torch = torch
    visual.target_statistics = target_stats
    visual.statistics = lambda _: regional_statistics(torch, candidate_features)
    s, c = visual.raw_regions(None)
    expected_s, expected_c = [], []
    for z, x in region_slices(7, 15):
        t = target[:, :, z, x].numpy().reshape(2, -1)
        a = candidate[:, :, z, x].numpy().reshape(2, -1)
        gt = t @ t.T / t.shape[1]
        expected_s.append(((a @ a.T / a.shape[1] - gt)**2).mean())
        expected_s.append(((4 * a @ a.T / a.shape[1] - gt)**2).mean())
        expected_c.append(((a.mean(1) - t.mean(1))**2).mean())
    np.testing.assert_allclose(s, np.mean(expected_s), rtol=2e-6)
    np.testing.assert_allclose(c, np.mean(expected_c), rtol=2e-6)


def test_thermal_maximum_includes_both_endpoints_and_retains_fp32():
    power = jnp.asarray([3., 8., 4.], jnp.float32)
    def temperature(i, p):
        return p - (jnp.asarray(i, jnp.float32) - jnp.asarray([0., 2., 4.], jnp.float32))**2
    actual = jax.jit(lambda p: runner.streaming_temperature_maximum(temperature, p, 4))(power)
    np.testing.assert_array_equal(actual, power)
    assert actual.dtype == np.float32


def test_actual_eta_and_power_archive_roundtrip(tmp_path):
    shape = (1, 2, 3)
    eta = np.arange(12, dtype=np.float32).reshape(6, 2) / 12
    q = np.full(12, 190 / 700, np.float32)
    # Distinct FP32 bits must survive; recomputing from q would lose these values.
    power = np.nextafter(np.full(134, 190, np.float32), np.float32(np.inf))
    small = {"q": q, "power_W": power, "update": np.asarray(3, np.int32),
             "shape_zyx": np.asarray(shape, np.int32), "xz_index": np.asarray(0, np.int32),
             "spacing_mm": np.full(3, .002, np.float64)}
    path = tmp_path / "actual_eta.npz"
    runner.save_actual_eta(path, eta, small)
    saved = geometry.read_arrays(path)
    for key, value in {"eta": eta, **small}.items():
        np.testing.assert_array_equal(saved[key], value)
        assert saved[key].dtype == value.dtype
    experiment = {"shape": shape, "best_update": 3,
                  "problem": {"config": SimpleNamespace(spacing=(.002,) * 3,
                                nucleation=SimpleNamespace(liquidus_temperature=1723.)), "xz_index": 0},
                  "target": {"P_active": np.full(134, 100, np.float32), "colors": np.ones((2, 3), np.float32), "sha256": "b" * 64},
                  "baseline": {"sha256": "c" * 64}, "normalizers": {"sha256": "d" * 64}, "candidate_sha256": "a" * 64,
                  "basis_tau_host": np.linspace(0, 1, 134), "basis_host": np.ones((134, 12)) / 12,
                  "knots_host": np.linspace(0, 1, 16), "greville_host": np.linspace(0, 1, 12)}
    state = {"eta": eta, "maximum_temperature": np.full(6, 1700, np.float32)}
    panels = [(role.title(), role, state) for role in ("initial", "best", "final", "target")]
    full_path = tmp_path / "morphology.npz"
    normalized.save_morphology_archive(full_path, experiment, panels, np.stack([q] * 3), final_update=10,
                                      candidate_powers=np.stack([power] * 3), temperature_sources=["pure thermal"] * 3 + ["target"])
    full = geometry.read_arrays(full_path)
    normalized.load_morphology_archive(full_path)
    np.testing.assert_array_equal(full["power_schedules_W"][:3], np.stack([power] * 3))
    np.testing.assert_array_equal(full["eta"], np.stack([eta] * 4))
    np.testing.assert_array_equal(full["candidate_updates"], [0, 3, 10])
    assert full["eta"].dtype == full["maximum_temperature"].dtype == full["power_schedules_W"].dtype == np.float32
    assert list(full["temperature_sources"]) == ["pure thermal"] * 3 + ["target"]

    from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import (
        export_morphology_metadata, assemble_morphology_archive,
    )
    metadata_path = tmp_path / "metadata.npz"
    export_morphology_metadata(full_path, metadata_path)
    candidate_paths = []
    for update in (0, 3, 10):
        candidate_path = tmp_path / f"actual_u{update}.npz"
        runner.save_actual_eta(candidate_path, eta, {**small, "update": np.asarray(update, np.int32)})
        candidate_paths.append(candidate_path)
    target_path = tmp_path / "target.npz"
    np.savez_compressed(target_path, eta=eta)
    assembled_path = tmp_path / "assembled.npz"
    assemble_morphology_archive(metadata_path, candidate_paths, target_path, assembled_path)
    assembled = geometry.read_arrays(assembled_path)
    assert set(assembled) == set(full)
    for key in full:
        np.testing.assert_array_equal(assembled[key], full[key])
        assert assembled[key].dtype == full[key].dtype
    with pytest.raises(ValueError, match="update association"):
        assemble_morphology_archive(metadata_path, candidate_paths[::-1], target_path, tmp_path / "bad.npz")


def test_dists_state_logging_requires_no_style_content_components():
    visual = SimpleNamespace(kind="dists", names=("dists_loss",))
    auxiliary = {"dists_loss": .2, "finite": True, "overflow_count": 0, "invalid_time_count": 0,
                 "ordering_error_count": 0, "fired": np.array([True]), "blocked": np.array([False]),
                 "maximum_opportunities": 1, "objective_boundary_mse": .3}
    row = runner.state_record(0, np.full(12, 190 / 700, np.float32), np.full(134, 190, np.float32), .2, auxiliary, 1., visual)
    assert row["dists_loss"] == row["total_loss"]
    assert not {"style_raw", "content_raw", "weighted_style", "weighted_content"} & row.keys()
    assert normalized._invalid_state_reasons(row, np.full(12, .3), np.ones(12)) == []


def test_normalized_builder_forwards_optional_loss_without_changing_controller(monkeypatch):
    seen = {}
    def build(arguments, compile_gradient, **kwargs):
        seen.update(kwargs)
        return {"basis_host": np.ones((134, 12)) / 12}
    monkeypatch.setattr(normalized.base, "_build_experiment", build)
    marker = object()
    normalized._build_experiment(None, False, visual_loss=marker, retain_eta=True)
    assert seen["visual_loss"] is marker and seen["retain_eta"] is True
    assert seen["power_scale"] == 700
    np.testing.assert_array_equal(seen["initial_controller"], np.full(12, 190 / 700, np.float32))
    normalized._build_experiment(None, False)
    assert seen["visual_loss"] is None and seen["retain_eta"] is False
