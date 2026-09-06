"""Small tests of the new normalization, density, and archive boundaries."""
import numpy as np
import pytest
import torch

from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


@pytest.fixture
def visual(monkeypatch):
    from src.pf.vgg_design import _wasserstein_distortion_official as official

    class TinyFeatures(torch.nn.Module):
        def forward(self, x, num_scales=3):
            return [x, torch.nn.functional.avg_pool2d(x, 2)]

    monkeypatch.setattr(official, "MultiscaleTruncatedVGG16", TinyFeatures)
    target = np.zeros((1, 101, 499), np.float32)
    target[:, 20:70, 50:450:20] = 1
    return LocalWassersteinDensity(target)


def test_freeze_after_actual_image_and_keep_constants(visual):
    candidate = np.roll(visual.target_boundary, 7, axis=2).copy()
    x = torch.tensor(candidate, requires_grad=True)
    with pytest.raises(RuntimeError, match="freeze normalization"):
        visual.evaluate_torch(x)
    wd0, density0, _ = visual.raw_terms(x)
    visual.freeze_scales({"wd0": float(wd0.detach()), "density0": float(density0.detach())})
    saved = dict(visual.scales)
    total, parts = visual.evaluate_torch(x)
    torch.testing.assert_close(total, torch.tensor(2.0))
    assert float(parts["wd_normalized"].detach()) == pytest.approx(1)
    gradient = torch.autograd.grad(total, x)[0]
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    zero = visual.evaluate(visual.target_boundary)
    assert zero["total"] == pytest.approx(0, abs=1e-8)
    visual.evaluate(candidate * .5)
    assert visual.scales == saved
    with pytest.raises(RuntimeError, match="already frozen"):
        visual.freeze_scales(saved)


def test_density_keeps_spatial_map_and_fixed_edge_denominator(visual):
    x = torch.ones((1, 101, 499))
    maps = visual.density_maps(x)
    for size, values in zip((5, 15, 31), maps, strict=True):
        assert values.shape == (1, 1, 101, 499)
        assert float(values[0, 0, 50, 200]) == pytest.approx(1)
        assert float(values[0, 0, 0, 0]) == pytest.approx(((size + 1) / 2 / size) ** 2)
    a = torch.zeros_like(x)
    a[..., 20:40, 40:60] = 1
    b = torch.flip(a, (-1,))
    assert all(not torch.equal(p, q) for p, q in zip(visual.density_maps(a), visual.density_maps(b)))


def test_zero_normalizer_is_rejected(visual):
    with pytest.raises(ValueError, match="finite and positive"):
        visual.freeze_scales({"wd0": 1, "density0": 0})


def test_five_state_archive_roundtrip(tmp_path):
    from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import validate_archive
    path = tmp_path / "states.npz"
    values = dict(schema_name=np.asarray("local_wd_density_five_states"), schema_version=np.asarray(1),
                  state_roles=np.asarray(("target", "initial", "first", "final", "best")),
                  shape_zyx=np.asarray((2, 2, 2)), eta=np.zeros((5, 8, 3), np.float32),
                  maximum_temperature=np.zeros((5, 8), np.float32),
                  candidate_q=np.zeros((4, 12), np.float32),
                  power_schedules_W=np.zeros((5, 134), np.float32),
                  boundary=np.zeros((5, 101, 499), np.float32))
    np.savez_compressed(path, **values)
    validate_archive(path)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in values.items():
            np.testing.assert_array_equal(saved[key], value)
            assert saved[key].dtype == value.dtype
    values["state_roles"] = np.asarray(("target", "initial", "final", "first", "best"))
    np.savez_compressed(path, **values)
    with pytest.raises(AssertionError):
        validate_archive(path)


def test_dists_comparison_requires_frozen_match():
    from src.pf.tasks.stochastic_gradient.analyze_local_wd_density_2um import matching_dists
    import copy

    cfg = {"controller": {"q0": [190 / 700] * 12}, "physics": {"kind": "time_only"},
           "roi_mode": "rectangular", "variant": "dists",
           "optimizer": dict(learning_rate_q=.1, beta1=.9, beta2=.999, epsilon=1e-8, projection="clip"),
           "loss": dict(fixed_bbox=[0, 50, 4, 253], boundary_beta=10, preprocessing="native", vertical_flip=True),
           **{key: {"sha256": key} for key in ("candidate", "target", "baseline", "normalizers")}}
    assert matching_dists(cfg, cfg)["matched"]
    other = copy.deepcopy(cfg)
    other["optimizer"]["learning_rate_q"] = .01
    assert not matching_dists(cfg, other)["matched"]
    other = copy.deepcopy(cfg)
    other["target"]["sha256"] = "different"
    assert not matching_dists(cfg, other)["matched"]
