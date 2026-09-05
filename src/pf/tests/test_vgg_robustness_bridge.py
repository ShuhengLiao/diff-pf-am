"""Image-only checks for the frozen VGG robustness variants; no PF forwards."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.vgg_design import config, vgg_bridge as bridge


@pytest.fixture(scope="module")
def pretrained_model():
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints/vgg19-dcbb9e9d.pth"
    if not checkpoint.is_file():
        pytest.skip("pretrained VGG19 weights not cached; no automatic download")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    weights = torchvision.models.VGG19_Weights.DEFAULT
    model = torchvision.models.vgg19(weights=weights).features.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    pools = {index: model[index] for index in (4, 9, 18, 27)}
    yield torch, model, pools, str(weights)
    bridge.clear_runtime_cache()
    torch.set_num_threads(previous_threads)


@pytest.fixture
def images():
    rng = np.random.default_rng(21)
    return tuple(rng.uniform(0.1, 0.9, (1, 101, 499)).astype(np.float32)
                 for _ in range(2))


@pytest.fixture
def configure(monkeypatch, pretrained_model, images):
    torch, model, pools, weights = pretrained_model
    target, _ = images

    def load():
        for index, layer in pools.items():
            model[index] = layer
        bridge._configure_pooling(torch, model, bridge._SETTINGS["pooling"])
        return torch, model, "cpu", weights

    monkeypatch.setattr(bridge, "_load_torchvision_model", load)

    def setup(**kwargs):
        bridge.configure(target, device="cpu", preprocessing="native",
                         vertical_flip=True, **kwargs)
        return bridge._ensure_cache()

    yield setup
    bridge.clear_runtime_cache()


@pytest.mark.parametrize("kwargs", [
    {"gaussian_sigma_native_px": -1},
    {"gaussian_sigma_native_px": float("nan")},
    {"gaussian_sigma_native_px": float("inf")},
    {"gaussian_sigma_native_px": 2, "preprocessing": "current"},
    {"pooling": "median"},
])
def test_invalid_variant_settings(kwargs):
    with pytest.raises(ValueError):
        bridge.configure(np.zeros((1, 32, 32), np.float32), **kwargs)


def test_sigma_zero_is_bitwise_default(configure, images):
    _, candidate = images
    configure()
    original = bridge.loss_and_grad_np(candidate)
    configure(gaussian_sigma_native_px=0.0, pooling="max")
    explicit = bridge.loss_and_grad_np(candidate)
    for name in ("total", "style", "content", "gradient"):
        np.testing.assert_array_equal(original[name], explicit[name])


def test_default_preprocessing_unchanged(pretrained_model):
    torch = pretrained_model[0]
    boundaries = torch.linspace(-0.1, 1.1, 41 * 67).reshape(1, 41, 67)
    for preprocessing, shape in (("current", (32, 64)), ("native", (41, 67))):
        actual = bridge._prepare_images(torch, boundaries, shape, "cpu", True,
                                        preprocessing)
        values = torch.flip(boundaries.clamp(0, 1)[:, None], dims=(2,))
        if preprocessing == "current":
            values = torch.nn.functional.interpolate(values, size=shape,
                                                     mode="bilinear", align_corners=False)
        expected = (values.repeat(1, 3, 1, 1)
                    - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        expected /= torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("variant", [
    {"gaussian_sigma_native_px": 2.0}, {"pooling": "avg"},
])
def test_variants_identity_reference_gradient_and_metadata(configure, images, variant):
    target, candidate = images
    cache = configure(**variant)
    torch = cache["torch"]
    identity = bridge.loss_and_grad_np(target)
    assert float(identity["total"]) == 0.0
    np.testing.assert_array_equal(identity["gradient"], 0)
    actual = bridge.loss_and_grad_np(candidate)
    assert np.isfinite(actual["gradient"]).all()
    assert np.linalg.norm(actual["gradient"]) > 0
    settings = bridge._SETTINGS

    def extract(values):
        prepared = bridge._prepare_images(
            torch, values, settings["input_shape"], "cpu", True, "native",
            settings["gaussian_sigma_native_px"])
        return bridge._extract_features(cache["model"], prepared)

    values = torch.tensor(candidate, requires_grad=True)
    with torch.no_grad():
        target_features = extract(torch.tensor(target))
    total, _, _ = bridge._per_slice_components(
        torch, extract(values),
        {name: bridge._gram_matrices(torch, target_features[name])
         for name in config.STYLE_LAYERS},
        {name: target_features[name] for name in config.CONTENT_LAYERS})
    total.mean().backward()
    np.testing.assert_allclose(actual["total"], total.detach().numpy().mean(), rtol=1e-6)
    np.testing.assert_allclose(actual["gradient"], values.grad.numpy(), rtol=1e-6, atol=1e-8)
    jax_value, jax_gradient = jax.value_and_grad(
        lambda x: bridge.vgg_loss_with_aux(x)[0])(jnp.asarray(candidate))
    np.testing.assert_allclose(jax_value, actual["total"], rtol=1e-6)
    np.testing.assert_allclose(jax_gradient, values.grad.numpy(), rtol=1e-6, atol=1e-8)
    weights = np.asarray(
        [0.5 / 27.35407257080078, 1.5 / 37.7912483215332], dtype=np.float32)
    weighted_values = torch.tensor(candidate, requires_grad=True)
    weighted_total, _, _ = bridge._per_slice_components(
        torch, extract(weighted_values),
        {name: bridge._gram_matrices(torch, target_features[name])
         for name in config.STYLE_LAYERS},
        {name: target_features[name] for name in config.CONTENT_LAYERS},
        style_weight=float(weights[0]), content_weight=float(weights[1]))
    weighted_total.mean().backward()
    weighted_jax_value, weighted_jax_gradient = jax.value_and_grad(
        lambda x: bridge.weighted_vgg_loss_with_aux(x, jnp.asarray(weights))[0]
    )(jnp.asarray(candidate))
    np.testing.assert_allclose(
        weighted_jax_value, weighted_total.detach().numpy().mean(), rtol=1e-6)
    np.testing.assert_allclose(
        weighted_jax_gradient, weighted_values.grad.numpy(), rtol=1e-6, atol=1e-8)
    cached = bridge.layer_components_np(candidate)
    explicit = bridge.layer_components_np(candidate, reference_boundaries=target)
    for kind in ("style", "content"):
        for name in cached[kind]:
            np.testing.assert_array_equal(cached[kind][name], explicit[kind][name])
    metadata = bridge.metadata()
    assert metadata["gaussian_sigma_native_px"] == variant.get("gaussian_sigma_native_px", 0)
    assert metadata["pooling"] == variant.get("pooling", "max")


def test_avgpool_only_replaces_expected_layers_and_preserves_shapes(configure):
    maximum = configure()
    original_shapes = dict(maximum["feature_shapes"])
    torch, model = maximum["torch"], maximum["model"]
    original_parameters = tuple(id(parameter) for parameter in model.parameters())
    average = configure(pooling="avg")
    assert average["feature_shapes"] == original_shapes
    assert tuple(id(parameter) for parameter in model.parameters()) == original_parameters
    for index in (4, 9, 18, 27):
        layer = model[index]
        assert isinstance(layer, torch.nn.AvgPool2d)
        assert (layer.kernel_size, layer.stride, layer.padding) == (2, 2, 0)
        assert not layer.ceil_mode and not layer.count_include_pad
        assert layer.divisor_override is None
    assert isinstance(model[36], torch.nn.MaxPool2d)


def test_gaussian_sigma_two_kernel_and_placement(pretrained_model):
    torch = pretrained_model[0]
    from src.pf.vgg_design.orthogonal_vgg_bridge import _gaussian_kernel
    kernel = _gaussian_kernel(torch, 2.0, "cpu")
    assert kernel.numel() == 13
    torch.testing.assert_close(kernel.sum(), torch.tensor(1.0))
    source = torch.linspace(-0.2, 1.2, 41 * 67).reshape(1, 41, 67).requires_grad_(True)
    actual = bridge._prepare_images(torch, source, (41, 67), "cpu", True, "native", 2.0)
    source_values = torch.flip(source.clamp(0, 1)[:, None], dims=(2,))
    weight = (kernel[:, None] * kernel[None, :])[None, None]
    expected = torch.nn.functional.conv2d(
        torch.nn.functional.pad(source_values, (6, 6, 6, 6), mode="reflect"), weight)
    expected = expected.repeat(1, 3, 1, 1)
    expected = ((expected - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
                / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    actual.square().mean().backward()
    assert torch.isfinite(source.grad).all() and source.grad.abs().sum() > 0
