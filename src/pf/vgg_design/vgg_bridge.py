"""Batched JAX-to-torchvision VGG loss against fixed target XZ sections."""

import gc
import importlib.util
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.calibration.vgg_bridge import VGG19_LAYER_INDEX
from src.pf.vgg_design import config
from src.pf.vgg_design.orthogonal_vgg_bridge import _blur_images


_SETTINGS = None
_CACHE = None


def clear_runtime_cache():
    """Release cached Torch features and cached CUDA allocations."""
    global _CACHE
    torch = (
        sys.modules.get("torch")
        if _CACHE is None
        else _CACHE.get("torch")
    )
    _CACHE = None
    gc.collect()
    if (
        torch is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.empty_cache()


def configure(
    target_boundaries,
    *,
    device="cuda",
    input_shape=config.VGG_INPUT_SHAPE,
    microbatch=config.DEFAULT_MICROBATCH,
    vertical_flip=False,
    preprocessing="current",
    gaussian_sigma_native_px=0.0,
    pooling="max",
):
    """Set the fixed target and clear all cached Torch features."""
    global _SETTINGS
    target = onp.asarray(target_boundaries, dtype=onp.float32)
    if target.ndim != 3:
        raise ValueError(
            "target_boundaries must have shape (sections, height, width)"
        )
    preprocessing = str(preprocessing)
    if preprocessing not in ("current", "native"):
        raise ValueError("preprocessing must be 'current' or 'native'")
    gaussian_sigma_native_px = float(gaussian_sigma_native_px)
    if not onp.isfinite(gaussian_sigma_native_px) or gaussian_sigma_native_px < 0:
        raise ValueError("gaussian_sigma_native_px must be finite and nonnegative")
    if gaussian_sigma_native_px > 0 and preprocessing != "native":
        raise ValueError("Gaussian smoothing requires native preprocessing")
    pooling = str(pooling)
    if pooling not in ("max", "avg"):
        raise ValueError("pooling must be 'max' or 'avg'")
    if preprocessing == "current":
        input_shape = tuple(int(value) for value in input_shape)
        if len(input_shape) != 2 or min(input_shape) < 32:
            raise ValueError(f"invalid VGG input shape {input_shape}")
    else:
        input_shape = tuple(int(value) for value in target.shape[-2:])
        if min(input_shape) < 32:
            raise ValueError(f"invalid native VGG input shape {input_shape}")
    microbatch = int(microbatch)
    if microbatch < 1:
        raise ValueError("microbatch must be positive")
    vertical_flip = bool(vertical_flip)
    clear_runtime_cache()
    _SETTINGS = {
        "target": onp.array(target, copy=True),
        "device": str(device),
        "input_shape": input_shape,
        "microbatch": microbatch,
        "vertical_flip": vertical_flip,
        "preprocessing": preprocessing,
        "gaussian_sigma_native_px": gaussian_sigma_native_px,
        "pooling": pooling,
    }


def _require_settings():
    if _SETTINGS is None:
        raise RuntimeError("configure() must be called before evaluating VGG")
    return _SETTINGS


def _missing_torch_message(missing):
    return (
        "torch and torchvision are required for VGG design loss. "
        f"Missing module(s): {', '.join(missing)}"
    )


def _load_torchvision_model():
    missing = [
        name
        for name in ("torch", "torchvision")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise RuntimeError(_missing_torch_message(missing))

    import torch
    from torchvision.models import VGG19_Weights, vgg19

    settings = _require_settings()
    requested = settings["device"]
    if requested == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            device = "mps"
        else:
            device = "cpu"
    else:
        device = requested
    model = vgg19(weights=VGG19_Weights.DEFAULT).features.to(device=device)
    _configure_pooling(torch, model, settings["pooling"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch, model, device, str(VGG19_Weights.DEFAULT)


def _configure_pooling(torch, model, pooling):
    """Replace only the four pools traversed by the configured VGG layers."""
    if pooling == "max":
        return
    if pooling != "avg":
        raise ValueError("pooling must be 'max' or 'avg'")
    for index in (4, 9, 18, 27):
        layer = model[index]
        assert isinstance(layer, torch.nn.MaxPool2d), (index, layer)
        assert layer.kernel_size in (2, (2, 2)), (index, layer)
        assert layer.stride in (2, (2, 2)), (index, layer)
        assert layer.padding in (0, (0, 0)), (index, layer)
        assert layer.dilation in (1, (1, 1)), (index, layer)
        assert not layer.ceil_mode and not layer.return_indices, (index, layer)
        model[index] = torch.nn.AvgPool2d(
            kernel_size=2,
            stride=2,
            padding=0,
            ceil_mode=False,
            count_include_pad=False,
            divisor_override=None,
        )


def _prepare_images(
    torch,
    boundaries,
    input_shape,
    device,
    vertical_flip=False,
    preprocessing="current",
    gaussian_sigma_native_px=0.0,
):
    values = boundaries.clamp(0.0, 1.0)[:, None]
    if vertical_flip:
        values = torch.flip(values, dims=(2,))
    if preprocessing == "current":
        values = torch.nn.functional.interpolate(
            values,
            size=input_shape,
            mode="bilinear",
            align_corners=False,
        )
    elif preprocessing != "native":
        raise ValueError("preprocessing must be 'current' or 'native'")
    if gaussian_sigma_native_px > 0 and preprocessing != "native":
        raise ValueError("Gaussian smoothing requires native preprocessing")
    values = _blur_images(torch, values, gaussian_sigma_native_px)
    values = values.repeat(1, 3, 1, 1)
    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32,
        device=device,
    )[None, :, None, None]
    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32,
        device=device,
    )[None, :, None, None]
    return (values - mean) / std


def _extract_features(model, images):
    layer_names = config.STYLE_LAYERS + config.CONTENT_LAYERS
    wanted = {VGG19_LAYER_INDEX[name]: name for name in layer_names}
    maximum = max(wanted)
    values = images
    features = {}
    for index, layer in enumerate(model):
        values = layer(values)
        if index in wanted:
            features[wanted[index]] = values
        if index >= maximum:
            break
    return features


def _gram_matrices(torch, values):
    flattened = values.flatten(2)
    return torch.bmm(
        flattened,
        flattened.transpose(1, 2),
    ) / flattened.shape[-1]


def _per_slice_components(
    torch,
    candidate,
    target_style_grams,
    target_content_features,
    *,
    style_weight=config.STYLE_WEIGHT,
    content_weight=config.CONTENT_WEIGHT,
):
    style_by_layer, content_by_layer = _per_slice_layer_components(
        torch,
        candidate,
        target_style_grams,
        target_content_features,
    )
    style = torch.stack(list(style_by_layer.values())).mean(dim=0)
    content = torch.stack(list(content_by_layer.values())).mean(dim=0)
    total = float(style_weight) * style + float(content_weight) * content
    return total, style, content


def _per_slice_layer_components(
    torch,
    candidate,
    target_style_grams,
    target_content_features,
):
    """Return configured style/content distances before layer averaging."""
    style = {
        name: torch.mean(
            (
                _gram_matrices(torch, candidate[name])
                - target_style_grams[name]
            )
            ** 2,
            dim=(1, 2),
        )
        for name in config.STYLE_LAYERS
    }
    content = {
        name: torch.mean(
            (candidate[name] - target_content_features[name]) ** 2,
            dim=(1, 2, 3),
        )
        for name in config.CONTENT_LAYERS
    }
    return style, content


def _ensure_cache():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    settings = _require_settings()
    torch, model, device, weights_name = _load_torchvision_model()
    target = torch.as_tensor(
        settings["target"],
        dtype=torch.float32,
        device=device,
    )
    target_style_parts = {
        name: []
        for name in config.STYLE_LAYERS
    }
    target_content_parts = {
        name: []
        for name in config.CONTENT_LAYERS
    }
    feature_shapes = {}
    with torch.no_grad():
        for start in range(0, target.shape[0], settings["microbatch"]):
            stop = min(start + settings["microbatch"], target.shape[0])
            images = _prepare_images(
                torch,
                target[start:stop],
                settings["input_shape"],
                device,
                settings["vertical_flip"],
                settings["preprocessing"],
                settings["gaussian_sigma_native_px"],
            )
            features = _extract_features(model, images)
            for name in config.STYLE_LAYERS:
                target_style_parts[name].append(
                    _gram_matrices(torch, features[name]).detach()
                )
            for name in config.CONTENT_LAYERS:
                target_content_parts[name].append(
                    features[name].detach()
                )
            for name, values in features.items():
                feature_shapes[name] = list(values.shape[1:])
    target_style_grams = {
        name: torch.cat(parts, dim=0)
        for name, parts in target_style_parts.items()
    }
    target_content_features = {
        name: torch.cat(parts, dim=0)
        for name, parts in target_content_parts.items()
    }
    _CACHE = {
        "torch": torch,
        "model": model,
        "device": device,
        "weights_name": weights_name,
        "target_style_grams": target_style_grams,
        "target_content_features": target_content_features,
        "feature_shapes": feature_shapes,
    }
    return _CACHE


def _torch_components_and_grad(
    boundaries,
    need_grad,
    *,
    style_weight=config.STYLE_WEIGHT,
    content_weight=config.CONTENT_WEIGHT,
):
    settings = _require_settings()
    cache = _ensure_cache()
    torch = cache["torch"]
    values = onp.asarray(boundaries, dtype=onp.float32)
    if (
        values.ndim != 3
        or values.shape[0] < 1
        or values.shape[0] != settings["target"].shape[0]
    ):
        raise ValueError(
            "candidate and target must have the same nonzero section count; "
            f"got candidate {values.shape} and target {settings['target'].shape}"
        )

    total_parts = []
    style_parts = []
    content_parts = []
    gradient = onp.empty_like(values) if need_grad else None
    section_count = values.shape[0]
    context = torch.enable_grad if need_grad else torch.no_grad
    for start in range(0, section_count, settings["microbatch"]):
        stop = min(start + settings["microbatch"], section_count)
        batch = torch.as_tensor(
            onp.array(values[start:stop], copy=True),
            dtype=torch.float32,
            device=cache["device"],
        )
        if need_grad:
            batch = batch.clone().detach().requires_grad_(True)
        else:
            batch = batch.clone().detach()
        with context():
            images = _prepare_images(
                torch,
                batch,
                settings["input_shape"],
                cache["device"],
                settings["vertical_flip"],
                settings["preprocessing"],
                settings["gaussian_sigma_native_px"],
            )
            candidate_features = _extract_features(cache["model"], images)
            target_style_grams = {
                name: target[start:stop]
                for name, target in cache[
                    "target_style_grams"
                ].items()
            }
            target_content_features = {
                name: target[start:stop]
                for name, target in cache[
                    "target_content_features"
                ].items()
            }
            total, style, content = _per_slice_components(
                torch,
                candidate_features,
                target_style_grams,
                target_content_features,
                style_weight=style_weight,
                content_weight=content_weight,
            )
            if need_grad:
                (total.sum() / section_count).backward()
        if need_grad:
            gradient[start:stop] = (
                batch.grad.detach().cpu().numpy().astype(onp.float32)
            )
        total_parts.append(total.detach().cpu().numpy())
        style_parts.append(style.detach().cpu().numpy())
        content_parts.append(content.detach().cpu().numpy())

    per_slice_total = onp.concatenate(total_parts).astype(onp.float32)
    per_slice_style = onp.concatenate(style_parts).astype(onp.float32)
    per_slice_content = onp.concatenate(content_parts).astype(onp.float32)
    aggregate = aggregate_slice_components(
        per_slice_total,
        per_slice_style,
        per_slice_content,
    )
    return {
        **aggregate,
        "per_slice_total": per_slice_total,
        "per_slice_style": per_slice_style,
        "per_slice_content": per_slice_content,
        "gradient": gradient,
    }


def aggregate_slice_components(total, style, content):
    """Equally average independent per-slice VGG loss components."""
    arrays = [
        onp.asarray(values, dtype=onp.float32)
        for values in (total, style, content)
    ]
    if any(values.ndim != 1 for values in arrays):
        raise ValueError("per-slice VGG components must be one-dimensional")
    if not arrays[0].size or any(
        values.shape != arrays[0].shape for values in arrays[1:]
    ):
        raise ValueError(
            "per-slice VGG components must have one shared nonempty shape"
        )
    return {
        "total": onp.asarray(arrays[0].mean(), dtype=onp.float32),
        "style": onp.asarray(arrays[1].mean(), dtype=onp.float32),
        "content": onp.asarray(arrays[2].mean(), dtype=onp.float32),
    }


def is_cuda_out_of_memory(error):
    """Recognize only CUDA allocation failures for microbatch fallback."""
    name = type(error).__name__.lower()
    message = str(error).lower()
    return (
        "outofmemory" in name
        or "cuda out of memory" in message
        or "cuda error: out of memory" in message
    )


def components_np(boundaries):
    """Return aggregate and per-slice forward components without gradients."""
    result = _torch_components_and_grad(boundaries, need_grad=False)
    return {key: value for key, value in result.items() if key != "gradient"}


def layer_components_np(boundaries, *, reference_boundaries=None):
    """Return read-only configured per-layer distances on the host.

    When ``reference_boundaries`` is omitted, distances use the configured
    frozen target.  An explicit reference is processed by the same VGG model
    and preprocessing without mutating the configured target or runtime cache.
    """
    settings = _require_settings()
    cache = _ensure_cache()
    torch = cache["torch"]
    values = onp.asarray(boundaries, dtype=onp.float32)
    if values.ndim != 3 or values.shape != settings["target"].shape:
        raise ValueError(
            f"candidate shape {values.shape} does not match target "
            f"{settings['target'].shape}"
        )
    reference = None
    if reference_boundaries is not None:
        reference = onp.asarray(reference_boundaries, dtype=onp.float32)
        if reference.shape != values.shape:
            raise ValueError(
                "explicit reference must have the same shape as candidate"
            )

    style_parts = {name: [] for name in config.STYLE_LAYERS}
    content_parts = {name: [] for name in config.CONTENT_LAYERS}
    with torch.no_grad():
        for start in range(0, values.shape[0], settings["microbatch"]):
            stop = min(start + settings["microbatch"], values.shape[0])
            candidate_images = _prepare_images(
                torch,
                torch.as_tensor(
                    onp.array(values[start:stop], copy=True),
                    dtype=torch.float32,
                    device=cache["device"],
                ),
                settings["input_shape"],
                cache["device"],
                settings["vertical_flip"],
                settings["preprocessing"],
                settings["gaussian_sigma_native_px"],
            )
            candidate_features = _extract_features(
                cache["model"], candidate_images
            )
            if reference is None:
                target_style_grams = {
                    name: target[start:stop]
                    for name, target in cache[
                        "target_style_grams"
                    ].items()
                }
                target_content_features = {
                    name: target[start:stop]
                    for name, target in cache[
                        "target_content_features"
                    ].items()
                }
            else:
                reference_images = _prepare_images(
                    torch,
                    torch.as_tensor(
                        onp.array(reference[start:stop], copy=True),
                        dtype=torch.float32,
                        device=cache["device"],
                    ),
                    settings["input_shape"],
                    cache["device"],
                    settings["vertical_flip"],
                    settings["preprocessing"],
                    settings["gaussian_sigma_native_px"],
                )
                reference_features = _extract_features(
                    cache["model"], reference_images
                )
                target_style_grams = {
                    name: _gram_matrices(torch, reference_features[name])
                    for name in config.STYLE_LAYERS
                }
                target_content_features = {
                    name: reference_features[name]
                    for name in config.CONTENT_LAYERS
                }
            style, content = _per_slice_layer_components(
                torch,
                candidate_features,
                target_style_grams,
                target_content_features,
            )
            for name, component in style.items():
                style_parts[name].append(component.cpu().numpy())
            for name, component in content.items():
                content_parts[name].append(component.cpu().numpy())

    return {
        "style": {
            name: onp.asarray(
                onp.concatenate(parts).mean(), dtype=onp.float32
            )
            for name, parts in style_parts.items()
        },
        "content": {
            name: onp.asarray(
                onp.concatenate(parts).mean(), dtype=onp.float32
            )
            for name, parts in content_parts.items()
        },
        "reference": (
            "explicit_boundaries"
            if reference is not None
            else "configured_target"
        ),
    }


def loss_and_grad_np(boundaries):
    """Return Torch loss components and the gradient of mean slice loss."""
    return _torch_components_and_grad(boundaries, need_grad=True)


def weighted_loss_and_grad_np(boundaries, weights):
    """Return raw components and the gradient of a fixed weighted VGG loss."""
    values = onp.asarray(weights, dtype=onp.float32)
    if values.shape != (2,) or not onp.all(onp.isfinite(values)):
        raise ValueError("weights must be two finite style/content scalars")
    return _torch_components_and_grad(
        boundaries,
        need_grad=True,
        style_weight=float(values[0]),
        content_weight=float(values[1]),
    )


def _callback_loss_aux_grad(boundaries):
    result = loss_and_grad_np(boundaries)
    return (
        result["total"],
        result["style"],
        result["content"],
        result["gradient"],
    )


def _jax_loss_aux_grad(boundaries):
    values = jnp.asarray(boundaries, dtype=jnp.float32)
    specs = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct(values.shape, jnp.float32),
    )
    return jax.pure_callback(
        _callback_loss_aux_grad,
        specs,
        values,
    )


@jax.custom_vjp
def vgg_loss_with_aux(boundaries):
    """Return mean total loss and nondifferentiated style/content monitors."""
    total, style, content, _ = _jax_loss_aux_grad(boundaries)
    return total, (style, content)


def _vgg_loss_with_aux_fwd(boundaries):
    total, style, content, gradient = _jax_loss_aux_grad(boundaries)
    return (total, (style, content)), gradient


def _vgg_loss_with_aux_bwd(gradient, cotangents):
    total_cotangent, _ = cotangents
    return (
        jnp.asarray(total_cotangent, dtype=gradient.dtype) * gradient,
    )


vgg_loss_with_aux.defvjp(
    _vgg_loss_with_aux_fwd,
    _vgg_loss_with_aux_bwd,
)


def _callback_weighted_loss_aux_grad(boundaries, weights):
    result = weighted_loss_and_grad_np(boundaries, weights)
    return (
        result["total"],
        result["style"],
        result["content"],
        result["gradient"],
    )


def _jax_weighted_loss_aux_grad(boundaries, weights):
    values = jnp.asarray(boundaries, dtype=jnp.float32)
    fixed_weights = jnp.asarray(weights, dtype=jnp.float32)
    if fixed_weights.shape != (2,):
        raise ValueError("weights must have shape (2,)")
    specs = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct(values.shape, jnp.float32),
    )
    return jax.pure_callback(
        _callback_weighted_loss_aux_grad,
        specs,
        values,
        fixed_weights,
    )


@jax.custom_vjp
def weighted_vgg_loss_with_aux(boundaries, weights):
    """Return a fixed weighted VGG loss and raw style/content monitors."""
    total, style, content, _ = _jax_weighted_loss_aux_grad(boundaries, weights)
    return total, (style, content)


def _weighted_vgg_loss_with_aux_fwd(boundaries, weights):
    total, style, content, gradient = _jax_weighted_loss_aux_grad(
        boundaries, weights
    )
    return (total, (style, content)), (gradient, jnp.asarray(weights))


def _weighted_vgg_loss_with_aux_bwd(residual, cotangents):
    gradient, weights = residual
    total_cotangent, _ = cotangents
    return (
        jnp.asarray(total_cotangent, dtype=gradient.dtype) * gradient,
        jnp.zeros_like(weights),
    )


weighted_vgg_loss_with_aux.defvjp(
    _weighted_vgg_loss_with_aux_fwd,
    _weighted_vgg_loss_with_aux_bwd,
)


def metadata():
    settings = _require_settings()
    cache = _ensure_cache()
    return {
        "model": "vgg19",
        "weights": cache["weights_name"],
        "device": str(cache["device"]),
        "style_layers": list(config.STYLE_LAYERS),
        "content_layers": list(config.CONTENT_LAYERS),
        "style_weight": config.STYLE_WEIGHT,
        "content_weight": config.CONTENT_WEIGHT,
        "target_shape": list(settings["target"].shape),
        "input_shape": list(settings["input_shape"]),
        "preprocessing": settings["preprocessing"],
        "gaussian_sigma_native_px": settings["gaussian_sigma_native_px"],
        "pooling": settings["pooling"],
        "microbatch": settings["microbatch"],
        "vertical_flip": settings["vertical_flip"],
        "feature_shapes": cache["feature_shapes"],
        "target_cache": "style_grams_and_content_features",
        "feature_mask": False,
    }
