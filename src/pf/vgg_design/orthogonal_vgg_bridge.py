"""Three-plane JAX-to-torchvision VGG loss with one shared VGG19 model."""

import gc
import importlib.util
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.calibration.vgg_bridge import VGG19_LAYER_INDEX
from src.pf.shsh_design.descriptors_3d import PLANE_NAMES
from src.pf.vgg_design import config
from src.pf.vgg_design.orthogonal_boundaries import (
    PlaneBoundaries,
    VGG_INPUT_SHAPES,
)


_SETTINGS = None
_CACHE = None
COMPONENT_NAMES = (
    "total",
    "vgg",
    "dice",
    "shallow_feature",
    "shallow_style",
)


def clear_runtime_cache():
    """Release target features, the shared model, and cached CUDA memory."""
    global _CACHE
    torch = (
        sys.modules.get("torch")
        if _CACHE is None
        else _CACHE.get("torch")
    )
    _CACHE = None
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _as_plane_tuple(values):
    return tuple(
        onp.asarray(getattr(values, plane), dtype=onp.float32)
        for plane in PLANE_NAMES
    )


def _deleted_reference(target, plane_index):
    seed = (
        config.HYBRID_REFERENCE_SEED_BASE
        + 100 * plane_index
        + int(100 * config.HYBRID_REFERENCE_DELETE_FRACTION)
    )
    random_state = onp.random.default_rng(seed)
    keep = (
        random_state.random(target.shape)
        >= config.HYBRID_REFERENCE_DELETE_FRACTION
    )
    return (target * keep).astype(onp.float32)


def configure(
    target_boundaries,
    *,
    device="cuda",
    microbatch=config.DEFAULT_MICROBATCH,
    input_shapes=VGG_INPUT_SHAPES,
):
    """Set fixed targets for XZ, YZ, and XY and clear prior Torch state."""
    global _SETTINGS
    targets = _as_plane_tuple(target_boundaries)
    if any(target.ndim != 3 for target in targets):
        raise ValueError("each target plane must have (sections, height, width)")
    shapes = tuple(
        tuple(int(value) for value in input_shapes[plane])
        for plane in PLANE_NAMES
    )
    if any(len(shape) != 2 or min(shape) < 32 for shape in shapes):
        raise ValueError(f"invalid VGG input shapes {shapes}")
    microbatch = int(microbatch)
    if microbatch < 1:
        raise ValueError("microbatch must be positive")
    clear_runtime_cache()
    _SETTINGS = {
        "targets": tuple(onp.array(value, copy=True) for value in targets),
        "references": tuple(
            _deleted_reference(target, plane_index)
            for plane_index, target in enumerate(targets)
        ),
        "device": str(device),
        "input_shapes": shapes,
        "microbatch": microbatch,
    }


def _require_settings():
    if _SETTINGS is None:
        raise RuntimeError("configure() must be called before evaluating VGG")
    return _SETTINGS


def _load_model():
    missing = [
        name
        for name in ("torch", "torchvision")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise RuntimeError(
            "torch and torchvision are required for orthogonal VGG loss; "
            f"missing {', '.join(missing)}"
        )
    import torch
    from torchvision.models import VGG19_Weights, vgg19

    requested = _require_settings()["device"]
    if requested == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested
    model = vgg19(weights=VGG19_Weights.DEFAULT).features.to(device=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch, model, device, str(VGG19_Weights.DEFAULT)


def _gaussian_kernel(torch, sigma, device):
    radius = max(1, int(onp.ceil(3.0 * sigma)))
    coordinates = torch.arange(
        -radius,
        radius + 1,
        dtype=torch.float32,
        device=device,
    )
    kernel = torch.exp(-0.5 * (coordinates / sigma) ** 2)
    return kernel / kernel.sum()


def _blur_images(torch, images, sigma):
    if sigma == 0.0:
        return images
    kernel = _gaussian_kernel(torch, sigma, images.device)
    radius = kernel.numel() // 2
    horizontal = kernel[None, None, None, :]
    vertical = kernel[None, None, :, None]
    values = torch.nn.functional.pad(
        images,
        (radius, radius, 0, 0),
        mode="reflect",
    )
    values = torch.nn.functional.conv2d(values, horizontal)
    values = torch.nn.functional.pad(
        values,
        (0, 0, radius, radius),
        mode="reflect",
    )
    return torch.nn.functional.conv2d(values, vertical)


def _prepare_images(torch, boundaries, input_shape, sigma, device):
    values = boundaries.clamp(0.0, 1.0)[:, None]
    values = torch.nn.functional.interpolate(
        values,
        size=input_shape,
        mode="bilinear",
        align_corners=False,
    )
    values = _blur_images(torch, values, sigma)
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
    layer_names = (
        config.HYBRID_FEATURE_LAYERS + config.HYBRID_STYLE_LAYERS
    )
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


def _relative_mse(torch, candidate, target, dimensions):
    numerator = torch.mean((candidate - target) ** 2, dim=dimensions)
    denominator = torch.mean(target**2, dim=dimensions)
    return numerator / torch.clamp(
        denominator,
        min=config.HYBRID_NORMALIZATION_EPSILON,
    )


def _per_scale_components(
    torch,
    candidate,
    target_style_grams,
    target_features,
):
    shallow_feature = torch.stack(
        [
            _relative_mse(
                torch,
                candidate[name],
                target_features[name],
                (1, 2, 3),
            )
            for name in config.HYBRID_FEATURE_LAYERS
        ]
    ).mean(dim=0)
    shallow_style = torch.stack(
        [
            _relative_mse(
                torch,
                _gram_matrices(torch, candidate[name]),
                target_style_grams[name],
                (1, 2),
            )
            for name in config.HYBRID_STYLE_LAYERS
        ]
    ).mean(dim=0)
    vgg = (
        config.HYBRID_FEATURE_WEIGHT * shallow_feature
        + config.HYBRID_STYLE_WEIGHT * shallow_style
    )
    return vgg, shallow_feature, shallow_style


def _per_slice_dice(torch, candidate, target):
    numerator = 2.0 * torch.sum(target * candidate, dim=(1, 2))
    denominator = torch.sum(
        target * target + candidate * candidate,
        dim=(1, 2),
    )
    return 1.0 - (
        numerator + config.HYBRID_NORMALIZATION_EPSILON
    ) / (
        denominator + config.HYBRID_NORMALIZATION_EPSILON
    )


def _ensure_cache():
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    settings = _require_settings()
    torch, model, device, weights_name = _load_model()
    plane_caches = {}
    feature_shapes = {}
    for plane, target, input_shape in zip(
        PLANE_NAMES,
        settings["targets"],
        settings["input_shapes"],
    ):
        target_tensor = torch.as_tensor(
            target,
            dtype=torch.float32,
            device=device,
        )
        scale_caches = {
            sigma: {
                "target_style_grams": {
                    name: []
                    for name in config.HYBRID_STYLE_LAYERS
                },
                "target_features": {
                    name: []
                    for name in config.HYBRID_FEATURE_LAYERS
                },
            }
            for sigma in config.HYBRID_OBSERVATION_SIGMAS
        }
        feature_shapes[plane] = {}
        with torch.no_grad():
            for start in range(0, target.shape[0], settings["microbatch"]):
                stop = min(start + settings["microbatch"], target.shape[0])
                for sigma in config.HYBRID_OBSERVATION_SIGMAS:
                    features = _extract_features(
                        model,
                        _prepare_images(
                            torch,
                            target_tensor[start:stop],
                            input_shape,
                            sigma,
                            device,
                        ),
                    )
                    for name in config.HYBRID_STYLE_LAYERS:
                        scale_caches[sigma][
                            "target_style_grams"
                        ][name].append(
                            _gram_matrices(
                                torch,
                                features[name],
                            ).detach().cpu()
                        )
                    for name in config.HYBRID_FEATURE_LAYERS:
                        scale_caches[sigma]["target_features"][
                            name
                        ].append(features[name].detach().cpu())
                    feature_shapes[plane][str(sigma)] = {
                        name: list(value.shape[1:])
                        for name, value in features.items()
                    }
        plane_caches[plane] = {
            "scales": {
                sigma: {
                    cache_name: {
                        name: torch.cat(parts, dim=0)
                        for name, parts in layer_parts.items()
                    }
                    for cache_name, layer_parts in scale_cache.items()
                }
                for sigma, scale_cache in scale_caches.items()
            }
        }

    reference_planes = {}
    with torch.no_grad():
        for plane_index, plane in enumerate(PLANE_NAMES):
            target = settings["targets"][plane_index]
            reference = settings["references"][plane_index]
            input_shape = settings["input_shapes"][plane_index]
            plane_cache = plane_caches[plane]
            parts = {
                name: []
                for name in (
                    "vgg",
                    "dice",
                    "shallow_feature",
                    "shallow_style",
                )
            }
            for start in range(0, target.shape[0], settings["microbatch"]):
                stop = min(start + settings["microbatch"], target.shape[0])
                target_batch = torch.as_tensor(
                    target[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                reference_batch = torch.as_tensor(
                    reference[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                scale_results = []
                for sigma in config.HYBRID_OBSERVATION_SIGMAS:
                    candidate = _extract_features(
                        model,
                        _prepare_images(
                            torch,
                            reference_batch,
                            input_shape,
                            sigma,
                            device,
                        ),
                    )
                    scale_cache = plane_cache["scales"][sigma]
                    scale_results.append(
                        _per_scale_components(
                            torch,
                            candidate,
                            {
                                name: values[start:stop].to(device)
                                for name, values in scale_cache[
                                    "target_style_grams"
                                ].items()
                            },
                            {
                                name: values[start:stop].to(device)
                                for name, values in scale_cache[
                                    "target_features"
                                ].items()
                            },
                        )
                    )
                for component_index, component in enumerate(
                    ("vgg", "shallow_feature", "shallow_style")
                ):
                    parts[component].append(
                        torch.stack(
                            [
                                result[component_index]
                                for result in scale_results
                            ]
                        ).mean(dim=0).cpu()
                    )
                parts["dice"].append(
                    _per_slice_dice(
                        torch,
                        reference_batch,
                        target_batch,
                    ).cpu()
                )
            reference_planes[plane] = {
                name: float(torch.cat(values).mean())
                for name, values in parts.items()
            }
    reference_vgg = onp.mean(
        [reference_planes[plane]["vgg"] for plane in PLANE_NAMES]
    )
    reference_dice = onp.mean(
        [reference_planes[plane]["dice"] for plane in PLANE_NAMES]
    )
    if (
        not onp.isfinite(reference_vgg)
        or not onp.isfinite(reference_dice)
        or reference_vgg <= config.HYBRID_NORMALIZATION_EPSILON
        or reference_dice <= config.HYBRID_NORMALIZATION_EPSILON
    ):
        raise FloatingPointError(
            "hybrid reference normalization constants must be finite "
            "and positive"
        )
    _CACHE = {
        "torch": torch,
        "model": model,
        "device": device,
        "weights_name": weights_name,
        "planes": plane_caches,
        "feature_shapes": feature_shapes,
        "reference": {
            "state": "target_50_percent_boundary_deletion",
            "vgg": float(reference_vgg),
            "dice": float(reference_dice),
            "planes": reference_planes,
        },
    }
    return _CACHE


def _plane_components_and_grad(plane, boundaries, need_grad):
    settings = _require_settings()
    cache = _ensure_cache()
    plane_index = PLANE_NAMES.index(plane)
    values = onp.asarray(boundaries, dtype=onp.float32)
    target = settings["targets"][plane_index]
    if values.shape != target.shape:
        raise ValueError(
            f"{plane} candidate shape {values.shape} does not match "
            f"target {target.shape}"
        )
    torch = cache["torch"]
    plane_cache = cache["planes"][plane]
    component_parts = {name: [] for name in COMPONENT_NAMES}
    gradient = onp.empty_like(values) if need_grad else None
    context = torch.enable_grad if need_grad else torch.no_grad
    for start in range(0, values.shape[0], settings["microbatch"]):
        stop = min(start + settings["microbatch"], values.shape[0])
        batch = torch.as_tensor(
            onp.array(values[start:stop], copy=True),
            dtype=torch.float32,
            device=cache["device"],
        ).clone().detach()
        if need_grad:
            batch.requires_grad_(True)
        with context():
            scale_results = []
            for sigma in config.HYBRID_OBSERVATION_SIGMAS:
                candidate = _extract_features(
                    cache["model"],
                    _prepare_images(
                        torch,
                        batch,
                        settings["input_shapes"][plane_index],
                        sigma,
                        cache["device"],
                    ),
                )
                scale_cache = plane_cache["scales"][sigma]
                scale_results.append(
                    _per_scale_components(
                        torch,
                        candidate,
                        {
                            name: target_values[start:stop].to(
                                cache["device"]
                            )
                            for name, target_values in scale_cache[
                                "target_style_grams"
                            ].items()
                        },
                        {
                            name: target_values[start:stop].to(
                                cache["device"]
                            )
                            for name, target_values in scale_cache[
                                "target_features"
                            ].items()
                        },
                    )
                )
            vgg, shallow_feature, shallow_style = (
                torch.stack(
                    [
                        torch.stack(
                            [result[index] for result in scale_results]
                        ).mean(dim=0)
                        for index in range(3)
                    ]
                )
            )
            target_batch = torch.as_tensor(
                target[start:stop],
                dtype=torch.float32,
                device=cache["device"],
            )
            dice = _per_slice_dice(
                torch,
                batch,
                target_batch,
            )
            total = (
                vgg / cache["reference"]["vgg"]
                + config.HYBRID_DICE_WEIGHT
                * dice
                / cache["reference"]["dice"]
            )
            if need_grad:
                (total.sum() / values.shape[0]).backward()
        if need_grad:
            gradient[start:stop] = (
                batch.grad.detach().cpu().numpy().astype(onp.float32)
            )
        components = {
            "total": total,
            "vgg": vgg,
            "dice": dice,
            "shallow_feature": shallow_feature,
            "shallow_style": shallow_style,
        }
        for name, component in components.items():
            component_parts[name].append(
                component.detach().cpu().numpy()
            )
    per_slice = {
        name: onp.concatenate(parts).astype(onp.float32)
        for name, parts in component_parts.items()
    }
    return {
        **{
            name: onp.asarray(component.mean(), dtype=onp.float32)
            for name, component in per_slice.items()
        },
        **{
            f"per_slice_{name}": component
            for name, component in per_slice.items()
        },
        "gradient": gradient,
    }


def _components_and_grad(boundaries, need_grad):
    values = _as_plane_tuple(boundaries)
    plane_results = {
        plane: _plane_components_and_grad(
            plane,
            plane_values,
            need_grad,
        )
        for plane, plane_values in zip(PLANE_NAMES, values)
    }
    plane_components = onp.asarray(
        [
            [
                plane_results[plane][component]
                for component in COMPONENT_NAMES
            ]
            for plane in PLANE_NAMES
        ],
        dtype=onp.float32,
    )
    aggregate = aggregate_plane_components(plane_components)
    result = {
        **aggregate,
        "plane_components": plane_components,
        "planes": plane_results,
    }
    if need_grad:
        result["gradients"] = PlaneBoundaries(
            **{
                plane: plane_results[plane]["gradient"] / len(PLANE_NAMES)
                for plane in PLANE_NAMES
            }
        )
    return result


def aggregate_plane_components(plane_components):
    """Give XZ, YZ, and XY equal weight after each plane's slice mean."""
    values = onp.asarray(plane_components, dtype=onp.float32)
    expected_shape = (len(PLANE_NAMES), len(COMPONENT_NAMES))
    if values.shape != expected_shape:
        raise ValueError(
            "plane_components must have shape "
            f"{expected_shape}, got {values.shape}"
        )
    return {
        component: onp.asarray(values[:, index].mean(), onp.float32)
        for index, component in enumerate(COMPONENT_NAMES)
    }


def components_np(boundaries):
    """Return equal-plane aggregate and per-slice forward components."""
    return _components_and_grad(boundaries, need_grad=False)


def loss_and_grad_np(boundaries):
    """Return equal-plane components and gradients for three boundary arrays."""
    return _components_and_grad(boundaries, need_grad=True)


def is_cuda_out_of_memory(error):
    name = type(error).__name__.lower()
    message = str(error).lower()
    return (
        "outofmemory" in name
        or "cuda out of memory" in message
        or "cuda error: out of memory" in message
    )


def _callback_loss_aux_grad(xz, yz, xy):
    result = loss_and_grad_np(PlaneBoundaries(xz=xz, yz=yz, xy=xy))
    return (
        *(result[name] for name in COMPONENT_NAMES),
        result["plane_components"],
        result["gradients"].xz,
        result["gradients"].yz,
        result["gradients"].xy,
    )


def _jax_loss_aux_grad(xz, yz, xy):
    values = tuple(
        jnp.asarray(value, dtype=jnp.float32)
        for value in (xz, yz, xy)
    )
    specs = (
        *(
            jax.ShapeDtypeStruct((), jnp.float32)
            for _ in COMPONENT_NAMES
        ),
        jax.ShapeDtypeStruct(
            (len(PLANE_NAMES), len(COMPONENT_NAMES)),
            jnp.float32,
        ),
        *(jax.ShapeDtypeStruct(value.shape, jnp.float32) for value in values),
    )
    return jax.pure_callback(
        _callback_loss_aux_grad,
        specs,
        *values,
    )


@jax.custom_vjp
def vgg_loss_with_aux(xz, yz, xy):
    """Return equal-plane loss and nondifferentiated component monitors."""
    result = _jax_loss_aux_grad(xz, yz, xy)
    total, vgg, dice, shallow_feature, shallow_style = result[:5]
    plane_components = result[5]
    return total, (
        vgg,
        dice,
        shallow_feature,
        shallow_style,
        plane_components,
    )


def _vgg_loss_with_aux_fwd(xz, yz, xy):
    (
        total,
        vgg,
        dice,
        shallow_feature,
        shallow_style,
        plane_components,
        xz_gradient,
        yz_gradient,
        xy_gradient,
    ) = _jax_loss_aux_grad(xz, yz, xy)
    return (
        (
            total,
            (
                vgg,
                dice,
                shallow_feature,
                shallow_style,
                plane_components,
            ),
        ),
        (xz_gradient, yz_gradient, xy_gradient),
    )


def _vgg_loss_with_aux_bwd(gradients, cotangents):
    total_cotangent, _ = cotangents
    return tuple(
        jnp.asarray(total_cotangent, dtype=gradient.dtype) * gradient
        for gradient in gradients
    )


vgg_loss_with_aux.defvjp(
    _vgg_loss_with_aux_fwd,
    _vgg_loss_with_aux_bwd,
)


def metadata():
    settings = _require_settings()
    cache = _ensure_cache()
    return {
        "model": "vgg19",
        "weights": cache["weights_name"],
        "device": str(cache["device"]),
        "objective": "multiscale_shallow_relative_vgg_plus_soft_dice",
        "feature_layers": list(config.HYBRID_FEATURE_LAYERS),
        "style_layers": list(config.HYBRID_STYLE_LAYERS),
        "observation_sigmas_vgg_pixels": list(
            config.HYBRID_OBSERVATION_SIGMAS
        ),
        "feature_weight": config.HYBRID_FEATURE_WEIGHT,
        "style_weight": config.HYBRID_STYLE_WEIGHT,
        "dice_weight": config.HYBRID_DICE_WEIGHT,
        "component_names": list(COMPONENT_NAMES),
        "normalization_reference": cache["reference"],
        "normalization_constants_are_fixed": True,
        "plane_weights": {
            plane: 1.0 / len(PLANE_NAMES)
            for plane in PLANE_NAMES
        },
        "target_shapes": {
            plane: list(shape)
            for plane, shape in zip(
                PLANE_NAMES,
                (target.shape for target in settings["targets"]),
            )
        },
        "input_shapes": {
            plane: list(shape)
            for plane, shape in zip(
                PLANE_NAMES,
                settings["input_shapes"],
            )
        },
        "microbatch": settings["microbatch"],
        "feature_shapes": cache["feature_shapes"],
        "target_cache": (
            "cpu_per_plane_per_scale_shallow_features_and_style_grams"
        ),
        "feature_mask": False,
    }
