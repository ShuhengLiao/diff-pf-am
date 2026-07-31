"""Probe collapse sensitivity of VGG losses on grain-boundary images only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from src.pf.calibration.vgg_bridge import VGG19_LAYER_INDEX


PLANES = ("xz", "yz", "xy")
INPUT_SHAPES = {
    "xz": (128, 880),
    "yz": (128, 293),
    "xy": (293, 880),
}
OBSERVATION_SIGMAS = (0.0, 2.0, 6.0)
FEATURE_LAYERS = (
    "conv1_1",
    "conv1_2",
    "conv2_1",
    "conv2_2",
    "conv3_1",
    "conv3_2",
    "conv5_2",
)
SCORE_VARIANTS = (
    "current_raw",
    "current_style_raw",
    "current_content_raw",
    "current_relative",
    "shallow_feature_relative",
    "shallow_style_relative",
    "shallow_combined_relative",
    "multiscale_current_relative",
    "multiscale_shallow_feature_relative",
    "multiscale_shallow_combined_relative",
    "pixel_mse",
    "balanced_mse",
    "soft_dice",
)
GRADIENT_VARIANTS = (
    "current_raw",
    "current_relative",
    "shallow_combined_relative",
    "multiscale_shallow_combined_relative",
    "current_raw_plus_dice_0p3",
    "multiscale_shallow_plus_dice_0p3",
    "soft_dice",
)
GRADIENT_STATES = (
    "amplitude_0p25",
    "delete_0p50",
    "blank",
    "actual_final_soft",
)
REFERENCE_STATE = "delete_0p50"
EPSILON = 1.0e-12


def _plane_mean(values):
    return float(np.mean([np.mean(values[plane]) for plane in PLANES]))


def _shift_zero(values, pixels):
    output = np.zeros_like(values)
    output[:, pixels:, pixels:] = values[:, :-pixels, :-pixels]
    return output


def _delete_boundary(values, fraction, seed):
    random_state = np.random.default_rng(seed)
    keep = random_state.random(values.shape) >= fraction
    return values * keep


def _same_density_noise(values, seed):
    random_state = np.random.default_rng(seed)
    output = np.empty_like(values)
    for index, image in enumerate(values):
        density = float(np.mean(image > 0.5))
        output[index] = (
            random_state.random(image.shape) < density
        ).astype(values.dtype)
    return output


def _build_states(target, archive):
    states = {
        "identity": {
            "family": "identity",
            "severity": 0.0,
            "values": target,
        },
        "actual_initial_soft": {
            "family": "actual",
            "severity": None,
            "values": {
                plane: archive[f"initial_soft_beta100_{plane}"]
                for plane in PLANES
            },
        },
        "actual_initial_hard": {
            "family": "actual",
            "severity": None,
            "values": {
                plane: archive[f"initial_hard_{plane}"]
                for plane in PLANES
            },
        },
        "actual_final_soft": {
            "family": "actual",
            "severity": None,
            "values": {
                plane: archive[f"final_soft_beta100_{plane}"]
                for plane in PLANES
            },
        },
        "actual_final_hard": {
            "family": "actual",
            "severity": None,
            "values": {
                plane: archive[f"final_hard_{plane}"]
                for plane in PLANES
            },
        },
    }
    for amplitude in (0.75, 0.50, 0.25):
        name = f"amplitude_{f'{amplitude:.2f}'.replace('.', 'p')}"
        states[name] = {
            "family": "amplitude",
            "severity": 1.0 - amplitude,
            "values": {
                plane: target[plane] * amplitude
                for plane in PLANES
            },
        }
    states["blank"] = {
        "family": "amplitude",
        "severity": 1.0,
        "values": {
            plane: np.zeros_like(target[plane])
            for plane in PLANES
        },
    }
    for fraction in (0.10, 0.30, 0.50, 0.70):
        name = f"delete_{f'{fraction:.2f}'.replace('.', 'p')}"
        states[name] = {
            "family": "delete",
            "severity": fraction,
            "values": {
                plane: _delete_boundary(
                    target[plane],
                    fraction,
                    seed=1000 + 100 * plane_index + int(100 * fraction),
                )
                for plane_index, plane in enumerate(PLANES)
            },
        }
    for sigma in (0.5, 1.0, 2.0):
        name = f"blur_{str(sigma).replace('.', 'p')}"
        states[name] = {
            "family": "blur",
            "severity": sigma,
            "values": {
                plane: ndimage.gaussian_filter(
                    target[plane],
                    sigma=(0.0, sigma, sigma),
                    mode="reflect",
                ).astype(np.float32)
                for plane in PLANES
            },
        }
    for pixels in (1, 2, 4):
        states[f"shift_{pixels}"] = {
            "family": "shift",
            "severity": float(pixels),
            "values": {
                plane: _shift_zero(target[plane], pixels)
                for plane in PLANES
            },
        }
    for radius in (1, 2):
        states[f"dilate_{radius}"] = {
            "family": "dilate",
            "severity": float(radius),
            "values": {
                plane: ndimage.maximum_filter(
                    target[plane],
                    size=(1, 2 * radius + 1, 2 * radius + 1),
                    mode="nearest",
                ).astype(np.float32)
                for plane in PLANES
            },
        }
    states["slice_reverse"] = {
        "family": "topology",
        "severity": 1.0,
        "values": {
            plane: target[plane][::-1].copy()
            for plane in PLANES
        },
    }
    states["same_density_noise"] = {
        "family": "topology",
        "severity": 1.0,
        "values": {
            plane: _same_density_noise(target[plane], 2000 + plane_index)
            for plane_index, plane in enumerate(PLANES)
        },
    }
    return states


def _hard_f1(target, candidate):
    target_binary = target > 0.5
    candidate_binary = candidate > 0.5
    intersection = np.sum(target_binary & candidate_binary, axis=(1, 2))
    denominator = (
        np.sum(target_binary, axis=(1, 2))
        + np.sum(candidate_binary, axis=(1, 2))
    )
    return np.where(
        denominator > 0,
        2.0 * intersection / denominator,
        1.0,
    )


def _soft_dice_error(target, candidate):
    numerator = 2.0 * np.sum(target * candidate, axis=(1, 2))
    denominator = np.sum(
        target * target + candidate * candidate,
        axis=(1, 2),
    )
    return 1.0 - (numerator + 1.0e-8) / (denominator + 1.0e-8)


def _symmetric_chamfer(target, candidate):
    output = []
    for target_image, candidate_image in zip(target, candidate):
        target_binary = target_image > 0.5
        candidate_binary = candidate_image > 0.5
        diagonal = float(np.hypot(*target_binary.shape))
        if not np.any(target_binary) and not np.any(candidate_binary):
            output.append(0.0)
        elif not np.any(target_binary) or not np.any(candidate_binary):
            output.append(1.0)
        else:
            target_distance = ndimage.distance_transform_edt(~target_binary)
            candidate_distance = ndimage.distance_transform_edt(
                ~candidate_binary
            )
            output.append(
                0.5
                * (
                    np.mean(target_distance[candidate_binary])
                    + np.mean(candidate_distance[target_binary])
                )
                / diagonal
            )
    return np.asarray(output, dtype=np.float64)


def _morphology_metrics(target, candidate):
    by_plane = {}
    for plane in PLANES:
        target_values = target[plane]
        candidate_values = candidate[plane]
        by_plane[plane] = {
            "hard_f1": _hard_f1(target_values, candidate_values),
            "soft_dice_error": _soft_dice_error(
                target_values,
                candidate_values,
            ),
            "pixel_mse": np.mean(
                (candidate_values - target_values) ** 2,
                axis=(1, 2),
            ),
            "density_error": np.abs(
                np.mean(candidate_values, axis=(1, 2))
                - np.mean(target_values, axis=(1, 2))
            ),
            "symmetric_chamfer": _symmetric_chamfer(
                target_values,
                candidate_values,
            ),
        }
    return {
        metric: _plane_mean(
            {
                plane: by_plane[plane][metric]
                for plane in PLANES
            }
        )
        for metric in (
            "hard_f1",
            "soft_dice_error",
            "pixel_mse",
            "density_error",
            "symmetric_chamfer",
        )
    }


def _gaussian_kernel(torch, sigma, device):
    radius = max(1, int(np.ceil(3.0 * sigma)))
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
    wanted = {
        VGG19_LAYER_INDEX[name]: name
        for name in FEATURE_LAYERS
    }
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


def _gram(torch, values):
    flattened = values.flatten(2)
    return torch.bmm(flattened, flattened.transpose(1, 2)) / (
        flattened.shape[-1]
    )


def _relative_mse(torch, candidate, target, dimensions):
    numerator = torch.mean((candidate - target) ** 2, dim=dimensions)
    denominator = torch.mean(target**2, dim=dimensions)
    return numerator / torch.clamp(denominator, min=EPSILON)


def _feature_components(torch, target, candidate):
    raw_style = torch.stack(
        [
            torch.mean(
                (_gram(torch, candidate[name]) - _gram(torch, target[name]))
                ** 2,
                dim=(1, 2),
            )
            for name in ("conv2_1", "conv3_1")
        ]
    ).mean(dim=0)
    raw_content = torch.mean(
        (candidate["conv5_2"] - target["conv5_2"]) ** 2,
        dim=(1, 2, 3),
    )
    relative_style = torch.stack(
        [
            _relative_mse(
                torch,
                _gram(torch, candidate[name]),
                _gram(torch, target[name]),
                (1, 2),
            )
            for name in ("conv2_1", "conv3_1")
        ]
    ).mean(dim=0)
    relative_content = _relative_mse(
        torch,
        candidate["conv5_2"],
        target["conv5_2"],
        (1, 2, 3),
    )
    shallow_feature = torch.stack(
        [
            _relative_mse(
                torch,
                candidate[name],
                target[name],
                (1, 2, 3),
            )
            for name in ("conv1_2", "conv2_2", "conv3_2")
        ]
    ).mean(dim=0)
    shallow_style = torch.stack(
        [
            _relative_mse(
                torch,
                _gram(torch, candidate[name]),
                _gram(torch, target[name]),
                (1, 2),
            )
            for name in ("conv1_1", "conv2_1", "conv3_1")
        ]
    ).mean(dim=0)
    return {
        "current_raw": raw_style + 0.05 * raw_content,
        "current_style_raw": raw_style,
        "current_content_raw": raw_content,
        "current_relative": relative_style + 0.05 * relative_content,
        "shallow_feature_relative": shallow_feature,
        "shallow_style_relative": shallow_style,
        "shallow_combined_relative": 0.5
        * (shallow_feature + shallow_style),
    }


def _boundary_components(torch, target, candidate):
    difference = candidate - target
    pixel_mse = torch.mean(difference**2, dim=(1, 2))
    positive = target > 0.5
    density = torch.mean(positive.to(target.dtype), dim=(1, 2))
    positive_weight = 0.5 / torch.clamp(density, min=1.0e-6)
    negative_weight = 0.5 / torch.clamp(1.0 - density, min=1.0e-6)
    weights = torch.where(
        positive,
        positive_weight[:, None, None],
        negative_weight[:, None, None],
    )
    balanced_mse = torch.mean(weights * difference**2, dim=(1, 2))
    numerator = 2.0 * torch.sum(target * candidate, dim=(1, 2))
    denominator = torch.sum(
        target * target + candidate * candidate,
        dim=(1, 2),
    )
    soft_dice = 1.0 - (numerator + 1.0e-8) / (
        denominator + 1.0e-8
    )
    return {
        "pixel_mse": pixel_mse,
        "balanced_mse": balanced_mse,
        "soft_dice": soft_dice,
    }


def _score_state(
    torch,
    model,
    device,
    target,
    candidate,
    microbatch,
):
    per_plane = {}
    with torch.no_grad():
        for plane in PLANES:
            target_values = target[plane]
            candidate_values = candidate[plane]
            plane_parts = {name: [] for name in SCORE_VARIANTS}
            for start in range(0, len(target_values), microbatch):
                stop = min(start + microbatch, len(target_values))
                target_batch = torch.as_tensor(
                    target_values[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                candidate_batch = torch.as_tensor(
                    candidate_values[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                boundary = _boundary_components(
                    torch,
                    target_batch,
                    candidate_batch,
                )
                scale_components = []
                for sigma in OBSERVATION_SIGMAS:
                    combined = torch.cat((target_batch, candidate_batch))
                    features = _extract_features(
                        model,
                        _prepare_images(
                            torch,
                            combined,
                            INPUT_SHAPES[plane],
                            sigma,
                            device,
                        ),
                    )
                    count = target_batch.shape[0]
                    scale_components.append(
                        _feature_components(
                            torch,
                            {
                                name: values[:count]
                                for name, values in features.items()
                            },
                            {
                                name: values[count:]
                                for name, values in features.items()
                            },
                        )
                    )
                for name in (
                    "current_raw",
                    "current_style_raw",
                    "current_content_raw",
                    "current_relative",
                    "shallow_feature_relative",
                    "shallow_style_relative",
                    "shallow_combined_relative",
                ):
                    plane_parts[name].append(
                        scale_components[0][name].cpu().numpy()
                    )
                plane_parts["multiscale_current_relative"].append(
                    torch.stack(
                        [
                            values["current_relative"]
                            for values in scale_components
                        ]
                    ).mean(dim=0).cpu().numpy()
                )
                plane_parts[
                    "multiscale_shallow_feature_relative"
                ].append(
                    torch.stack(
                        [
                            values["shallow_feature_relative"]
                            for values in scale_components
                        ]
                    ).mean(dim=0).cpu().numpy()
                )
                plane_parts[
                    "multiscale_shallow_combined_relative"
                ].append(
                    torch.stack(
                        [
                            values["shallow_combined_relative"]
                            for values in scale_components
                        ]
                    ).mean(dim=0).cpu().numpy()
                )
                for name, values in boundary.items():
                    plane_parts[name].append(values.cpu().numpy())
            per_plane[plane] = {
                name: np.concatenate(parts)
                for name, parts in plane_parts.items()
            }
    return {
        name: _plane_mean(
            {
                plane: per_plane[plane][name]
                for plane in PLANES
            }
        )
        for name in SCORE_VARIANTS
    }, per_plane


def _add_hybrid_scores(score_rows):
    reference = score_rows[REFERENCE_STATE]
    reference_dice = max(reference["soft_dice"], EPSILON)
    for values in score_rows.values():
        current = values["current_raw"] / max(
            reference["current_raw"],
            EPSILON,
        )
        multiscale = values[
            "multiscale_shallow_combined_relative"
        ] / max(
            reference["multiscale_shallow_combined_relative"],
            EPSILON,
        )
        dice = values["soft_dice"] / reference_dice
        for weight in (0.1, 0.3, 1.0):
            suffix = str(weight).replace(".", "p")
            values[f"current_raw_plus_dice_{suffix}"] = (
                current + weight * dice
            )
            values[f"multiscale_shallow_plus_dice_{suffix}"] = (
                multiscale + weight * dice
            )


def _variant_batch_loss(
    torch,
    model,
    device,
    target,
    candidate,
    plane,
    variant,
    reference,
):
    boundary = _boundary_components(torch, target, candidate)
    if variant == "soft_dice":
        return boundary["soft_dice"]
    multiscale = variant.startswith("multiscale")
    sigmas = OBSERVATION_SIGMAS if multiscale else (0.0,)
    components = []
    for sigma in sigmas:
        target_features = _extract_features(
            model,
            _prepare_images(
                torch,
                target,
                INPUT_SHAPES[plane],
                sigma,
                device,
            ),
        )
        candidate_features = _extract_features(
            model,
            _prepare_images(
                torch,
                candidate,
                INPUT_SHAPES[plane],
                sigma,
                device,
            ),
        )
        components.append(
            _feature_components(
                torch,
                target_features,
                candidate_features,
            )
        )
    if variant == "current_raw":
        return components[0]["current_raw"]
    if variant == "current_relative":
        return components[0]["current_relative"]
    if variant == "shallow_combined_relative":
        return components[0]["shallow_combined_relative"]
    if variant == "multiscale_shallow_combined_relative":
        return torch.stack(
            [
                values["shallow_combined_relative"]
                for values in components
            ]
        ).mean(dim=0)
    if variant == "current_raw_plus_dice_0p3":
        return (
            components[0]["current_raw"]
            / max(reference["current_raw"], EPSILON)
            + 0.3
            * boundary["soft_dice"]
            / max(reference["soft_dice"], EPSILON)
        )
    if variant == "multiscale_shallow_plus_dice_0p3":
        return (
            torch.stack(
                [
                    values["shallow_combined_relative"]
                    for values in components
                ]
            ).mean(dim=0)
            / max(
                reference["multiscale_shallow_combined_relative"],
                EPSILON,
            )
            + 0.3
            * boundary["soft_dice"]
            / max(reference["soft_dice"], EPSILON)
        )
    raise ValueError(f"unknown gradient variant {variant!r}")


def _gradient_recovery(
    torch,
    model,
    device,
    target,
    candidate,
    microbatch,
    variant,
    reference,
):
    gradients = {}
    losses = []
    for plane in PLANES:
        target_values = target[plane]
        candidate_values = candidate[plane]
        plane_gradient = np.empty_like(candidate_values)
        plane_losses = []
        for start in range(0, len(target_values), microbatch):
            stop = min(start + microbatch, len(target_values))
            target_batch = torch.as_tensor(
                target_values[start:stop],
                dtype=torch.float32,
                device=device,
            )
            candidate_batch = torch.as_tensor(
                np.array(candidate_values[start:stop], copy=True),
                dtype=torch.float32,
                device=device,
            ).requires_grad_(True)
            per_slice = _variant_batch_loss(
                torch,
                model,
                device,
                target_batch,
                candidate_batch,
                plane,
                variant,
                reference,
            )
            (per_slice.mean() / len(PLANES)).backward()
            plane_gradient[start:stop] = (
                candidate_batch.grad.detach().cpu().numpy()
            )
            plane_losses.append(per_slice.detach().cpu().numpy())
        gradients[plane] = plane_gradient
        losses.append(np.concatenate(plane_losses).mean())

    dot = 0.0
    descent_norm_squared = 0.0
    recovery_norm_squared = 0.0
    missing_descent = []
    background_descent = []
    missing_positive_means = []
    background_positive_means = []
    boundary_absolute_mass = 0.0
    total_absolute_mass = 0.0
    for plane in PLANES:
        descent = -gradients[plane].astype(np.float64)
        recovery = (
            target[plane].astype(np.float64)
            - candidate[plane].astype(np.float64)
        )
        dot += float(np.vdot(descent, recovery))
        descent_norm_squared += float(np.vdot(descent, descent))
        recovery_norm_squared += float(np.vdot(recovery, recovery))
        missing = (target[plane] > 0.5) & (candidate[plane] < 0.1)
        background = target[plane] < 0.1
        target_boundary = target[plane] > 0.5
        positive_descent = np.maximum(descent, 0.0)
        absolute_descent = np.abs(descent)
        boundary_absolute_mass += float(
            np.sum(absolute_descent[target_boundary])
        )
        total_absolute_mass += float(np.sum(absolute_descent))
        if np.any(missing):
            missing_descent.append(np.mean(descent[missing] > 0.0))
            missing_positive_means.append(
                np.mean(positive_descent[missing])
            )
        if np.any(background):
            background_descent.append(np.mean(descent[background] > 0.0))
            background_positive_means.append(
                np.mean(positive_descent[background])
            )
    denominator = np.sqrt(
        descent_norm_squared * recovery_norm_squared
    )
    missing_positive_mean = (
        float(np.mean(missing_positive_means))
        if missing_positive_means
        else None
    )
    background_positive_mean = float(
        np.mean(background_positive_means)
    )
    return {
        "loss": float(np.mean(losses)),
        "descent_recovery_cosine": (
            dot / denominator if denominator > 0.0 else 0.0
        ),
        "gradient_l2_norm_float64": float(
            np.sqrt(descent_norm_squared)
        ),
        "recovery_directional_derivative": -dot,
        "missing_boundary_positive_descent_fraction": (
            float(np.mean(missing_descent))
            if missing_descent
            else None
        ),
        "background_positive_descent_fraction": float(
            np.mean(background_descent)
        ),
        "target_boundary_absolute_gradient_fraction": (
            boundary_absolute_mass / total_absolute_mass
            if total_absolute_mass > 0.0
            else 0.0
        ),
        "missing_boundary_positive_descent_mean": missing_positive_mean,
        "background_positive_descent_mean": background_positive_mean,
        "background_to_missing_positive_mean_ratio": (
            background_positive_mean / missing_positive_mean
            if missing_positive_mean is not None
            and missing_positive_mean > 0.0
            else None
        ),
    }, gradients


def _rank(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    unique, inverse, counts = np.unique(
        values,
        return_inverse=True,
        return_counts=True,
    )
    if np.any(counts > 1):
        for index in range(len(unique)):
            locations = np.flatnonzero(inverse == index)
            ranks[locations] = np.mean(ranks[locations])
    return ranks


def _spearman(left, right):
    left_rank = _rank(np.asarray(left, dtype=np.float64))
    right_rank = _rank(np.asarray(right, dtype=np.float64))
    if np.std(left_rank) == 0.0 or np.std(right_rank) == 0.0:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def _ranking_summary(states, score_rows, morphology_rows):
    synthetic_names = [
        name
        for name, state in states.items()
        if state["family"] != "actual"
    ]
    variants = list(score_rows["identity"])
    summaries = {}
    for variant in variants:
        losses = [score_rows[name][variant] for name in synthetic_names]
        summaries[variant] = {
            "spearman_soft_dice_error": _spearman(
                losses,
                [
                    morphology_rows[name]["soft_dice_error"]
                    for name in synthetic_names
                ],
            ),
            "spearman_one_minus_hard_f1": _spearman(
                losses,
                [
                    1.0 - morphology_rows[name]["hard_f1"]
                    for name in synthetic_names
                ],
            ),
            "spearman_symmetric_chamfer": _spearman(
                losses,
                [
                    morphology_rows[name]["symmetric_chamfer"]
                    for name in synthetic_names
                ],
            ),
            "blank_over_delete50": (
                score_rows["blank"][variant]
                / max(score_rows[REFERENCE_STATE][variant], EPSILON)
            ),
            "actual_final_over_initial_soft": (
                score_rows["actual_final_soft"][variant]
                / max(
                    score_rows["actual_initial_soft"][variant],
                    EPSILON,
                )
            ),
        }
        family_scores = []
        for family in ("amplitude", "delete", "blur", "shift", "dilate"):
            members = [
                (state["severity"], score_rows[name][variant])
                for name, state in states.items()
                if state["family"] == family
            ]
            members.append((0.0, score_rows["identity"][variant]))
            members.sort()
            family_scores.append(
                np.mean(
                    [
                        members[index + 1][1] >= members[index][1]
                        for index in range(len(members) - 1)
                    ]
                )
            )
        summaries[variant]["family_monotonicity"] = float(
            np.mean(family_scores)
        )
        summaries[variant]["composite_rank_score"] = float(
            np.mean(
                [
                    summaries[variant]["spearman_soft_dice_error"],
                    summaries[variant]["spearman_one_minus_hard_f1"],
                    summaries[variant]["spearman_symmetric_chamfer"],
                    summaries[variant]["family_monotonicity"],
                ]
            )
        )
    return summaries


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(boundaries_path, output_directory, *, device="cuda", microbatch=4):
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    numpy_directory = output / "numpy"
    report_directory = output / "reports"
    numpy_directory.mkdir()
    report_directory.mkdir()

    archive = np.load(boundaries_path)
    target = {
        plane: np.asarray(
            archive[f"target_hard_{plane}"],
            dtype=np.float32,
        )
        for plane in PLANES
    }
    states = _build_states(target, archive)

    import torch
    from torchvision.models import VGG19_Weights, vgg19

    torch_device = torch.device(device)
    weights = VGG19_Weights.DEFAULT
    model = vgg19(weights=weights).features.to(device=torch_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    score_rows = {}
    per_slice = {}
    morphology_rows = {}
    for state_index, (state_name, state) in enumerate(states.items()):
        print(
            f"score {state_index + 1}/{len(states)} {state_name}",
            flush=True,
        )
        morphology_rows[state_name] = _morphology_metrics(
            target,
            state["values"],
        )
        score_rows[state_name], state_per_slice = _score_state(
            torch,
            model,
            torch_device,
            target,
            state["values"],
            microbatch,
        )
        for plane in PLANES:
            for variant, values in state_per_slice[plane].items():
                per_slice[f"{state_name}_{plane}_{variant}"] = values

    _add_hybrid_scores(score_rows)
    ranking = _ranking_summary(states, score_rows, morphology_rows)

    reference = score_rows[REFERENCE_STATE]
    gradient_rows = {}
    gradient_maps = {}
    for state_name in GRADIENT_STATES:
        gradient_rows[state_name] = {}
        for variant in GRADIENT_VARIANTS:
            print(
                f"gradient {state_name} {variant}",
                flush=True,
            )
            gradient_values, gradients = _gradient_recovery(
                torch,
                model,
                torch_device,
                target,
                states[state_name]["values"],
                microbatch,
                variant,
                reference,
            )
            gradient_rows[state_name][variant] = gradient_values
            xz_gradient = gradients["xz"]
            gradient_maps[f"{state_name}_{variant}_xz_descent"] = (
                -xz_gradient[len(xz_gradient) // 2]
            )

    representative = {
        f"{state_name}_{plane}": states[state_name]["values"][plane][
            len(states[state_name]["values"][plane]) // 2
        ]
        for state_name in (
            "identity",
            "actual_initial_soft",
            "actual_final_soft",
            "amplitude_0p25",
            "delete_0p50",
            "blur_2p0",
            "shift_4",
            "dilate_2",
            "same_density_noise",
            "blank",
        )
        for plane in ("xz",)
    }
    np.savez_compressed(
        numpy_directory / "probe_data.npz",
        **per_slice,
        **representative,
        **gradient_maps,
    )

    variants = list(score_rows["identity"])
    score_csv_rows = []
    for state_name, state in states.items():
        for variant in variants:
            score_csv_rows.append(
                {
                    "state": state_name,
                    "family": state["family"],
                    "severity": state["severity"],
                    "variant": variant,
                    "loss": score_rows[state_name][variant],
                    **morphology_rows[state_name],
                }
            )
    _write_csv(report_directory / "loss_scores.csv", score_csv_rows)

    gradient_csv_rows = []
    for state_name, state_values in gradient_rows.items():
        for variant, values in state_values.items():
            gradient_csv_rows.append(
                {
                    "state": state_name,
                    "variant": variant,
                    **values,
                }
            )
    _write_csv(
        report_directory / "gradient_recovery.csv",
        gradient_csv_rows,
    )

    ranking_rows = [
        {"variant": variant, **values}
        for variant, values in ranking.items()
    ]
    ranking_rows.sort(
        key=lambda row: row["composite_rank_score"],
        reverse=True,
    )
    _write_csv(report_directory / "ranking.csv", ranking_rows)

    report = {
        "experiment": "boundary_vgg_collapse_image_probe",
        "phase_field_or_optimizer_executed": False,
        "input": str(boundaries_path),
        "planes": list(PLANES),
        "slice_counts": {
            plane: int(target[plane].shape[0])
            for plane in PLANES
        },
        "input_shapes": INPUT_SHAPES,
        "model": "torchvision VGG19",
        "weights": str(weights),
        "device": str(torch_device),
        "microbatch": int(microbatch),
        "observation_sigmas_vgg_pixels": list(OBSERVATION_SIGMAS),
        "current_loss": (
            "raw Gram MSE at conv2_1/conv3_1 plus "
            "0.05 raw feature MSE at conv5_2"
        ),
        "reference_state_for_hybrid_scaling": REFERENCE_STATE,
        "states": {
            name: {
                "family": state["family"],
                "severity": state["severity"],
                "morphology": morphology_rows[name],
                "scores": score_rows[name],
            }
            for name, state in states.items()
        },
        "gradient_recovery": gradient_rows,
        "ranking": ranking_rows,
        "artifacts": {
            "probe_data": "numpy/probe_data.npz",
            "loss_scores": "reports/loss_scores.csv",
            "gradient_recovery": "reports/gradient_recovery.csv",
            "ranking": "reports/ranking.csv",
        },
    }
    (report_directory / "probe.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["ranking"][:8], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, default=4)
    options = parser.parse_args()
    run(
        options.boundaries,
        options.output_dir,
        device=options.device,
        microbatch=options.microbatch,
    )


if __name__ == "__main__":
    main()
