"""Attribute a corrected continuous-loss jump across configured VGG layers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_soft_boundary,
)
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_boundary_pf_integration_5um import (
    CAPACITY,
)
from src.pf.tasks.stochastic_gradient.probe_eta_direct_boundary_renderer_5um import (
    ALPHAS,
    _forward_eta_record,
    _load_json,
    _load_path_points,
    _validate_endpoint_inputs,
    _write_json,
)
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


SOURCE_INDEX = 5
DESTINATION_INDEX = 6
FULL_WEIGHTS = {
    "conv2_1": 0.5,
    "conv3_1": 0.5,
    "conv5_2": 0.05,
}
DEEP_WEIGHTS = {
    "conv3_1": 21.0 / 22.0,
    "conv5_2": 21.0 / 220.0,
}


def _validate_configuration():
    if tuple(vgg_config.STYLE_LAYERS) != ("conv2_1", "conv3_1"):
        raise RuntimeError("configured VGG style layers changed")
    if tuple(vgg_config.CONTENT_LAYERS) != ("conv5_2",):
        raise RuntimeError("configured VGG content layers changed")
    if float(vgg_config.STYLE_WEIGHT) != 1.0:
        raise RuntimeError("configured VGG style weight changed")
    if float(vgg_config.CONTENT_WEIGHT) != 0.05:
        raise RuntimeError("configured VGG content weight changed")
    if not np.isclose(sum(FULL_WEIGHTS.values()), 1.05):
        raise RuntimeError("full effective VGG weights do not close")
    if not np.isclose(sum(DEEP_WEIGHTS.values()), 1.05):
        raise RuntimeError("deep diagnostic VGG weights do not close")


def _flatten_components(result):
    values = {
        **{name: float(value) for name, value in result["style"].items()},
        **{name: float(value) for name, value in result["content"].items()},
    }
    if set(values) != set(FULL_WEIGHTS):
        raise RuntimeError("per-layer VGG result has unexpected layers")
    if not np.all(np.isfinite(list(values.values()))):
        raise RuntimeError("per-layer VGG distance is non-finite")
    return values


def _weighted_loss(components, weights):
    return float(
        sum(float(weights[name]) * float(components[name]) for name in weights)
    )


def _layer_record(boundary):
    result = vgg_bridge.layer_components_np(boundary[None, ...])
    return _flatten_components(result)


def _maximum_adjacent(rows, key, coordinate):
    index = int(np.argmax([abs(float(row[key])) for row in rows]))
    row = rows[index]
    return {
        f"{coordinate}_left": row[f"{coordinate}_left"],
        f"{coordinate}_right": row[f"{coordinate}_right"],
        "signed_change": float(row[key]),
        "absolute_change": abs(float(row[key])),
    }


def _concentration(rows, key):
    values = np.asarray([abs(float(row[key])) for row in rows], dtype=np.float64)
    total = float(np.sum(values))
    return float(np.max(values) / total) if total > 0.0 else 0.0


def _curve_report(coordinates, components, scale, coordinate):
    points = []
    for value, layer_values in zip(coordinates, components, strict=True):
        full_raw = _weighted_loss(layer_values, FULL_WEIGHTS)
        deep_raw = _weighted_loss(layer_values, DEEP_WEIGHTS)
        points.append(
            {
                coordinate: float(value),
                "layers": {
                    name: {
                        "raw_distance": float(layer_values[name]),
                        "frozen_normalized_distance": float(
                            layer_values[name] / scale
                        ),
                        "full_effective_weight": float(FULL_WEIGHTS[name]),
                        "full_weighted_raw_contribution": float(
                            FULL_WEIGHTS[name] * layer_values[name]
                        ),
                        "full_weighted_normalized_contribution": float(
                            FULL_WEIGHTS[name] * layer_values[name] / scale
                        ),
                    }
                    for name in FULL_WEIGHTS
                },
                "full_vgg_raw": full_raw,
                "full_vgg_frozen_normalized": float(full_raw / scale),
                "deep_diagnostic_raw": deep_raw,
                "deep_diagnostic_frozen_normalized": float(deep_raw / scale),
            }
        )

    adjacent = []
    for left, right in zip(points[:-1], points[1:], strict=True):
        adjacent.append(
            {
                f"{coordinate}_left": left[coordinate],
                f"{coordinate}_right": right[coordinate],
                "full_vgg_normalized_change": float(
                    right["full_vgg_frozen_normalized"]
                    - left["full_vgg_frozen_normalized"]
                ),
                "deep_diagnostic_normalized_change": float(
                    right["deep_diagnostic_frozen_normalized"]
                    - left["deep_diagnostic_frozen_normalized"]
                ),
            }
        )
    locked = next(
        row
        for row in adjacent
        if row[f"{coordinate}_left"] == 0.625
        and row[f"{coordinate}_right"] == 0.75
    )
    return {
        "points": points,
        "adjacent": adjacent,
        "locked_0.625_to_0.75": locked,
        "full_maximum_adjacent_change": _maximum_adjacent(
            adjacent, "full_vgg_normalized_change", coordinate
        ),
        "deep_maximum_adjacent_change": _maximum_adjacent(
            adjacent, "deep_diagnostic_normalized_change", coordinate
        ),
        "full_change_concentration": _concentration(
            adjacent, "full_vgg_normalized_change"
        ),
        "deep_change_concentration": _concentration(
            adjacent, "deep_diagnostic_normalized_change"
        ),
    }


def _validate_full_curve(curve, expected, coordinate, expected_key):
    if len(curve["points"]) != len(expected):
        raise RuntimeError(f"{coordinate} full VGG curve length changed")
    for current, prior in zip(curve["points"], expected, strict=True):
        if float(current[coordinate]) != float(prior[coordinate]):
            raise RuntimeError(f"{coordinate} grid changed")
        if not np.isclose(
            float(current["full_vgg_frozen_normalized"]),
            float(prior[expected_key]),
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"{coordinate} full VGG curve changed")


def _jump_attribution(curve, scale):
    source = curve["points"][SOURCE_INDEX]
    destination = curve["points"][DESTINATION_INDEX]
    contributions = {}
    for name in FULL_WEIGHTS:
        raw_change = float(
            destination["layers"][name]["raw_distance"]
            - source["layers"][name]["raw_distance"]
        )
        weighted_raw = float(FULL_WEIGHTS[name] * raw_change)
        contributions[name] = {
            "raw_distance_change": raw_change,
            "full_effective_weight": float(FULL_WEIGHTS[name]),
            "weighted_raw_contribution": weighted_raw,
            "weighted_normalized_contribution": float(weighted_raw / scale),
        }
    total_raw = float(
        destination["full_vgg_raw"] - source["full_vgg_raw"]
    )
    total_normalized = float(total_raw / scale)
    summed_raw = float(
        sum(row["weighted_raw_contribution"] for row in contributions.values())
    )
    summed_normalized = float(
        sum(
            row["weighted_normalized_contribution"]
            for row in contributions.values()
        )
    )
    if not np.isclose(
        summed_raw, total_raw, rtol=1.0e-6, atol=1.0e-8
    ) or not np.isclose(
        summed_normalized,
        total_normalized,
        rtol=1.0e-6,
        atol=1.0e-8,
    ):
        raise RuntimeError("per-layer jump contributions do not close")
    for row in contributions.values():
        row["unclipped_fraction_of_total_jump"] = (
            float(row["weighted_raw_contribution"] / total_raw)
            if total_raw != 0.0
            else None
        )
    return {
        "total_raw_jump": total_raw,
        "total_frozen_normalized_jump": total_normalized,
        "per_layer": contributions,
        "summed_raw_contributions": summed_raw,
        "summed_normalized_contributions": summed_normalized,
        "closure_valid": True,
    }


def _deep_distance_record(name, components, scale):
    raw = _weighted_loss(components, DEEP_WEIGHTS)
    return {
        "name": name,
        "raw_distance": raw,
        "frozen_normalized_distance": float(raw / scale),
        "finite": bool(np.isfinite(raw)),
        "strictly_nonzero": bool(raw > 0.0),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    _validate_configuration()
    renderer_attribution = _load_json(arguments.renderer_vgg_attribution)
    if not bool(renderer_attribution.get("attribution_valid", False)):
        raise RuntimeError("renderer-vgg-attribution input was invalid")
    first_jump = _load_json(arguments.corrected_first_jump)
    points = _load_path_points(first_jump)
    _validate_endpoint_inputs(points, renderer_attribution)

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scale = float(normalization["vgg"])
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError("invalid frozen VGG normalization")
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)
    forward = make_continuous_hard_forward(
        problem,
        target,
        {"vgg": scale, "mask": float(normalization["mask"])},
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_final_fields=True,
    )
    sample = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    compiled_forward = jax.jit(forward).lower(sample).compile()
    records = []
    for point in points:
        record = _forward_eta_record(
            compiled_forward(jnp.asarray(point["q"], dtype=jnp.float32)),
            point,
            accepted,
        )
        records.append(record)
        print(
            json.dumps(
                {
                    "event": "path_point",
                    "alpha": point["alpha"],
                    "loss": record["corrected_continuous_loss"],
                    "vgg": record["old_vgg_normalized_from_forward"],
                    "fired": record["fired_count"],
                }
            ),
            flush=True,
        )

    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])

    def render(eta):
        return roi_soft_boundary(eta, fixed_roi, bounding_box)

    compiled_renderer = jax.jit(render).lower(
        jnp.asarray(records[0]["eta_xz"], dtype=jnp.float32)
    ).compile()
    path_boundaries = []
    for record in records:
        boundary = np.asarray(
            jax.device_get(
                compiled_renderer(jnp.asarray(record["eta_xz"], dtype=jnp.float32))
            ),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(boundary)):
            raise RuntimeError("path boundary is non-finite")
        path_boundaries.append(boundary)
    path_components = [_layer_record(boundary) for boundary in path_boundaries]
    path_curve = _curve_report(ALPHAS, path_components, scale, "alpha")
    _validate_full_curve(
        path_curve,
        [
            {
                "alpha": record["alpha"],
                "vgg": record["old_vgg_normalized_from_forward"],
            }
            for record in records
        ],
        "alpha",
        "vgg",
    )

    source_eta = records[SOURCE_INDEX]["eta_xz"]
    destination_eta = records[DESTINATION_INDEX]["eta_xz"]
    interpolation_boundaries = []
    for value in ALPHAS:
        eta = source_eta + np.float32(value) * (
            destination_eta - source_eta
        )
        interpolation_boundaries.append(
            np.asarray(
                jax.device_get(
                    compiled_renderer(jnp.asarray(eta, dtype=jnp.float32))
                ),
                dtype=np.float32,
            )
        )
    interpolation_components = [
        _layer_record(boundary) for boundary in interpolation_boundaries
    ]
    interpolation_curve = _curve_report(
        ALPHAS, interpolation_components, scale, "lambda"
    )
    _validate_full_curve(
        interpolation_curve,
        renderer_attribution["eta_space_interpolation"]["beta_100"]["points"],
        "lambda",
        "vgg_loss_normalized",
    )

    pairwise = _flatten_components(
        vgg_bridge.layer_components_np(
            path_boundaries[DESTINATION_INDEX][None, ...],
            reference_boundaries=path_boundaries[SOURCE_INDEX][None, ...],
        )
    )
    distinctions = [
        _deep_distance_record(
            "target_to_alpha_0.625",
            path_components[SOURCE_INDEX],
            scale,
        ),
        _deep_distance_record(
            "target_to_alpha_0.75",
            path_components[DESTINATION_INDEX],
            scale,
        ),
        _deep_distance_record(
            "alpha_0.625_to_alpha_0.75", pairwise, scale
        ),
    ]
    distinction_valid = all(
        row["finite"] and row["strictly_nonzero"] for row in distinctions
    )
    if not distinction_valid:
        raise RuntimeError("deep diagnostic cannot distinguish morphology")

    report = {
        "scope": "configured_three_layer_vgg_jump_attribution",
        "configured_vgg": {
            "style_layers": list(vgg_config.STYLE_LAYERS),
            "content_layers": list(vgg_config.CONTENT_LAYERS),
            "style_weight": float(vgg_config.STYLE_WEIGHT),
            "content_weight": float(vgg_config.CONTENT_WEIGHT),
            "full_effective_layer_weights": FULL_WEIGHTS,
        },
        "deep_diagnostic_candidate": {
            "removed_layers": ["conv2_1"],
            "retained_layers": ["conv3_1", "conv5_2"],
            "effective_layer_weights": DEEP_WEIGHTS,
            "retained_relative_weight_conv3_to_conv5": 10.0,
            "total_weight": float(sum(DEEP_WEIGHTS.values())),
            "diagnostic_only_not_training_configuration": True,
        },
        "normalization": {
            "frozen_vgg_scale": scale,
            "recalibrated": False,
            "full_and_deep_absolute_losses_not_compared": True,
        },
        "corrected_q_path": path_curve,
        "eta_interpolation": interpolation_curve,
        "q_path_jump_attribution": _jump_attribution(path_curve, scale),
        "eta_interpolation_jump_attribution": _jump_attribution(
            interpolation_curve, scale
        ),
        "deep_morphology_distinction": {
            "distances": distinctions,
            "all_finite_and_nonzero": True,
            "distance_definition": (
                "renormalized conv3_1 Gram-MSE plus conv5_2 feature-MSE"
            ),
        },
        "validation": {
            "nine_exact_q_points": True,
            "all_points_fired_written_202": True,
            "full_vgg_path_matches_existing_objective": True,
            "full_vgg_eta_interpolation_matches_previous_probe": True,
            "per_layer_jump_closure": True,
        },
        "interpretation": "manual_shallow_vs_deep_jump_attribution_required",
        "attribution_valid": True,
        "no_gradient_adam_renderer_pf_nucleation_st_fd_gaussian_or_mlp": True,
    }
    _write_json(reports / "vgg_multiscale_jump_attribution.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "q_path_jump_attribution": report["q_path_jump_attribution"],
                "q_path_full_jump": path_curve["locked_0.625_to_0.75"][
                    "full_vgg_normalized_change"
                ],
                "q_path_deep_jump": path_curve["locked_0.625_to_0.75"][
                    "deep_diagnostic_normalized_change"
                ],
                "eta_full_jump": interpolation_curve[
                    "locked_0.625_to_0.75"
                ]["full_vgg_normalized_change"],
                "eta_deep_jump": interpolation_curve[
                    "locked_0.625_to_0.75"
                ]["deep_diagnostic_normalized_change"],
                "deep_morphology_distinction_valid": distinction_valid,
                "attribution_valid": True,
            }
        ),
        flush=True,
    )


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--tesr", type=Path, required=True)
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument(
        "--renderer-vgg-attribution", type=Path, required=True
    )
    value.add_argument("--corrected-first-jump", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
