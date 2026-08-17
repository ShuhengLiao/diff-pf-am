"""Probe a beta-free eta-direct grain-boundary renderer for SS316L 5 um."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_eta_boundary,
    roi_hard_boundary,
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
from src.pf.tasks.stochastic_gradient.probe_corrected_fired_boundary_integration_5um import (
    _event_record,
)
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


ALPHAS = np.linspace(0.0, 1.0, 9, dtype=np.float64)
EXPECTED_FIRED_COUNT = 202


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_path_points(first_jump):
    raw_points = first_jump.get("points")
    if not isinstance(raw_points, list) or len(raw_points) != len(ALPHAS):
        raise RuntimeError("corrected-first-jump must contain nine points")
    points = []
    for expected_alpha, raw in zip(ALPHAS, raw_points, strict=True):
        alpha = float(raw["alpha"])
        q = np.asarray(raw["q"], dtype=np.float32)
        loss = float(raw["corrected_continuous_loss"])
        fired_count = int(raw["fired_count"])
        written_count = int(raw["written_count"])
        if alpha != float(expected_alpha):
            raise RuntimeError("corrected-first-jump alpha grid changed")
        if q.shape != (2,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"alpha={alpha:g} has invalid q")
        if not np.isfinite(loss):
            raise RuntimeError(f"alpha={alpha:g} has invalid loss")
        if fired_count != EXPECTED_FIRED_COUNT or written_count != fired_count:
            raise RuntimeError(f"alpha={alpha:g} event count changed")
        points.append(
            {
                "alpha": alpha,
                "q": q,
                "expected_loss": loss,
                "expected_fired_count": fired_count,
                "expected_written_count": written_count,
            }
        )
    return points


def _validate_endpoint_inputs(points, attribution):
    endpoints = attribution.get("endpoints", {})
    for alpha, key in ((0.625, "alpha_0.625"), (0.75, "alpha_0.75")):
        point = points[int(round(alpha * 8.0))]
        endpoint = endpoints.get(key)
        if not isinstance(endpoint, dict):
            raise RuntimeError(f"renderer attribution lacks {key}")
        q = np.asarray(endpoint["q"], dtype=np.float32)
        if not np.array_equal(q, point["q"]):
            raise RuntimeError(f"{key} q disagrees between inputs")
        if not np.isclose(
            float(endpoint["total_loss"]),
            point["expected_loss"],
            rtol=0.0,
            atol=0.0,
        ):
            raise RuntimeError(f"{key} loss disagrees between inputs")
        point["expected_vgg"] = float(endpoint["vgg_loss_normalized"])


def _forward_eta_record(device_result, point, accepted):
    name = f"alpha_{point['alpha']:g}"
    record = _event_record(device_result, point["q"], name, accepted)
    _, auxiliary = jax.device_get(device_result)
    diagnostics = {
        key: np.asarray(value) for key, value in auxiliary[-1].items()
    }
    eta = np.asarray(diagnostics["final_eta_xz"], dtype=np.float32)
    old_boundary = np.asarray(
        diagnostics["boundary_soft_roi"], dtype=np.float32
    )
    old_vgg = float(np.asarray(diagnostics["vgg_roi_loss_normalized"]))
    if not np.isclose(
        record["loss"],
        point["expected_loss"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError(f"{name} corrected loss changed")
    if record["fired_ids"].size != EXPECTED_FIRED_COUNT:
        raise RuntimeError(f"{name} fired count changed")
    if np.count_nonzero(record["written"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError(f"{name} written count changed")
    if eta.ndim != 3 or old_boundary.ndim != 2:
        raise RuntimeError(f"{name} final field shape changed")
    if not np.all(np.isfinite(eta)) or not np.all(np.isfinite(old_boundary)):
        raise RuntimeError(f"{name} final fields are non-finite")
    if not np.isfinite(old_vgg):
        raise RuntimeError(f"{name} old VGG loss is non-finite")
    expected_vgg = point.get("expected_vgg")
    if expected_vgg is not None and not np.isclose(
        old_vgg, expected_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(f"{name} old VGG endpoint changed")
    return {
        "alpha": point["alpha"],
        "q": point["q"].astype(np.float64),
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "corrected_continuous_loss": record["loss"],
        "old_vgg_normalized_from_forward": old_vgg,
        "fired_count": int(record["fired_ids"].size),
        "written_count": int(np.count_nonzero(record["written"])),
        "eta_xz": eta,
        "old_boundary_from_forward": old_boundary,
    }


def _difference(left, right):
    delta = np.asarray(right, dtype=np.float64) - np.asarray(
        left, dtype=np.float64
    )
    return {
        "l2": float(np.linalg.norm(delta.ravel())),
        "max_abs": float(np.max(np.abs(delta))),
        "rms": float(np.sqrt(np.mean(delta**2))),
    }


def _maximum_interval(rows, key, coordinate_name):
    index = int(np.argmax([float(row[key]) for row in rows]))
    row = rows[index]
    return {
        f"{coordinate_name}_left": row[f"{coordinate_name}_left"],
        f"{coordinate_name}_right": row[f"{coordinate_name}_right"],
        "value": float(row[key]),
    }


def _concentration(rows, key):
    values = np.asarray([abs(float(row[key])) for row in rows], dtype=np.float64)
    total = float(np.sum(values))
    return float(np.max(values) / total) if total > 0.0 else 0.0


def _curve_report(
    coordinates,
    boundaries,
    raw_losses,
    scale,
    coordinate_name,
    point_context=None,
):
    normalized = [float(value / scale) for value in raw_losses]
    points = []
    for index, coordinate in enumerate(coordinates):
        row = {
            coordinate_name: float(coordinate),
            "vgg_loss_raw": float(raw_losses[index]),
            "vgg_loss_frozen_normalized": normalized[index],
        }
        if point_context is not None:
            row.update(point_context[index])
        points.append(row)

    adjacent = []
    for index in range(1, len(coordinates)):
        difference = _difference(boundaries[index - 1], boundaries[index])
        raw_delta = float(raw_losses[index] - raw_losses[index - 1])
        normalized_delta = float(normalized[index] - normalized[index - 1])
        adjacent.append(
            {
                f"{coordinate_name}_left": float(coordinates[index - 1]),
                f"{coordinate_name}_right": float(coordinates[index]),
                "boundary_l2_change": difference["l2"],
                "boundary_max_abs_change": difference["max_abs"],
                "boundary_rms_change": difference["rms"],
                "vgg_loss_raw_change": raw_delta,
                "vgg_loss_raw_abs_change": abs(raw_delta),
                "vgg_loss_frozen_normalized_change": normalized_delta,
                "vgg_loss_frozen_normalized_abs_change": abs(
                    normalized_delta
                ),
            }
        )
    return {
        "points": points,
        "adjacent": adjacent,
        "maximum_adjacent_boundary_l2": _maximum_interval(
            adjacent, "boundary_l2_change", coordinate_name
        ),
        "maximum_adjacent_boundary_max_abs": _maximum_interval(
            adjacent, "boundary_max_abs_change", coordinate_name
        ),
        "maximum_adjacent_vgg_loss_abs": _maximum_interval(
            adjacent, "vgg_loss_frozen_normalized_abs_change", coordinate_name
        ),
        "boundary_l2_change_concentration": _concentration(
            adjacent, "boundary_l2_change"
        ),
        "vgg_loss_change_concentration": _concentration(
            adjacent, "vgg_loss_frozen_normalized_abs_change"
        ),
    }


def _compile_renderer_evaluator(renderer, sample_eta, fixed_roi, bounding_box):
    def evaluate(eta):
        boundary = renderer(eta, fixed_roi, bounding_box)
        raw_loss, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        return boundary, raw_loss

    return jax.jit(evaluate).lower(sample_eta).compile()


def _evaluate_eta_list(compiled, eta_values):
    boundaries = []
    raw_losses = []
    for eta in eta_values:
        boundary_device, loss_device = compiled(
            jnp.asarray(eta, dtype=jnp.float32)
        )
        loss_device.block_until_ready()
        boundary, loss = jax.device_get((boundary_device, loss_device))
        boundary = np.asarray(boundary, dtype=np.float32)
        loss = float(np.asarray(loss))
        if not np.all(np.isfinite(boundary)) or not np.isfinite(loss):
            raise RuntimeError("renderer/VGG evaluation is non-finite")
        if float(np.min(boundary)) < -1.0e-6 or float(np.max(boundary)) > 1.0 + 1.0e-6:
            raise RuntimeError("renderer output lies outside [0, 1]")
        boundaries.append(boundary)
        raw_losses.append(loss)
    return boundaries, raw_losses


def _semantic_statistics(eta, candidate, fixed_roi, bounding_box):
    orientation_ids = jnp.argmax(jnp.asarray(eta), axis=-1)
    hard_device = roi_hard_boundary(
        orientation_ids, fixed_roi, bounding_box
    )
    hard = np.asarray(jax.device_get(hard_device), dtype=np.float32)
    if hard.shape != candidate.shape:
        raise RuntimeError("hard and eta-direct boundary shapes differ")
    boundary_mask = hard > 0.0
    nonboundary_mask = hard == 0.0
    if not np.any(boundary_mask) or not np.any(nonboundary_mask):
        raise RuntimeError("hard-boundary semantic partition is empty")

    def statistics(mask):
        values = np.asarray(candidate[mask], dtype=np.float64)
        return {
            "count": int(values.size),
            "mean": float(np.mean(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }

    boundary = statistics(boundary_mask)
    nonboundary = statistics(nonboundary_mask)
    return {
        "hard_boundary_pixels": boundary,
        "hard_nonboundary_pixels": nonboundary,
        "hard_boundary_mean_exceeds_nonboundary_mean": bool(
            boundary["mean"] > nonboundary["mean"]
        ),
        "candidate_range": {
            "minimum": float(np.min(candidate)),
            "maximum": float(np.max(candidate)),
        },
    }


def _curve_comparison(old, new, coordinate_name):
    return {
        "coordinate": coordinate_name,
        "old_boundary_l2_concentration": old[
            "boundary_l2_change_concentration"
        ],
        "new_boundary_l2_concentration": new[
            "boundary_l2_change_concentration"
        ],
        "old_vgg_change_concentration": old[
            "vgg_loss_change_concentration"
        ],
        "new_vgg_change_concentration": new[
            "vgg_loss_change_concentration"
        ],
        "old_maximum_adjacent_boundary_l2": old[
            "maximum_adjacent_boundary_l2"
        ],
        "new_maximum_adjacent_boundary_l2": new[
            "maximum_adjacent_boundary_l2"
        ],
        "old_maximum_adjacent_vgg_loss_abs": old[
            "maximum_adjacent_vgg_loss_abs"
        ],
        "new_maximum_adjacent_vgg_loss_abs": new[
            "maximum_adjacent_vgg_loss_abs"
        ],
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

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
    accepted = int(problem["bank"].accepted_count)
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])

    target_eta = np.asarray(target["frozen"]["eta_xz"], dtype=np.float32)
    if target_eta.ndim != 3 or not np.all(np.isfinite(target_eta)):
        raise RuntimeError("target eta_xz is missing or invalid")
    target_eta_boundary = np.asarray(
        jax.device_get(
            roi_eta_boundary(
                jnp.asarray(target_eta), fixed_roi, bounding_box
            )
        ),
        dtype=np.float32,
    )
    if target_eta_boundary.shape != tuple(
        target["frozen"]["boundary_soft_roi"].shape
    ):
        raise RuntimeError("eta-direct target boundary shape changed")
    if not np.all(np.isfinite(target_eta_boundary)):
        raise RuntimeError("eta-direct target boundary is non-finite")

    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    forward = make_continuous_hard_forward(
        problem,
        target,
        {
            "vgg": float(normalization["vgg"]),
            "mask": float(normalization["mask"]),
        },
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_final_fields=True,
    )
    sample_q = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    compiled_forward = jax.jit(forward).lower(sample_q).compile()
    records_by_index = {}
    for index in (5, 6):
        point = points[index]
        result = compiled_forward(jnp.asarray(point["q"], dtype=jnp.float32))
        records_by_index[index] = _forward_eta_record(
            result, point, accepted
        )
    source_eta = records_by_index[5]["eta_xz"]
    destination_eta = records_by_index[6]["eta_xz"]

    configure_vgg_target(target_eta_boundary, device="cpu")
    endpoint_new_compiled = _compile_renderer_evaluator(
        roi_eta_boundary,
        jnp.asarray(source_eta),
        fixed_roi,
        bounding_box,
    )
    endpoint_new_boundaries, _ = _evaluate_eta_list(
        endpoint_new_compiled, (source_eta, destination_eta)
    )
    semantic = {
        "alpha_0.625": _semantic_statistics(
            source_eta,
            endpoint_new_boundaries[0],
            fixed_roi,
            bounding_box,
        ),
        "alpha_0.75": _semantic_statistics(
            destination_eta,
            endpoint_new_boundaries[1],
            fixed_roi,
            bounding_box,
        ),
    }
    semantic_valid = all(
        row["hard_boundary_mean_exceeds_nonboundary_mean"]
        for row in semantic.values()
    )
    if not semantic_valid:
        report = {
            "scope": "postprocessing_only_beta_free_eta_direct_boundary_probe",
            "renderer_definition": {
                "orientation_normalization": "eta / max(l2_norm(eta), 1e-3)",
                "occupancy": "clip(l2_norm(eta) / 1e-3, 0, 1)",
                "edge_strength": (
                    "occupancy_a * occupancy_b * "
                    "clip(1 - dot(unit_a, unit_b), 0, 1)"
                ),
                "boundary_epsilon": float(vgg_config.BOUNDARY_EPSILON),
                "target_uses_same_eta_direct_renderer": True,
                "production_objective_unchanged": True,
            },
            "semantic_sanity": semantic,
            "semantic_valid": False,
            "interpretation": "eta_direct_renderer_rejected_by_hard_boundary_sanity",
            "attribution_valid": False,
            "remaining_seven_pf_points_skipped": True,
        }
        _write_json(reports / "eta_direct_boundary_renderer_probe.json", report)
        print(json.dumps({"event": "complete", **report}), flush=True)
        return

    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    for index, point in enumerate(points):
        if index in records_by_index:
            continue
        result = compiled_forward(jnp.asarray(point["q"], dtype=jnp.float32))
        records_by_index[index] = _forward_eta_record(
            result, point, accepted
        )
    records = [records_by_index[index] for index in range(len(points))]
    eta_path = [record["eta_xz"] for record in records]
    eta_interpolation = [
        source_eta
        + np.float32(value) * (destination_eta - source_eta)
        for value in ALPHAS
    ]

    old_renderer = lambda eta, roi, box: roi_soft_boundary(
        eta, roi, box, beta=100.0
    )
    old_compiled = _compile_renderer_evaluator(
        old_renderer,
        jnp.asarray(source_eta),
        fixed_roi,
        bounding_box,
    )
    old_interp_boundaries, old_interp_losses = _evaluate_eta_list(
        old_compiled, eta_interpolation
    )
    old_path_boundaries, old_path_losses = _evaluate_eta_list(
        old_compiled, eta_path
    )
    for index, record in enumerate(records):
        if not np.allclose(
            old_path_boundaries[index],
            record["old_boundary_from_forward"],
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"alpha={record['alpha']:g} old boundary changed")
        if not np.isclose(
            old_path_losses[index] / scale,
            record["old_vgg_normalized_from_forward"],
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"alpha={record['alpha']:g} old VGG changed")

    configure_vgg_target(target_eta_boundary, device="cpu")
    new_compiled = _compile_renderer_evaluator(
        roi_eta_boundary,
        jnp.asarray(source_eta),
        fixed_roi,
        bounding_box,
    )
    new_interp_boundaries, new_interp_losses = _evaluate_eta_list(
        new_compiled, eta_interpolation
    )
    new_path_boundaries, new_path_losses = _evaluate_eta_list(
        new_compiled, eta_path
    )

    if not np.allclose(
        new_path_boundaries[5], endpoint_new_boundaries[0], rtol=0.0, atol=0.0
    ) or not np.allclose(
        new_path_boundaries[6], endpoint_new_boundaries[1], rtol=0.0, atol=0.0
    ):
        raise RuntimeError("eta-direct endpoint rendering changed after target reset")

    old_interp_curve = _curve_report(
        ALPHAS,
        old_interp_boundaries,
        old_interp_losses,
        scale,
        "lambda",
    )
    new_interp_curve = _curve_report(
        ALPHAS,
        new_interp_boundaries,
        new_interp_losses,
        scale,
        "lambda",
    )
    path_context = [
        {
            "q": record["q"].astype(float).tolist(),
            "P_W": record["P_W"],
            "v_mm_per_s": record["v_mm_per_s"],
            "corrected_continuous_loss": record[
                "corrected_continuous_loss"
            ],
            "fired_count": record["fired_count"],
            "written_count": record["written_count"],
        }
        for record in records
    ]
    old_path_curve = _curve_report(
        ALPHAS,
        old_path_boundaries,
        old_path_losses,
        scale,
        "alpha",
        point_context=path_context,
    )
    new_path_curve = _curve_report(
        ALPHAS,
        new_path_boundaries,
        new_path_losses,
        scale,
        "alpha",
        point_context=path_context,
    )

    report = {
        "scope": "postprocessing_only_beta_free_eta_direct_boundary_probe",
        "renderer_definition": {
            "orientation_normalization": "eta / max(l2_norm(eta), 1e-3)",
            "occupancy": "clip(l2_norm(eta) / 1e-3, 0, 1)",
            "edge_strength": (
                "occupancy_a * occupancy_b * "
                "clip(1 - dot(unit_a, unit_b), 0, 1)"
            ),
            "boundary_epsilon": float(vgg_config.BOUNDARY_EPSILON),
            "target_uses_same_eta_direct_renderer": True,
            "production_objective_unchanged": True,
        },
        "target": {
            "eta_xz_shape": list(target_eta.shape),
            "eta_direct_boundary_shape": list(target_eta_boundary.shape),
            "eta_direct_boundary_minimum": float(np.min(target_eta_boundary)),
            "eta_direct_boundary_maximum": float(np.max(target_eta_boundary)),
        },
        "semantic_sanity": semantic,
        "semantic_valid": semantic_valid,
        "eta_interpolation": {
            "old_beta100": old_interp_curve,
            "eta_direct": new_interp_curve,
            "comparison": _curve_comparison(
                old_interp_curve, new_interp_curve, "lambda"
            ),
        },
        "corrected_q_path": {
            "old_beta100": old_path_curve,
            "eta_direct": new_path_curve,
            "comparison": _curve_comparison(
                old_path_curve, new_path_curve, "alpha"
            ),
        },
        "normalization": {
            "frozen_vgg_scale": scale,
            "recalibrated": False,
            "old_new_absolute_losses_are_not_comparable": True,
        },
        "interpretation": (
            "manual_curve_shape_attribution_required"
            if semantic_valid
            else "eta_direct_renderer_rejected_by_hard_boundary_sanity"
        ),
        "attribution_valid": semantic_valid,
        "no_gradient_adam_st_fd_gaussian_mlp_or_new_q_points": True,
    }
    _write_json(reports / "eta_direct_boundary_renderer_probe.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "semantic_valid": semantic_valid,
                "eta_interpolation": report["eta_interpolation"][
                    "comparison"
                ],
                "corrected_q_path": report["corrected_q_path"][
                    "comparison"
                ],
                "attribution_valid": semantic_valid,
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
