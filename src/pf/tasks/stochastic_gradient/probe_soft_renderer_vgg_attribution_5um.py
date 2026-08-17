"""Attribute a corrected continuous-loss jump between renderer and VGG."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import boundary as boundary_module
from src.pf.ss316l_design.roi_vgg_design import (
    BOUNDARY_BETA,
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
from src.pf.tasks.stochastic_gradient.probe_corrected_fired_boundary_integration_5um import (
    _event_record,
)
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


LAMBDAS = np.linspace(0.0, 1.0, 9, dtype=np.float64)
BETAS = (100.0, 50.0, 20.0)
EXPECTED_FIRED_COUNT = 202


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _source_location(function):
    lines, first_line = inspect.getsourcelines(function)
    return {
        "module": function.__module__,
        "function": function.__name__,
        "first_line": int(first_line),
        "line_count": int(len(lines)),
    }


def _call_chain_audit():
    return {
        "boundary_beta_in_current_objective": float(BOUNDARY_BETA),
        "boundary_epsilon": float(vgg_config.BOUNDARY_EPSILON),
        "renderer": boundary_module.EDGE_CENTERED_RENDERER,
        "vgg": {
            "model": "torchvision VGG19 IMAGENET1K_V1",
            "style_layers": list(vgg_config.STYLE_LAYERS),
            "content_layers": list(vgg_config.CONTENT_LAYERS),
            "style_weight": float(vgg_config.STYLE_WEIGHT),
            "content_weight": float(vgg_config.CONTENT_WEIGHT),
            "input_shape": list(vgg_config.VGG_INPUT_SHAPE),
        },
        "operations": [
            "eta orientation-axis L2 normalization with maximum(norm, 1e-3)",
            "softmax(beta * normalized_eta) on the orientation axis",
            "adjacent-cell probability total variation using absolute value",
            "two-sided fixed ROI multiplication",
            "edge-centered algebraic boundary rendering and ROI crop",
            "boundary clamp to [0, 1]",
            "bilinear resize with align_corners=False",
            "grayscale-to-RGB replication and ImageNet normalization",
            "VGG19 convolution, ReLU, max-pool, Gram-MSE and feature-MSE",
        ],
        "piecewise_continuous_operations": [
            "maximum norm floor",
            "absolute value",
            "boundary clamp",
            "ReLU",
            "max-pool",
        ],
        "hidden_data_dependent_hard_operations": [],
        "explicitly_absent": [
            "argmax",
            "hard threshold",
            "binarization",
            "uint8 conversion",
            "data-dependent hard where in renderer",
        ],
        "source_locations": {
            "roi_soft_boundary": _source_location(roi_soft_boundary),
            "orientation_probabilities": _source_location(
                __import__(
                    "src.pf.ss316l_design.roi_vgg_design",
                    fromlist=["_orientation_probabilities"],
                )._orientation_probabilities
            ),
            "edge_centered_renderer": _source_location(
                boundary_module.edge_centered_boundary_from_edges
            ),
            "vgg_input_preparation": _source_location(
                vgg_bridge._prepare_images
            ),
            "vgg_component_loss": _source_location(
                vgg_bridge._per_slice_components
            ),
        },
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


def _maximum_interval(rows, key):
    index = int(np.argmax([float(row[key]) for row in rows]))
    row = rows[index]
    return {
        "lambda_left": row["lambda_left"],
        "lambda_right": row["lambda_right"],
        "value": float(row[key]),
    }


def _concentration(rows, key):
    values = np.asarray([abs(float(row[key])) for row in rows], dtype=np.float64)
    total = float(np.sum(values))
    return float(np.max(values) / total) if total > 0.0 else 0.0


def _curve_report(boundaries, losses):
    if len(boundaries) != len(LAMBDAS) or len(losses) != len(LAMBDAS):
        raise RuntimeError("interpolation curve has the wrong length")
    points = [
        {
            "lambda": float(value),
            "vgg_loss_normalized": float(loss),
        }
        for value, loss in zip(LAMBDAS, losses, strict=True)
    ]
    adjacent = []
    for index in range(1, len(LAMBDAS)):
        difference = _difference(boundaries[index - 1], boundaries[index])
        vgg_delta = float(losses[index] - losses[index - 1])
        adjacent.append(
            {
                "lambda_left": float(LAMBDAS[index - 1]),
                "lambda_right": float(LAMBDAS[index]),
                "boundary_l2_change": difference["l2"],
                "boundary_max_abs_change": difference["max_abs"],
                "boundary_rms_change": difference["rms"],
                "vgg_loss_change": vgg_delta,
                "vgg_loss_abs_change": abs(vgg_delta),
            }
        )
    return {
        "points": points,
        "adjacent": adjacent,
        "maximum_adjacent_boundary_l2": _maximum_interval(
            adjacent, "boundary_l2_change"
        ),
        "maximum_adjacent_boundary_max_abs": _maximum_interval(
            adjacent, "boundary_max_abs_change"
        ),
        "maximum_adjacent_vgg_loss_abs": _maximum_interval(
            adjacent, "vgg_loss_abs_change"
        ),
        "boundary_l2_change_concentration": _concentration(
            adjacent, "boundary_l2_change"
        ),
        "vgg_loss_change_concentration": _concentration(
            adjacent, "vgg_loss_abs_change"
        ),
    }


def _point_from_report(report, key):
    try:
        point = report["points"][key]
        q = np.asarray(point["q"], dtype=np.float32)
        loss = float(point["loss"])
        vgg = float(point["loss_components"]["vgg_roi_loss_normalized"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid final-attribution point {key}") from error
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"invalid q for {key}")
    if not np.isfinite(loss) or not np.isfinite(vgg):
        raise RuntimeError(f"invalid expected loss for {key}")
    return q, loss, vgg


def _endpoint_record(device_result, q, name, expected_loss, expected_vgg, accepted):
    record = _event_record(device_result, q, name, accepted)
    _, auxiliary = jax.device_get(device_result)
    diagnostics = {
        key: np.asarray(value) for key, value in auxiliary[-1].items()
    }
    eta = np.asarray(diagnostics["final_eta_xz"], dtype=np.float32)
    boundary = np.asarray(diagnostics["boundary_soft_roi"], dtype=np.float32)
    vgg = float(np.asarray(diagnostics["vgg_roi_loss_normalized"]))
    if eta.ndim != 3 or boundary.ndim != 2:
        raise RuntimeError(f"{name} final field shape changed")
    if record["fired_ids"].size != EXPECTED_FIRED_COUNT:
        raise RuntimeError(f"{name} fired count changed")
    if not np.isclose(
        record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(f"{name} total loss changed")
    if not np.isclose(vgg, expected_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} VGG loss changed")
    if not np.all(np.isfinite(eta)) or not np.all(np.isfinite(boundary)):
        raise RuntimeError(f"{name} final fields are non-finite")
    return {
        **record,
        "eta_xz": eta,
        "boundary_beta100": boundary,
        "vgg_beta100": vgg,
    }


def _evaluate_eta_curves(source_eta, destination_eta, fixed_roi, bounding_box, scale):
    def evaluate(eta, beta):
        boundary = roi_soft_boundary(
            eta, fixed_roi, bounding_box, beta=beta
        )
        raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        return boundary, raw / scale

    sample_beta = jnp.asarray(BETAS[0], dtype=source_eta.dtype)
    compiled = jax.jit(evaluate).lower(source_eta, sample_beta).compile()
    curves = {}
    endpoint_boundaries = {}
    for beta in BETAS:
        boundaries = []
        losses = []
        beta_value = jnp.asarray(beta, dtype=source_eta.dtype)
        for fraction in LAMBDAS:
            eta = source_eta + jnp.asarray(fraction, source_eta.dtype) * (
                destination_eta - source_eta
            )
            boundary_device, loss_device = compiled(eta, beta_value)
            loss_device.block_until_ready()
            boundary, loss = jax.device_get((boundary_device, loss_device))
            boundary = np.asarray(boundary, dtype=np.float32)
            loss = float(np.asarray(loss))
            if not np.all(np.isfinite(boundary)) or not np.isfinite(loss):
                raise RuntimeError(f"beta={beta:g} interpolation is non-finite")
            boundaries.append(boundary)
            losses.append(loss)
        curves[f"beta_{int(beta)}"] = _curve_report(boundaries, losses)
        endpoint_boundaries[float(beta)] = (boundaries[0], boundaries[-1])
    return curves, endpoint_boundaries


def _evaluate_image_curve(source_boundary, destination_boundary, scale):
    def evaluate(boundary):
        raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        return raw / scale

    compiled = jax.jit(evaluate).lower(source_boundary).compile()
    boundaries = []
    losses = []
    for fraction in LAMBDAS:
        boundary = source_boundary + jnp.asarray(
            fraction, source_boundary.dtype
        ) * (destination_boundary - source_boundary)
        loss_device = compiled(boundary)
        loss_device.block_until_ready()
        loss = float(np.asarray(jax.device_get(loss_device)))
        boundary_host = np.asarray(jax.device_get(boundary), dtype=np.float32)
        if not np.isfinite(loss) or not np.all(np.isfinite(boundary_host)):
            raise RuntimeError("image-space interpolation is non-finite")
        boundaries.append(boundary_host)
        losses.append(loss)
    return _curve_report(boundaries, losses)


def _validate_curve_endpoints(curves, source_vgg, destination_vgg):
    for name, curve in curves.items():
        if name != "beta_100":
            continue
        losses = [row["vgg_loss_normalized"] for row in curve["points"]]
        if not np.isclose(
            losses[0], source_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError("beta=100 source VGG endpoint changed")
        if not np.isclose(
            losses[-1], destination_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError("beta=100 destination VGG endpoint changed")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    previous = _load_json(arguments.final_attribution)
    if not bool(previous.get("attribution_valid", False)):
        raise RuntimeError("final-attribution input was invalid")
    source_q, source_loss, source_vgg = _point_from_report(
        previous, "alpha_0.625"
    )
    destination_q, destination_loss, destination_vgg = _point_from_report(
        previous, "alpha_0.75"
    )

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    vgg_scale = jnp.asarray(float(normalization["vgg"]), dtype=jnp.float32)
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)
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
    sample = jnp.asarray(source_q, dtype=jnp.float32)
    compiled_forward = jax.jit(forward).lower(sample).compile()
    source = _endpoint_record(
        compiled_forward(sample),
        source_q,
        "alpha_0.625",
        source_loss,
        source_vgg,
        accepted,
    )
    destination = _endpoint_record(
        compiled_forward(jnp.asarray(destination_q, dtype=jnp.float32)),
        destination_q,
        "alpha_0.75",
        destination_loss,
        destination_vgg,
        accepted,
    )
    if not np.array_equal(source["fired"], destination["fired"]):
        raise RuntimeError("endpoint fired sets changed")
    if not np.array_equal(source["sequence"], destination["sequence"]):
        raise RuntimeError("endpoint firing order changed")
    if source["eta_xz"].shape != destination["eta_xz"].shape:
        raise RuntimeError("endpoint eta shapes differ")

    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    source_eta = jnp.asarray(source["eta_xz"], dtype=jnp.float32)
    destination_eta = jnp.asarray(destination["eta_xz"], dtype=jnp.float32)
    eta_curves, endpoints = _evaluate_eta_curves(
        source_eta,
        destination_eta,
        fixed_roi,
        bounding_box,
        vgg_scale,
    )
    _validate_curve_endpoints(eta_curves, source_vgg, destination_vgg)
    source_boundary, destination_boundary = endpoints[100.0]
    if not np.allclose(
        source_boundary,
        source["boundary_beta100"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("beta=100 source boundary changed")
    if not np.allclose(
        destination_boundary,
        destination["boundary_beta100"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("beta=100 destination boundary changed")

    image_curve = _evaluate_image_curve(
        jnp.asarray(source_boundary),
        jnp.asarray(destination_boundary),
        vgg_scale,
    )
    image_losses = [
        row["vgg_loss_normalized"] for row in image_curve["points"]
    ]
    if not np.isclose(
        image_losses[0], source_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ) or not np.isclose(
        image_losses[-1], destination_vgg, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("image-space VGG endpoints do not close")

    report = {
        "scope": "postprocessing_only_eta_soft_boundary_vgg_attribution",
        "call_chain_audit": _call_chain_audit(),
        "endpoints": {
            "alpha_0.625": {
                "q": source_q.astype(float).tolist(),
                "P_W": float(source["process"][0]),
                "v_mm_per_s": float(source["process"][1]),
                "total_loss": source["loss"],
                "vgg_loss_normalized": source_vgg,
                "fired_count": int(source["fired_ids"].size),
                "written_count": int(np.count_nonzero(source["written"])),
                "eta_xz_shape": list(source["eta_xz"].shape),
                "boundary_shape": list(source_boundary.shape),
            },
            "alpha_0.75": {
                "q": destination_q.astype(float).tolist(),
                "P_W": float(destination["process"][0]),
                "v_mm_per_s": float(destination["process"][1]),
                "total_loss": destination["loss"],
                "vgg_loss_normalized": destination_vgg,
                "fired_count": int(destination["fired_ids"].size),
                "written_count": int(np.count_nonzero(destination["written"])),
                "eta_xz_shape": list(destination["eta_xz"].shape),
                "boundary_shape": list(destination_boundary.shape),
            },
        },
        "eta_space_interpolation": eta_curves,
        "image_space_interpolation_beta100": image_curve,
        "interpretation": "manual_renderer_vs_vgg_curve_attribution_required",
        "beta_variants_are_diagnostic_only": True,
        "no_pf_nucleation_renderer_objective_or_optimizer_change": True,
        "attribution_valid": True,
    }
    _write_json(reports / "soft_renderer_vgg_attribution.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "beta100": eta_curves["beta_100"][
                    "maximum_adjacent_boundary_l2"
                ],
                "beta50": eta_curves["beta_50"][
                    "maximum_adjacent_boundary_l2"
                ],
                "beta20": eta_curves["beta_20"][
                    "maximum_adjacent_boundary_l2"
                ],
                "image_space_max_vgg_change": image_curve[
                    "maximum_adjacent_vgg_loss_abs"
                ],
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
    value.add_argument("--final-attribution", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
