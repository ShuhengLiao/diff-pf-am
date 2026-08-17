"""Probe a fixed 15 um eta-direct morphology objective for SS316L 5 um."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_WEIGHT,
    configure_vgg_target,
    roi_eta_boundary,
    roi_eta_boundary_15um,
    roi_hard_boundary,
    soft_dice_loss,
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
    EXPECTED_FIRED_COUNT,
    _compile_renderer_evaluator,
    _curve_comparison,
    _curve_report,
    _evaluate_eta_list,
    _forward_eta_record,
    _load_json,
    _load_path_points,
    _semantic_statistics,
    _write_json,
)
from src.pf.vgg_design import vgg_bridge


GRADIENT_EPSILON = 5.0e-5


def _make_physical_scale_loss_snapshot(result, target, scales):
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_melt = jnp.asarray(
        target["frozen"]["melt_mask_soft_xz"], dtype=jnp.float32
    )
    rendered = roi_eta_boundary_15um(
        result["eta_xz"], fixed_roi, bounding_box
    )
    vgg_raw, _ = vgg_bridge.vgg_loss_with_aux(rendered[None, ...])
    mask_raw = soft_dice_loss(result["melt_mask_soft_xz"], target_melt)
    vgg_normalized = vgg_raw / jnp.asarray(
        scales["vgg"], dtype=jnp.float32
    )
    mask_normalized = mask_raw / jnp.asarray(
        scales["mask"], dtype=jnp.float32
    )
    total = (
        vgg_normalized
        + mask_normalized
        + OVERFLOW_WEIGHT * result["overflow_loss"]
    )
    return {
        **result,
        "boundary_soft_roi": rendered,
        "vgg_roi_loss_normalized": vgg_normalized,
        "mask_loss_normalized": mask_normalized,
        "L_ref": total,
    }


def _validate_previous_probe(previous, points):
    if not bool(previous.get("attribution_valid", False)):
        raise RuntimeError("eta-direct renderer input was invalid")
    previous_points = previous["corrected_q_path"]["eta_direct"]["points"]
    if len(previous_points) != len(points):
        raise RuntimeError("eta-direct renderer path has the wrong length")
    for point, prior in zip(points, previous_points, strict=True):
        if float(prior["alpha"]) != point["alpha"]:
            raise RuntimeError("eta-direct renderer alpha grid changed")
        if not np.array_equal(
            np.asarray(prior["q"], dtype=np.float32), point["q"]
        ):
            raise RuntimeError("eta-direct renderer q path changed")


def _hard_boundary(eta, fixed_roi, bounding_box):
    ids = jnp.argmax(jnp.asarray(eta), axis=-1)
    return np.asarray(
        jax.device_get(roi_hard_boundary(ids, fixed_roi, bounding_box)),
        dtype=np.float32,
    )


def _save_comparison_figure(
    path,
    endpoint_eta,
    target_direct,
    target_coarse,
    fixed_roi,
    bounding_box,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figures.icces_figs.plot_style import apply_relative_frame_style

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7.0,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(
        3,
        3,
        figsize=(183.0 / 25.4, 93.0 / 25.4),
        constrained_layout=False,
    )
    column_labels = ("Hard boundary", "Eta-direct", "15 µm average")
    row_labels = (r"$\alpha=0.625$", r"$\alpha=0.75$", "Target")
    visible_axes = []
    for row, eta in enumerate(endpoint_eta):
        images = (
            _hard_boundary(eta, fixed_roi, bounding_box),
            np.asarray(
                jax.device_get(
                    roi_eta_boundary(
                        jnp.asarray(eta), fixed_roi, bounding_box
                    )
                ),
                dtype=np.float32,
            ),
            np.asarray(
                jax.device_get(
                    roi_eta_boundary_15um(
                        jnp.asarray(eta), fixed_roi, bounding_box
                    )
                ),
                dtype=np.float32,
            ),
        )
        for column, image in enumerate(images):
            axis = axes[row, column]
            axis.imshow(
                image,
                origin="lower",
                interpolation="nearest",
                cmap="magma",
                vmin=0.0,
                vmax=1.0,
                aspect="auto",
                rasterized=True,
            )
            axis.set_xticks(())
            axis.set_yticks(())
            if row == 0:
                axis.set_title(column_labels[column], pad=3.0)
            if column == 0:
                axis.set_ylabel(row_labels[row], labelpad=5.0)
            visible_axes.append(axis)

    axes[2, 0].axis("off")
    for column, image in ((1, target_direct), (2, target_coarse)):
        axis = axes[2, column]
        axis.imshow(
            image,
            origin="lower",
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            rasterized=True,
        )
        axis.set_xticks(())
        axis.set_yticks(())
        visible_axes.append(axis)
    axes[2, 1].set_ylabel(row_labels[2], labelpad=5.0)

    figure.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.04,
        top=0.92,
        wspace=0.08,
        hspace=0.28,
    )
    apply_relative_frame_style(visible_axes)
    figure.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def _validate_direct_curve(curve, previous_curve, coordinate_name):
    if len(curve["points"]) != len(previous_curve["points"]):
        raise RuntimeError(f"{coordinate_name} direct curve length changed")
    for current, previous in zip(
        curve["points"], previous_curve["points"], strict=True
    ):
        if float(current[coordinate_name]) != float(previous[coordinate_name]):
            raise RuntimeError(f"{coordinate_name} grid changed")
        if not np.isclose(
            float(current["vgg_loss_frozen_normalized"]),
            float(previous["vgg_loss_frozen_normalized"]),
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"{coordinate_name} direct VGG curve changed")


def _gradient_gate(direct, coarse):
    values = {
        "maximum_adjacent_boundary_l2": (
            float(coarse["maximum_adjacent_boundary_l2"]["value"]),
            float(direct["maximum_adjacent_boundary_l2"]["value"]),
        ),
        "boundary_l2_change_concentration": (
            float(coarse["boundary_l2_change_concentration"]),
            float(direct["boundary_l2_change_concentration"]),
        ),
        "maximum_adjacent_vgg_loss_abs": (
            float(coarse["maximum_adjacent_vgg_loss_abs"]["value"]),
            float(direct["maximum_adjacent_vgg_loss_abs"]["value"]),
        ),
        "vgg_loss_change_concentration": (
            float(coarse["vgg_loss_change_concentration"]),
            float(direct["vgg_loss_change_concentration"]),
        ),
    }
    gates = {
        name: {
            "coarse": coarse_value,
            "eta_direct": direct_value,
            "strictly_lower": bool(coarse_value < direct_value),
        }
        for name, (coarse_value, direct_value) in values.items()
    }
    return gates, all(row["strictly_lower"] for row in gates.values())


def _auxiliary_record(result, q, name):
    loss_device, auxiliary_device = result
    loss_device.block_until_ready()
    loss, auxiliary = jax.device_get((loss_device, auxiliary_device))
    if len(auxiliary) != 7:
        raise RuntimeError(f"{name} coarse aux contract changed")
    (
        process,
        fired,
        written,
        overflow,
        maximum_crossings,
        invalid_times,
        ordering_errors,
    ) = auxiliary
    loss = float(np.asarray(loss))
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    if not np.isfinite(loss) or not np.all(np.isfinite(process)):
        raise RuntimeError(f"{name} coarse result is non-finite")
    if fired.shape != written.shape or not np.array_equal(fired, written):
        raise RuntimeError(f"{name} coarse fired/written sets differ")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError(f"{name} coarse forward overflowed")
    if int(np.asarray(invalid_times)) != 0:
        raise RuntimeError(f"{name} coarse forward has invalid event times")
    if int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError(f"{name} coarse forward has ordering errors")
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(process[0]),
        "v_mm_per_s": float(process[1]),
        "loss": loss,
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "maximum_crossings": int(np.asarray(maximum_crossings)),
    }


def _run_gradient_probe(problem, target, scales, q):
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        loss_snapshot_fn=_make_physical_scale_loss_snapshot,
    )
    sample = jnp.asarray(q, dtype=jnp.float32)
    value_and_grad = jax.jit(jax.value_and_grad(forward, has_aux=True))
    compiled_value_and_grad = value_and_grad.lower(sample).compile()
    (loss_aux, gradient_device) = compiled_value_and_grad(sample)
    gradient_device.block_until_ready()
    current = _auxiliary_record(loss_aux, q, "q3")
    gradient = np.asarray(jax.device_get(gradient_device), dtype=np.float64)
    norm = float(np.linalg.norm(gradient))
    if gradient.shape != (2,) or not np.all(np.isfinite(gradient)):
        raise RuntimeError("coarse gradient is non-finite")
    if not np.isfinite(norm) or norm <= 1.0e-12:
        raise RuntimeError("coarse gradient cannot be normalized")
    direction = -gradient / norm
    q_down = np.asarray(q, dtype=np.float64) + GRADIENT_EPSILON * direction
    q_up = np.asarray(q, dtype=np.float64) - GRADIENT_EPSILON * direction
    compiled_forward = jax.jit(forward).lower(sample).compile()
    down = _auxiliary_record(
        compiled_forward(jnp.asarray(q_down, dtype=jnp.float32)),
        q_down,
        "down",
    )
    up = _auxiliary_record(
        compiled_forward(jnp.asarray(q_up, dtype=jnp.float32)),
        q_up,
        "up",
    )
    direction_valid = bool(
        down["loss"] < current["loss"] < up["loss"]
    )
    return {
        "executed": True,
        "epsilon": GRADIENT_EPSILON,
        "gradient": {
            "logP": float(gradient[0]),
            "logv": float(gradient[1]),
            "norm": norm,
        },
        "direction": {
            "logP": float(direction[0]),
            "logv": float(direction[1]),
        },
        "current": current,
        "down": down,
        "up": up,
        "direction_valid": direction_valid,
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    previous = _load_json(arguments.eta_direct_renderer)
    first_jump = _load_json(arguments.corrected_first_jump)
    points = _load_path_points(first_jump)
    _validate_previous_probe(previous, points)

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    if min(scales.values()) <= 0.0 or not np.all(np.isfinite(list(scales.values()))):
        raise RuntimeError("normalization scales are invalid")
    accepted = int(problem["bank"].accepted_count)
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_eta = np.asarray(target["frozen"]["eta_xz"], dtype=np.float32)
    target_direct = np.asarray(
        jax.device_get(
            roi_eta_boundary(jnp.asarray(target_eta), fixed_roi, bounding_box)
        ),
        dtype=np.float32,
    )
    target_coarse = np.asarray(
        jax.device_get(
            roi_eta_boundary_15um(
                jnp.asarray(target_eta), fixed_roi, bounding_box
            )
        ),
        dtype=np.float32,
    )
    if target_direct.shape != target_coarse.shape:
        raise RuntimeError("direct and coarse target shapes differ")
    if not np.all(np.isfinite(target_coarse)):
        raise RuntimeError("coarse target is non-finite")

    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    default_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
        return_final_fields=True,
    )
    sample_q = jnp.asarray(points[0]["q"], dtype=jnp.float32)
    compiled_default = jax.jit(default_forward).lower(sample_q).compile()
    records_by_index = {}
    for index in (5, 6):
        result = compiled_default(jnp.asarray(points[index]["q"]))
        records_by_index[index] = _forward_eta_record(
            result, points[index], accepted
        )
    endpoint_eta = (
        records_by_index[5]["eta_xz"],
        records_by_index[6]["eta_xz"],
    )
    endpoint_coarse = tuple(
        np.asarray(
            jax.device_get(
                roi_eta_boundary_15um(
                    jnp.asarray(eta), fixed_roi, bounding_box
                )
            ),
            dtype=np.float32,
        )
        for eta in endpoint_eta
    )
    semantic = {
        "alpha_0.625": _semantic_statistics(
            endpoint_eta[0], endpoint_coarse[0], fixed_roi, bounding_box
        ),
        "alpha_0.75": _semantic_statistics(
            endpoint_eta[1], endpoint_coarse[1], fixed_roi, bounding_box
        ),
    }
    semantic_valid = all(
        row["hard_boundary_mean_exceeds_nonboundary_mean"]
        for row in semantic.values()
    )
    figure_path = reports / "physical_scale_boundary_comparison.png"
    _save_comparison_figure(
        figure_path,
        endpoint_eta,
        target_direct,
        target_coarse,
        fixed_roi,
        bounding_box,
    )
    if not semantic_valid:
        report = {
            "scope": "fixed_15um_physical_scale_morphology_objective_probe",
            "semantic_sanity": semantic,
            "semantic_valid": False,
            "remaining_seven_pf_points_skipped": True,
            "gradient_probe": {"executed": False},
            "figure": figure_path.name,
            "interpretation": "coarse_renderer_rejected_by_semantic_sanity",
            "attribution_valid": False,
        }
        _write_json(
            reports / "physical_scale_morphology_objective_probe.json",
            report,
        )
        print(json.dumps({"event": "complete", **report}), flush=True)
        return

    for index, point in enumerate(points):
        if index in records_by_index:
            continue
        result = compiled_default(jnp.asarray(point["q"]))
        records_by_index[index] = _forward_eta_record(result, point, accepted)
    records = [records_by_index[index] for index in range(len(points))]
    eta_path = [record["eta_xz"] for record in records]
    source_eta = eta_path[5]
    destination_eta = eta_path[6]
    eta_interpolation = [
        source_eta + np.float32(alpha) * (destination_eta - source_eta)
        for alpha in ALPHAS
    ]

    configure_vgg_target(target_direct, device="cpu")
    direct_compiled = _compile_renderer_evaluator(
        roi_eta_boundary,
        jnp.asarray(source_eta),
        fixed_roi,
        bounding_box,
    )
    direct_interpolation_boundaries, direct_interpolation_losses = (
        _evaluate_eta_list(direct_compiled, eta_interpolation)
    )
    direct_path_boundaries, direct_path_losses = _evaluate_eta_list(
        direct_compiled, eta_path
    )

    configure_vgg_target(target_coarse, device="cpu")
    coarse_compiled = _compile_renderer_evaluator(
        roi_eta_boundary_15um,
        jnp.asarray(source_eta),
        fixed_roi,
        bounding_box,
    )
    coarse_interpolation_boundaries, coarse_interpolation_losses = (
        _evaluate_eta_list(coarse_compiled, eta_interpolation)
    )
    coarse_path_boundaries, coarse_path_losses = _evaluate_eta_list(
        coarse_compiled, eta_path
    )

    scale = scales["vgg"]
    direct_interpolation_curve = _curve_report(
        ALPHAS,
        direct_interpolation_boundaries,
        direct_interpolation_losses,
        scale,
        "lambda",
    )
    coarse_interpolation_curve = _curve_report(
        ALPHAS,
        coarse_interpolation_boundaries,
        coarse_interpolation_losses,
        scale,
        "lambda",
    )
    context = [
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
    direct_path_curve = _curve_report(
        ALPHAS,
        direct_path_boundaries,
        direct_path_losses,
        scale,
        "alpha",
        point_context=context,
    )
    coarse_path_curve = _curve_report(
        ALPHAS,
        coarse_path_boundaries,
        coarse_path_losses,
        scale,
        "alpha",
        point_context=context,
    )
    _validate_direct_curve(
        direct_interpolation_curve,
        previous["eta_interpolation"]["eta_direct"],
        "lambda",
    )
    _validate_direct_curve(
        direct_path_curve,
        previous["corrected_q_path"]["eta_direct"],
        "alpha",
    )

    gradient_gates, gradient_gate_passed = _gradient_gate(
        direct_path_curve, coarse_path_curve
    )
    if gradient_gate_passed:
        configure_vgg_target(target_coarse, device="cpu")
        gradient_probe = _run_gradient_probe(
            problem, target, scales, points[0]["q"]
        )
    else:
        gradient_probe = {
            "executed": False,
            "reason": "four_q_path_smoothing_gates_did_not_all_pass",
        }

    report = {
        "scope": "fixed_15um_physical_scale_morphology_objective_probe",
        "renderer": {
            "base": "occupancy_weighted_eta_direct_boundary",
            "boundary_grid_spacing_um": 2.5,
            "average_kernel": [7, 7],
            "sampling_center_span_um": 15.0,
            "padding": "edge_3_pixels_each_side",
            "stride": 1,
            "fixed_divisor": 49.0,
            "target_uses_identical_renderer": True,
        },
        "semantic_sanity": semantic,
        "semantic_valid": True,
        "eta_interpolation": {
            "eta_direct": direct_interpolation_curve,
            "physical_scale_15um": coarse_interpolation_curve,
            "comparison": _curve_comparison(
                direct_interpolation_curve,
                coarse_interpolation_curve,
                "lambda",
            ),
        },
        "corrected_q_path": {
            "eta_direct": direct_path_curve,
            "physical_scale_15um": coarse_path_curve,
            "comparison": _curve_comparison(
                direct_path_curve, coarse_path_curve, "alpha"
            ),
        },
        "gradient_gate": {
            "metrics": gradient_gates,
            "passed": gradient_gate_passed,
            "no_ratio_threshold": True,
        },
        "gradient_probe": gradient_probe,
        "normalization": {
            "frozen_vgg_scale": scale,
            "frozen_mask_scale": scales["mask"],
            "recalibrated": False,
            "mask_and_overflow_preserved_in_gradient_objective": True,
            "direct_and_coarse_absolute_vgg_losses_are_not_compared": True,
        },
        "figure": figure_path.name,
        "interpretation": "manual_physical_scale_curve_attribution_required",
        "attribution_valid": True,
        "no_adam_st_fd_gaussian_mlp_or_other_kernel_scale": True,
    }
    _write_json(
        reports / "physical_scale_morphology_objective_probe.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "semantic_valid": True,
                "gradient_gate_passed": gradient_gate_passed,
                "gradient_probe_executed": gradient_probe["executed"],
                "eta_interpolation": report["eta_interpolation"][
                    "comparison"
                ],
                "corrected_q_path": report["corrected_q_path"][
                    "comparison"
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
    value.add_argument("--eta-direct-renderer", type=Path, required=True)
    value.add_argument("--corrected-first-jump", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
