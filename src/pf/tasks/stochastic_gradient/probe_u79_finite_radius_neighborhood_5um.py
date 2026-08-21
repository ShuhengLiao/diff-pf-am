"""Probe a fixed finite-radius hard-forward neighborhood around beta10 u79.

Figure contract:
    Core conclusion: determine whether a strictly lower hard morphology loss
        exists at one of 24 fixed finite q-space offsets around update 79.
    Evidence: a loss-colored q-space neighborhood and a common-scale hard-IPF
        plate comparing u79, the best finite candidate, and Target.
    Archetype: quantitative scatter plus image plate; Python/matplotlib,
        PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.audit_beta10_late_gradient_5um import (
    _auxiliary,
    make_event_decomposition_evaluator,
)
from src.pf.tasks.stochastic_gradient.audit_hard_v2_zero_gradient_layers_5um import (
    _same_primal,
    _validate_result,
)
from src.pf.tasks.stochastic_gradient.audit_morphology_terminal_gradient_beta_5um import (
    normalizers_from_initial,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _track_xz,
    center_xz_artificial_boundary_mask,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _morphology_fields,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _draw_morphology,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CAPACITY,
    INITIAL_PROCESS,
    TARGET_PROCESS,
    _boundary_image,
    _boundary_mse,
    _hard_record,
    process_from_q,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
)
from src.pf.vgg_design import vgg_bridge


CENTER_UPDATE = 79
RADII = (0.02, 0.05, 0.10)
DIRECTION_LABELS = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
MELT_GUARD_TOLERANCE = 1.0e-12
CSV_NAME = "u79_finite_radius_neighborhood_5um.csv"
QSPACE_FIGURE_NAME = "u79_finite_radius_qspace_5um.png"
MORPHOLOGY_FIGURE_NAME = "u79_finite_radius_morphology_5um.png"

CSV_FIELDS = (
    "row_kind",
    "candidate_id",
    "direction_index",
    "direction",
    "theta_rad",
    "radius",
    "delta_qP",
    "delta_qv",
    "qP",
    "qv",
    "P",
    "v",
    "eligible",
    "exclusion_reason",
    "is_best_candidate",
    "is_accepted",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "L_image",
    "melt_guard",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "software_valid",
    "finite",
    "overflow_count",
    "invalid_time_count",
    "ordering_error_count",
    "gradient_source",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "direct_qP",
    "direct_qv",
    "direct_q_norm",
    "event_qP",
    "event_qv",
    "event_q_norm",
    "direct_event_total_qP",
    "direct_event_total_qv",
    "direct_event_total_q_norm",
    "direct_event_cancellation_ratio",
    "direct_event_closure_residual_norm",
    "direct_event_closure_limit",
    "direct_event_closure_passed",
)


def fixed_candidates(center_q):
    center = np.asarray(center_q, dtype=np.float64)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("center q must be a finite vector with shape (2,)")
    candidates = []
    for radius in RADII:
        for direction_index, direction in enumerate(DIRECTION_LABELS):
            theta = direction_index * np.pi / 4.0
            delta = radius * np.asarray((np.cos(theta), np.sin(theta)))
            q = np.asarray(center + delta, dtype=np.float32)
            candidates.append(
                {
                    "candidate_id": f"r{radius:.2f}_{direction}",
                    "direction_index": direction_index,
                    "direction": direction,
                    "theta_rad": theta,
                    "radius": radius,
                    "delta_q": np.asarray(delta, dtype=np.float64),
                    "q": q,
                }
            )
    return candidates


def select_best_candidate(rows):
    eligible = [
        row
        for row in rows
        if row["row_kind"] == "candidate" and bool(row["eligible"])
    ]
    if not eligible:
        raise RuntimeError("all 24 finite-radius candidates are ineligible")
    return min(
        eligible,
        key=lambda row: (
            float(row["L_image"]),
            float(row["radius"]),
            int(row["direction_index"]),
        ),
    )


def strictly_improves(center_row, candidate_row):
    return float(candidate_row["L_image"]) < float(center_row["L_image"])


def should_compute_candidate_gradient(center_row, candidate_row):
    return strictly_improves(center_row, candidate_row)


def conditionally_compute_selected_diagnostics(center_row, candidate_row, compute):
    if not should_compute_candidate_gradient(center_row, candidate_row):
        return False
    candidate_row.update(compute())
    return True


def _read_rows(path):
    with Path(path).resolve().open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _finite_float(row, field):
    value = float(row[field])
    if not np.isfinite(value):
        raise FloatingPointError(f"non-finite {field}")
    return value


def load_center_state(raw_segment, late_gradient_audit):
    raw_rows = _read_rows(raw_segment)
    if [int(row["global_update"]) for row in raw_rows] != list(range(50, 101)):
        raise RuntimeError("raw segment must contain global updates 50..100")
    raw = raw_rows[CENTER_UPDATE - 50]
    if int(raw["global_update"]) != CENTER_UPDATE:
        raise RuntimeError("raw center row is not update 79")
    if _finite_float(raw, "boundary_beta") != BOUNDARY_BETA:
        raise RuntimeError("raw center beta is not 10")
    normalizers = np.asarray(
        tuple(_finite_float(raw, field) for field in ("S0", "C0", "B0")),
        dtype=np.float64,
    )
    if not np.allclose(
        normalizers,
        np.asarray(EXPECTED_NORMALIZERS),
        rtol=1.0e-6,
        atol=1.0e-8,
    ):
        raise RuntimeError("raw center normalizers changed")
    q = np.asarray(
        (_finite_float(raw, "qP"), _finite_float(raw, "qv")), dtype=np.float32
    )
    process = np.asarray(process_from_q(q), dtype=np.float64)
    recorded_process = np.asarray(
        (
            _finite_float(raw, "power_W"),
            _finite_float(raw, "velocity_mm_per_s"),
        )
    )
    if not np.allclose(process, recorded_process, rtol=1.0e-6, atol=1.0e-5):
        raise RuntimeError("raw center q/process mismatch")
    if abs(_finite_float(raw, "melt_guard")) > MELT_GUARD_TOLERANCE:
        raise RuntimeError("raw center melt guard is nonzero")

    audit_rows = _read_rows(late_gradient_audit)
    matches = [row for row in audit_rows if int(row["update"]) == CENTER_UPDATE]
    if len(matches) != 1:
        raise RuntimeError("late-gradient audit must contain one update 79 row")
    audit = matches[0]
    for field in (
        "production_reproduction_passed",
        "direct_event_closure_passed",
    ):
        if audit[field] != "True":
            raise RuntimeError(f"late-gradient audit {field} is not true")
    raw_gradient = np.asarray(
        (
            _finite_float(raw, "gradient_qP"),
            _finite_float(raw, "gradient_qv"),
        ),
        dtype=np.float64,
    )
    audit_gradient = np.asarray(
        (_finite_float(audit, "total_qP"), _finite_float(audit, "total_qv")),
        dtype=np.float64,
    )
    if not np.allclose(raw_gradient, audit_gradient, rtol=1.0e-3, atol=1.0e-11):
        raise RuntimeError("raw and V2-4M center gradients differ")
    return {
        "q": q,
        "process": recorded_process,
        "normalizers": normalizers,
        "style_hat": _finite_float(raw, "normalized_style"),
        "content_hat": _finite_float(raw, "normalized_content"),
        "boundary_hat": _finite_float(raw, "normalized_boundary"),
        "L_image": _finite_float(raw, "image_loss"),
        "fired_count": int(raw["fired_count"]),
        "blocked_count": int(raw["blocked_count"]),
        "maximum_opportunities": int(raw["maximum_opportunities"]),
        "gradient": raw_gradient,
        "audit": audit,
    }


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    for directory in (reports, figures):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"output directory is not empty: {directory}")
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return reports, figures


def _configure_plotting():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.8,
        }
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in", width=0.88, length=3.0, top=False, right=False
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _diagnostic_fields_from_audit(audit):
    direct_norm = _finite_float(audit, "direct_q_norm")
    event_norm = _finite_float(audit, "event_q_norm")
    denominator = direct_norm + event_norm
    return {
        "gradient_source": "trajectory+V2-4M",
        "gradient_qP": _finite_float(audit, "total_qP"),
        "gradient_qv": _finite_float(audit, "total_qv"),
        "gradient_norm": _finite_float(audit, "total_q_norm"),
        "direct_qP": _finite_float(audit, "direct_qP"),
        "direct_qv": _finite_float(audit, "direct_qv"),
        "direct_q_norm": direct_norm,
        "event_qP": _finite_float(audit, "event_qP"),
        "event_qv": _finite_float(audit, "event_qv"),
        "event_q_norm": event_norm,
        "direct_event_total_qP": _finite_float(audit, "direct_event_total_qP"),
        "direct_event_total_qv": _finite_float(audit, "direct_event_total_qv"),
        "direct_event_total_q_norm": _finite_float(
            audit, "direct_event_total_q_norm"
        ),
        "direct_event_cancellation_ratio": _finite_float(
            audit, "direct_event_total_q_norm"
        )
        / denominator,
        "direct_event_closure_residual_norm": _finite_float(
            audit, "direct_event_closure_residual_norm"
        ),
        "direct_event_closure_limit": _finite_float(
            audit, "direct_event_closure_limit"
        ),
        "direct_event_closure_passed": True,
    }


def _blank_diagnostic_fields():
    return {field: "" for field in CSV_FIELDS[29:]}


def _center_row(center, record, hard_result):
    counts = _hard_counts(hard_result)
    row = {
        "row_kind": "center",
        "candidate_id": "u79",
        "direction_index": "",
        "direction": "",
        "theta_rad": "",
        "radius": 0.0,
        "delta_qP": 0.0,
        "delta_qv": 0.0,
        "qP": float(center["q"][0]),
        "qv": float(center["q"][1]),
        "P": float(center["process"][0]),
        "v": float(center["process"][1]),
        "eligible": True,
        "exclusion_reason": "",
        "is_best_candidate": False,
        "is_accepted": False,
        "style_hat": float(record["normalized_style"]),
        "content_hat": float(record["normalized_content"]),
        "boundary_hat": float(record["normalized_boundary"]),
        "L_image": float(record["image_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "fired_count": counts["fired_count"],
        "blocked_count": counts["blocked_count"],
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "software_valid": bool(record["software_valid"]),
        "finite": bool(hard_result["finite"]),
        "overflow_count": int(record["overflow_count"]),
        "invalid_time_count": int(record["invalid_time_count"]),
        "ordering_error_count": int(record["ordering_error_count"]),
    }
    row.update(_diagnostic_fields_from_audit(center["audit"]))
    row.update(
        {
            "gradient_source": "trajectory+V2-4M",
            "gradient_qP": float(center["gradient"][0]),
            "gradient_qv": float(center["gradient"][1]),
            "gradient_norm": float(np.linalg.norm(center["gradient"])),
        }
    )
    return row


def _invalid_candidate_row(spec, hard_result):
    process = np.asarray(process_from_q(spec["q"]), dtype=np.float64)
    counts = _hard_counts(hard_result)
    row = {
        "row_kind": "candidate",
        "candidate_id": spec["candidate_id"],
        "direction_index": spec["direction_index"],
        "direction": spec["direction"],
        "theta_rad": spec["theta_rad"],
        "radius": spec["radius"],
        "delta_qP": float(spec["delta_q"][0]),
        "delta_qv": float(spec["delta_q"][1]),
        "qP": float(spec["q"][0]),
        "qv": float(spec["q"][1]),
        "P": float(process[0]),
        "v": float(process[1]),
        "eligible": False,
        "exclusion_reason": "hard_result_invalid",
        "is_best_candidate": False,
        "is_accepted": False,
        "style_hat": "",
        "content_hat": "",
        "boundary_hat": "",
        "L_image": "",
        "melt_guard": "",
        "fired_count": counts["fired_count"],
        "blocked_count": counts["blocked_count"],
        "maximum_opportunities": int(hard_result["maximum_crossings"]),
        "software_valid": False,
        "finite": bool(hard_result["finite"]),
        "overflow_count": int(hard_result["overflow_count"]),
        "invalid_time_count": int(hard_result["invalid_time_count"]),
        "ordering_error_count": int(hard_result["ordering_error_count"]),
    }
    row.update(_blank_diagnostic_fields())
    return row


def _candidate_row(spec, record, hard_result):
    values = np.asarray(
        (
            record["normalized_style"],
            record["normalized_content"],
            record["normalized_boundary"],
            record["image_loss"],
            record["melt_guard"],
        ),
        dtype=np.float64,
    )
    finite = bool(np.all(np.isfinite(values)))
    guard_zero = bool(abs(float(record["melt_guard"])) <= MELT_GUARD_TOLERANCE)
    reasons = []
    if not finite:
        reasons.append("nonfinite_objective")
    if not guard_zero:
        reasons.append("melt_guard_nonzero")
    row = {
        "row_kind": "candidate",
        "candidate_id": spec["candidate_id"],
        "direction_index": spec["direction_index"],
        "direction": spec["direction"],
        "theta_rad": spec["theta_rad"],
        "radius": spec["radius"],
        "delta_qP": float(spec["delta_q"][0]),
        "delta_qv": float(spec["delta_q"][1]),
        "qP": float(spec["q"][0]),
        "qv": float(spec["q"][1]),
        "P": float(record["process"][0]),
        "v": float(record["process"][1]),
        "eligible": finite and guard_zero,
        "exclusion_reason": ";".join(reasons),
        "is_best_candidate": False,
        "is_accepted": False,
        "style_hat": float(record["normalized_style"]),
        "content_hat": float(record["normalized_content"]),
        "boundary_hat": float(record["normalized_boundary"]),
        "L_image": float(record["image_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "software_valid": bool(record["software_valid"]),
        "finite": bool(hard_result["finite"]),
        "overflow_count": int(record["overflow_count"]),
        "invalid_time_count": int(record["invalid_time_count"]),
        "ordering_error_count": int(record["ordering_error_count"]),
    }
    row.update(_blank_diagnostic_fields())
    return row


def _validate_center(center, row):
    comparisons = {
        "style": (row["style_hat"], center["style_hat"]),
        "content": (row["content_hat"], center["content_hat"]),
        "boundary": (row["boundary_hat"], center["boundary_hat"]),
        "L_image": (row["L_image"], center["L_image"]),
    }
    for name, (observed, expected) in comparisons.items():
        if not np.isclose(observed, expected, rtol=1.0e-5, atol=1.0e-6):
            raise RuntimeError(f"recomputed u79 {name} changed")
    if row["fired_count"] != center["fired_count"]:
        raise RuntimeError("recomputed u79 fired topology changed")
    if row["blocked_count"] != center["blocked_count"]:
        raise RuntimeError("recomputed u79 blocked topology changed")


def _write_csv(path, rows):
    if len(rows) != 25:
        raise RuntimeError(f"neighborhood CSV requires 25 rows, found {len(rows)}")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _save_qspace_figure(path, rows, best):
    _configure_plotting()
    center = rows[0]
    candidates = [
        row
        for row in rows[1:]
        if row["L_image"] != "" and np.isfinite(float(row["L_image"]))
    ]
    values = np.asarray([float(row["L_image"]) for row in [center, *candidates]])
    norm = mpl.colors.Normalize(vmin=float(np.min(values)), vmax=float(np.max(values)))
    figure, axis = plt.subplots(figsize=(110.0 / 25.4, 85.0 / 25.4))
    scatter = axis.scatter(
        [float(row["qP"]) for row in candidates],
        [float(row["qv"]) for row in candidates],
        c=[float(row["L_image"]) for row in candidates],
        cmap="cividis",
        norm=norm,
        s=29.0,
        marker="o",
        edgecolors="#202124",
        linewidths=0.45,
        zorder=2,
    )
    invalid = [row for row in rows[1:] if row not in candidates]
    if invalid:
        axis.scatter(
            [float(row["qP"]) for row in invalid],
            [float(row["qv"]) for row in invalid],
            color="#9E9E9E",
            marker="x",
            s=24.0,
            linewidths=0.8,
            label="Invalid",
            zorder=3,
        )
    axis.scatter(
        [float(center["qP"])],
        [float(center["qv"])],
        c=[float(center["L_image"])],
        cmap="cividis",
        norm=norm,
        marker="s",
        s=52.0,
        edgecolors="#202124",
        linewidths=1.1,
        label="u79",
        zorder=4,
    )
    axis.scatter(
        [float(best["qP"])],
        [float(best["qv"])],
        facecolors="none",
        edgecolors="#B23A48",
        marker="*",
        s=130.0,
        linewidths=1.2,
        label="Best candidate",
        zorder=5,
    )
    axis.set_xlabel(r"$q_P$")
    axis.set_ylabel(r"$q_v$")
    axis.set_aspect("equal", adjustable="box")
    _style_axis(axis)
    axis.legend(loc="best", frameon=False)
    colorbar = figure.colorbar(scatter, ax=axis, fraction=0.055, pad=0.04)
    colorbar.set_label(r"$L_{\mathrm{image}}$")
    colorbar.ax.tick_params(direction="in", width=0.88, length=3.0)
    colorbar.outline.set_edgecolor("#202124")
    colorbar.outline.set_linewidth(0.88)
    figure.subplots_adjust(left=0.16, right=0.88, bottom=0.16, top=0.97)
    figure.savefig(path, dpi=400, facecolor="white")
    plt.close(figure)


def _save_morphology_figure(path, problem, panels):
    _configure_plotting()
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(183.0 / 25.4, 55.0 / 25.4),
        gridspec_kw={"wspace": 0.16},
    )
    for index, (label, process, result) in enumerate(panels):
        _draw_morphology(
            axes[index],
            _morphology_fields(problem, result, colors),
            show_x=True,
            show_z=index == 0,
        )
        axes[index].text(
            0.5,
            1.08,
            f"{label}\nP={process[0]:.1f} W, v={process[1]:.1f} mm/s",
            transform=axes[index].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
            linespacing=1.05,
        )
    figure.subplots_adjust(left=0.07, right=0.97, bottom=0.20, top=0.82)
    figure.savefig(path, dpi=400, facecolor="white")
    plt.close(figure)


def _selected_diagnostics(
    q,
    expected_loss,
    hard_result,
    problem,
    parameters,
    terminal_image_loss,
    production_forward,
    n_steps,
):
    def q_objective(current_q):
        result = production_forward(process_from_q(current_q), parameters)
        image_loss = terminal_image_loss(result["eta"])
        return image_loss, _auxiliary(result, image_loss)

    q0 = jnp.zeros((2,), dtype=jnp.float32)
    compiled = jax.jit(jax.value_and_grad(q_objective, has_aux=True)).lower(q0).compile()
    value, _ = _run_compiled(compiled, jnp.asarray(q, dtype=jnp.float32))
    (loss_auxiliary, gradient_device) = value
    loss_device, auxiliary_device = loss_auxiliary
    loss, auxiliary, gradient = jax.device_get(
        (loss_device, auxiliary_device, gradient_device)
    )
    _validate_result(auxiliary, hard=False)
    _same_primal(hard_result, (("production", auxiliary),))
    if not np.isclose(float(loss), expected_loss, rtol=1.0e-5, atol=1.0e-6):
        raise RuntimeError("selected production primal loss changed")
    gradient = np.asarray(gradient, dtype=np.float64)
    if gradient.shape != (2,) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("selected production gradient is invalid")
    evaluator = make_event_decomposition_evaluator(
        problem, parameters, terminal_image_loss, n_steps
    )
    event = evaluator(q, expected_loss, hard_result, gradient)
    denominator = float(event["direct_q_norm"] + event["event_q_norm"])
    if denominator <= 0.0:
        raise RuntimeError("selected direct/event norms are both zero")
    return {
        "gradient_source": "selected-production",
        "gradient_qP": float(gradient[0]),
        "gradient_qv": float(gradient[1]),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "direct_qP": event["direct_qP"],
        "direct_qv": event["direct_qv"],
        "direct_q_norm": event["direct_q_norm"],
        "event_qP": event["event_qP"],
        "event_qv": event["event_qv"],
        "event_q_norm": event["event_q_norm"],
        "direct_event_total_qP": event["direct_event_total_qP"],
        "direct_event_total_qv": event["direct_event_total_qv"],
        "direct_event_total_q_norm": event["direct_event_total_q_norm"],
        "direct_event_cancellation_ratio": event["direct_event_total_q_norm"]
        / denominator,
        "direct_event_closure_residual_norm": event[
            "direct_event_closure_residual_norm"
        ],
        "direct_event_closure_limit": event["direct_event_closure_limit"],
        "direct_event_closure_passed": event["direct_event_closure_passed"],
    }


def run(output_dir, tesr_path, raw_segment, late_gradient_audit, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    reports, figures = _prepare_output(output_dir)
    center = load_center_state(raw_segment, late_gradient_audit)
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"finite-radius probe requires 5 um, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
    hard_compiled = jax.jit(lambda process: hard_forward(process, parameters)).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()

    initial_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    center_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(center["process"], dtype=jnp.float32)
    )
    initial, target, center_result = jax.device_get(
        (initial_device, target_device, center_device)
    )
    for name, result in (("Initial", initial), ("Target", target), ("u79", center_result)):
        if not _hard_result_valid(result):
            raise RuntimeError(f"{name} hard forward failed software gates")

    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    initial_boundary = _boundary_image(
        initial["eta"], shape, fixed_roi, bounding_box, boundary_beta=BOUNDARY_BETA
    )
    target_boundary = _boundary_image(
        target["eta"], shape, fixed_roi, bounding_box, boundary_beta=BOUNDARY_BETA
    )
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    normalizers = normalizers_from_initial(
        initial_components, _boundary_mse(initial_boundary, target_boundary)
    )
    if not np.allclose(
        normalizers, center["normalizers"], rtol=1.0e-5, atol=1.0e-6
    ):
        raise RuntimeError("recomputed beta10 normalizers changed")
    boundary_mask = center_xz_artificial_boundary_mask(shape)
    center_record = _hard_record(
        center["q"],
        center_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=BOUNDARY_BETA,
    )
    center_row = _center_row(center, center_record, center_result)
    _validate_center(center, center_row)
    rows = [center_row]

    best_result = None
    best_record = None
    for spec in fixed_candidates(center["q"]):
        result_device, elapsed = _run_compiled(
            hard_compiled, jnp.asarray(process_from_q(spec["q"]), dtype=jnp.float32)
        )
        result = jax.device_get(result_device)
        if not _hard_result_valid(result):
            row = _invalid_candidate_row(spec, result)
        else:
            record = _hard_record(
                spec["q"],
                result,
                fixed_roi=fixed_roi,
                bounding_box=bounding_box,
                target_boundary=target_boundary,
                normalizers=normalizers,
                shape=shape,
                spacing_um=spacing_um,
                boundary_mask=boundary_mask,
                boundary_beta=BOUNDARY_BETA,
            )
            row = _candidate_row(spec, record, result)
            if row["eligible"] and (
                best_record is None
                or (
                    float(row["L_image"]),
                    float(row["radius"]),
                    int(row["direction_index"]),
                )
                < (
                    float(best_record["L_image"]),
                    float(best_record["radius"]),
                    int(best_record["direction_index"]),
                )
            ):
                best_result = result
                best_record = row
        rows.append(row)
        print(
            json.dumps(
                {
                    "event": "candidate",
                    "candidate_id": row["candidate_id"],
                    "eligible": row["eligible"],
                    "L_image": row["L_image"],
                    "runtime_seconds": elapsed,
                }
            ),
            flush=True,
        )

    best = select_best_candidate(rows)
    if best_record is None or best_result is None or best is not best_record:
        raise RuntimeError("streaming best state does not match row selection")
    escaped = strictly_improves(center_row, best)
    best["is_best_candidate"] = True
    best["is_accepted"] = escaped

    if should_compute_candidate_gradient(center_row, best):
        fixed_roi_device = jax.lax.stop_gradient(
            jnp.asarray(fixed_roi, dtype=jnp.float32)
        )
        target_boundary_device = jax.lax.stop_gradient(
            jnp.asarray(target_boundary, dtype=jnp.float32)
        )
        weights = jax.lax.stop_gradient(
            jnp.asarray((0.5 / normalizers[0], 0.5 / normalizers[1]), jnp.float32)
        )
        boundary_scale = jax.lax.stop_gradient(
            jnp.asarray(normalizers[2], dtype=jnp.float32)
        )

        def terminal_image_loss(eta):
            rendered = roi_soft_boundary(
                _eta_xz(eta, shape),
                fixed_roi_device,
                bounding_box,
                beta=BOUNDARY_BETA,
            )
            weighted_vgg, _ = vgg_bridge.weighted_vgg_loss_with_aux(
                rendered[None, ...], weights
            )
            boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
            return weighted_vgg + boundary_mse / boundary_scale

        production_forward = make_hard_v2_backward_forward(
            problem,
            n_steps=n_steps,
            capacity=CAPACITY,
            backward_kind="time_only",
            q_occ_max=Q_OCC_MAX,
            remat_chunk_steps=REMAT_CHUNK_STEPS,
            remat_mode="two_level",
            pf_integrator="custom_vjp",
            fixed_pf_parameters=parameters,
        )
        conditionally_compute_selected_diagnostics(
            center_row,
            best,
            lambda: _selected_diagnostics(
                np.asarray((best["qP"], best["qv"]), dtype=np.float32),
                float(best["L_image"]),
                best_result,
                problem,
                parameters,
                terminal_image_loss,
                production_forward,
                n_steps,
            ),
        )

    csv_path = reports / CSV_NAME
    qspace_path = figures / QSPACE_FIGURE_NAME
    morphology_path = figures / MORPHOLOGY_FIGURE_NAME
    _write_csv(csv_path, rows)
    _save_qspace_figure(qspace_path, rows, best)
    best_label = "Selected" if escaped else "Best candidate"
    _save_morphology_figure(
        morphology_path,
        problem,
        (
            ("u79", center["process"], center_result),
            (best_label, (best["P"], best["v"]), best_result),
            ("Target", TARGET_PROCESS, target),
        ),
    )
    verdict = "ESCAPED" if escaped else "NO IMPROVEMENT"
    print(
        json.dumps(
            {
                "event": "complete",
                "verdict": verdict,
                "center_L_image": center_row["L_image"],
                "best_candidate": best["candidate_id"],
                "best_L_image": best["L_image"],
                "row_count": len(rows),
                "candidate_gradient_computed": escaped,
                "csv": str(csv_path),
                "qspace_figure": str(qspace_path),
                "morphology_figure": str(morphology_path),
            }
        ),
        flush=True,
    )
    return rows


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tesr-path", required=True)
    parser.add_argument("--raw-segment", required=True)
    parser.add_argument("--late-gradient-audit", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    args = _parse_args()
    run(
        args.output_dir,
        args.tesr_path,
        args.raw_segment,
        args.late_gradient_audit,
        n_steps=args.n_steps,
    )


if __name__ == "__main__":
    main()
