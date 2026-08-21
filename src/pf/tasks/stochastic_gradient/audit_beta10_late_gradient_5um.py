"""Diagnose the late beta=10 morphology-gradient decay at six fixed states.

Figure contract:
- The upper panel shows which normalized loss components improve or regress.
- The lower panel shows whether component q-gradients weaken or cancel.
- Backend: Python/matplotlib, PNG only.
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
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.audit_hard_v2_zero_gradient_layers_5um import (
    NONZERO_TOLERANCE,
    TAU_PARITY_ATOL,
    TAU_PARITY_RTOL,
    _make_fixed_tau_function,
    _run_compiled,
    _same_primal,
    _validate_result,
    _vector_statistics,
)
from src.pf.tasks.stochastic_gradient.audit_morphology_terminal_gradient_beta_5um import (
    normalizers_from_initial,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _track_xz,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CAPACITY,
    INITIAL_PROCESS,
    TARGET_PROCESS,
    _boundary_mse,
    process_from_q,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
)
from src.pf.vgg_design import vgg_bridge


DIAGNOSTIC_UPDATES = (57, 70, 79, 85, 86, 95)
EVENT_UPDATES = (79, 85, 95)
REFERENCE_UPDATES = (57, 70)
LATE_UPDATES = (85, 86, 95)
CSV_NAME = "beta10_late_gradient_audit_5um.csv"
FIGURE_NAME = "beta10_late_gradient_audit_5um.png"
Q_CLOSURE_RTOL = 1.0e-3
Q_CLOSURE_ATOL = 1.0e-11
ETA_CLOSURE_RTOL = 1.0e-5
ETA_CLOSURE_ATOL = 1.0e-10
TRAJECTORY_GRADIENT_ATOL = 1.0e-11
ATTENUATION_REFERENCE = 0.1
CANCELLATION_REFERENCE = 0.1
EVENT_ATTENUATION_TRIGGER = 0.2

BASE_FIELDS = (
    "update",
    "boundary_beta",
    "qP",
    "qv",
    "P",
    "v",
    "S0",
    "C0",
    "B0",
    "style_hat",
    "content_hat",
    "boundary_hat",
    "L_image",
    "delta_style_hat",
    "delta_content_hat",
    "delta_boundary_hat",
    "delta_L_image",
    "next_L_image",
    "delta_qP",
    "delta_qv",
    "delta_q_norm",
    "style_eta_grad_norm",
    "style_eta_grad_max",
    "content_eta_grad_norm",
    "content_eta_grad_max",
    "boundary_eta_grad_norm",
    "boundary_eta_grad_max",
    "total_eta_grad_norm",
    "total_eta_grad_max",
    "eta_closure_residual_norm",
    "eta_closure_limit",
    "eta_closure_passed",
    "style_qP",
    "style_qv",
    "style_q_norm",
    "content_qP",
    "content_qv",
    "content_q_norm",
    "boundary_qP",
    "boundary_qv",
    "boundary_q_norm",
    "reconstructed_total_qP",
    "reconstructed_total_qv",
    "reconstructed_total_q_norm",
    "total_qP",
    "total_qv",
    "total_q_norm",
    "recorded_total_qP",
    "recorded_total_qv",
    "recorded_total_q_norm",
    "q_closure_residual_norm",
    "q_closure_limit",
    "q_closure_passed",
    "production_residual_norm",
    "production_reproduction_passed",
    "cos_style_content",
    "cos_style_boundary",
    "cos_content_boundary",
    "cancellation_ratio",
)

EVENT_FIELDS = (
    "resolved_event_count",
    "loss_tau_grad_norm",
    "loss_tau_grad_max",
    "tau_qP_jvp_norm",
    "tau_qP_jvp_max",
    "tau_qv_jvp_norm",
    "tau_qv_jvp_max",
    "direct_qP",
    "direct_qv",
    "direct_q_norm",
    "event_qP",
    "event_qv",
    "event_q_norm",
    "direct_event_total_qP",
    "direct_event_total_qv",
    "direct_event_total_q_norm",
    "event_contraction_residual_norm",
    "direct_event_closure_residual_norm",
    "direct_event_closure_limit",
    "direct_event_closure_passed",
    "event_qP_positive_sum",
    "event_qP_negative_sum",
    "event_qv_positive_sum",
    "event_qv_negative_sum",
)


def _read_rows(path):
    with Path(path).resolve().open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _float(row, field):
    value = row[field]
    if value == "":
        raise RuntimeError(f"field {field} is empty at update {row.get('update')}")
    output = float(value)
    if not np.isfinite(output):
        raise FloatingPointError(
            f"field {field} is non-finite at update {row.get('update')}"
        )
    return output


def _validate_segment(rows, expected_updates, name):
    updates = [int(row["global_update"]) for row in rows]
    if updates != list(expected_updates):
        raise RuntimeError(f"{name} updates do not match {expected_updates}")
    expected = np.asarray(EXPECTED_NORMALIZERS, dtype=np.float64)
    for row in rows:
        if _float(row, "boundary_beta") != BOUNDARY_BETA:
            raise RuntimeError(f"{name} beta changed at update {row['global_update']}")
        observed = np.asarray(
            (_float(row, "S0"), _float(row, "C0"), _float(row, "B0")),
            dtype=np.float64,
        )
        if not np.allclose(observed, expected, rtol=1.0e-6, atol=1.0e-8):
            raise RuntimeError(
                f"{name} normalizers changed at update {row['global_update']}"
            )
        q = np.asarray((_float(row, "qP"), _float(row, "qv")), dtype=np.float64)
        process = np.asarray(process_from_q(q), dtype=np.float64)
        recorded = np.asarray(
            (_float(row, "power_W"), _float(row, "velocity_mm_per_s")),
            dtype=np.float64,
        )
        if not np.allclose(process, recorded, rtol=1.0e-6, atol=1.0e-5):
            raise RuntimeError(f"{name} q/process mismatch at update {row['global_update']}")


def _validate_overlap(old_row, new_row):
    fields = (
        "boundary_beta",
        "qP",
        "qv",
        "power_W",
        "velocity_mm_per_s",
        "image_loss",
        "normalized_style",
        "normalized_content",
        "normalized_boundary",
        "S0",
        "C0",
        "B0",
        "fired_count",
        "blocked_count",
    )
    for field in fields:
        if not np.isclose(
            _float(old_row, field),
            _float(new_row, field),
            rtol=1.0e-6,
            atol=1.0e-8,
        ):
            raise RuntimeError(f"update 50 overlap differs in {field}")


def load_trajectory(segment_0000_0050, segment_0050_0100):
    old_rows = _read_rows(segment_0000_0050)
    new_rows = _read_rows(segment_0050_0100)
    _validate_segment(old_rows, range(51), "segment 0-50")
    _validate_segment(new_rows, range(50, 101), "segment 50-100")
    _validate_overlap(old_rows[-1], new_rows[0])
    full_rows = old_rows[:50] + new_rows
    if [int(row["global_update"]) for row in full_rows] != list(range(101)):
        raise RuntimeError("in-memory trajectory must be exactly updates 0..100")

    by_update = {int(row["global_update"]): row for row in new_rows}
    states = []
    for update in DIAGNOSTIC_UPDATES:
        row = by_update[update]
        following = by_update[update + 1]
        q = np.asarray((_float(row, "qP"), _float(row, "qv")), dtype=np.float64)
        next_q = np.asarray(
            (_float(following, "qP"), _float(following, "qv")), dtype=np.float64
        )
        gradient = np.asarray(
            (_float(row, "gradient_qP"), _float(row, "gradient_qv")),
            dtype=np.float64,
        )
        if _float(row, "melt_guard") > NONZERO_TOLERANCE:
            raise RuntimeError(f"update {update} melt guard is not zero")
        states.append(
            {
                "update": update,
                "q": q,
                "process": np.asarray(
                    (
                        _float(row, "power_W"),
                        _float(row, "velocity_mm_per_s"),
                    ),
                    dtype=np.float64,
                ),
                "image_loss": _float(row, "image_loss"),
                "style_hat": _float(row, "normalized_style"),
                "content_hat": _float(row, "normalized_content"),
                "boundary_hat": _float(row, "normalized_boundary"),
                "gradient": gradient,
                "outgoing_delta_q": next_q - q,
                "next_image_loss": _float(following, "image_loss"),
            }
        )
    return full_rows, states


def component_closure(style, content, boundary, total, *, eta=False):
    style = np.asarray(style, dtype=np.float64)
    content = np.asarray(content, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    reconstructed = 0.5 * style + 0.5 * content + boundary
    residual_norm = float(np.linalg.norm((reconstructed - total).reshape(-1)))
    scale = float(
        0.5 * np.linalg.norm(style.reshape(-1))
        + 0.5 * np.linalg.norm(content.reshape(-1))
        + np.linalg.norm(boundary.reshape(-1))
    )
    relative = ETA_CLOSURE_RTOL if eta else Q_CLOSURE_RTOL
    absolute = ETA_CLOSURE_ATOL if eta else Q_CLOSURE_ATOL
    limit = max(absolute, relative * scale)
    return {
        "reconstructed": reconstructed,
        "residual_norm": residual_norm,
        "limit": limit,
        "passed": bool(residual_norm <= limit),
    }


def cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= NONZERO_TOLERANCE or right_norm <= NONZERO_TOLERANCE:
        return None
    value = float(np.dot(left, right) / (left_norm * right_norm))
    if not np.isfinite(value):
        return None
    return float(np.clip(value, -1.0, 1.0))


def cancellation_ratio(style, content, boundary):
    style = np.asarray(style, dtype=np.float64)
    content = np.asarray(content, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    denominator = float(
        0.5 * np.linalg.norm(style)
        + 0.5 * np.linalg.norm(content)
        + np.linalg.norm(boundary)
    )
    if denominator <= NONZERO_TOLERANCE:
        return None
    total = 0.5 * style + 0.5 * content + boundary
    return float(np.linalg.norm(total) / denominator)


def _median_ratio(rows, field):
    by_update = {int(row["update"]): row for row in rows}
    reference = float(np.median([by_update[u][field] for u in REFERENCE_UPDATES]))
    late = float(np.median([by_update[u][field] for u in LATE_UPDATES]))
    if reference <= NONZERO_TOLERANCE:
        return None
    return late / reference


def should_run_event_decomposition(rows):
    by_update = {int(row["update"]): row for row in rows}
    terminal_alive = all(
        by_update[update][f"{name}_eta_grad_norm"] > NONZERO_TOLERANCE
        for update in EVENT_UPDATES
        for name in ("style", "content", "boundary")
    )
    clearly_cancelled = sum(
        by_update[update]["cancellation_ratio"] != ""
        and by_update[update]["cancellation_ratio"] <= CANCELLATION_REFERENCE
        and all(
            by_update[update][f"{name}_q_norm"] > NONZERO_TOLERANCE
            for name in ("style", "content", "boundary")
        )
        for update in EVENT_UPDATES
    ) >= 2
    weak_components = all(
        (ratio := _median_ratio(rows, f"{name}_q_norm")) is not None
        and ratio <= EVENT_ATTENUATION_TRIGGER
        for name in ("style", "content", "boundary", "total")
    )
    absolutely_weak = all(
        np.median(
            [by_update[update][f"{name}_q_norm"] for update in LATE_UPDATES]
        )
        <= NONZERO_TOLERANCE
        for name in ("style", "content", "boundary")
    )
    return bool(terminal_alive and not clearly_cancelled and (weak_components or absolutely_weak))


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


def _auxiliary(result, image_loss):
    return {
        "eta": result["eta"],
        "state": result["state"],
        "blocked": result["blocked"],
        "exact_opportunity_count": result["exact_opportunity_count"],
        "guard_only_opportunity_count": result["guard_only_opportunity_count"],
        "overflow_count": result["overflow_count"],
        "invalid_time_count": result["invalid_time_count"],
        "ordering_error_count": result["ordering_error_count"],
        "maximum_opportunities": result["maximum_opportunities"],
        "finite": result["finite"],
        "image_loss": image_loss,
    }


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in",
        width=0.88,
        length=3.0,
        top=False,
        right=False,
        colors="#202124",
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _plot_summary(path, trajectory, rows):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    updates = np.asarray([int(row["global_update"]) for row in trajectory])
    total = np.asarray([_float(row, "image_loss") for row in trajectory])
    style = np.asarray([_float(row, "normalized_style") for row in trajectory])
    content = np.asarray([_float(row, "normalized_content") for row in trajectory])
    boundary = np.asarray([_float(row, "normalized_boundary") for row in trajectory])
    selected = np.asarray(DIAGNOSTIC_UPDATES, dtype=np.int32)
    selected_indices = selected

    colors = {
        "style": "#2166AC",
        "content": "#7B6BA8",
        "boundary": "#B23A48",
        "total": "#202124",
    }
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(4.330709, 3.346457),
        sharex=True,
        gridspec_kw={"height_ratios": (1.15, 1.0), "hspace": 0.12},
    )
    total_line = axes[0].plot(
        updates, total, color=colors["total"], linewidth=1.45, label="Total"
    )[0]
    axes[0].plot(
        selected,
        total[selected_indices],
        linestyle="none",
        marker="o",
        markersize=3.0,
        color=colors["total"],
    )
    component_axis = axes[0].twinx()
    component_lines = []
    for name, values, label in (
        ("style", style, "Style"),
        ("content", content, "Content"),
        ("boundary", boundary, "Boundary"),
    ):
        component_lines.append(
            component_axis.plot(
                updates,
                values,
                color=colors[name],
                linewidth=1.15,
                label=label,
            )[0]
        )
        component_axis.plot(
            selected,
            values[selected_indices],
            linestyle="none",
            marker="o",
            markersize=2.8,
            color=colors[name],
        )
    axes[0].set_ylabel("Total loss")
    component_axis.set_ylabel("Normalized component")
    component_axis.grid(False)
    component_axis.tick_params(
        axis="y",
        direction="in",
        width=0.88,
        length=3.0,
        left=False,
        right=True,
        labelleft=False,
        labelright=True,
        colors="#202124",
    )
    for name, spine in component_axis.spines.items():
        spine.set_visible(name == "right")
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    axes[0].legend(
        (*component_lines, total_line),
        ("Style", "Content", "Boundary", "Total"),
        loc="upper right",
        ncol=2,
        frameon=False,
    )

    display_floor = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    for name, label in (
        ("style", "Style"),
        ("content", "Content"),
        ("boundary", "Boundary"),
        ("total", "Total"),
    ):
        values = np.asarray([row[f"{name}_q_norm"] for row in rows], dtype=np.float64)
        axes[1].plot(
            selected,
            np.maximum(values, display_floor),
            color=colors[name],
            linewidth=1.15 if name != "total" else 1.45,
            marker="o",
            markersize=3.0,
            label=label,
        )
    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"$\|dL_i/dq\|_2$")
    axes[1].set_xlabel("Update")
    axes[1].set_xlim(0, 100)
    axes[1].legend(loc="best", ncol=2, frameon=False)
    for axis in axes:
        _style_axis(axis)
    figure.subplots_adjust(left=0.16, right=0.84, bottom=0.15, top=0.97)
    figure.savefig(path, dpi=400, facecolor="white")
    plt.close(figure)


def _write_csv(path, rows, include_event):
    fields = list(BASE_FIELDS)
    if include_event:
        fields.extend(EVENT_FIELDS)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _event_cancellation_sums(cotangent, tau_qP, tau_qv):
    output = {}
    suppressed = False
    for name, values in (
        ("qP", cotangent * tau_qP),
        ("qv", cotangent * tau_qv),
    ):
        absolute_sum = float(np.sum(np.abs(values)))
        signed_sum = float(np.sum(values))
        if absolute_sum > NONZERO_TOLERANCE:
            suppressed |= abs(signed_sum) <= CANCELLATION_REFERENCE * absolute_sum
        output[f"event_{name}_positive_sum"] = float(
            np.sum(values[values > 0.0])
        )
        output[f"event_{name}_negative_sum"] = float(
            np.sum(values[values < 0.0])
        )
    return output if suppressed else {}


def make_event_decomposition_evaluator(
    problem,
    parameters,
    terminal_image_loss,
    n_steps,
):
    """Compile and return the validated direct/event diagnostic for one state."""
    accepted = int(problem["bank"].accepted_count)
    zero_offsets = jnp.zeros((accepted,), dtype=jnp.float32)
    diagnostic_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
        timing_diagnostic=True,
    )
    event_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
        stop_pf_temperature_gradient=True,
    )

    def result_for(q, forward, offsets=None):
        result = (
            forward(process_from_q(q), parameters)
            if offsets is None
            else forward(process_from_q(q), parameters, offsets)
        )
        loss = terminal_image_loss(result["eta"])
        return loss, _auxiliary(result, loss)

    def direct_objective(q):
        return result_for(q, diagnostic_forward, zero_offsets)

    def event_objective(q):
        return result_for(q, event_forward)

    def timing_objective(q, offsets):
        return result_for(jax.lax.stop_gradient(q), diagnostic_forward, offsets)

    q0 = jnp.zeros((2,), dtype=jnp.float32)
    direct_compiled = jax.jit(
        jax.value_and_grad(direct_objective, has_aux=True)
    ).lower(q0).compile()
    event_compiled = jax.jit(
        jax.value_and_grad(event_objective, has_aux=True)
    ).lower(q0).compile()
    timing_compiled = jax.jit(
        jax.value_and_grad(timing_objective, argnums=1, has_aux=True)
    ).lower(q0, zero_offsets).compile()
    fixed_tau = _make_fixed_tau_function(problem, parameters, n_steps)

    def fixed_tau_jvp(q, resolution_steps, tangent):
        return jax.jvp(
            lambda current: fixed_tau(current, resolution_steps),
            (q,),
            (tangent,),
        )

    tau_jvp_compiled = jax.jit(fixed_tau_jvp).lower(
        q0,
        jnp.full((accepted,), -1, dtype=jnp.int32),
        jnp.asarray((1.0, 0.0), dtype=jnp.float32),
    ).compile()
    def evaluate(q, expected_loss, hard_state, production_gradient):
        q = jnp.asarray(q, dtype=jnp.float32)
        direct_result, _ = _run_compiled(direct_compiled, q)
        event_result, _ = _run_compiled(event_compiled, q)
        timing_result, _ = _run_compiled(timing_compiled, q, zero_offsets)
        (direct_value, direct_gradient_device) = direct_result
        (event_value, event_gradient_device) = event_result
        (timing_value, timing_gradient_device) = timing_result
        direct_loss_device, direct_aux_device = direct_value
        event_loss_device, event_aux_device = event_value
        timing_loss_device, timing_aux_device = timing_value
        (
            direct_loss,
            direct_aux,
            direct_gradient,
            event_loss,
            event_aux,
            event_gradient,
            timing_loss,
            timing_aux,
            timing_gradient,
        ) = jax.device_get(
            (
                direct_loss_device,
                direct_aux_device,
                direct_gradient_device,
                event_loss_device,
                event_aux_device,
                event_gradient_device,
                timing_loss_device,
                timing_aux_device,
                timing_gradient_device,
            )
        )
        for auxiliary in (direct_aux, event_aux, timing_aux):
            _validate_result(auxiliary, hard=False)
        _same_primal(
            hard_state,
            (("direct", direct_aux), ("event", event_aux), ("timing", timing_aux)),
        )
        for name, loss in (
            ("direct", direct_loss),
            ("event", event_loss),
            ("timing", timing_loss),
        ):
            if not np.isclose(
                float(loss), expected_loss, rtol=1.0e-5, atol=1.0e-6
            ):
                raise RuntimeError(f"{name} event diagnostic primal loss changed")

        hard = hard_state
        resolved = np.asarray(hard["state"].resolved, dtype=bool)
        resolved_ids = np.flatnonzero(resolved).astype(np.int32)
        resolution_steps = np.asarray(hard["resolution_step"], dtype=np.int32)
        hard_tau = np.asarray(hard["resolution_fraction"], dtype=np.float64)[
            resolved_ids
        ]
        if resolved_ids.size == 0 or np.any(resolution_steps[resolved_ids] < 0):
            raise RuntimeError("resolved event trace is invalid")
        tau_qP_result, _ = _run_compiled(
            tau_jvp_compiled,
            q,
            jnp.asarray(resolution_steps, dtype=jnp.int32),
            jnp.asarray((1.0, 0.0), dtype=jnp.float32),
        )
        tau_qv_result, _ = _run_compiled(
            tau_jvp_compiled,
            q,
            jnp.asarray(resolution_steps, dtype=jnp.int32),
            jnp.asarray((0.0, 1.0), dtype=jnp.float32),
        )
        tau_primal_device, tau_qP_device = tau_qP_result
        _, tau_qv_device = tau_qv_result
        explicit_event_device = jnp.stack(
            (
                jnp.vdot(timing_gradient_device, tau_qP_device),
                jnp.vdot(timing_gradient_device, tau_qv_device),
            )
        )
        explicit_event_device.block_until_ready()
        tau_primal_all, tau_qP_all, tau_qv_all, explicit_event = jax.device_get(
            (tau_primal_device, tau_qP_device, tau_qv_device, explicit_event_device)
        )
        tau_primal = np.asarray(tau_primal_all, dtype=np.float64)[resolved_ids]
        tau_qP = np.asarray(tau_qP_all, dtype=np.float64)[resolved_ids]
        tau_qv = np.asarray(tau_qv_all, dtype=np.float64)[resolved_ids]
        if not np.allclose(
            tau_primal, hard_tau, rtol=TAU_PARITY_RTOL, atol=TAU_PARITY_ATOL
        ):
            raise RuntimeError("fixed-path tau differs")
        cotangent = np.asarray(timing_gradient, dtype=np.float64)[resolved_ids]
        direct_gradient = np.asarray(direct_gradient, dtype=np.float64)
        event_gradient = np.asarray(event_gradient, dtype=np.float64)
        explicit_event = np.asarray(explicit_event, dtype=np.float64)
        event_residual = explicit_event - event_gradient
        total = direct_gradient + event_gradient
        production = np.asarray(production_gradient, dtype=np.float64)
        scale = float(np.linalg.norm(direct_gradient) + np.linalg.norm(event_gradient))
        limit = max(Q_CLOSURE_ATOL, Q_CLOSURE_RTOL * scale)
        closure_residual = total - production
        if np.linalg.norm(event_residual) > max(
            Q_CLOSURE_ATOL, Q_CLOSURE_RTOL * np.linalg.norm(event_gradient)
        ):
            raise RuntimeError("event contraction closure failed")
        if np.linalg.norm(closure_residual) > limit:
            raise RuntimeError("direct/event closure failed")
        tau_stats = _vector_statistics(cotangent)
        tau_qP_stats = _vector_statistics(tau_qP)
        tau_qv_stats = _vector_statistics(tau_qv)
        output = {
                "resolved_event_count": int(resolved_ids.size),
                "loss_tau_grad_norm": tau_stats["norm"],
                "loss_tau_grad_max": tau_stats["max"],
                "tau_qP_jvp_norm": tau_qP_stats["norm"],
                "tau_qP_jvp_max": tau_qP_stats["max"],
                "tau_qv_jvp_norm": tau_qv_stats["norm"],
                "tau_qv_jvp_max": tau_qv_stats["max"],
                "direct_qP": float(direct_gradient[0]),
                "direct_qv": float(direct_gradient[1]),
                "direct_q_norm": float(np.linalg.norm(direct_gradient)),
                "event_qP": float(event_gradient[0]),
                "event_qv": float(event_gradient[1]),
                "event_q_norm": float(np.linalg.norm(event_gradient)),
                "direct_event_total_qP": float(total[0]),
                "direct_event_total_qv": float(total[1]),
                "direct_event_total_q_norm": float(np.linalg.norm(total)),
                "event_contraction_residual_norm": float(
                    np.linalg.norm(event_residual)
                ),
                "direct_event_closure_residual_norm": float(
                    np.linalg.norm(closure_residual)
                ),
                "direct_event_closure_limit": limit,
                "direct_event_closure_passed": True,
            }
        output.update(_event_cancellation_sums(cotangent, tau_qP, tau_qv))
        return output

    return evaluate


def _run_event_decomposition(
    rows,
    states,
    hard_states,
    problem,
    parameters,
    terminal_image_loss,
    production_gradients,
    n_steps,
):
    evaluate = make_event_decomposition_evaluator(
        problem, parameters, terminal_image_loss, n_steps
    )
    by_state = {int(state["update"]): state for state in states}
    by_row = {int(row["update"]): row for row in rows}
    for update in EVENT_UPDATES:
        state = by_state[update]
        row = by_row[update]
        row.update(
            evaluate(
                state["q"],
                state["image_loss"],
                hard_states[update],
                production_gradients[update],
            )
        )
        print(json.dumps({"event": "event_audit", **row}), flush=True)


def run(
    output_dir,
    tesr_path,
    segment_0000_0050,
    segment_0050_0100,
    n_steps=POC_N_STEPS,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    reports, figures = _prepare_output(output_dir)
    trajectory, states = load_trajectory(segment_0000_0050, segment_0050_0100)
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"late-gradient audit requires 5 um, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )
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
    hard_compiled = jax.jit(lambda process: hard_forward(process, parameters)).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    initial_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, _ = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    _validate_result(initial, hard=True)
    _validate_result(target, hard=True)
    hard_states = {}
    for state in states:
        result_device, _ = _run_compiled(
            hard_compiled, jnp.asarray(state["process"], dtype=jnp.float32)
        )
        result = jax.device_get(result_device)
        _validate_result(result, hard=True)
        hard_states[int(state["update"])] = result

    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )

    def render(eta):
        return roi_soft_boundary(
            _eta_xz(eta, shape),
            fixed_roi_device,
            bounding_box,
            beta=BOUNDARY_BETA,
        )

    initial_boundary = np.asarray(render(jnp.asarray(initial["eta"])), dtype=np.float32)
    target_boundary = np.asarray(render(jnp.asarray(target["eta"])), dtype=np.float32)
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    normalizers = normalizers_from_initial(
        initial_components, _boundary_mse(initial_boundary, target_boundary)
    )
    if not np.allclose(
        normalizers,
        np.asarray(EXPECTED_NORMALIZERS),
        rtol=1.0e-5,
        atol=1.0e-6,
    ):
        raise RuntimeError("beta10 normalizers changed")
    target_boundary_device = jax.lax.stop_gradient(jnp.asarray(target_boundary))
    style_weights = jnp.asarray((1.0 / normalizers[0], 0.0), dtype=jnp.float32)
    content_weights = jnp.asarray((0.0, 1.0 / normalizers[1]), dtype=jnp.float32)
    total_weights = jnp.asarray(
        (0.5 / normalizers[0], 0.5 / normalizers[1]), dtype=jnp.float32
    )
    zero_weights = jnp.zeros((2,), dtype=jnp.float32)
    boundary_scale = jnp.asarray(normalizers[2], dtype=jnp.float32)

    def vgg_component(eta, weights):
        value, _ = vgg_bridge.weighted_vgg_loss_with_aux(
            render(eta)[None, ...], weights
        )
        return value

    def boundary_component(eta):
        boundary = render(eta)
        return jnp.mean((boundary - target_boundary_device) ** 2) / boundary_scale

    def terminal_objective(eta, weights, boundary_weight):
        return vgg_component(eta, weights) + boundary_weight * boundary_component(eta)

    def q_objective(q, weights, boundary_weight):
        result = production_forward(process_from_q(q), parameters)
        image_loss = terminal_objective(result["eta"], weights, boundary_weight)
        return image_loss, _auxiliary(result, image_loss)

    eta_template = jnp.asarray(initial["eta"], dtype=jnp.float32)
    q0 = jnp.zeros((2,), dtype=jnp.float32)
    terminal_compiled = jax.jit(
        jax.value_and_grad(terminal_objective)
    ).lower(eta_template, style_weights, jnp.asarray(0.0, dtype=jnp.float32)).compile()
    q_compiled = jax.jit(
        jax.value_and_grad(q_objective, has_aux=True)
    ).lower(q0, style_weights, jnp.asarray(0.0, dtype=jnp.float32)).compile()

    component_arguments = {
        "style": (style_weights, jnp.asarray(0.0, dtype=jnp.float32)),
        "content": (content_weights, jnp.asarray(0.0, dtype=jnp.float32)),
        "boundary": (zero_weights, jnp.asarray(1.0, dtype=jnp.float32)),
        "total": (total_weights, jnp.asarray(1.0, dtype=jnp.float32)),
    }
    rows = []
    production_gradients = {}
    previous_values = None
    for state in states:
        update = int(state["update"])
        eta = jnp.asarray(hard_states[update]["eta"], dtype=jnp.float32)
        terminal_results = {}
        for name, (weights, boundary_weight) in component_arguments.items():
            result, _ = _run_compiled(
                terminal_compiled, eta, weights, boundary_weight
            )
            value, gradient = jax.device_get(result)
            terminal_results[name] = (
                float(value),
                np.asarray(gradient, dtype=np.float64),
            )
        eta_closure = component_closure(
            terminal_results["style"][1],
            terminal_results["content"][1],
            terminal_results["boundary"][1],
            terminal_results["total"][1],
            eta=True,
        )
        if not eta_closure["passed"]:
            raise RuntimeError(f"update {update} terminal component closure failed")
        expected_total = (
            0.5 * terminal_results["style"][0]
            + 0.5 * terminal_results["content"][0]
            + terminal_results["boundary"][0]
        )
        if not np.isclose(
            terminal_results["total"][0], expected_total, rtol=1.0e-5, atol=1.0e-6
        ):
            raise RuntimeError(f"update {update} terminal primal closure failed")

        q_results = {}
        for name, (weights, boundary_weight) in component_arguments.items():
            result, _ = _run_compiled(
                q_compiled,
                jnp.asarray(state["q"], dtype=jnp.float32),
                weights,
                boundary_weight,
            )
            (value, gradient_device) = result
            loss_device, auxiliary_device = value
            loss, auxiliary, gradient = jax.device_get(
                (loss_device, auxiliary_device, gradient_device)
            )
            _validate_result(auxiliary, hard=False)
            _same_primal(hard_states[update], ((name, auxiliary),))
            if not np.isclose(
                float(loss), terminal_results[name][0], rtol=1.0e-5, atol=1.0e-6
            ):
                raise RuntimeError(f"update {update} {name} q primal differs")
            q_results[name] = np.asarray(gradient, dtype=np.float64)
        q_closure = component_closure(
            q_results["style"],
            q_results["content"],
            q_results["boundary"],
            q_results["total"],
        )
        if not q_closure["passed"]:
            raise RuntimeError(
                f"update {update} q component closure failed: "
                f"residual={q_closure['residual_norm']}, "
                f"limit={q_closure['limit']}"
            )
        production_residual = q_results["total"] - state["gradient"]
        production_passed = bool(
            np.allclose(
                q_results["total"],
                state["gradient"],
                rtol=Q_CLOSURE_RTOL,
                atol=TRAJECTORY_GRADIENT_ATOL,
            )
        )
        if not production_passed:
            raise RuntimeError(f"update {update} production gradient changed")
        production_gradients[update] = q_results["total"]
        values = {
            name: terminal_results[name][0]
            for name in ("style", "content", "boundary", "total")
        }
        deltas = (
            {name: "" for name in values}
            if previous_values is None
            else {name: values[name] - previous_values[name] for name in values}
        )
        previous_values = values
        eta_stats = {
            name: _vector_statistics(terminal_results[name][1])
            for name in component_arguments
        }
        q_norms = {name: float(np.linalg.norm(q_results[name])) for name in q_results}
        outgoing_delta = np.asarray(state["outgoing_delta_q"], dtype=np.float64)
        ratio = cancellation_ratio(
            q_results["style"], q_results["content"], q_results["boundary"]
        )
        row = {
            "update": update,
            "boundary_beta": BOUNDARY_BETA,
            "qP": float(state["q"][0]),
            "qv": float(state["q"][1]),
            "P": float(state["process"][0]),
            "v": float(state["process"][1]),
            "S0": float(normalizers[0]),
            "C0": float(normalizers[1]),
            "B0": float(normalizers[2]),
            "style_hat": values["style"],
            "content_hat": values["content"],
            "boundary_hat": values["boundary"],
            "L_image": values["total"],
            "delta_style_hat": deltas["style"],
            "delta_content_hat": deltas["content"],
            "delta_boundary_hat": deltas["boundary"],
            "delta_L_image": deltas["total"],
            "next_L_image": float(state["next_image_loss"]),
            "delta_qP": float(outgoing_delta[0]),
            "delta_qv": float(outgoing_delta[1]),
            "delta_q_norm": float(np.linalg.norm(outgoing_delta)),
            "eta_closure_residual_norm": eta_closure["residual_norm"],
            "eta_closure_limit": eta_closure["limit"],
            "eta_closure_passed": eta_closure["passed"],
            "reconstructed_total_qP": float(q_closure["reconstructed"][0]),
            "reconstructed_total_qv": float(q_closure["reconstructed"][1]),
            "reconstructed_total_q_norm": float(
                np.linalg.norm(q_closure["reconstructed"])
            ),
            "total_qP": float(q_results["total"][0]),
            "total_qv": float(q_results["total"][1]),
            "total_q_norm": q_norms["total"],
            "recorded_total_qP": float(state["gradient"][0]),
            "recorded_total_qv": float(state["gradient"][1]),
            "recorded_total_q_norm": float(np.linalg.norm(state["gradient"])),
            "q_closure_residual_norm": q_closure["residual_norm"],
            "q_closure_limit": q_closure["limit"],
            "q_closure_passed": q_closure["passed"],
            "production_residual_norm": float(np.linalg.norm(production_residual)),
            "production_reproduction_passed": production_passed,
            "cos_style_content": cosine(q_results["style"], q_results["content"]),
            "cos_style_boundary": cosine(q_results["style"], q_results["boundary"]),
            "cos_content_boundary": cosine(
                q_results["content"], q_results["boundary"]
            ),
            "cancellation_ratio": "" if ratio is None else ratio,
        }
        for name in component_arguments:
            row[f"{name}_eta_grad_norm"] = eta_stats[name]["norm"]
            row[f"{name}_eta_grad_max"] = eta_stats[name]["max"]
            row[f"{name}_qP"] = float(q_results[name][0])
            row[f"{name}_qv"] = float(q_results[name][1])
            row[f"{name}_q_norm"] = q_norms[name]
        for key in ("cos_style_content", "cos_style_boundary", "cos_content_boundary"):
            if row[key] is None:
                row[key] = ""
        rows.append(row)
        print(json.dumps({"event": "audit_state", **row}), flush=True)

    include_event = should_run_event_decomposition(rows)
    print(
        json.dumps(
            {
                "event": "conditional_event_time_decision",
                "run": include_event,
                "terminal_attenuation": {
                    name: _median_ratio(rows, f"{name}_eta_grad_norm")
                    for name in ("style", "content", "boundary", "total")
                },
                "q_attenuation": {
                    name: _median_ratio(rows, f"{name}_q_norm")
                    for name in ("style", "content", "boundary", "total")
                },
                "late_cancellation_ratios": {
                    str(update): next(
                        row["cancellation_ratio"]
                        for row in rows
                        if int(row["update"]) == update
                    )
                    for update in EVENT_UPDATES
                },
            }
        ),
        flush=True,
    )
    if include_event:
        _run_event_decomposition(
            rows,
            states,
            hard_states,
            problem,
            parameters,
            lambda eta: terminal_objective(
                eta, total_weights, jnp.asarray(1.0, dtype=jnp.float32)
            ),
            production_gradients,
            n_steps,
        )
    csv_path = reports / CSV_NAME
    figure_path = figures / FIGURE_NAME
    _write_csv(csv_path, rows, include_event)
    _plot_summary(figure_path, trajectory, rows)
    print(
        json.dumps(
            {
                "event": "complete",
                "row_count": len(rows),
                "event_time_decomposition": include_event,
                "csv": str(csv_path),
                "figure": str(figure_path),
            }
        ),
        flush=True,
    )
    return rows


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--segment-0000-0050", required=True)
    parser.add_argument("--segment-0050-0100", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.segment_0000_0050,
        arguments.segment_0050_0100,
        n_steps=arguments.n_steps,
    )


if __name__ == "__main__":
    main()
