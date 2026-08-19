"""Run real-target VGG morphology induction with hard-V2 event-time AD.

Figure contract:
    Core conclusion: determine whether a frozen production VGG grain-boundary
        objective moves one reachable hard-V2 morphology toward another.
    Evidence: raw and best-so-far VGG loss, melt guard, and a common-scale
        Initial/Best/Target hard-boundary morphology plate.
    Archetype: quantitative trend plus image plate; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import optax

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_TEMPERATURE_SCALE_K,
    OVERFLOW_WEIGHT,
    artificial_boundary_indices,
    configure_vgg_target,
    overflow_relu_loss,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.ss316l_design.thermal import melt_envelope_metrics
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_cet_forward_5um import (
    _make_control_forward,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _prepare_output,
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)
from src.pf.vgg_design import vgg_bridge


INITIAL_PROCESS = (310.0, 700.0)
TARGET_PROCESS = (190.0, 300.0)
N_UPDATES = 20
CAPACITY = 16
LEARNING_RATE = 0.00625
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
MELT_GUARD_ZERO_TOLERANCE = 1.0e-12
TARGET_SELF_TOLERANCE = 1.0e-8
INITIAL_TARGET_ABSOLUTE_MINIMUM = 1.0e-6
INITIAL_TARGET_SELF_FACTOR = 100.0
VGG_REFERENCE_IMPROVEMENT_FRACTION = 0.10
EXPECTED_BANK_SHA256 = (
    "2b172e4578c5ba86a219a4beea36828f78a2f2b1cfa90b29582da5bb0fc3afb0"
)

CSV_FIELDS = (
    "update",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "total_loss",
    "vgg_loss",
    "melt_guard",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "melt_length_um",
    "melt_width_um",
    "melt_depth_um",
    "through_thickness",
    "first_half_equiaxed_fraction",
    "first_half_columnar_fraction",
    "second_half_equiaxed_fraction",
    "second_half_columnar_fraction",
    "best_vgg_loss_so_far",
    "best_update_so_far",
    "gradient_runtime_seconds",
)


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    base = jnp.asarray(INITIAL_PROCESS, dtype=values.dtype)
    return base * jnp.exp(values)


def common_fixed_roi(
    initial_melted,
    initial_final_solid,
    target_melted,
    target_final_solid,
):
    arrays = tuple(
        np.asarray(value, dtype=bool)
        for value in (
            initial_melted,
            initial_final_solid,
            target_melted,
            target_final_solid,
        )
    )
    if arrays[0].ndim != 2 or any(value.shape != arrays[0].shape for value in arrays):
        raise ValueError("common ROI inputs must share one two-dimensional shape")
    roi = arrays[0] & arrays[1] & arrays[2] & arrays[3]
    if not np.any(roi):
        raise ValueError("common fixed ROI is empty")
    return roi


def melt_guard_from_boundary_maximum(maximum_boundary_temperature):
    return OVERFLOW_WEIGHT * overflow_relu_loss(maximum_boundary_temperature)


def split_roi_halves(fixed_roi, bounding_box):
    roi = np.asarray(fixed_roi, dtype=bool)
    if roi.ndim != 2:
        raise ValueError("fixed ROI must be two-dimensional")
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    if not (0 <= z0 < z1 <= roi.shape[0] and 0 <= x0 < x1 <= roi.shape[1]):
        raise ValueError("bounding box lies outside the fixed ROI")
    midpoint = x0 + (x1 - x0) // 2
    if midpoint <= x0 or midpoint >= x1:
        raise ValueError("fixed ROI is too narrow to split into two halves")
    columns = np.arange(roi.shape[1])[None, :]
    within_rows = np.zeros_like(roi)
    within_rows[z0:z1, :] = True
    first = roi & within_rows & (columns >= x0) & (columns < midpoint)
    second = roi & within_rows & (columns >= midpoint) & (columns < x1)
    if not np.any(first) or not np.any(second):
        raise ValueError("both fixed ROI halves must be nonempty")
    return first, second, midpoint


def half_morphology_fractions(
    equiaxed_track_xz,
    columnar_track_xz,
    track_solid_xz,
    first_half,
    second_half,
):
    equiaxed = np.asarray(equiaxed_track_xz, dtype=bool)
    columnar = np.asarray(columnar_track_xz, dtype=bool)
    track = np.asarray(track_solid_xz, dtype=bool)
    halves = tuple(np.asarray(value, dtype=bool) for value in (first_half, second_half))
    if any(value.shape != track.shape for value in (equiaxed, columnar, *halves)):
        raise ValueError("half-morphology fields must share one shape")
    output = {}
    for name, half in zip(("first", "second"), halves):
        support = track & half
        count = int(np.count_nonzero(support))
        if count == 0:
            equiaxed_fraction = 0.0
            columnar_fraction = 0.0
        else:
            equiaxed_fraction = float(np.count_nonzero(equiaxed & support) / count)
            columnar_fraction = float(np.count_nonzero(columnar & support) / count)
        output[f"{name}_half_equiaxed_fraction"] = equiaxed_fraction
        output[f"{name}_half_columnar_fraction"] = columnar_fraction
        output[f"{name}_half_track_solid_cells"] = count
    return output


def updated_best(best, record, update):
    loss = float(record["vgg_loss"])
    guard = float(record["melt_guard"])
    eligible = bool(
        record["software_valid"]
        and np.isfinite(loss)
        and np.isfinite(guard)
        and guard <= MELT_GUARD_ZERO_TOLERANCE
    )
    if not eligible or (best is not None and loss >= float(best["vgg_loss"])):
        return best, False
    return (
        {
            "update": int(update),
            "q": np.asarray(record["q"], dtype=np.float64).tolist(),
            "process": np.asarray(record["process"], dtype=np.float64).tolist(),
            "vgg_loss": loss,
            "total_loss": float(record["total_loss"]),
            "melt_guard": guard,
            "fired_count": int(record["fired_count"]),
            "blocked_count": int(record["blocked_count"]),
            "maximum_opportunities": int(record["maximum_opportunities"]),
            "melt_length_um": float(record["melt_length_um"]),
            "melt_width_um": float(record["melt_width_um"]),
            "melt_depth_um": float(record["melt_depth_um"]),
            "through_thickness": bool(record["through_thickness"]),
            "first_half_equiaxed_fraction": float(
                record["first_half_equiaxed_fraction"]
            ),
            "first_half_columnar_fraction": float(
                record["first_half_columnar_fraction"]
            ),
            "second_half_equiaxed_fraction": float(
                record["second_half_equiaxed_fraction"]
            ),
            "second_half_columnar_fraction": float(
                record["second_half_columnar_fraction"]
            ),
        },
        True,
    )


def validate_complete_history(rows):
    if len(rows) != N_UPDATES + 1:
        raise RuntimeError(f"expected 21 states, found {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("history updates must be exactly 0..20")
    for row in rows[:-1]:
        if row["gradient_runtime_seconds"] == "" or row["gradient_qP"] == "":
            raise RuntimeError("updates 0..19 must contain gradient fields")
    final = rows[-1]
    if any(
        final[name] != ""
        for name in (
            "gradient_qP",
            "gradient_qv",
            "gradient_norm",
            "gradient_runtime_seconds",
        )
    ):
        raise RuntimeError("update 20 must not contain gradient fields")


def _write_history(path, rows):
    if not rows:
        raise ValueError("VGG induction history must be nonempty")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _make_boundary_guard_monitor(problem, n_steps):
    temperature = problem["temperature_for_process"]
    shape = tuple(int(value) for value in problem["shape_zyx"])
    boundary_indices = jnp.asarray(artificial_boundary_indices(shape))

    def monitor(process):
        initial = jnp.asarray(
            jnp.reshape(temperature(0, process), (-1,))[boundary_indices]
        )

        def one_step(maximum, step_id):
            current = jnp.asarray(
                jnp.reshape(temperature(step_id + 1, process), (-1,))[
                    boundary_indices
                ],
                dtype=maximum.dtype,
            )
            return jnp.maximum(maximum, current), None

        maximum, _ = jax.lax.scan(
            one_step,
            initial,
            jnp.arange(int(n_steps), dtype=jnp.int32),
        )
        return melt_guard_from_boundary_maximum(maximum)

    return monitor


def _track_fields(problem, eta, maximum_temperature):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta_values = np.asarray(eta)
    eta_grid = eta_values.reshape((*shape, eta_values.shape[-1]))
    phi = np.sum(eta_grid, axis=-1)
    final_solid = phi >= SOLID_PHI_MIN
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    melted = np.asarray(maximum_temperature).reshape(shape) >= liquidus
    return melted, final_solid


def _morphology_metrics(
    problem,
    stencil,
    eta,
    control_eta,
    fired,
    maximum_temperature,
    first_half,
    second_half,
):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    equiaxed, _, phi, _ = _equiaxed_mask(
        np.asarray(eta),
        np.asarray(control_eta),
        np.asarray(fired, dtype=bool),
        stencil,
        shape,
    )
    melted = np.asarray(maximum_temperature).reshape(shape) >= float(
        problem["config"].nucleation.liquidus_temperature
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    equiaxed_track = equiaxed & track_solid
    columnar_track = _columnar_mask(
        final_solid, melted, equiaxed_track
    ) & track_solid
    y_index = int(problem["xz_index"])
    half = half_morphology_fractions(
        equiaxed_track[:, y_index, :],
        columnar_track[:, y_index, :],
        track_solid[:, y_index, :],
        first_half,
        second_half,
    )
    envelope = jax.device_get(
        melt_envelope_metrics(
            jnp.asarray(melted),
            shape,
            problem["config"].spacing,
        )
    )
    return {
        "melt_length_um": float(envelope["length_um"]),
        "melt_width_um": float(envelope["width_um"]),
        "melt_depth_um": float(envelope["depth_um"]),
        "through_thickness": bool(envelope["through_thickness"]),
        **half,
    }


def _record_from_gradient(
    problem,
    stencil,
    q,
    value,
    elapsed,
    control,
    first_half,
    second_half,
):
    (total, auxiliary), gradient = value
    q_host = np.asarray(q, dtype=np.float64)
    gradient_host = np.asarray(gradient, dtype=np.float64)
    process = np.asarray(auxiliary["process"], dtype=np.float64)
    metrics = _morphology_metrics(
        problem,
        stencil,
        auxiliary["eta"],
        control["eta"],
        auxiliary["fired"],
        control["maximum_temperature"],
        first_half,
        second_half,
    )
    valid_gradient = bool(
        gradient_host.shape == (2,) and np.all(np.isfinite(gradient_host))
    )
    return {
        "q": q_host,
        "process": process,
        "total_loss": float(total),
        "vgg_loss": float(auxiliary["vgg_loss"]),
        "vgg_style_loss": float(auxiliary["vgg_style_loss"]),
        "vgg_content_loss": float(auxiliary["vgg_content_loss"]),
        "melt_guard": float(auxiliary["melt_guard"]),
        "gradient": gradient_host,
        "gradient_runtime_seconds": float(elapsed),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "software_valid": bool(_backward_result_valid(auxiliary) and valid_gradient),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        **metrics,
    }


def _record_from_hard(
    problem,
    stencil,
    q,
    result,
    control,
    vgg_components,
    first_half,
    second_half,
):
    q_host = np.asarray(q, dtype=np.float64)
    process = np.asarray(process_from_q(jnp.asarray(q_host)), dtype=np.float64)
    boundary_indices = artificial_boundary_indices(problem["shape_zyx"])
    guard = float(
        melt_guard_from_boundary_maximum(
            jnp.asarray(result["maximum_temperature"])[boundary_indices]
        )
    )
    metrics = _morphology_metrics(
        problem,
        stencil,
        result["eta"],
        control["eta"],
        result["state"].fired,
        result["maximum_temperature"],
        first_half,
        second_half,
    )
    return {
        "q": q_host,
        "process": process,
        "total_loss": float(vgg_components["total"]) + guard,
        "vgg_loss": float(vgg_components["total"]),
        "vgg_style_loss": float(vgg_components["style"]),
        "vgg_content_loss": float(vgg_components["content"]),
        "melt_guard": guard,
        "gradient": None,
        "gradient_runtime_seconds": None,
        "fired_count": int(np.count_nonzero(result["state"].fired)),
        "blocked_count": int(np.count_nonzero(result["blocked"])),
        "maximum_opportunities": int(result["maximum_crossings"]),
        "software_valid": bool(_hard_result_valid(result)),
        "overflow_count": int(result["overflow_count"]),
        "invalid_time_count": int(result["invalid_time_count"]),
        "ordering_error_count": int(result["ordering_error_count"]),
        **metrics,
    }


def _history_row(update, record, best):
    gradient = record["gradient"]
    return {
        "update": int(update),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "total_loss": float(record["total_loss"]),
        "vgg_loss": float(record["vgg_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": "" if gradient is None else float(np.linalg.norm(gradient)),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_length_um": float(record["melt_length_um"]),
        "melt_width_um": float(record["melt_width_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "through_thickness": bool(record["through_thickness"]),
        "first_half_equiaxed_fraction": float(
            record["first_half_equiaxed_fraction"]
        ),
        "first_half_columnar_fraction": float(
            record["first_half_columnar_fraction"]
        ),
        "second_half_equiaxed_fraction": float(
            record["second_half_equiaxed_fraction"]
        ),
        "second_half_columnar_fraction": float(
            record["second_half_columnar_fraction"]
        ),
        "best_vgg_loss_so_far": float(best["vgg_loss"]),
        "best_update_so_far": int(best["update"]),
        "gradient_runtime_seconds": (
            ""
            if record["gradient_runtime_seconds"] is None
            else float(record["gradient_runtime_seconds"])
        ),
    }


def _boundary_components(eta, shape, fixed_roi, bounding_box):
    eta_xz = np.asarray(_eta_xz(eta, shape), dtype=np.float32)
    rendered = np.asarray(
        roi_soft_boundary(
            jnp.asarray(eta_xz),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    return rendered, vgg_bridge.components_np(rendered[None, ...])


def _save_loss_figure(path, rows):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    raw = np.asarray([row["vgg_loss"] for row in rows], dtype=np.float64)
    best = np.asarray([row["best_vgg_loss_so_far"] for row in rows], dtype=np.float64)
    guard = np.asarray([row["melt_guard"] for row in rows], dtype=np.float64)
    has_guard = bool(np.any(guard > MELT_GUARD_ZERO_TOLERANCE))
    if has_guard:
        figure, axes = plt.subplots(
            2,
            1,
            figsize=(89.0 / 25.4, 90.0 / 25.4),
            sharex=True,
            gridspec_kw={"height_ratios": (3.0, 1.0), "hspace": 0.12},
        )
        loss_axis, guard_axis = axes
    else:
        figure, loss_axis = plt.subplots(figsize=(89.0 / 25.4, 64.0 / 25.4))
        guard_axis = None
    loss_axis.plot(updates, raw, color="#7A8793", linewidth=1.0, label="Raw VGG")
    loss_axis.plot(updates, best, color="#2166AC", linewidth=1.8, label="Best-so-far")
    loss_axis.set_ylabel("VGG loss")
    loss_axis.legend(loc="best", fontsize=6.5, frameon=False)
    if guard_axis is not None:
        guard_axis.plot(updates, guard, color="#B23A48", linewidth=1.2)
        guard_axis.set_ylabel("Guard")
        guard_axis.set_xlabel("Update")
    else:
        loss_axis.set_xlabel("Update")
    for axis in (loss_axis,) if guard_axis is None else (loss_axis, guard_axis):
        axis.set_xlim(0, N_UPDATES)
        axis.tick_params(direction="in", width=0.88, length=3.0, top=False, right=False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#202124")
            spine.set_linewidth(0.88)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _gradient_timing(seconds):
    values = np.asarray(seconds, dtype=np.float64)
    if values.shape != (N_UPDATES,) or not np.all(np.isfinite(values)):
        raise RuntimeError("complete VGG run requires 20 finite gradient runtimes")
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "samples_seconds": values.tolist(),
    }


def _partial_summary(history, best, refreshes, completed_updates, stop_reason):
    return {
        "task": "Stage V2-4A real-target VGG morphology induction POC",
        "complete": False,
        "software_valid": False,
        "scientific_status": "not-evaluated",
        "completed_updates": int(completed_updates),
        "history_row_count": len(history),
        "best": best,
        "best_refresh_sequence": refreshes,
        "stop_reason": stop_reason,
    }


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports, figures = _prepare_output(output_dir)
    _configure_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"VGG induction requires 5 um spacing, got {spacing_um}")
    formal_configuration = int(n_steps) == POC_N_STEPS
    if formal_configuration and problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank does not match the frozen V2 reference")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )

    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started

    control_forward = _make_control_forward(problem, n_steps=n_steps)

    def fixed_control_forward(process):
        return control_forward(process, parameters)

    compile_started = time.perf_counter()
    control_compiled = jax.jit(fixed_control_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    control_compile_seconds = time.perf_counter() - compile_started

    initial, initial_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target, target_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial_control, initial_control_seconds = _run_compiled(
        control_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_control, target_control_seconds = _run_compiled(
        control_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")
    if not bool(np.asarray(initial_control["finite"])) or not bool(
        np.asarray(target_control["finite"])
    ):
        raise RuntimeError("Initial or Target control forward is nonfinite")

    initial_melted, initial_solid = _track_fields(
        problem, initial["eta"], initial["maximum_temperature"]
    )
    target_melted, target_solid = _track_fields(
        problem, target["eta"], target["maximum_temperature"]
    )
    y_index = int(problem["xz_index"])
    fixed_roi = common_fixed_roi(
        initial_melted[:, y_index, :],
        initial_solid[:, y_index, :],
        target_melted[:, y_index, :],
        target_solid[:, y_index, :],
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    first_half, second_half, roi_midpoint = split_roi_halves(
        fixed_roi, bounding_box
    )
    target_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(target["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    initial_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(initial["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    configure_vgg_target(target_boundary, device="cpu")
    target_self = vgg_bridge.components_np(target_boundary[None, ...])
    initial_target = vgg_bridge.components_np(initial_boundary[None, ...])

    boundary_indices = artificial_boundary_indices(shape)
    initial_guard = float(
        melt_guard_from_boundary_maximum(
            jnp.asarray(initial["maximum_temperature"])[boundary_indices]
        )
    )
    target_guard = float(
        melt_guard_from_boundary_maximum(
            jnp.asarray(target["maximum_temperature"])[boundary_indices]
        )
    )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    boundary_guard_monitor = _make_boundary_guard_monitor(problem, n_steps)
    fixed_roi_device = jax.lax.stop_gradient(jnp.asarray(fixed_roi, jnp.float32))

    def objective(q):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        melt_guard = boundary_guard_monitor(process)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bounding_box,
        )
        vgg_loss, (style_loss, content_loss) = vgg_bridge.vgg_loss_with_aux(
            rendered[None, ...]
        )
        total = vgg_loss + melt_guard
        auxiliary = {
            "process": process,
            "eta": result["eta"],
            "vgg_loss": vgg_loss,
            "vgg_style_loss": style_loss,
            "vgg_content_loss": content_loss,
            "melt_guard": melt_guard,
            "resolved": result["state"].resolved,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return total, auxiliary

    q_device = jnp.zeros((2,), dtype=jnp.float32)
    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(q_device).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started
    q0_value, q0_gradient_seconds = _run_compiled(gradient_compiled, q_device)
    (_, q0_auxiliary), q0_gradient = q0_value
    q0_gradient_host = np.asarray(q0_gradient, dtype=np.float64)
    gate_checks = {
        "target_vs_target": bool(
            float(target_self["total"]) <= TARGET_SELF_TOLERANCE
        ),
        "initial_vs_target": bool(
            float(initial_target["total"])
            > max(
                INITIAL_TARGET_ABSOLUTE_MINIMUM,
                INITIAL_TARGET_SELF_FACTOR * float(target_self["total"]),
            )
        ),
        "q0_gradient": bool(
            q0_gradient_host.shape == (2,)
            and np.all(np.isfinite(q0_gradient_host))
            and np.linalg.norm(q0_gradient_host) > 0.0
            and _backward_result_valid(q0_auxiliary)
        ),
        "initial_target_melt_guard": bool(
            initial_guard <= MELT_GUARD_ZERO_TOLERANCE
            and target_guard <= MELT_GUARD_ZERO_TOLERANCE
        ),
        "capacity": CAPACITY == 16,
        "pf_custom_vjp": True,
    }
    gate_report = {
        "task": "Stage V2-4A real-target VGG pipeline gate",
        "passed": bool(all(gate_checks.values())),
        "checks": gate_checks,
        "target_vs_target_vgg_loss": float(target_self["total"]),
        "initial_vs_target_vgg_loss": float(initial_target["total"]),
        "initial_melt_guard": initial_guard,
        "target_melt_guard": target_guard,
        "q0_gradient": q0_gradient_host,
        "q0_gradient_norm": float(np.linalg.norm(q0_gradient_host)),
        "q0_gradient_runtime_seconds": q0_gradient_seconds,
        "common_roi_cell_count": int(np.count_nonzero(fixed_roi)),
        "common_roi_fraction_of_xz": float(np.mean(fixed_roi)),
        "roi_bounding_box_z0_z1_x0_x1": bounding_box,
        "roi_midpoint_x_index": roi_midpoint,
        "capacity": CAPACITY,
        "pf_integrator": "custom_vjp",
        "vgg": vgg_bridge.metadata(),
    }
    _write_json(reports / "real_target_vgg_pipeline_gate.json", gate_report)
    print(json.dumps({"event": "pipeline_gate", **gate_report}, default=str), flush=True)
    if not gate_report["passed"]:
        raise RuntimeError("real-target VGG pipeline gate failed")

    optimizer = optax.adam(
        LEARNING_RATE,
        b1=BETA1,
        b2=BETA2,
        eps=ADAM_EPSILON,
    )
    optimizer_state = optimizer.init(q_device)
    history = []
    best = None
    best_refreshes = []
    gradient_seconds = []
    history_path = reports / "real_target_vgg_induction_20step.csv"
    summary_path = reports / "real_target_vgg_induction_summary.json"
    pending_value = q0_value
    pending_elapsed = q0_gradient_seconds

    for update in range(N_UPDATES):
        if update == 0:
            value, elapsed = pending_value, pending_elapsed
            control = initial_control
        else:
            value, elapsed = _run_compiled(gradient_compiled, q_device)
            control, _ = _run_compiled(
                control_compiled, process_from_q(q_device)
            )
        record = _record_from_gradient(
            problem,
            stencil,
            np.asarray(jax.device_get(q_device), dtype=np.float64),
            value,
            elapsed,
            control,
            first_half,
            second_half,
        )
        best, refreshed = updated_best(best, record, update)
        if refreshed:
            best_refreshes.append(
                {"update": int(update), "vgg_loss": float(record["vgg_loss"])}
            )
        if best is None:
            raise RuntimeError("no guard-zero software-valid VGG state exists")
        history.append(_history_row(update, record, best))
        gradient_seconds.append(float(elapsed))
        _write_history(history_path, history)
        _write_json(
            summary_path,
            _partial_summary(history, best, best_refreshes, update, "running"),
        )
        print(json.dumps({"event": "state", **history[-1]}), flush=True)
        if not record["software_valid"]:
            _write_json(
                summary_path,
                _partial_summary(
                    history,
                    best,
                    best_refreshes,
                    update,
                    "invalid-gradient-state",
                ),
            )
            raise RuntimeError("VGG induction encountered an invalid gradient state")
        gradient_device = jnp.asarray(value[1], dtype=q_device.dtype)
        updates, optimizer_state = optimizer.update(
            gradient_device, optimizer_state, q_device
        )
        q_device = optax.apply_updates(q_device, updates)

    final_process = process_from_q(q_device)
    final_result, final_forward_seconds = _run_compiled(
        hard_compiled, final_process
    )
    final_control, final_control_seconds = _run_compiled(
        control_compiled, final_process
    )
    if not _hard_result_valid(final_result):
        raise RuntimeError("final hard forward failed software gates")
    _, final_components = _boundary_components(
        final_result["eta"], shape, fixed_roi, bounding_box
    )
    final_record = _record_from_hard(
        problem,
        stencil,
        np.asarray(jax.device_get(q_device), dtype=np.float64),
        final_result,
        final_control,
        final_components,
        first_half,
        second_half,
    )
    best, refreshed = updated_best(best, final_record, N_UPDATES)
    if refreshed:
        best_refreshes.append(
            {"update": N_UPDATES, "vgg_loss": float(final_record["vgg_loss"])}
        )
    history.append(_history_row(N_UPDATES, final_record, best))
    validate_complete_history(history)
    _write_history(history_path, history)
    print(json.dumps({"event": "state", **history[-1]}), flush=True)

    best_q = jnp.asarray(best["q"], dtype=jnp.float32)
    if int(best["update"]) == 0:
        best_result = initial
        best_control = initial_control
        best_forward_seconds = 0.0
    elif int(best["update"]) == N_UPDATES:
        best_result = final_result
        best_control = final_control
        best_forward_seconds = 0.0
    else:
        best_result, best_forward_seconds = _run_compiled(
            hard_compiled, process_from_q(best_q)
        )
        best_control, _ = _run_compiled(control_compiled, process_from_q(best_q))
        if not _hard_result_valid(best_result):
            raise RuntimeError("best hard forward failed software gates")
    _, best_components = _boundary_components(
        best_result["eta"], shape, fixed_roi, bounding_box
    )
    if not np.isclose(
        float(best_components["total"]),
        float(best["vgg_loss"]),
        rtol=1.0e-5,
        atol=1.0e-8,
    ):
        raise RuntimeError("best hard morphology does not reproduce best VGG loss")

    target_metrics = _morphology_metrics(
        problem,
        stencil,
        target["eta"],
        target_control["eta"],
        target["state"].fired,
        target["maximum_temperature"],
        first_half,
        second_half,
    )
    initial_metrics = _morphology_metrics(
        problem,
        stencil,
        initial["eta"],
        initial_control["eta"],
        initial["state"].fired,
        initial["maximum_temperature"],
        first_half,
        second_half,
    )
    best_metrics = _morphology_metrics(
        problem,
        stencil,
        best_result["eta"],
        best_control["eta"],
        best_result["state"].fired,
        best_result["maximum_temperature"],
        first_half,
        second_half,
    )

    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_loss_figure(
        figures / "real_target_vgg_induction_loss.png",
        history,
    )
    _save_morphology_figure(
        figures / "real_target_vgg_induction_morphology.png",
        problem,
        (
            ("Initial", INITIAL_PROCESS, initial),
            ("Best", tuple(best["process"]), best_result),
            ("Target", TARGET_PROCESS, target),
        ),
        colors,
    )

    initial_vgg = float(history[0]["vgg_loss"])
    best_vgg = float(best["vgg_loss"])
    improvement_fraction = (initial_vgg - best_vgg) / initial_vgg
    all_guards_zero = bool(
        all(
            float(row["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
            for row in history
        )
    )
    summary = {
        "task": "Stage V2-4A real-target VGG morphology induction POC",
        "complete": True,
        "software_valid": True,
        "scientific_status": "pending-morphology-review",
        "configuration": {
            "grid_shape_zyx": shape,
            "spacing_xyz_um": spacing_um,
            "n_steps": int(n_steps),
            "formal_configuration": formal_configuration,
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "bank_sha256": problem["bank_sha256"],
            "initial_process": INITIAL_PROCESS,
            "target_process": TARGET_PROCESS,
            "hard_capacity": CAPACITY,
            "opportunity_capacity": CAPACITY,
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "hard_fire_gradient": "stop_gradient",
            "adam": {
                "updates": N_UPDATES,
                "learning_rate": LEARNING_RATE,
                "beta1": BETA1,
                "beta2": BETA2,
                "epsilon": ADAM_EPSILON,
                "scheduler": False,
                "projection": False,
                "rollback": False,
            },
            "melt_guard": {
                "weight": OVERFLOW_WEIGHT,
                "temperature_scale_K": OVERFLOW_TEMPERATURE_SCALE_K,
                "included_faces": ["x_min", "x_max", "y_min", "y_max", "z_min"],
                "excluded_face": "z_max_physical_surface",
            },
            "vgg": vgg_bridge.metadata(),
        },
        "pipeline_gate": gate_report,
        "roi": {
            "definition": "initial_and_target_melted_and_final_solid",
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "fraction_of_xz": float(np.mean(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": bounding_box,
            "midpoint_x_index": roi_midpoint,
        },
        "initial": {
            "update": 0,
            "process": INITIAL_PROCESS,
            "vgg_loss": initial_vgg,
            "melt_guard": float(history[0]["melt_guard"]),
            **_hard_counts(initial),
            **initial_metrics,
        },
        "target": {
            "process": TARGET_PROCESS,
            "vgg_self_loss": float(target_self["total"]),
            "melt_guard": target_guard,
            **_hard_counts(target),
            **target_metrics,
        },
        "best": {**best, "vgg_components": best_components, **best_metrics},
        "final": {
            "update": N_UPDATES,
            "q": [history[-1]["qP"], history[-1]["qv"]],
            "process": [history[-1]["power_W"], history[-1]["velocity_mm_per_s"]],
            "vgg_loss": history[-1]["vgg_loss"],
            "total_loss": history[-1]["total_loss"],
            "melt_guard": history[-1]["melt_guard"],
            **_hard_counts(final_result),
        },
        "best_refresh_sequence": best_refreshes,
        "initial_to_best_vgg_improvement_fraction": improvement_fraction,
        "initial_to_best_vgg_improvement_percent": 100.0 * improvement_fraction,
        "ten_percent_reference_met": bool(
            improvement_fraction >= VGG_REFERENCE_IMPROVEMENT_FRACTION
        ),
        "all_melt_guards_zero": all_guards_zero,
        "maximum_observed_opportunities": max(
            int(row["maximum_opportunities"]) for row in history
        ),
        "completed_updates": N_UPDATES,
        "history_row_count": len(history),
        "gradient_call_count": N_UPDATES,
        "stop_reason": "completed-20-updates",
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "control_compile_seconds": control_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
            "initial_forward_seconds": initial_forward_seconds,
            "target_forward_seconds": target_forward_seconds,
            "initial_control_seconds": initial_control_seconds,
            "target_control_seconds": target_control_seconds,
            "final_forward_seconds": final_forward_seconds,
            "final_control_seconds": final_control_seconds,
            "best_forward_seconds": best_forward_seconds,
            "gradient": _gradient_timing(gradient_seconds),
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "history": reports / "real_target_vgg_induction_20step.csv",
            "summary": reports / "real_target_vgg_induction_summary.json",
            "loss_figure": figures / "real_target_vgg_induction_loss.png",
            "morphology_figure": figures / "real_target_vgg_induction_morphology.png",
        },
    }
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", **summary}, default=str), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the 20-step hard-V2 real-target VGG induction POC."
    )
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    args = _parse_args()
    run(args.output_dir, args.tesr, n_steps=args.n_steps)


if __name__ == "__main__":
    main()
