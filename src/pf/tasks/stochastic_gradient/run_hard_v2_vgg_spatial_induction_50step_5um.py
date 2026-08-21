"""Run a 50-update high-contrast hard-V2 spatial VGG induction POC.

Figure contract:
    Core conclusion: test whether normalized VGG style/content plus a direct
        spatial boundary term moves a fine/CET-like hard morphology toward a
        strongly columnar real hard-V2 target.
    Evidence: raw and best image/boundary histories plus a common-scale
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
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    _hard_maximum_xz,
    _track_xz,
    center_xz_artificial_boundary_mask,
    make_center_xz_thermal_monitor,
    melt_guard_from_xz_maximum,
    xz_melt_metrics,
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
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    EXPECTED_BANK_SHA256,
    common_fixed_roi,
)
from src.pf.vgg_design import vgg_bridge


INITIAL_PROCESS = (190.0, 700.0)
TARGET_PROCESS = (310.0, 300.0)
N_UPDATES = 50
CAPACITY = 16
BOUNDARY_BETA = 100.0
LEARNING_RATE = 0.00625
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
MELT_GUARD_ZERO_TOLERANCE = 1.0e-12
TARGET_IMAGE_TOLERANCE = 1.0e-8
INITIAL_IMAGE_RTOL = 1.0e-5
INITIAL_IMAGE_ATOL = 1.0e-6
GRADIENT_RELEVANCE_TOLERANCE = 1.0e-12

CSV_FIELDS = (
    "update",
    "qP",
    "qv",
    "delta_qP",
    "delta_qv",
    "qP_plus_qv",
    "power_W",
    "velocity_mm_per_s",
    "total_loss",
    "image_loss",
    "normalized_style",
    "normalized_content",
    "normalized_boundary",
    "melt_guard",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "melt_x_extent_um",
    "melt_depth_um",
    "touches_x_boundary",
    "touches_bottom",
    "best_image_loss_so_far",
    "best_image_update_so_far",
    "best_boundary_so_far",
    "best_boundary_update_so_far",
    "gradient_runtime_seconds",
)


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    return jnp.asarray(INITIAL_PROCESS, dtype=values.dtype) * jnp.exp(values)


def normalized_image_components(style, content, boundary, normalizers):
    values = np.asarray((style, content, boundary), dtype=np.float64)
    scales = np.asarray(normalizers, dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("image components must be three finite scalars")
    if scales.shape != (3,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("normalizers must be three positive finite scalars")
    normalized = values / scales
    return {
        "normalized_style": float(normalized[0]),
        "normalized_content": float(normalized[1]),
        "normalized_boundary": float(normalized[2]),
        "image_loss": float(
            0.5 * normalized[0] + 0.5 * normalized[1] + normalized[2]
        ),
    }


def endpoint_image_gate(initial_image_loss, target_image_loss, normalizers, initial_guard):
    """Validate image normalization and q0 guard without gating Target melt."""
    scales = np.asarray(normalizers, dtype=np.float64)
    return {
        "target_image_zero": bool(
            abs(float(target_image_loss)) <= TARGET_IMAGE_TOLERANCE
        ),
        "initial_image_two": bool(
            np.isclose(
                float(initial_image_loss),
                2.0,
                rtol=INITIAL_IMAGE_RTOL,
                atol=INITIAL_IMAGE_ATOL,
            )
        ),
        "positive_finite_normalizers": bool(
            scales.shape == (3,)
            and np.all(np.isfinite(scales))
            and np.all(scales > 0.0)
        ),
        "initial_guard_zero": bool(
            float(initial_guard) <= MELT_GUARD_ZERO_TOLERANCE
        ),
    }


def _eligible(record):
    return bool(
        record["software_valid"]
        and np.isfinite(float(record["image_loss"]))
        and np.isfinite(float(record["melt_guard"]))
        and float(record["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
    )


def update_best(best, record, update, *, key):
    if key not in ("image_loss", "normalized_boundary"):
        raise ValueError("best key must be image_loss or normalized_boundary")
    if not _eligible(record):
        return best, False
    value = float(record[key])
    if best is not None and value >= float(best[key]):
        return best, False
    output = {
        "update": int(update),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "qP_plus_qv": float(np.sum(np.asarray(record["q"], dtype=np.float64))),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "image_loss": float(record["image_loss"]),
        "normalized_style": float(record["normalized_style"]),
        "normalized_content": float(record["normalized_content"]),
        "normalized_boundary": float(record["normalized_boundary"]),
        "total_loss": float(record["total_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
    }
    return output, True


def history_row(update, record, best_image, best_boundary, delta_q=(0.0, 0.0)):
    gradient = record["gradient"]
    delta = np.asarray(delta_q, dtype=np.float64)
    if delta.shape != (2,) or not np.all(np.isfinite(delta)):
        raise ValueError("delta_q must contain two finite values")
    return {
        "update": int(update),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "delta_qP": float(delta[0]),
        "delta_qv": float(delta[1]),
        "qP_plus_qv": float(record["q"][0] + record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "total_loss": float(record["total_loss"]),
        "image_loss": float(record["image_loss"]),
        "normalized_style": float(record["normalized_style"]),
        "normalized_content": float(record["normalized_content"]),
        "normalized_boundary": float(record["normalized_boundary"]),
        "melt_guard": float(record["melt_guard"]),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": "" if gradient is None else float(np.linalg.norm(gradient)),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
        "best_image_loss_so_far": float(best_image["image_loss"]),
        "best_image_update_so_far": int(best_image["update"]),
        "best_boundary_so_far": float(best_boundary["normalized_boundary"]),
        "best_boundary_update_so_far": int(best_boundary["update"]),
        "gradient_runtime_seconds": (
            ""
            if record["gradient_runtime_seconds"] is None
            else float(record["gradient_runtime_seconds"])
        ),
    }


def validate_complete_history(rows, n_updates=N_UPDATES):
    expected = int(n_updates)
    if len(rows) != expected + 1:
        raise RuntimeError(f"expected {expected + 1} states, found {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(expected + 1)):
        raise RuntimeError(f"history updates must be exactly 0..{expected}")
    for row in rows[:-1]:
        if row["gradient_qP"] == "" or row["gradient_runtime_seconds"] == "":
            raise RuntimeError("optimization states must contain gradient fields")
    if any(
        rows[-1][field] != ""
        for field in (
            "gradient_qP",
            "gradient_qv",
            "gradient_norm",
            "gradient_runtime_seconds",
        )
    ):
        raise RuntimeError("final pure-hard state must have empty gradient fields")
    trajectory = np.asarray(
        [
            (
                float(row["qP"]),
                float(row["qv"]),
                float(row["delta_qP"]),
                float(row["delta_qv"]),
                float(row["qP_plus_qv"]),
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError("q trajectory fields must be finite")
    if not np.allclose(trajectory[:, 4], trajectory[:, 0] + trajectory[:, 1]):
        raise RuntimeError("qP_plus_qv does not match the q trajectory")
    if not np.allclose(trajectory[0, 2:4], 0.0):
        raise RuntimeError("update 0 must have zero q deltas")
    if not np.allclose(
        trajectory[1:, 2:4], np.diff(trajectory[:, :2], axis=0)
    ):
        raise RuntimeError("q deltas do not match consecutive q states")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    live_log = output / "logs" / "run.log"
    if output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    reports = output / "reports"
    figures = output / "figures"
    logs = output / "logs"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    return output, reports, figures


def _write_history(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _boundary_image(
    eta,
    shape,
    fixed_roi,
    bounding_box,
    *,
    boundary_beta=BOUNDARY_BETA,
):
    return np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(eta, shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
            beta=boundary_beta,
        ),
        dtype=np.float32,
    )


def _boundary_mse(candidate, target):
    left = np.asarray(candidate, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("boundary images must share one two-dimensional shape")
    return float(np.mean((left - right) ** 2))


def _software_valid(auxiliary, gradient):
    values = np.asarray(gradient, dtype=np.float64)
    return bool(
        values.shape == (2,)
        and np.all(np.isfinite(values))
        and _backward_result_valid(auxiliary)
    )


def _record_from_gradient(q, value, elapsed, normalizers, spacing_um):
    (total_loss, auxiliary), gradient = value
    gradient_host = np.asarray(gradient, dtype=np.float64)
    components = normalized_image_components(
        auxiliary["style_loss"],
        auxiliary["content_loss"],
        auxiliary["boundary_mse"],
        normalizers,
    )
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(auxiliary["process"], dtype=np.float64),
        "total_loss": float(total_loss),
        **components,
        "melt_guard": float(auxiliary["melt_guard"]),
        "gradient": gradient_host,
        "gradient_runtime_seconds": float(elapsed),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "software_valid": _software_valid(auxiliary, gradient_host),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        **xz_melt_metrics(auxiliary["maximum_temperature_xz"], spacing_um),
    }


def _hard_record(
    q,
    result,
    *,
    fixed_roi,
    bounding_box,
    target_boundary,
    normalizers,
    shape,
    spacing_um,
    boundary_mask,
    boundary_beta,
):
    boundary = _boundary_image(
        result["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    components = vgg_bridge.components_np(boundary[None, ...])
    boundary_mse = _boundary_mse(boundary, target_boundary)
    normalized = normalized_image_components(
        components["style"], components["content"], boundary_mse, normalizers
    )
    maximum_xz = _hard_maximum_xz(result, shape)
    guard = float(melt_guard_from_xz_maximum(maximum_xz, boundary_mask))
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(process_from_q(q), dtype=np.float64),
        "total_loss": float(normalized["image_loss"] + guard),
        **normalized,
        "melt_guard": guard,
        "gradient": None,
        "gradient_runtime_seconds": None,
        **_hard_counts(result),
        "maximum_opportunities": int(result["maximum_crossings"]),
        "software_valid": bool(_hard_result_valid(result)),
        "overflow_count": int(result["overflow_count"]),
        "invalid_time_count": int(result["invalid_time_count"]),
        "ordering_error_count": int(result["ordering_error_count"]),
        **xz_melt_metrics(maximum_xz, spacing_um),
    }


def _partial_summary(history, best_image, best_boundary, refreshes, *, task_name):
    return {
        "task": task_name,
        "complete": False,
        "completed_gradient_updates": len(history),
        "history_row_count": len(history),
        "best_image": best_image,
        "best_boundary": best_boundary,
        "best_refresh_sequence": refreshes,
    }


def _gradient_timing(rows, *, n_updates=N_UPDATES):
    values = np.asarray(
        [float(row["gradient_runtime_seconds"]) for row in rows[:-1]],
        dtype=np.float64,
    )
    if values.shape != (n_updates,) or not np.all(np.isfinite(values)):
        raise RuntimeError(
            f"complete run requires {n_updates} finite gradient runtimes"
        )
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
    }


def normalize_snapshot_updates(snapshot_updates, *, n_updates):
    values = tuple(snapshot_updates)
    if any(
        not isinstance(value, int) or isinstance(value, bool) for value in values
    ):
        raise ValueError("snapshot updates must be integers")
    if any(value < 0 or value > n_updates for value in values):
        raise ValueError(f"snapshot updates must lie within 0..{n_updates}")
    return tuple(sorted(set(values)))


def missing_snapshot_updates(snapshot_updates, cached_updates):
    cached = set(cached_updates)
    return tuple(update for update in snapshot_updates if update not in cached)


def gradient_behavior(rows):
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    zero_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) == 0.0
    ]
    zero_intervals = []
    for update in zero_updates:
        if not zero_intervals or update != zero_intervals[-1][1] + 1:
            zero_intervals.append([update, update])
        else:
            zero_intervals[-1][1] = update
    first_zero = None if not zero_updates else zero_updates[0]
    reappearances = []
    if first_zero is not None:
        for row in gradient_rows:
            update = int(row["update"])
            norm = float(row["gradient_norm"])
            if update > first_zero and norm != 0.0:
                reappearances.append(
                    {
                        "update": update,
                        "gradient_norm": norm,
                        "gradient_qP": float(row["gradient_qP"]),
                        "gradient_qv": float(row["gradient_qv"]),
                        "power_W": float(row["power_W"]),
                        "velocity_mm_per_s": float(row["velocity_mm_per_s"]),
                    }
                )
    relevant_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) > GRADIENT_RELEVANCE_TOLERANCE
    ]
    irrelevant_updates = [
        int(row["update"])
        for row in gradient_rows
        if float(row["gradient_norm"]) <= GRADIENT_RELEVANCE_TOLERANCE
    ]
    irrelevant_intervals = []
    for update in irrelevant_updates:
        if not irrelevant_intervals or update != irrelevant_intervals[-1][1] + 1:
            irrelevant_intervals.append([update, update])
        else:
            irrelevant_intervals[-1][1] = update
    checkpoints = {}
    for row in gradient_rows:
        update = int(row["update"])
        if update in (0, 1, 2, 10, 20, 30, 40, 49):
            checkpoints[str(update)] = {
                "gradient_norm": float(row["gradient_norm"]),
                "gradient_qP": float(row["gradient_qP"]),
                "gradient_qv": float(row["gradient_qv"]),
            }
    late_rows = gradient_rows[-10:]
    late_norms = np.asarray(
        [float(row["gradient_norm"]) for row in late_rows], dtype=np.float64
    )
    return {
        "first_exact_zero_update": first_zero,
        "exact_zero_intervals": zero_intervals,
        "nonzero_reappearances_after_first_zero": reappearances,
        "relevance_tolerance": GRADIENT_RELEVANCE_TOLERANCE,
        "relevant_gradient_update_count": len(relevant_updates),
        "relevant_gradient_updates": relevant_updates,
        "irrelevant_gradient_intervals": irrelevant_intervals,
        "checkpoint_gradients": checkpoints,
        "last_ten_gradient_range": {
            "first_update": int(late_rows[0]["update"]),
            "last_update": int(late_rows[-1]["update"]),
            "minimum": float(np.min(late_norms)),
            "maximum": float(np.max(late_norms)),
            "median": float(np.median(late_norms)),
            "relevant_count": int(
                np.count_nonzero(late_norms > GRADIENT_RELEVANCE_TOLERANCE)
            ),
        },
    }


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in", width=0.88, length=3.0, top=False, right=False
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _save_loss_figure(path, rows, *, n_updates=N_UPDATES):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    image = np.asarray([row["image_loss"] for row in rows], dtype=np.float64)
    best_image = np.asarray(
        [row["best_image_loss_so_far"] for row in rows], dtype=np.float64
    )
    boundary = np.asarray(
        [row["normalized_boundary"] for row in rows], dtype=np.float64
    )
    best_boundary = np.asarray(
        [row["best_boundary_so_far"] for row in rows], dtype=np.float64
    )
    gradient_rows = [row for row in rows if row["gradient_norm"] != ""]
    gradient_updates = np.asarray(
        [row["update"] for row in gradient_rows], dtype=np.int32
    )
    gradient_norm = np.asarray(
        [row["gradient_norm"] for row in gradient_rows], dtype=np.float64
    )
    display_floor = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    gradient_display = np.maximum(gradient_norm, display_floor)
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(110.0 / 25.4, 120.0 / 25.4),
        sharex=True,
        gridspec_kw={"hspace": 0.10},
    )
    axes[0].plot(updates, image, color="#7A8793", linewidth=1.0, label="Raw")
    axes[0].plot(
        updates, best_image, color="#2166AC", linewidth=1.8, label="Best-so-far"
    )
    axes[0].set_ylabel("Image loss")
    axes[0].legend(loc="best", fontsize=6.5, frameon=False)
    axes[1].plot(updates, boundary, color="#7A8793", linewidth=1.0, label="Raw")
    axes[1].plot(
        updates,
        best_boundary,
        color="#B23A48",
        linewidth=1.8,
        label="Best-so-far",
    )
    axes[1].set_ylabel("Boundary loss")
    axes[2].plot(
        gradient_updates,
        gradient_display,
        color="#3C5488",
        linewidth=1.25,
    )
    axes[2].set_yscale("log")
    axes[2].set_ylabel(r"$\|dL/dq\|_2$")
    axes[2].set_xlabel("Update")
    for axis in axes:
        axis.set_xlim(0, n_updates)
        _style_axis(axis)
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(
    output_dir,
    tesr_path,
    n_steps=POC_N_STEPS,
    *,
    n_updates=N_UPDATES,
    learning_rate=LEARNING_RATE,
    artifact_prefix=None,
    task_name="Stage V2-4F high-contrast spatial VGG induction POC",
    snapshot_updates=(),
    boundary_beta=BOUNDARY_BETA,
    expected_normalizers=None,
    expected_q0_gradient=None,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    if (
        not isinstance(n_updates, int)
        or isinstance(n_updates, bool)
        or n_updates <= 0
    ):
        raise ValueError("n_updates must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    if not np.isfinite(boundary_beta) or boundary_beta <= 0.0:
        raise ValueError("boundary_beta must be positive and finite")
    if artifact_prefix is not None and (
        not isinstance(artifact_prefix, str) or not artifact_prefix
    ):
        raise ValueError("artifact_prefix must be a nonempty string or None")
    snapshot_updates = normalize_snapshot_updates(
        snapshot_updates, n_updates=n_updates
    )

    output, reports, figures = _prepare_output(output_dir)
    _configure_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
        }
    )
    started = time.perf_counter()
    if artifact_prefix is None:
        history_path = reports / "vgg_spatial_induction_5um_50step.csv"
        summary_path = reports / "vgg_spatial_induction_5um_summary.json"
        loss_figure_path = figures / "vgg_spatial_induction_loss.png"
        morphology_figure_path = figures / "vgg_spatial_induction_morphology.png"
        snapshot_figure_path = figures / "vgg_spatial_induction_progression.png"
    else:
        history_path = reports / f"{artifact_prefix}_{n_updates}step.csv"
        summary_path = reports / f"{artifact_prefix}_summary.json"
        loss_figure_path = figures / f"{artifact_prefix}_loss.png"
        morphology_figure_path = figures / f"{artifact_prefix}_morphology.png"
        snapshot_figure_path = figures / f"{artifact_prefix}_progression.png"

    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if not np.allclose(spacing_um, (5.0, 5.0, 5.0)):
        raise RuntimeError(f"spatial induction requires 5 um spacing, got {spacing_um}")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    boundary_mask = center_xz_artificial_boundary_mask(shape)

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    initial_boundary = _boundary_image(
        initial["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    target_boundary = _boundary_image(
        target["eta"],
        shape,
        fixed_roi,
        bounding_box,
        boundary_beta=boundary_beta,
    )
    configure_vgg_target(target_boundary, device="cpu")
    initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
    target_components = vgg_bridge.components_np(target_boundary[None, ...])
    boundary0 = _boundary_mse(initial_boundary, target_boundary)
    normalizers = np.asarray(
        (initial_components["style"], initial_components["content"], boundary0),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
        raise RuntimeError("S0, C0, and B0 must be positive finite values")
    initial_image = normalized_image_components(
        initial_components["style"],
        initial_components["content"],
        boundary0,
        normalizers,
    )
    target_image = normalized_image_components(
        target_components["style"],
        target_components["content"],
        _boundary_mse(target_boundary, target_boundary),
        normalizers,
    )
    initial_maximum_xz = _hard_maximum_xz(initial, shape)
    target_maximum_xz = _hard_maximum_xz(target, shape)
    initial_guard = float(
        melt_guard_from_xz_maximum(initial_maximum_xz, boundary_mask)
    )
    target_guard = float(
        melt_guard_from_xz_maximum(target_maximum_xz, boundary_mask)
    )
    initial_melt = xz_melt_metrics(initial_maximum_xz, spacing_um)
    target_melt = xz_melt_metrics(target_maximum_xz, spacing_um)

    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_boundary_device = jax.lax.stop_gradient(
        jnp.asarray(target_boundary, dtype=jnp.float32)
    )
    weights_device = jax.lax.stop_gradient(
        jnp.asarray((0.5 / normalizers[0], 0.5 / normalizers[1]), jnp.float32)
    )
    boundary_scale_device = jax.lax.stop_gradient(
        jnp.asarray(normalizers[2], dtype=jnp.float32)
    )
    time_forward = make_hard_v2_backward_forward(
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
    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)

    def objective(q):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        maximum_xz, melt_guard = thermal_monitor(process)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape),
            fixed_roi_device,
            bounding_box,
            beta=boundary_beta,
        )
        weighted_vgg, (style_loss, content_loss) = (
            vgg_bridge.weighted_vgg_loss_with_aux(
                rendered[None, ...], weights_device
            )
        )
        boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
        image_loss = weighted_vgg + boundary_mse / boundary_scale_device
        auxiliary = {
            "process": process,
            "style_loss": style_loss,
            "content_loss": content_loss,
            "boundary_mse": boundary_mse,
            "image_loss": image_loss,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return image_loss + melt_guard, auxiliary

    q_device = jnp.zeros((2,), dtype=jnp.float32)
    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(q_device).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started
    pending_value, pending_elapsed = _run_compiled(gradient_compiled, q_device)
    (_, q0_auxiliary), q0_gradient = pending_value
    q0_gradient_host = np.asarray(q0_gradient, dtype=np.float64)
    q0_image = float(q0_auxiliary["image_loss"])
    normalizers_match_expected = True
    if expected_normalizers is not None:
        expected = np.asarray(expected_normalizers, dtype=np.float64)
        normalizers_match_expected = bool(
            expected.shape == (3,)
            and np.all(np.isfinite(expected))
            and np.allclose(normalizers, expected, rtol=1.0e-5, atol=1.0e-6)
        )
    q0_gradient_matches_expected = True
    if expected_q0_gradient is not None:
        expected = np.asarray(expected_q0_gradient, dtype=np.float64)
        q0_gradient_matches_expected = bool(
            expected.shape == (2,)
            and np.all(np.isfinite(expected))
            and np.allclose(
                q0_gradient_host, expected, rtol=1.0e-5, atol=1.0e-6
            )
        )
    gate_checks = {
        **endpoint_image_gate(
            initial_image["image_loss"],
            target_image["image_loss"],
            normalizers,
            initial_guard,
        ),
        "q0_primal_parity": bool(
            np.isclose(q0_image, initial_image["image_loss"], rtol=1.0e-5, atol=1.0e-6)
            and np.count_nonzero(q0_auxiliary["fired"])
            == _hard_counts(initial)["fired_count"]
            and np.count_nonzero(q0_auxiliary["blocked"])
            == _hard_counts(initial)["blocked_count"]
        ),
        "q0_gradient": bool(
            q0_gradient_host.shape == (2,)
            and np.all(np.isfinite(q0_gradient_host))
            and np.linalg.norm(q0_gradient_host) > 0.0
            and _backward_result_valid(q0_auxiliary)
        ),
        "pf_custom_vjp": True,
        "expected_normalizers": normalizers_match_expected,
        "expected_q0_gradient": q0_gradient_matches_expected,
    }
    gate_report = {
        "passed": bool(all(gate_checks.values())),
        "checks": gate_checks,
        "normalizers": {"S0": normalizers[0], "C0": normalizers[1], "B0": normalizers[2]},
        "initial_image_loss": initial_image["image_loss"],
        "target_image_loss": target_image["image_loss"],
        "initial_melt_guard": initial_guard,
        "target_melt_guard_diagnostic_only": target_guard,
        "target_through_thickness_diagnostic_only": target_melt["touches_bottom"],
        "q0_gradient": q0_gradient_host,
        "q0_gradient_norm": float(np.linalg.norm(q0_gradient_host)),
        "q0_gradient_runtime_seconds": pending_elapsed,
        "roi_cell_count": int(np.count_nonzero(fixed_roi)),
        "roi_fraction_of_xz": float(np.mean(fixed_roi)),
        "roi_bounding_box_z0_z1_x0_x1": bounding_box,
        "vgg": vgg_bridge.metadata(),
    }
    print(json.dumps({"event": "pipeline_gate", **_jsonable(gate_report)}), flush=True)
    if not gate_report["passed"]:
        _write_json(summary_path, {"complete": False, "pipeline_gate": gate_report})
        raise RuntimeError("spatial VGG pipeline gate failed")

    optimizer = optax.adam(
        learning_rate, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )
    optimizer_state = optimizer.init(q_device)
    history = []
    best_image = None
    best_boundary = None
    image_refreshes = []
    boundary_refreshes = []
    previous_q = None
    for update in range(n_updates):
        if update == 0:
            value, elapsed = pending_value, pending_elapsed
        else:
            value, elapsed = _run_compiled(gradient_compiled, q_device)
        record = _record_from_gradient(
            np.asarray(jax.device_get(q_device), dtype=np.float64),
            value,
            elapsed,
            normalizers,
            spacing_um,
        )
        best_image, image_refreshed = update_best(
            best_image, record, update, key="image_loss"
        )
        best_boundary, boundary_refreshed = update_best(
            best_boundary, record, update, key="normalized_boundary"
        )
        if best_image is None or best_boundary is None:
            raise RuntimeError("q0 did not establish guard-zero best records")
        if image_refreshed:
            image_refreshes.append(
                {"update": update, "image_loss": record["image_loss"]}
            )
        if boundary_refreshed:
            boundary_refreshes.append(
                {"update": update, "normalized_boundary": record["normalized_boundary"]}
            )
        current_q = np.asarray(record["q"], dtype=np.float64)
        delta_q = (
            np.zeros(2, dtype=np.float64)
            if previous_q is None
            else current_q - previous_q
        )
        history.append(
            history_row(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=delta_q,
            )
        )
        previous_q = current_q
        _write_history(history_path, history)
        _write_json(
            summary_path,
            _partial_summary(
                history,
                best_image,
                best_boundary,
                {"image": image_refreshes, "boundary": boundary_refreshes},
                task_name=task_name,
            ),
        )
        print(json.dumps({"event": "state", **_jsonable(history[-1])}), flush=True)
        if not record["software_valid"]:
            raise RuntimeError("spatial VGG induction encountered an invalid state")
        updates, optimizer_state = optimizer.update(
            jnp.asarray(value[1], dtype=q_device.dtype), optimizer_state, q_device
        )
        q_device = optax.apply_updates(q_device, updates)

    final_device, final_forward_seconds = _run_compiled(
        hard_compiled, process_from_q(q_device)
    )
    final_result = jax.device_get(final_device)
    if not _hard_result_valid(final_result):
        raise RuntimeError("final hard forward failed software gates")
    final_record = _hard_record(
        jax.device_get(q_device),
        final_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=boundary_beta,
    )
    best_image, image_refreshed = update_best(
        best_image, final_record, n_updates, key="image_loss"
    )
    best_boundary, boundary_refreshed = update_best(
        best_boundary, final_record, n_updates, key="normalized_boundary"
    )
    if image_refreshed:
        image_refreshes.append(
            {"update": n_updates, "image_loss": final_record["image_loss"]}
        )
    if boundary_refreshed:
        boundary_refreshes.append(
            {
                "update": n_updates,
                "normalized_boundary": final_record["normalized_boundary"],
            }
        )
    final_q = np.asarray(final_record["q"], dtype=np.float64)
    history.append(
        history_row(
            n_updates,
            final_record,
            best_image,
            best_boundary,
            delta_q=final_q - previous_q,
        )
    )
    validate_complete_history(history, n_updates=n_updates)
    _write_history(history_path, history)

    best_q = jnp.asarray(best_image["q"], dtype=jnp.float32)
    if best_image["update"] == 0:
        best_result = initial
        best_forward_seconds = 0.0
    elif best_image["update"] == n_updates:
        best_result = final_result
        best_forward_seconds = 0.0
    else:
        best_device, best_forward_seconds = _run_compiled(
            hard_compiled, process_from_q(best_q)
        )
        best_result = jax.device_get(best_device)
        if not _hard_result_valid(best_result):
            raise RuntimeError("best hard forward failed software gates")
    best_record = _hard_record(
        best_q,
        best_result,
        fixed_roi=fixed_roi,
        bounding_box=bounding_box,
        target_boundary=target_boundary,
        normalizers=normalizers,
        shape=shape,
        spacing_um=spacing_um,
        boundary_mask=boundary_mask,
        boundary_beta=boundary_beta,
    )
    if not np.isclose(
        best_record["image_loss"], best_image["image_loss"], rtol=1.0e-5, atol=1.0e-6
    ):
        raise RuntimeError("best hard morphology does not reproduce best image loss")

    _save_loss_figure(loss_figure_path, history, n_updates=n_updates)
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_morphology_figure(
        morphology_figure_path,
        problem,
        (
            ("Initial", INITIAL_PROCESS, initial),
            ("Best", tuple(best_image["process"]), best_result),
            ("Target", TARGET_PROCESS, target),
        ),
        colors,
        dpi=400,
    )
    cached_results = {
        0: initial,
        n_updates: final_result,
        int(best_image["update"]): best_result,
    }
    snapshot_forward_seconds = {}
    snapshot_states = {}
    snapshot_panels = []
    missing_updates = set(
        missing_snapshot_updates(snapshot_updates, cached_results)
    )
    for update in snapshot_updates:
        row = history[update]
        if update in missing_updates:
            snapshot_device, elapsed = _run_compiled(
                hard_compiled,
                process_from_q(
                    jnp.asarray((row["qP"], row["qv"]), dtype=jnp.float32)
                ),
            )
            snapshot_result = jax.device_get(snapshot_device)
            if not _hard_result_valid(snapshot_result):
                raise RuntimeError(f"snapshot update {update} failed software gates")
            cached_results[update] = snapshot_result
            snapshot_forward_seconds[str(update)] = elapsed
        else:
            snapshot_forward_seconds[str(update)] = 0.0
        snapshot_states[str(update)] = {
            key: row[key]
            for key in (
                "update",
                "qP",
                "qv",
                "delta_qP",
                "delta_qv",
                "qP_plus_qv",
                "power_W",
                "velocity_mm_per_s",
                "image_loss",
                "normalized_boundary",
                "melt_guard",
                "fired_count",
                "blocked_count",
            )
        }
        label = "Initial" if update == 0 else f"Update {update}"
        snapshot_panels.append(
            (
                label,
                (float(row["power_W"]), float(row["velocity_mm_per_s"])),
                cached_results[update],
            )
        )
    if snapshot_panels:
        snapshot_panels.append(("Target", TARGET_PROCESS, target))
        _save_morphology_figure(
            snapshot_figure_path,
            problem,
            tuple(snapshot_panels),
            colors,
            dpi=400,
        )
    initial_loss = float(history[0]["image_loss"])
    best_loss = float(best_image["image_loss"])
    summary = {
        "task": task_name,
        "complete": True,
        "software_valid": True,
        "scientific_status": "pending-morphology-review",
        "configuration": {
            "initial_process": INITIAL_PROCESS,
            "target_process": TARGET_PROCESS,
            "target_role": "real hard morphology reference; through-thickness is diagnostic",
            "n_steps": int(n_steps),
            "updates": n_updates,
            "capacity": CAPACITY,
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "boundary_beta": boundary_beta,
            "image_loss": "0.5*style/S0 + 0.5*content/C0 + boundary/B0",
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "snapshot_updates": snapshot_updates,
            "adam": {
                "learning_rate": learning_rate,
                "beta1": BETA1,
                "beta2": BETA2,
                "epsilon": ADAM_EPSILON,
            },
        },
        "pipeline_gate": gate_report,
        "normalizers": {"S0": normalizers[0], "C0": normalizers[1], "B0": normalizers[2]},
        "roi": {
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "fraction_of_xz": float(np.mean(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": bounding_box,
        },
        "initial": {**history[0], **initial_melt},
        "target": {
            "process": TARGET_PROCESS,
            **target_image,
            "melt_guard_diagnostic_only": target_guard,
            "through_thickness_diagnostic_only": target_melt["touches_bottom"],
            **_hard_counts(target),
            **target_melt,
        },
        "best_image": best_image,
        "best_boundary": best_boundary,
        "final": history[-1],
        "best_refresh_sequence": {
            "image": image_refreshes,
            "boundary": boundary_refreshes,
        },
        "component_change_initial_to_best": {
            "normalized_style": (
                best_image["normalized_style"]
                - history[0]["normalized_style"]
            ),
            "normalized_content": (
                best_image["normalized_content"]
                - history[0]["normalized_content"]
            ),
            "normalized_boundary": (
                best_image["normalized_boundary"]
                - history[0]["normalized_boundary"]
            ),
        },
        "initial_to_best_image_improvement_fraction": (initial_loss - best_loss) / initial_loss,
        "all_scientific_best_guards_zero": best_image["melt_guard"] <= MELT_GUARD_ZERO_TOLERANCE,
        "maximum_observed_opportunities": max(row["maximum_opportunities"] for row in history),
        "history_row_count": len(history),
        "gradient_call_count": n_updates,
        "gradient_behavior": gradient_behavior(history),
        "snapshot_states": snapshot_states,
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
            "initial_forward_seconds": initial_forward_seconds,
            "target_forward_seconds": target_forward_seconds,
            "final_forward_seconds": final_forward_seconds,
            "best_forward_seconds": best_forward_seconds,
            "snapshot_forward_seconds": snapshot_forward_seconds,
            "gradient": _gradient_timing(history, n_updates=n_updates),
            "wall_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "history": history_path,
            "summary": summary_path,
            "loss_figure": loss_figure_path,
            "morphology_figure": morphology_figure_path,
            "snapshot_figure": snapshot_figure_path if snapshot_panels else None,
        },
    }
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", **_jsonable(summary)}), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the 50-step hard-V2 spatial VGG induction POC."
    )
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, n_steps=arguments.n_steps)


if __name__ == "__main__":
    main()
