"""Audit VGG and spatial grain-boundary losses on real hard-V2 states.

Figure contract:
    Core conclusion: identify which fixed loss ranking best matches visible
        hard grain-boundary morphology relative to one real target.
    Archetype: image plate plus quantitative ranking.
    Backend: Python/matplotlib, PNG only.
    Hero evidence: four ranked strips of identical hard-boundary thumbnails.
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

POWERS_W = (190.0, 250.0, 310.0)
VELOCITIES_MM_PER_S = (300.0, 500.0, 700.0)
TARGET_PROCESS = (190.0, 300.0)
INITIAL_PROCESS = (310.0, 700.0)
PREVIOUS_BEST_PROCESS = (296.73681640625, 731.1796264648438)
POC_N_STEPS = 14167
CAPACITY = 16
BOUNDARY_BETA = 100.0
MEAN_UNDERCOOLING_K = 8.0
STD_UNDERCOOLING_K = 4.0
Q_OCC_MAX = 0.1
SOLID_PHI_MIN = 0.99
LIQUIDUS_TEMPERATURE_K = 1723.0
OVERFLOW_TEMPERATURE_SCALE_K = 10.0
OVERFLOW_WEIGHT = 10.0
EXPECTED_INITIAL_VGG = 2.951456308364868
EXPECTED_PREVIOUS_BEST_VGG = 2.5413360595703125
VGG_REPRODUCTION_RTOL = 1.0e-5
VGG_REPRODUCTION_ATOL = 1.0e-6
TARGET_SELF_TOLERANCE = 1.0e-8
EDGE_COLOR = "#202124"

SCORE_FIELDS = (
    ("current_vgg", "Current VGG"),
    ("content_heavy", "Content-heavy"),
    ("boundary", "Boundary"),
    ("hybrid", "Hybrid"),
)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def case_specs():
    """Return the fixed ten unique process states with semantic role labels."""
    cases = []
    for power in POWERS_W:
        for velocity in VELOCITIES_MM_PER_S:
            process = (float(power), float(velocity))
            roles = ["pv_map"]
            if process == TARGET_PROCESS:
                roles.append("target")
            if process == INITIAL_PROCESS:
                roles.append("initial")
            cases.append(
                {
                    "case_id": f"p{power:g}_v{velocity:g}",
                    "power_W": process[0],
                    "velocity_mm_per_s": process[1],
                    "roles": "+".join(roles),
                }
            )
    cases.append(
        {
            "case_id": "previous_best",
            "power_W": PREVIOUS_BEST_PROCESS[0],
            "velocity_mm_per_s": PREVIOUS_BEST_PROCESS[1],
            "roles": "previous_best",
        }
    )
    processes = {
        (case["power_W"], case["velocity_mm_per_s"]) for case in cases
    }
    if len(cases) != 10 or len(processes) != 10:
        raise RuntimeError("fixed audit cases must contain ten unique processes")
    return cases


def boundary_mse(candidate, target):
    left = np.asarray(candidate, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("boundary images must share one two-dimensional shape")
    value = float(np.mean((left - right) ** 2))
    if not np.isfinite(value):
        raise FloatingPointError("boundary MSE is nonfinite")
    return value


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


def split_roi_halves(fixed_roi, bounding_box):
    roi = np.asarray(fixed_roi, dtype=bool)
    if roi.ndim != 2:
        raise ValueError("fixed ROI must be two-dimensional")
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    if not (0 <= z0 < z1 <= roi.shape[0] and 0 <= x0 < x1 <= roi.shape[1]):
        raise ValueError("bounding box lies outside the fixed ROI")
    midpoint = x0 + (x1 - x0) // 2
    columns = np.arange(roi.shape[1])[None, :]
    rows = np.zeros_like(roi)
    rows[z0:z1, :] = True
    left = roi & rows & (columns >= x0) & (columns < midpoint)
    right = roi & rows & (columns >= midpoint) & (columns < x1)
    if not np.any(left) or not np.any(right):
        raise ValueError("both fixed ROI halves must be nonempty")
    return left, right, midpoint


def center_xz_artificial_boundary_mask(shape_zyx):
    nz, _, nx = (int(value) for value in shape_zyx)
    mask = np.zeros((nz, nx), dtype=bool)
    mask[:, 0] = True
    mask[:, -1] = True
    mask[0, :] = True
    return mask


def melt_guard_from_xz_maximum(maximum_temperature_xz, boundary_mask):
    maximum = jnp.asarray(maximum_temperature_xz)
    mask = np.asarray(boundary_mask, dtype=bool)
    if maximum.shape != mask.shape:
        raise ValueError("XZ maximum and artificial-boundary mask must match")
    indices = jnp.asarray(np.flatnonzero(mask.reshape(-1)), dtype=jnp.int32)
    excess = jax.nn.relu(
        (jnp.reshape(maximum, (-1,))[indices] - LIQUIDUS_TEMPERATURE_K)
        / OVERFLOW_TEMPERATURE_SCALE_K
    )
    return OVERFLOW_WEIGHT * jnp.mean(excess**2)


def _render_soft_boundary(eta_xz, fixed_roi, bounding_box):
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    return np.asarray(
        roi_soft_boundary(
            jnp.asarray(eta_xz),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
            beta=BOUNDARY_BETA,
        ),
        dtype=np.float32,
    )


def _render_hard_boundary(eta_xz, fixed_roi, bounding_box):
    from src.pf.ss316l_design.roi_vgg_design import roi_hard_boundary

    eta = np.asarray(eta_xz)
    final_solid = np.sum(eta, axis=-1) >= SOLID_PHI_MIN
    dominant = np.argmax(eta, axis=-1)
    return np.asarray(
        roi_hard_boundary(
            jnp.asarray(dominant),
            jnp.asarray(np.asarray(fixed_roi, dtype=bool) & final_solid),
            bounding_box,
        ),
        dtype=np.float32,
    )


def normalize_and_rank(rows):
    """Add normalized loss components, fixed scores, and stable ranks."""
    initial = next(row for row in rows if "initial" in row["roles"].split("+"))
    denominators = {
        "style": float(initial["style_loss"]),
        "content": float(initial["content_loss"]),
        "boundary": float(initial["boundary_mse"]),
        "boundary_left": float(initial["boundary_mse_left"]),
        "boundary_right": float(initial["boundary_mse_right"]),
    }
    if any(not np.isfinite(value) or value <= 0.0 for value in denominators.values()):
        raise ValueError("Initial loss denominators must be finite and positive")

    for row in rows:
        row["normalized_style"] = float(row["style_loss"] / denominators["style"])
        row["normalized_content"] = float(
            row["content_loss"] / denominators["content"]
        )
        row["normalized_boundary"] = float(
            row["boundary_mse"] / denominators["boundary"]
        )
        row["normalized_boundary_left"] = float(
            row["boundary_mse_left"] / denominators["boundary_left"]
        )
        row["normalized_boundary_right"] = float(
            row["boundary_mse_right"] / denominators["boundary_right"]
        )
        row["score_current_vgg"] = float(
            row["style_loss"] + 0.05 * row["content_loss"]
        )
        row["score_content_heavy"] = float(
            row["normalized_style"] + row["normalized_content"]
        )
        row["score_boundary"] = float(row["normalized_boundary"])
        row["score_hybrid"] = float(
            0.5 * row["normalized_style"]
            + 0.5 * row["normalized_content"]
            + row["normalized_boundary"]
        )

    for name, _ in SCORE_FIELDS:
        score_key = f"score_{name}"
        ordered = sorted(
            rows,
            key=lambda row: (
                float(row[score_key]),
                float(row["power_W"]),
                float(row["velocity_mm_per_s"]),
                str(row["case_id"]),
            ),
        )
        for rank, row in enumerate(ordered, start=1):
            row[f"rank_{name}"] = rank
    return rows


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.linewidth": 0.88,
            "axes.edgecolor": EDGE_COLOR,
            "axes.labelcolor": EDGE_COLOR,
            "xtick.color": EDGE_COLOR,
            "ytick.color": EDGE_COLOR,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _thumbnail_label(row):
    roles = set(row["roles"].split("+"))
    prefix = (
        "T "
        if "target" in roles
        else "I "
        if "initial" in roles
        else "B "
        if "previous_best" in roles
        else ""
    )
    power = float(row["power_W"])
    velocity = float(row["velocity_mm_per_s"])
    process = (
        f"{power:g}/{velocity:g}"
        if power.is_integer() and velocity.is_integer()
        else f"{power:.1f}/{velocity:.1f}"
    )
    return f"{prefix}{process}"


def save_ranking_figure(path, rows, hard_boundaries):
    """Save four ordered strips of common-scale hard-boundary thumbnails."""
    _configure_style()
    figure, axes = plt.subplots(
        len(SCORE_FIELDS),
        len(rows),
        figsize=(240.0 / 25.4, 48.0 / 25.4),
        gridspec_kw={"wspace": 0.05, "hspace": 1.25},
        squeeze=False,
    )
    for row_index, (name, label) in enumerate(SCORE_FIELDS):
        ordered = sorted(rows, key=lambda row: int(row[f"rank_{name}"]))
        for column_index, row in enumerate(ordered):
            axis = axes[row_index, column_index]
            image = 1.0 - np.clip(hard_boundaries[row["case_id"]], 0.0, 1.0)
            axis.imshow(
                image,
                origin="lower",
                interpolation="nearest",
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(
                f"{column_index + 1}  {_thumbnail_label(row)}",
                fontsize=6.2,
                labelpad=2.0,
            )
            if column_index == 0:
                axis.text(
                    -0.08,
                    0.5,
                    label,
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=7.2,
                    color=EDGE_COLOR,
                )
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color(EDGE_COLOR)
                spine.set_linewidth(0.88)
    figure.subplots_adjust(left=0.09, right=0.995, top=0.98, bottom=0.08)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _xz_tracks(result, shape):
    nz, ny, nx = shape
    eta = np.asarray(result["eta"])
    eta_xz = np.asarray(
        eta.reshape((nz, ny, nx, eta.shape[-1]))[:, ny // 2, :, :],
        dtype=np.float32,
    )
    maximum = np.asarray(result["maximum_temperature"]).reshape(shape)
    maximum_xz = maximum[:, shape[1] // 2, :]
    melted_xz = maximum_xz >= LIQUIDUS_TEMPERATURE_K
    final_solid_xz = np.sum(eta_xz, axis=-1) >= SOLID_PHI_MIN
    return eta_xz, maximum_xz, melted_xz, final_solid_xz


def _melt_record(result, problem, maximum_xz):
    from src.pf.ss316l_design.thermal import melt_envelope_metrics

    shape = tuple(int(value) for value in problem["shape_zyx"])
    melted = (
        np.asarray(result["maximum_temperature"]).reshape(shape)
        >= LIQUIDUS_TEMPERATURE_K
    )
    envelope = jax.device_get(
        melt_envelope_metrics(
            jnp.asarray(melted),
            shape,
            problem["config"].spacing,
        )
    )
    boundary_mask = center_xz_artificial_boundary_mask(shape)
    return {
        "melt_length_um": float(envelope["length_um"]),
        "melt_width_um": float(envelope["width_um"]),
        "melt_depth_um": float(envelope["depth_um"]),
        "through_thickness": bool(envelope["through_thickness"]),
        "melt_guard": float(
            melt_guard_from_xz_maximum(maximum_xz, boundary_mask)
        ),
    }


def _role_row(rows, role):
    return next(row for row in rows if role in row["roles"].split("+"))


def _hard_result_valid(result):
    return bool(
        np.asarray(result["finite"])
        and int(np.asarray(result["overflow_count"])) == 0
        and int(np.asarray(result["invalid_time_count"])) == 0
        and int(np.asarray(result["ordering_error_count"])) == 0
    )


def _run_compiled(compiled, argument, parameters):
    started = time.perf_counter()
    result = compiled(argument, parameters)
    leaves = jax.tree_util.tree_leaves(result)
    if leaves:
        leaves[0].block_until_ready()
    return result, time.perf_counter() - started


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        roi_bounding_box,
    )
    from src.pf.vgg_design import vgg_bridge

    output, reports_dir, figures_dir = _prepare_output(output_dir)
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    forward = make_hard_v2_forward(
        problem,
        n_steps=int(n_steps),
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )
    example = jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    compile_started = time.perf_counter()
    compiled = jax.jit(forward).lower(example, parameters).compile()
    compile_seconds = time.perf_counter() - compile_started

    results = {}
    run_seconds = {}
    specs = case_specs()
    for spec in specs:
        process = jnp.asarray(
            (spec["power_W"], spec["velocity_mm_per_s"]), dtype=jnp.float32
        )
        result, elapsed = _run_compiled(compiled, process, parameters)
        if not _hard_result_valid(result):
            raise RuntimeError(f"hard forward failed software gates: {spec['case_id']}")
        results[spec["case_id"]] = jax.device_get(result)
        run_seconds[spec["case_id"]] = elapsed
        print(
            json.dumps(
                {
                    "hard_forward_complete": spec["case_id"],
                    "elapsed_seconds": elapsed,
                }
            ),
            flush=True,
        )

    target_spec = next(spec for spec in specs if "target" in spec["roles"].split("+"))
    initial_spec = next(spec for spec in specs if "initial" in spec["roles"].split("+"))
    target_eta, _, target_melted, target_solid = _xz_tracks(
        results[target_spec["case_id"]], shape
    )
    initial_eta, _, initial_melted, initial_solid = _xz_tracks(
        results[initial_spec["case_id"]], shape
    )
    fixed_roi = common_fixed_roi(
        initial_melted,
        initial_solid,
        target_melted,
        target_solid,
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    left_roi, right_roi, roi_midpoint = split_roi_halves(fixed_roi, bounding_box)
    left_bbox = roi_bounding_box(left_roi, padding=1)
    right_bbox = roi_bounding_box(right_roi, padding=1)

    target_boundary = _render_soft_boundary(target_eta, fixed_roi, bounding_box)
    target_boundary_left = _render_soft_boundary(target_eta, left_roi, left_bbox)
    target_boundary_right = _render_soft_boundary(target_eta, right_roi, right_bbox)
    configure_vgg_target(target_boundary, device="cpu")

    rows = []
    hard_boundaries = {}
    for spec in specs:
        result = results[spec["case_id"]]
        eta_xz, maximum_xz, _, _ = _xz_tracks(result, shape)
        soft = _render_soft_boundary(eta_xz, fixed_roi, bounding_box)
        soft_left = _render_soft_boundary(eta_xz, left_roi, left_bbox)
        soft_right = _render_soft_boundary(eta_xz, right_roi, right_bbox)
        components = vgg_bridge.components_np(soft[None, ...])
        row = {
            **spec,
            "style_loss": float(components["style"]),
            "content_loss": float(components["content"]),
            "boundary_mse": boundary_mse(soft, target_boundary),
            "boundary_mse_left": boundary_mse(soft_left, target_boundary_left),
            "boundary_mse_right": boundary_mse(soft_right, target_boundary_right),
            "fired_count": int(np.count_nonzero(result["state"].fired)),
            "blocked_count": int(np.count_nonzero(result["blocked"])),
            "maximum_opportunities": int(result["maximum_crossings"]),
            "finite": bool(result["finite"]),
            "overflow_count": int(result["overflow_count"]),
            "invalid_time_count": int(result["invalid_time_count"]),
            "ordering_error_count": int(result["ordering_error_count"]),
            "hard_forward_seconds": float(run_seconds[spec["case_id"]]),
            **_melt_record(result, problem, maximum_xz),
        }
        rows.append(row)
        hard_boundaries[spec["case_id"]] = _render_hard_boundary(
            eta_xz, fixed_roi, bounding_box
        )

    normalize_and_rank(rows)
    target_row = _role_row(rows, "target")
    initial_row = _role_row(rows, "initial")
    previous_best_row = _role_row(rows, "previous_best")
    if float(target_row["score_current_vgg"]) > TARGET_SELF_TOLERANCE:
        raise RuntimeError("Target-vs-Target VGG loss is not approximately zero")
    if not np.isclose(
        initial_row["score_current_vgg"],
        EXPECTED_INITIAL_VGG,
        rtol=VGG_REPRODUCTION_RTOL,
        atol=VGG_REPRODUCTION_ATOL,
    ):
        raise RuntimeError("Initial current-VGG loss does not reproduce baseline")
    if not np.isclose(
        previous_best_row["score_current_vgg"],
        EXPECTED_PREVIOUS_BEST_VGG,
        rtol=VGG_REPRODUCTION_RTOL,
        atol=VGG_REPRODUCTION_ATOL,
    ):
        raise RuntimeError("Previous Best current-VGG loss does not reproduce baseline")

    csv_path = reports_dir / "vgg_spatial_loss_audit_5um.csv"
    json_path = reports_dir / "vgg_spatial_loss_audit_5um.json"
    figure_path = figures_dir / "vgg_spatial_loss_ranking_5um.png"
    _write_csv(csv_path, rows)
    save_ranking_figure(figure_path, rows, hard_boundaries)

    rankings = {
        name: [
            row["case_id"]
            for row in sorted(rows, key=lambda item: int(item[f"rank_{name}"]))
        ]
        for name, _ in SCORE_FIELDS
    }
    summary = {
        "task": "Stage V2-4E VGG/spatial-boundary loss audit",
        "complete": True,
        "n_steps": int(n_steps),
        "capacity": CAPACITY,
        "boundary_beta": BOUNDARY_BETA,
        "case_count": len(rows),
        "unique_process_count": len(
            {(row["power_W"], row["velocity_mm_per_s"]) for row in rows}
        ),
        "fixed_roi": {
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": list(bounding_box),
            "midpoint_x_index": int(roi_midpoint),
        },
        "loss_definitions": {
            "current_vgg": "style + 0.05 * content",
            "content_heavy": "normalized_style + normalized_content",
            "boundary": "normalized_boundary_mse",
            "hybrid": (
                "0.5 * normalized_style + 0.5 * normalized_content "
                "+ normalized_boundary_mse"
            ),
        },
        "three_state_diagnosis": {
            "target": target_row,
            "initial": initial_row,
            "previous_best": previous_best_row,
        },
        "rankings_best_to_worst": rankings,
        "cases": rows,
        "scientific_verdict": None,
        "manual_morphology_review_required": True,
        "software_gates": {
            "all_hard_forwards_valid": all(
                row["finite"]
                and row["overflow_count"] == 0
                and row["invalid_time_count"] == 0
                and row["ordering_error_count"] == 0
                for row in rows
            ),
            "target_self_vgg_zero": True,
            "initial_vgg_reproduced": True,
            "previous_best_vgg_reproduced": True,
        },
        "timing": {
            "compile_seconds": compile_seconds,
            "hard_forward_total_seconds": float(sum(run_seconds.values())),
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {"csv": csv_path, "json": json_path, "figure": figure_path},
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_json(json_path, summary)
    print(json.dumps(_json_safe(summary), indent=2), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Audit VGG and spatial-boundary rankings of ten 5 um "
            "hard-V2 morphologies."
        )
    )
    parser.add_argument("--tesr", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, arguments.n_steps)


if __name__ == "__main__":
    main()
