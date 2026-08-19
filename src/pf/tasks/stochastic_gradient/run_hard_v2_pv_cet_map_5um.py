"""Map process-controlled CET at fixed hard-V2 nucleation physics.

Figure contract:
    Core conclusion: decide whether constant P and v alone can move the fixed
        8/4 K hard-V2 model from columnar growth to a genuine CET morphology.
    Archetype: image plate plus quantitative heatmaps.
    Backend: Python/matplotlib, PNG only.
    Hero evidence: one common-scale 3 x 3 centerline XZ morphology grid.
"""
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

from src.pf.calibration import boundary as boundary_ops
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.solver import (
    make_crossing_capacity_preflight,
    make_hard_v2_forward,
)
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.parameters import LIQUIDUS_TEMPERATURE_K
from src.pf.ss316l_design.thermal import melt_envelope_metrics
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_cet_forward_5um import (
    Q_OCC_MAX,
    _make_control_forward,
    _run_compiled,
)


POWERS_W = (190.0, 250.0, 310.0)
VELOCITIES_MM_PER_S = (300.0, 500.0, 700.0)
MEAN_UNDERCOOLING_K = 8.0
STD_UNDERCOOLING_K = 4.0
EDGE_COLOR = "#202124"
MELT_BACKGROUND = "#E3E6EA"
OUTSIDE_COLOR = "#FFFFFF"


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
    output_dir = Path(output_dir).resolve()
    live_log = output_dir / "logs" / "run.log"
    if output_dir.exists():
        existing = [
            path
            for path in output_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output_dir}")
    reports = output_dir / "reports"
    figures = output_dir / "figures"
    cases = output_dir / "cases"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    cases.mkdir(parents=True, exist_ok=True)
    return output_dir, reports, figures, cases


def _case_id(power_W, velocity_mm_per_s):
    return f"p{float(power_W):g}_v{float(velocity_mm_per_s):g}"


def endpoint_eligible(row):
    """Return whether a case can serve as a morphology endpoint."""
    return bool(
        row["software_valid"]
        and row["melted_cell_count"] > 0
        and not row["through_thickness"]
    )


def hard_orientation_boundary(orientation_ids, final_solid):
    """Render only interfaces whose two adjacent cells are both solid."""
    ids = jnp.asarray(orientation_ids)
    solid = jnp.asarray(final_solid, dtype=bool)
    if ids.ndim != 2 or ids.shape != solid.shape:
        raise ValueError("orientation_ids and final_solid must share one 2D shape")
    edge_x = (
        (ids[:, 1:] != ids[:, :-1])
        & solid[:, 1:]
        & solid[:, :-1]
    ).astype(jnp.float32)
    edge_z = (
        (ids[1:, :] != ids[:-1, :])
        & solid[1:, :]
        & solid[:-1, :]
    ).astype(jnp.float32)
    return boundary_ops.render_boundary_edges(
        edge_x,
        edge_z,
        renderer=boundary_ops.EDGE_CENTERED_RENDERER,
    )


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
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
            "legend.frameon": False,
        }
    )


def _style_morphology_axis(axis, *, show_x, show_z):
    axis.set_xlim(0.0, 520.0)
    axis.set_ylim(0.0, 100.0)
    axis.set_xticks((0.0, 260.0, 520.0))
    axis.set_yticks((0.0, 50.0, 100.0))
    axis.set_xlabel("x (µm)" if show_x else "")
    axis.set_ylabel("z (µm)" if show_z else "")
    axis.tick_params(width=0.88, length=3.0, top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(EDGE_COLOR)
        spine.set_linewidth(0.88)


def _orientation_rgb(dominant, final_solid, melted, colors):
    dominant = np.asarray(dominant, dtype=np.int32)
    final_solid = np.asarray(final_solid, dtype=bool)
    melted = np.asarray(melted, dtype=bool)
    image = np.ones((*dominant.shape, 3), dtype=np.float32)
    image[final_solid & (~melted)] = np.asarray(
        mpl.colors.to_rgb(MELT_BACKGROUND), dtype=np.float32
    )
    track_solid = final_solid & melted
    image[track_solid] = np.asarray(colors, dtype=np.float32)[
        dominant[track_solid]
    ]
    return image


def _boundary_rgba(boundary):
    values = np.clip(np.asarray(boundary, dtype=np.float32), 0.0, 1.0)
    image = np.zeros((*values.shape, 4), dtype=np.float32)
    image[..., :3] = np.asarray(mpl.colors.to_rgb(EDGE_COLOR))
    image[..., 3] = values
    return image


def _draw_morphology(axis, fields, *, show_x, show_z):
    axis.imshow(
        fields["orientation_rgb"],
        origin="lower",
        interpolation="nearest",
        extent=(0.0, 520.0, 0.0, 100.0),
        aspect="equal",
    )
    axis.imshow(
        fields["boundary_rgba"],
        origin="lower",
        interpolation="nearest",
        extent=(0.0, 520.0, 0.0, 100.0),
        aspect="equal",
    )
    _style_morphology_axis(axis, show_x=show_x, show_z=show_z)


def _save_orientation_map(path, fields, row):
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 28.0 / 25.4))
    axis.imshow(
        fields["orientation_rgb"],
        origin="lower",
        interpolation="nearest",
        extent=(0.0, 520.0, 0.0, 100.0),
        aspect="equal",
    )
    _style_morphology_axis(axis, show_x=True, show_z=True)
    axis.text(
        0.985,
        0.94,
        f"P={row['power_W']:g} W, v={row['velocity_mm_per_s']:g} mm/s",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
    )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_boundary_map(path, fields, row):
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 28.0 / 25.4))
    background = np.zeros((*fields["melted_xz"].shape, 3), dtype=np.float32)
    background[...] = np.asarray(mpl.colors.to_rgb(OUTSIDE_COLOR))
    background[fields["melted_xz"]] = np.asarray(
        mpl.colors.to_rgb(MELT_BACKGROUND)
    )
    axis.imshow(
        background,
        origin="lower",
        interpolation="nearest",
        extent=(0.0, 520.0, 0.0, 100.0),
        aspect="equal",
    )
    axis.imshow(
        fields["boundary_rgba"],
        origin="lower",
        interpolation="nearest",
        extent=(0.0, 520.0, 0.0, 100.0),
        aspect="equal",
    )
    _style_morphology_axis(axis, show_x=True, show_z=True)
    axis.text(
        0.985,
        0.94,
        f"P={row['power_W']:g} W, v={row['velocity_mm_per_s']:g} mm/s",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
    )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_morphology_grid(path, case_items):
    figure, axes = plt.subplots(
        3,
        3,
        figsize=(183.0 / 25.4, 72.0 / 25.4),
        gridspec_kw={"wspace": 0.16, "hspace": 0.50},
    )
    by_process = {
        (row["power_W"], row["velocity_mm_per_s"]): (row, fields)
        for row, fields in case_items
    }
    for row_index, power in enumerate(POWERS_W):
        for column_index, velocity in enumerate(VELOCITIES_MM_PER_S):
            row, fields = by_process[(power, velocity)]
            _draw_morphology(
                axes[row_index, column_index],
                fields,
                show_x=row_index == len(POWERS_W) - 1,
                show_z=column_index == 0,
            )
            if row_index == 0:
                axes[row_index, column_index].text(
                    0.5,
                    1.08,
                    f"v={row['velocity_mm_per_s']:g} mm/s",
                    transform=axes[row_index, column_index].transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color="#111111",
                )
            if column_index == 0:
                axes[row_index, column_index].text(
                    0.015,
                    0.91,
                    f"P={row['power_W']:g} W",
                    transform=axes[row_index, column_index].transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.0,
                    color="#111111",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.72,
                        "pad": 1.0,
                    },
                )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_heatmap(path, rows, key, label):
    values = np.zeros((len(POWERS_W), len(VELOCITIES_MM_PER_S)))
    by_process = {
        (row["power_W"], row["velocity_mm_per_s"]): row for row in rows
    }
    for row_index, power in enumerate(POWERS_W):
        for column_index, velocity in enumerate(VELOCITIES_MM_PER_S):
            values[row_index, column_index] = by_process[(power, velocity)][key]

    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 72.0 / 25.4))
    image = axis.imshow(
        values,
        origin="upper",
        interpolation="nearest",
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    axis.set_xticks(np.arange(len(VELOCITIES_MM_PER_S)))
    axis.set_xticklabels([f"{value:g}" for value in VELOCITIES_MM_PER_S])
    axis.set_yticks(np.arange(len(POWERS_W)))
    axis.set_yticklabels([f"{value:g}" for value in POWERS_W])
    axis.set_xlabel("v (mm/s)")
    axis.set_ylabel("P (W)")
    axis.tick_params(width=0.88, length=3.0, top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(EDGE_COLOR)
        spine.set_linewidth(0.88)
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            text_color = "white" if value < 0.35 else "#111111"
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=text_color,
            )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label(label)
    colorbar.ax.tick_params(direction="in", width=0.88, length=3.0)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _summarize_case(
    problem,
    stencil,
    colors,
    result,
    control,
    *,
    power_W,
    velocity_mm_per_s,
    elapsed_seconds,
):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta = np.asarray(result["eta"])
    control_eta = np.asarray(control["eta"])
    fired = np.asarray(result["state"].fired, dtype=bool)
    blocked = np.asarray(result["blocked"], dtype=bool)
    maximum_temperature = np.asarray(result["maximum_temperature"])
    melted = (maximum_temperature >= LIQUIDUS_TEMPERATURE_K).reshape(shape)
    equiaxed, _, phi, dominant = _equiaxed_mask(
        eta,
        control_eta,
        fired,
        stencil,
        shape,
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    equiaxed_track = equiaxed & track_solid
    columnar = _columnar_mask(final_solid, melted, equiaxed_track)
    columnar_track = columnar & track_solid
    denominator = max(int(np.count_nonzero(track_solid)), 1)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    topology, _ = cet_topology_metrics(
        equiaxed_track,
        columnar_track,
        track_solid,
        spacing_zyx_um,
    )
    envelope = jax.device_get(
        melt_envelope_metrics(
            jnp.asarray(melted),
            shape,
            problem["config"].spacing,
        )
    )
    row = {
        "case_id": _case_id(power_W, velocity_mm_per_s),
        "power_W": float(power_W),
        "velocity_mm_per_s": float(velocity_mm_per_s),
        "mean_undercooling_K": MEAN_UNDERCOOLING_K,
        "std_undercooling_K": STD_UNDERCOOLING_K,
        "fired_count": int(np.count_nonzero(fired)),
        "blocked_count": int(np.count_nonzero(blocked)),
        "equiaxed_fraction": float(
            np.count_nonzero(equiaxed_track) / denominator
        ),
        "substrate_connected_columnar_fraction": float(
            np.count_nonzero(columnar_track) / denominator
        ),
        "normalized_columnar_z_reach": float(
            topology["minimum_columnar_z_reach_fraction"]
        ),
        "sustained_cet_band_um": float(topology["maximum_passing_band_um"]),
        "melt_length_um": float(envelope["length_um"]),
        "melt_width_um": float(envelope["width_um"]),
        "melt_depth_um": float(envelope["depth_um"]),
        "melted_cell_count": int(envelope["liquid_cell_count"]),
        "through_thickness": bool(envelope["through_thickness"]),
        "finite": bool(np.asarray(result["finite"])),
        "overflow_count": int(np.asarray(result["overflow_count"])),
        "invalid_time_count": int(np.asarray(result["invalid_time_count"])),
        "ordering_error_count": int(
            np.asarray(result["ordering_error_count"])
        ),
        "maximum_crossings": int(np.asarray(result["maximum_crossings"])),
        "elapsed_seconds": float(elapsed_seconds),
    }
    row["software_valid"] = bool(
        row["finite"]
        and row["overflow_count"] == 0
        and row["invalid_time_count"] == 0
        and row["ordering_error_count"] == 0
    )
    row["endpoint_eligible"] = endpoint_eligible(row)
    row["topology_cet_candidate"] = bool(
        row["endpoint_eligible"]
        and topology["pass"]
        and row["normalized_columnar_z_reach"] < 1.0
        and row["sustained_cet_band_um"] > 0.0
    )
    row["regime"] = (
        "through_thickness_reference"
        if row["through_thickness"]
        else "cet_candidate"
        if row["topology_cet_candidate"]
        else "columnar"
        if row["normalized_columnar_z_reach"] >= 1.0 - 1.0e-6
        and row["substrate_connected_columnar_fraction"]
        >= row["equiaxed_fraction"]
        else "mixed"
    )

    y_index = int(problem["xz_index"])
    dominant_xz = dominant[:, y_index, :]
    final_solid_xz = final_solid[:, y_index, :]
    melted_xz = melted[:, y_index, :]
    boundary = hard_orientation_boundary(dominant_xz, final_solid_xz)
    fields = {
        "orientation_rgb": _orientation_rgb(
            dominant_xz,
            final_solid_xz,
            melted_xz,
            colors,
        ),
        "boundary_rgba": _boundary_rgba(boundary),
        "melted_xz": melted_xz,
    }
    return row, fields


def _rank_endpoints(rows):
    eligible = [row for row in rows if endpoint_eligible(row)]
    if not eligible:
        return None, None, None, None
    columnar = min(
        eligible,
        key=lambda row: (
            -row["substrate_connected_columnar_fraction"],
            -row["normalized_columnar_z_reach"],
            row["equiaxed_fraction"],
            row["power_W"],
            row["velocity_mm_per_s"],
        ),
    )
    cet_candidates = [row for row in eligible if row["topology_cet_candidate"]]
    cet = (
        min(
            cet_candidates,
            key=lambda row: (
                -row["equiaxed_fraction"],
                row["substrate_connected_columnar_fraction"],
                row["normalized_columnar_z_reach"],
                -row["sustained_cet_band_um"],
                row["power_W"],
                row["velocity_mm_per_s"],
            ),
        )
        if cet_candidates
        else None
    )
    most_equiaxed = min(
        eligible,
        key=lambda row: (
            -row["equiaxed_fraction"],
            row["substrate_connected_columnar_fraction"],
            row["normalized_columnar_z_reach"],
            row["power_W"],
            row["velocity_mm_per_s"],
        ),
    )
    mixed = [row for row in eligible if row["regime"] == "mixed"]
    mixed_representative = (
        min(
            mixed,
            key=lambda row: (
                abs(row["equiaxed_fraction"] - 0.5),
                row["power_W"],
                row["velocity_mm_per_s"],
            ),
        )
        if mixed
        else None
    )
    return columnar, cet, most_equiaxed, mixed_representative


def run_problem(output_dir, problem, n_steps, *, task):
    """Run the fixed 8/4 K P-v map for one resolution-specific problem."""
    output_dir, reports_dir, figures_dir, cases_dir = _prepare_output(output_dir)
    _configure_style()
    started = time.perf_counter()
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )

    preflight = jax.jit(
        make_crossing_capacity_preflight(problem, n_steps=n_steps)
    )
    preflight_rows = []
    capacity = 0
    for power in POWERS_W:
        for velocity in VELOCITIES_MM_PER_S:
            process = jnp.asarray((power, velocity), dtype=jnp.float32)
            maximum = int(np.asarray(preflight(process, parameters)))
            capacity = max(capacity, maximum)
            preflight_rows.append(
                {
                    "power_W": power,
                    "velocity_mm_per_s": velocity,
                    "maximum_exact_crossings": maximum,
                }
            )
    capacity = max(capacity, 1)
    print(json.dumps({"preflight": preflight_rows, "capacity": capacity}), flush=True)

    forward = make_hard_v2_forward(
        problem,
        n_steps=n_steps,
        capacity=capacity,
        q_occ_max=Q_OCC_MAX,
    )
    control_forward = _make_control_forward(problem, n_steps=n_steps)
    example_process = jnp.asarray(
        (POWERS_W[0], VELOCITIES_MM_PER_S[0]), dtype=jnp.float32
    )
    compile_started = time.perf_counter()
    compiled_forward = jax.jit(forward).lower(
        example_process, parameters
    ).compile()
    forward_compile_seconds = time.perf_counter() - compile_started
    compile_started = time.perf_counter()
    compiled_control = jax.jit(control_forward).lower(
        example_process, parameters
    ).compile()
    control_compile_seconds = time.perf_counter() - compile_started

    rows = []
    case_items = []
    control_seconds = 0.0
    for power in POWERS_W:
        for velocity in VELOCITIES_MM_PER_S:
            process = jnp.asarray((power, velocity), dtype=jnp.float32)
            control, elapsed_control = _run_compiled(
                compiled_control, process, parameters
            )
            control_seconds += elapsed_control
            if not bool(np.asarray(control["finite"])):
                raise FloatingPointError(
                    f"non-finite no-nucleation control at {power:g}/{velocity:g}"
                )
            result, elapsed = _run_compiled(
                compiled_forward, process, parameters
            )
            row, fields = _summarize_case(
                problem,
                stencil,
                colors,
                result,
                control,
                power_W=power,
                velocity_mm_per_s=velocity,
                elapsed_seconds=elapsed,
            )
            rows.append(row)
            case_items.append((row, fields))
            case_dir = cases_dir / row["case_id"]
            case_dir.mkdir(parents=True, exist_ok=True)
            _save_orientation_map(case_dir / "orientation_map.png", fields, row)
            _save_boundary_map(case_dir / "grain_boundaries.png", fields, row)
            print(json.dumps({"case": _json_safe(row)}), flush=True)

    _save_morphology_grid(
        figures_dir / "pv_cet_morphology_grid.png", case_items
    )
    _save_heatmap(
        figures_dir / "pv_equiaxed_fraction.png",
        rows,
        "equiaxed_fraction",
        "Equiaxed fraction",
    )
    _save_heatmap(
        figures_dir / "pv_columnar_reach.png",
        rows,
        "normalized_columnar_z_reach",
        "Columnar z reach",
    )
    _write_csv(reports_dir / "pv_cet_cases.csv", rows)

    software_valid = all(row["software_valid"] for row in rows)
    columnar, cet, most_equiaxed, mixed = _rank_endpoints(rows)
    quantitative_pass = bool(software_valid and cet is not None)
    spacing_xyz_um = [
        1000.0 * float(value) for value in problem["config"].spacing
    ]
    summary = {
        "task": str(task),
        "complete": True,
        "n_steps": int(n_steps),
        "grid_shape_zyx": [int(value) for value in problem["shape_zyx"]],
        "spacing_xyz_um": spacing_xyz_um,
        "fixed_nucleation": {
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "bank_sha256": problem["bank_sha256"],
        },
        "powers_W": list(POWERS_W),
        "velocities_mm_per_s": list(VELOCITIES_MM_PER_S),
        "capacity": capacity,
        "preflight": preflight_rows,
        "software_valid": software_valid,
        "columnar_endpoint": (
            columnar["case_id"] if columnar is not None else None
        ),
        "cet_endpoint": cet["case_id"] if cet is not None else None,
        "most_equiaxed_non_through_thickness": (
            most_equiaxed["case_id"] if most_equiaxed is not None else None
        ),
        "mixed_representative": mixed["case_id"] if mixed is not None else None,
        "quantitative_cet_pass": quantitative_pass,
        "morphology_review_required": True,
        "step1_pass_requires": [
            "non-through-thickness columnar z reach is truncated",
            "a sustained equiaxed-dominated region is present",
            "the XZ hard-boundary image visibly interrupts columnar penetration",
        ],
        "cases": rows,
        "timing": {
            "forward_compile_seconds": forward_compile_seconds,
            "control_compile_seconds": control_compile_seconds,
            "control_total_seconds": control_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "cases_csv": reports_dir / "pv_cet_cases.csv",
            "morphology_grid": figures_dir / "pv_cet_morphology_grid.png",
            "equiaxed_heatmap": figures_dir / "pv_equiaxed_fraction.png",
            "columnar_reach_heatmap": figures_dir / "pv_columnar_reach.png",
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_json(reports_dir / "pv_cet_summary.json", summary)
    print(json.dumps(_json_safe(summary), indent=2), flush=True)
    return summary


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    problem = build_poc_problem(tesr_path)
    return run_problem(
        output_dir,
        problem,
        n_steps,
        task="Stage V2-1B fixed-nucleation 5 um P-v CET capability map",
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Map fixed-8/4-K hard-V2 CET morphology over nine P-v cases."
    )
    parser.add_argument("--tesr", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, arguments.n_steps)
