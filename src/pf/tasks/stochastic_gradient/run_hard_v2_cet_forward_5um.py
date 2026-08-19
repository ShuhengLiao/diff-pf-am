"""Run the fixed Step-1 CET capability gate for continuous hard V2."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.solver import (
    make_crossing_capacity_preflight,
    make_hard_v2_forward,
)
from src.pf.ss316l_design.parameters import LIQUIDUS_TEMPERATURE_K
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import SOLID_PHI_MIN
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
)


THRESHOLD_DISTRIBUTIONS_K = (
    (12.0, 6.0),
    (8.0, 4.0),
    (6.0, 3.0),
    (4.0, 2.0),
)
PROCESS_INITIAL = (190.0, 400.0)
PROCESS_TARGET = (250.0, 300.0)
Q_OCC_MAX = 0.1
MIN_EQUIAXED_CHANGE = 0.05
MIN_COLUMNAR_CHANGE = 0.05
MIN_REACH_CHANGE = 0.10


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
    if not rows:
        return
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
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return output_dir, reports, figures


def _make_control_forward(problem, *, n_steps):
    integrate = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    initial_eta = jnp.asarray(problem["initial_eta"])
    temperature = problem["temperature_for_process"]

    def forward(process, parameters):
        initial_temperature = jnp.asarray(
            jnp.reshape(temperature(0, process), (-1,)),
            dtype=initial_eta.dtype,
        )

        def one_step(carry, step_id):
            eta, previous, maximum = carry
            current = jnp.asarray(
                jnp.reshape(temperature(step_id + 1, process), (-1,)),
                dtype=initial_eta.dtype,
            )
            eta_next = integrate(
                eta,
                previous,
                current,
                parameters,
                jnp.asarray(0.0, dtype=eta.dtype),
                jnp.asarray(1.0, dtype=eta.dtype),
            )
            return (
                eta_next,
                current,
                jnp.maximum(maximum, current),
            ), None

        final, _ = jax.lax.scan(
            one_step,
            (initial_eta, initial_temperature, initial_temperature),
            jnp.arange(int(n_steps), dtype=jnp.int32),
        )
        eta, final_temperature, maximum_temperature = final
        return {
            "eta": eta,
            "temperature": final_temperature,
            "maximum_temperature": maximum_temperature,
            "finite": (
                jnp.all(jnp.isfinite(eta))
                & jnp.all(jnp.isfinite(final_temperature))
                & jnp.all(jnp.isfinite(maximum_temperature))
            ),
        }

    return forward


def _regime(equiaxed_fraction, columnar_fraction, topology):
    columnar = equiaxed_fraction <= 0.20 and columnar_fraction >= 0.70
    equiaxed = bool(topology["pass"])
    mixed = (
        (not columnar)
        and (not equiaxed)
        and equiaxed_fraction > 0.20
        and columnar_fraction > 0.20
    )
    if columnar:
        return "columnar"
    if equiaxed:
        return "equiaxed"
    if mixed:
        return "mixed"
    return "unclassified"


def _summarize_case(
    problem,
    stencil,
    result,
    control,
    *,
    process,
    mean_undercooling_K,
    std_undercooling_K,
    sweep,
    elapsed_seconds,
):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta = np.asarray(result["eta"])
    control_eta = np.asarray(control["eta"])
    fired = np.asarray(result["state"].fired, dtype=bool)
    blocked = np.asarray(result["blocked"], dtype=bool)
    resolved = np.asarray(result["state"].resolved, dtype=bool)
    maximum_temperature = np.asarray(result["maximum_temperature"])
    melted = (maximum_temperature >= LIQUIDUS_TEMPERATURE_K).reshape(shape)
    equiaxed, q, phi, dominant = _equiaxed_mask(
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
    track_count = max(int(np.count_nonzero(track_solid)), 1)
    equiaxed_fraction = float(
        np.count_nonzero(equiaxed_track) / track_count
    )
    columnar_fraction = float(
        np.count_nonzero(columnar_track) / track_count
    )
    spacing_zyx_um = tuple(
        1000.0 * float(value)
        for value in problem["config"].spacing[::-1]
    )
    topology, _ = cet_topology_metrics(
        equiaxed_track,
        columnar_track,
        track_solid,
        spacing_zyx_um,
    )
    regime = _regime(equiaxed_fraction, columnar_fraction, topology)
    process = tuple(float(value) for value in process)
    row = {
        "sweep": sweep,
        "case_id": (
            f"p{process[0]:g}_v{process[1]:g}_"
            f"mu{mean_undercooling_K:g}_sigma{std_undercooling_K:g}"
        ),
        "power_W": process[0],
        "velocity_mm_per_s": process[1],
        "mean_undercooling_K": float(mean_undercooling_K),
        "std_undercooling_K": float(std_undercooling_K),
        "fired_count": int(np.count_nonzero(fired)),
        "blocked_count": int(np.count_nonzero(blocked)),
        "resolved_count": int(np.count_nonzero(resolved)),
        "equiaxed_fraction": equiaxed_fraction,
        "substrate_connected_columnar_fraction": columnar_fraction,
        "normalized_columnar_z_reach": float(
            topology["minimum_columnar_z_reach_fraction"]
        ),
        "sustained_cet_band_um": float(
            topology["maximum_passing_band_um"]
        ),
        "maximum_equiaxed_share": float(
            topology["maximum_equiaxed_share"]
        ),
        "maximum_equiaxed_y_span_fraction": float(
            topology["maximum_equiaxed_y_span_fraction"]
        ),
        "regime": regime,
        "finite": bool(np.asarray(result["finite"])),
        "overflow_count": int(np.asarray(result["overflow_count"])),
        "invalid_time_count": int(
            np.asarray(result["invalid_time_count"])
        ),
        "ordering_error_count": int(
            np.asarray(result["ordering_error_count"])
        ),
        "maximum_crossings": int(np.asarray(result["maximum_crossings"])),
        "q_max": float(np.max(q)),
        "melted_cell_count": int(np.count_nonzero(melted)),
        "elapsed_seconds": float(elapsed_seconds),
    }
    row["software_valid"] = bool(
        row["finite"]
        and row["overflow_count"] == 0
        and row["invalid_time_count"] == 0
        and row["ordering_error_count"] == 0
    )
    section = np.zeros((shape[0], shape[2]), dtype=np.uint8)
    y_index = shape[1] // 2
    section[track_solid[:, y_index, :]] = 1
    section[columnar_track[:, y_index, :]] = 2
    section[equiaxed_track[:, y_index, :]] = 3
    fields = {
        "section": section,
        "melt_mask": melted,
        "maximum_temperature": maximum_temperature,
        "dominant": dominant,
    }
    return row, fields


def _sweep_a_pass(rows):
    return bool(
        all(row["software_valid"] for row in rows)
        and rows[0]["regime"] == "columnar"
        and rows[-1]["regime"] == "equiaxed"
        and any(row["regime"] == "mixed" for row in rows[1:-1])
        and rows[-1]["fired_count"] > rows[0]["fired_count"]
        and rows[-1]["equiaxed_fraction"]
        > rows[0]["equiaxed_fraction"]
        and rows[-1]["substrate_connected_columnar_fraction"]
        < rows[0]["substrate_connected_columnar_fraction"]
        and rows[-1]["normalized_columnar_z_reach"]
        < rows[0]["normalized_columnar_z_reach"]
    )


def _mixed_distribution(rows):
    for requested in ((8.0, 4.0), (6.0, 3.0)):
        for row in rows:
            if (
                row["mean_undercooling_K"],
                row["std_undercooling_K"],
            ) == requested and row["regime"] == "mixed":
                return requested
    return None


def _configure_figure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "font.size": 8.0,
            "axes.linewidth": 0.88,
            "axes.edgecolor": "#202124",
            "axes.labelcolor": "#202124",
            "xtick.color": "#202124",
            "ytick.color": "#202124",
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


def _style_image_axis(axis, *, show_y_label, show_x_label):
    axis.set_xlim(0.0, 520.0)
    axis.set_ylim(0.0, 100.0)
    axis.set_xticks((0.0, 260.0, 520.0))
    axis.set_yticks((0.0, 50.0, 100.0))
    axis.set_xlabel("x (µm)" if show_x_label else "")
    axis.set_ylabel("z (µm)" if show_y_label else "")
    axis.tick_params(width=0.88, length=3.0, top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _draw_section(axis, values, label, parameter_text, *, show_y, show_x):
    colors = ("#FFFFFF", "#C7CBD1", "#4E79A7", "#E69F3A")
    cmap = ListedColormap(colors)
    norm = BoundaryNorm((-0.5, 0.5, 1.5, 2.5, 3.5), cmap.N)
    axis.imshow(
        values,
        origin="lower",
        extent=(0.0, 520.0, 0.0, 100.0),
        interpolation="nearest",
        aspect="equal",
        cmap=cmap,
        norm=norm,
    )
    _style_image_axis(axis, show_y_label=show_y, show_x_label=show_x)
    axis.text(
        0.015,
        0.93,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color="#111111",
    )
    axis.text(
        0.985,
        0.93,
        parameter_text,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color="#111111",
    )


def _plot_morphology(path, sweep_a, sweep_b):
    _configure_figure_style()
    if sweep_b:
        figure = plt.figure(figsize=(183.0 / 25.4, 72.0 / 25.4))
        grid = figure.add_gridspec(
            2,
            4,
            height_ratios=(1.0, 1.0),
            hspace=0.78,
            wspace=0.22,
        )
        axes_a = [figure.add_subplot(grid[0, index]) for index in range(4)]
        axes_b = [
            figure.add_subplot(grid[1, 0:2]),
            figure.add_subplot(grid[1, 2:4]),
        ]
    else:
        figure, axes = plt.subplots(
            1,
            4,
            figsize=(183.0 / 25.4, 35.0 / 25.4),
            gridspec_kw={"wspace": 0.22},
        )
        axes_a = list(axes)
        axes_b = []

    labels = "abcdef"
    for index, item in enumerate(sweep_a):
        row, fields = item
        parameter = (
            f"{row['mean_undercooling_K']:g}/"
            f"{row['std_undercooling_K']:g} K"
        )
        _draw_section(
            axes_a[index],
            fields["section"],
            labels[index],
            parameter,
            show_y=index == 0,
            show_x=not sweep_b,
        )
    for index, item in enumerate(sweep_b):
        row, fields = item
        parameter = f"{row['power_W']:g} W, {row['velocity_mm_per_s']:g} mm/s"
        _draw_section(
            axes_b[index],
            fields["section"],
            labels[4 + index],
            parameter,
            show_y=index == 0,
            show_x=True,
        )

    legend = (
        Patch(facecolor="#C7CBD1", edgecolor="none", label="Other solid"),
        Patch(facecolor="#4E79A7", edgecolor="none", label="Columnar"),
        Patch(facecolor="#E69F3A", edgecolor="none", label="Equiaxed"),
    )
    figure.legend(
        handles=legend,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02 if sweep_b else -0.12),
        columnspacing=1.4,
        handlelength=1.5,
    )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _run_compiled(compiled, *arguments):
    started = time.perf_counter()
    result = compiled(*arguments)
    jax.block_until_ready(result)
    return jax.device_get(result), time.perf_counter() - started


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    output_dir, reports_dir, figures_dir = _prepare_output(output_dir)
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    parameters_base = problem["parameters"]
    process_target = jnp.asarray(PROCESS_TARGET, dtype=jnp.float32)
    process_initial = jnp.asarray(PROCESS_INITIAL, dtype=jnp.float32)

    preflight = jax.jit(
        make_crossing_capacity_preflight(problem, n_steps=n_steps)
    )
    preflight_rows = []
    capacity = 0
    for process_name, process in (
        ("initial", process_initial),
        ("target", process_target),
    ):
        for mean_K, std_K in THRESHOLD_DISTRIBUTIONS_K:
            parameters = parameters_base._replace(
                mean_undercooling_K=mean_K,
                std_undercooling_K=std_K,
            )
            maximum = int(np.asarray(preflight(process, parameters)))
            capacity = max(capacity, maximum)
            preflight_rows.append(
                {
                    "process": process_name,
                    "mean_undercooling_K": mean_K,
                    "std_undercooling_K": std_K,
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
    example_parameters = parameters_base._replace(
        mean_undercooling_K=12.0,
        std_undercooling_K=6.0,
    )
    compile_started = time.perf_counter()
    compiled_forward = jax.jit(forward).lower(
        process_target, example_parameters
    ).compile()
    forward_compile_seconds = time.perf_counter() - compile_started
    compile_started = time.perf_counter()
    compiled_control = jax.jit(control_forward).lower(
        process_target, example_parameters
    ).compile()
    control_compile_seconds = time.perf_counter() - compile_started

    target_control, target_control_seconds = _run_compiled(
        compiled_control, process_target, example_parameters
    )
    if not bool(np.asarray(target_control["finite"])):
        raise FloatingPointError("target-process no-nucleation control is non-finite")

    rows = []
    sweep_a_items = []
    by_threshold = {}
    for mean_K, std_K in THRESHOLD_DISTRIBUTIONS_K:
        parameters = parameters_base._replace(
            mean_undercooling_K=mean_K,
            std_undercooling_K=std_K,
        )
        result, elapsed = _run_compiled(
            compiled_forward, process_target, parameters
        )
        row, fields = _summarize_case(
            problem,
            stencil,
            result,
            target_control,
            process=PROCESS_TARGET,
            mean_undercooling_K=mean_K,
            std_undercooling_K=std_K,
            sweep="A",
            elapsed_seconds=elapsed,
        )
        rows.append(row)
        sweep_a_items.append((row, fields))
        by_threshold[(mean_K, std_K)] = (row, fields)
        print(json.dumps({"case": _json_safe(row)}), flush=True)

    sweep_a_pass = _sweep_a_pass(rows)
    mixed_distribution = _mixed_distribution(rows) if sweep_a_pass else None
    sweep_b_items = []
    sweep_b_report = {
        "executed": False,
        "pass": False,
        "reason": "Sweep A did not establish ordered CET capability",
    }

    if sweep_a_pass and mixed_distribution is not None:
        mean_K, std_K = mixed_distribution
        parameters = parameters_base._replace(
            mean_undercooling_K=mean_K,
            std_undercooling_K=std_K,
        )
        initial_control, initial_control_seconds = _run_compiled(
            compiled_control, process_initial, parameters
        )
        if not bool(np.asarray(initial_control["finite"])):
            raise FloatingPointError(
                "initial-process no-nucleation control is non-finite"
            )
        initial_result, elapsed = _run_compiled(
            compiled_forward, process_initial, parameters
        )
        initial_row, initial_fields = _summarize_case(
            problem,
            stencil,
            initial_result,
            initial_control,
            process=PROCESS_INITIAL,
            mean_undercooling_K=mean_K,
            std_undercooling_K=std_K,
            sweep="B",
            elapsed_seconds=elapsed,
        )
        target_row, target_fields = by_threshold[mixed_distribution]
        target_row["sweep"] = "A+B"
        rows.append(initial_row)
        sweep_b_items = [
            (initial_row, initial_fields),
            (target_row, target_fields),
        ]
        melt_masks_differ = not np.array_equal(
            initial_fields["melt_mask"], target_fields["melt_mask"]
        )
        delta_equ = (
            target_row["equiaxed_fraction"]
            - initial_row["equiaxed_fraction"]
        )
        delta_columnar = (
            target_row["substrate_connected_columnar_fraction"]
            - initial_row["substrate_connected_columnar_fraction"]
        )
        delta_reach = (
            target_row["normalized_columnar_z_reach"]
            - initial_row["normalized_columnar_z_reach"]
        )
        clear_change = bool(
            abs(delta_equ) >= MIN_EQUIAXED_CHANGE
            or abs(delta_columnar) >= MIN_COLUMNAR_CHANGE
            or abs(delta_reach) >= MIN_REACH_CHANGE
        )
        sweep_b_pass = bool(
            initial_row["software_valid"]
            and target_row["software_valid"]
            and melt_masks_differ
            and clear_change
        )
        sweep_b_report = {
            "executed": True,
            "pass": sweep_b_pass,
            "threshold_distribution_K": [mean_K, std_K],
            "melt_masks_differ": melt_masks_differ,
            "delta_target_minus_initial": {
                "equiaxed_fraction": delta_equ,
                "substrate_connected_columnar_fraction": delta_columnar,
                "normalized_columnar_z_reach": delta_reach,
                "fired_count": (
                    target_row["fired_count"] - initial_row["fired_count"]
                ),
            },
            "clear_change_thresholds": {
                "equiaxed_fraction": MIN_EQUIAXED_CHANGE,
                "columnar_fraction": MIN_COLUMNAR_CHANGE,
                "columnar_reach": MIN_REACH_CHANGE,
            },
            "initial_control_seconds": initial_control_seconds,
        }
        print(json.dumps({"case": _json_safe(initial_row)}), flush=True)

    figure_path = figures_dir / "morphology_comparison.png"
    _plot_morphology(figure_path, sweep_a_items, sweep_b_items)
    _write_csv(reports_dir / "cases.csv", rows)
    overall_pass = bool(sweep_a_pass and sweep_b_report["pass"])
    report = {
        "task": "simplified continuous CET hard nucleation V2 Step 1",
        "complete": True,
        "n_steps": int(n_steps),
        "grid_shape_zyx": list(problem["shape_zyx"]),
        "spacing_um": [
            1000.0 * float(value) for value in problem["config"].spacing
        ],
        "q_occ_max": Q_OCC_MAX,
        "capacity": capacity,
        "preflight": preflight_rows,
        "sweep_a": {
            "pass": sweep_a_pass,
            "process": list(PROCESS_TARGET),
            "fixed_distributions_K": [
                list(values) for values in THRESHOLD_DISTRIBUTIONS_K
            ],
            "ordered_regimes": [row["regime"] for row in rows[:4]],
        },
        "sweep_b": sweep_b_report,
        "cases": rows,
        "timing": {
            "forward_compile_seconds": forward_compile_seconds,
            "control_compile_seconds": control_compile_seconds,
            "target_control_seconds": target_control_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "cases_csv": reports_dir / "cases.csv",
            "morphology_png": figure_path,
        },
        "cet_capability_pass": overall_pass,
        "verdict": "Yes" if overall_pass else "No",
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_json(reports_dir / "report.json", report)
    print(json.dumps(_json_safe(report), indent=2), flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    run(arguments.output_dir, arguments.tesr, arguments.n_steps)
