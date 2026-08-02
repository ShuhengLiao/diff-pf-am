"""Render the reduced Allen-Cahn P-v morphology probe."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.shsh_design import config
from src.pf.tasks.probe_reduced_allen_cahn_pv_morphology import (
    FIRST_WINDOW_MM,
    REFERENCE_ROI_Z,
    SECOND_WINDOW_MM,
    SWITCH_POSITION_MM,
)


DARK = "#202020"
GRAY = "#727272"
LIGHT_GRAY = "#D6D6D6"
BLUE = "#225EA8"
TEAL = "#238B8E"
ORANGE = "#D97706"
RED = "#B6423C"
FORMATS = ("svg", "pdf", "png")
FIGURE_STEMS = ("pv_morphology_atlas", "pv_program_spatial_response")


def _set_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font_name = next(
        name for name in ("Arial", "Helvetica", "DejaVu Sans") if name in available
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_name,
            "mathtext.it": f"{font_name}:italic",
            "mathtext.bf": f"{font_name}:bold",
            "mathtext.fallback": "stix",
            "font.size": 7.5,
            "axes.labelsize": 8.5,
            "axes.labelcolor": DARK,
            "axes.edgecolor": DARK,
            "axes.grid": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def _style_axes(axes):
    axes = np.asarray(axes, dtype=object).reshape(-1)
    for axis in axes:
        axis.grid(False)
        axis.set_facecolor("white")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(DARK)
    apply_relative_frame_style(axes)


def _panel_label(axis, label, *, x=-0.16, y=1.06):
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="bottom",
    )


def _save_all(figure, output_stem):
    output_stem = Path(output_stem)
    figure.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(figure)


def _load_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in tuple(row.items()):
            if value in ("", "None"):
                row[key] = np.nan
                continue
            if key in {"program", "condition", "order", "key"}:
                continue
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return rows


def _load(result_directory):
    result_directory = Path(result_directory)
    with (result_directory / "reports/report.json").open(
        "r", encoding="utf-8"
    ) as stream:
        report = json.load(stream)
    atlas = np.load(result_directory / "numpy/atlas.npz")
    selected = np.load(result_directory / "numpy/selected_cases.npz")
    dynamic = np.load(result_directory / "numpy/dynamic_programs.npz")
    profiles = _load_rows(result_directory / "reports/local_profiles.csv")
    return report, atlas, selected, dynamic, profiles


def _heatmap(axis, values, powers, velocities, *, cmap, label, log=False):
    values = np.asarray(values, dtype=float)
    norm = None
    plot_cmap = cmap
    if log:
        positive = values[values > 0.0]
        floor = np.min(positive) if positive.size else 1.0
        maximum = float(np.max(positive)) if positive.size else float(floor)
        ceiling = max(maximum, float(floor) * (1.0 + 1.0e-6))
        values = np.ma.masked_less_equal(values, 0.0)
        plot_cmap = plt.get_cmap(cmap).copy()
        plot_cmap.set_bad(LIGHT_GRAY)
        norm = LogNorm(vmin=floor, vmax=ceiling)
    power_step = (
        float(np.median(np.diff(powers)))
        if len(powers) > 1
        else max(1.0, 0.1 * float(powers[0]))
    )
    velocity_step = (
        float(np.median(np.diff(velocities)))
        if len(velocities) > 1
        else max(1.0, 0.1 * float(velocities[0]))
    )
    image = axis.imshow(
        values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=plot_cmap,
        norm=norm,
        extent=(
            powers[0] - 0.5 * power_step,
            powers[-1] + 0.5 * power_step,
            velocities[0] - 0.5 * velocity_step,
            velocities[-1] + 0.5 * velocity_step,
        ),
    )
    axis.set_xlabel("Power (W)")
    axis.set_ylabel("Speed (mm/s)")
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label(label)
    colorbar.ax.tick_params(direction="in", width=0.8, colors=DARK)
    colorbar.outline.set_edgecolor(DARK)
    return image


def _orientation_cmap():
    base = plt.get_cmap("tab20")
    return ListedColormap([base(index) for index in range(config.NUM_ORIENTATIONS)])


def _orientation_slice(axis, labels, mask, condition_text):
    y_index = config.NY // 2
    z_start, z_stop = REFERENCE_ROI_Z
    image = np.asarray(labels[z_start:z_stop, y_index, :], dtype=float)
    section_mask = np.asarray(mask[z_start:z_stop, y_index, :], dtype=bool)
    image[~section_mask] = np.nan
    cmap = _orientation_cmap()
    cmap.set_bad("white")
    dx = config.DOMAIN_LENGTH / config.NX
    dz = config.DOMAIN_HEIGHT / config.NZ
    axis.imshow(
        image,
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap=cmap,
        vmin=-0.5,
        vmax=config.NUM_ORIENTATIONS - 0.5,
        extent=(0.0, config.DOMAIN_LENGTH, z_start * dz, z_stop * dz),
    )
    axis.text(
        0.03,
        0.93,
        condition_text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        color=DARK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
    )
    axis.set_xlabel("Scan position (mm)")
    axis.set_ylabel("Build position (mm)")


def _selected_label(report, name):
    condition = report[name]
    return f"{condition['power_w']:g} W, {condition['velocity_mm_s']:g} mm/s"


def _plot_atlas(report, atlas, selected, figure_directory):
    powers = np.asarray(atlas["powers_w"], dtype=float)
    velocities = np.asarray(atlas["velocities_mm_s"], dtype=float)
    figure = plt.figure(figsize=(7.087, 4.65), constrained_layout=True)
    grid = figure.add_gridspec(3, 3, height_ratios=(1.0, 0.30, 0.30))
    axes = np.asarray(
        [
            figure.add_subplot(grid[0, 0]),
            figure.add_subplot(grid[0, 1]),
            figure.add_subplot(grid[0, 2]),
            figure.add_subplot(grid[1, :]),
            figure.add_subplot(grid[2, :]),
        ],
        dtype=object,
    )
    _heatmap(
        axes[0],
        atlas["normalized_build_chord_ratio"],
        powers,
        velocities,
        cmap="magma",
        label=r"Normalized $A_z$",
    )
    _heatmap(
        axes[1],
        atlas["reference_remelt_fraction"],
        powers,
        velocities,
        cmap="Blues",
        label="Remelt fraction",
    )
    _heatmap(
        axes[2],
        atlas["mean_gradient_over_rate_k_s_m2"],
        powers,
        velocities,
        cmap="viridis",
        label=r"$G/R$ (K s m$^{-2}$)",
        log=True,
    )
    reference_mask = atlas["reference_mask"].astype(bool)
    _orientation_slice(
        axes[3],
        selected["near_orientation_ids"],
        reference_mask,
        _selected_label(report, "selected_near_equiaxed_condition"),
    )
    _orientation_slice(
        axes[4],
        selected["columnar_orientation_ids"],
        reference_mask,
        _selected_label(report, "selected_columnar_condition"),
    )
    axes[4].set_ylabel("")
    for index, (label, axis) in enumerate(zip("abcde", axes)):
        if index >= 3:
            _panel_label(axis, label, x=-0.03)
        else:
            _panel_label(axis, label)
    _style_axes(axes)
    _save_all(figure, figure_directory / "pv_morphology_atlas")


def _active_program(dynamic, prefix):
    velocity = np.asarray(dynamic[f"{prefix}_velocity"], dtype=float)
    active = np.nonzero(velocity > 0.0)[0]
    stop = int(active[-1]) + 1 if active.size else 0
    return (
        np.asarray(dynamic[f"{prefix}_position"], dtype=float)[:stop],
        np.asarray(dynamic[f"{prefix}_power"], dtype=float)[:stop],
        velocity[:stop],
    )


def _profile_summary(rows, program, metric):
    selected = [row for row in rows if row["program"] == program]
    x_values = sorted({float(row["x_mm"]) for row in selected})
    means = []
    standard_deviations = []
    for x_value in x_values:
        values = np.asarray(
            [
                float(row[metric])
                for row in selected
                if np.isclose(float(row["x_mm"]), x_value)
            ]
        )
        means.append(float(np.mean(values)))
        standard_deviations.append(float(np.std(values)))
    return np.asarray(x_values), np.asarray(means), np.asarray(standard_deviations)


def _window_shading(axis):
    axis.axvspan(*FIRST_WINDOW_MM, color=TEAL, alpha=0.10, linewidth=0.0)
    axis.axvspan(*SECOND_WINDOW_MM, color=ORANGE, alpha=0.10, linewidth=0.0)
    axis.axvline(SWITCH_POSITION_MM, color=GRAY, linewidth=1.0, linestyle="--")


def _plot_programs(report, atlas, dynamic, profiles, figure_directory):
    figure = plt.figure(figsize=(7.087, 6.10), constrained_layout=True)
    grid = figure.add_gridspec(4, 6, height_ratios=(0.80, 0.27, 0.27, 0.92))
    axes = np.asarray(
        [
            figure.add_subplot(grid[0, 0:3]),
            figure.add_subplot(grid[0, 3:6]),
            figure.add_subplot(grid[1, :]),
            figure.add_subplot(grid[2, :]),
            figure.add_subplot(grid[3, 0:2]),
            figure.add_subplot(grid[3, 2:4]),
            figure.add_subplot(grid[3, 4:6]),
        ],
        dtype=object,
    )
    if report["program_matching"].get("morphology_programming_supported", False):
        display_labels = ("Near to columnar", "Columnar to near")
    else:
        display_labels = ("Low to high input", "High to low input")
    program_display = (
        ("near_to_columnar", TEAL, display_labels[0]),
        ("columnar_to_near", ORANGE, display_labels[1]),
    )
    for prefix, color, label in program_display:
        position, power, velocity = _active_program(dynamic, prefix)
        axes[0].plot(position, power, color=color, linewidth=1.7, label=label)
        axes[1].plot(position, velocity, color=color, linewidth=1.7, label=label)
    axes[0].set_xlabel("Scan position (mm)")
    axes[0].set_ylabel("Power (W)")
    axes[1].set_xlabel("Scan position (mm)")
    axes[1].set_ylabel("Speed (mm/s)")
    axes[0].legend(loc="best")
    axes[1].legend(loc="best")
    reference_mask = atlas["reference_mask"].astype(bool)
    _orientation_slice(
        axes[2],
        dynamic["near_to_columnar_orientation_ids"],
        reference_mask,
        display_labels[0],
    )
    _orientation_slice(
        axes[3],
        dynamic["columnar_to_near_orientation_ids"],
        reference_mask,
        display_labels[1],
    )
    axes[3].set_ylabel("")
    for program, color, label in program_display:
        x, mean, spread = _profile_summary(
            profiles, program, "normalized_build_chord_ratio"
        )
        axes[4].plot(x, mean, color=color, linewidth=1.7, label=label)
        axes[4].fill_between(
            x,
            mean - spread,
            mean + spread,
            color=color,
            alpha=0.18,
            linewidth=0.0,
        )
        x, remelt, _ = _profile_summary(profiles, program, "remelt_fraction")
        axes[5].plot(x, remelt, color=color, linewidth=1.7, label=label)
        x, ratio, _ = _profile_summary(
            profiles, program, "mean_gradient_over_rate_k_s_m2"
        )
        axes[6].plot(
            x,
            np.where(ratio > 0.0, ratio, np.nan),
            color=color,
            linewidth=1.7,
            label=label,
        )
    axes[4].axhline(1.0, color=GRAY, linewidth=1.0, linestyle=":")
    axes[4].set_xlabel("Scan position (mm)")
    axes[4].set_ylabel(r"Normalized $A_z$")
    axes[5].set_xlabel("Scan position (mm)")
    axes[5].set_ylabel("Remelt fraction")
    axes[5].set_ylim(-0.02, 1.02)
    axes[6].set_xlabel("Scan position (mm)")
    axes[6].set_yscale("log", nonpositive="clip")
    axes[6].set_ylabel(r"$G/R$ (K s m$^{-2}$)")
    axes[4].legend(loc="best")
    axes[5].legend(loc="best")
    axes[6].legend(loc="best")
    for axis in (axes[0], axes[1], axes[4], axes[5], axes[6]):
        _window_shading(axis)
    for index, (label, axis) in enumerate(zip("abcdefg", axes)):
        if index in (2, 3):
            _panel_label(axis, label, x=-0.03)
        else:
            _panel_label(axis, label)
    _style_axes(axes)
    _save_all(figure, figure_directory / "pv_program_spatial_response")


def render(result_directory):
    result_directory = Path(result_directory)
    figure_directory = result_directory / "figures"
    figure_directory.mkdir(parents=True, exist_ok=True)
    _set_style()
    report, atlas, selected, dynamic, profiles = _load(result_directory)
    _plot_atlas(report, atlas, selected, figure_directory)
    _plot_programs(report, atlas, dynamic, profiles, figure_directory)
    manifest = {
        "formats": list(FORMATS),
        "figure_stems": list(FIGURE_STEMS),
        "backend": "python_matplotlib",
        "width_mm": 180.0,
        "classification": report["assessment"]["classification"],
        "program_success": report["program_matching"]["success"],
        "morphology_programming_supported": report["program_matching"].get(
            "morphology_programming_supported", False
        ),
    }
    with (figure_directory / "figure_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2)
    print(f"saved figures to {figure_directory.resolve()}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    options = parser.parse_args()
    render(options.result_dir)


if __name__ == "__main__":
    main()
