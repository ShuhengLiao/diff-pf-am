"""Render local figures and a concise conclusion from one capability audit."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.shsh_design import config
from src.pf.tasks.audit_reduced_allen_cahn_capability import (
    DEFAULT_ROI_ZX,
    local_morphology_profiles,
)


DARK = "#202020"
GRAY = "#777777"
LIGHT_GRAY = "#D5D5D5"
BLUE = "#0F4D92"
TEAL = "#42949E"
ORANGE = "#D97706"
RED = "#B64342"
COMMON_FILL = np.asarray([0.90, 0.96, 0.95, 1.0])
OUTSIDE_FILL = np.asarray([1.0, 1.0, 1.0, 1.0])
OUTSIDE_BOUNDARY = np.asarray([0.72, 0.72, 0.72, 1.0])
FORMATS = ("svg", "pdf", "png")
FIGURE_STEMS = (
    "constant_power_hard_atlas",
    "common_remelt_summary",
    "step_programmability",
    "power_bin_sensitivity",
)


def _set_style():
    available = {
        font.name
        for font in font_manager.fontManager.ttflist
    }
    font_name = next(
        name
        for name in ("Arial", "Helvetica", "DejaVu Sans")
        if name in available
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_name,
            "mathtext.it": f"{font_name}:italic",
            "mathtext.bf": f"{font_name}:bold",
            "mathtext.cal": f"{font_name}:italic",
            "mathtext.sf": font_name,
            "mathtext.tt": font_name,
            "mathtext.fallback": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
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
        }
    )


def _style_axes(axes):
    flat = np.asarray(axes, dtype=object).reshape(-1)
    for axis in flat:
        axis.grid(False)
        axis.set_facecolor("white")
        for spine in axis.spines.values():
            spine.set_color(DARK)
    apply_relative_frame_style(flat)


def _panel_label(axis, label):
    axis.text(
        -0.16,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="bottom",
    )


def _save_all(figure, stem):
    stem = Path(stem)
    figure.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def _edge_mask(cell_mask):
    values = np.repeat(
        np.repeat(np.asarray(cell_mask, dtype=bool), 2, axis=0),
        2,
        axis=1,
    )
    return np.pad(values, ((0, 1), (0, 1)), mode="edge")


def _masked_boundary_rgba(boundary, common_cell_mask):
    boundary = np.asarray(boundary) > 0.5
    common = _edge_mask(common_cell_mask)
    image = np.broadcast_to(
        OUTSIDE_FILL,
        (*boundary.shape, 4),
    ).copy()
    image[common] = COMMON_FILL
    image[boundary & ~common] = OUTSIDE_BOUNDARY
    image[boundary & common] = np.asarray([0.06, 0.06, 0.06, 1.0])
    return image


def _image_extent():
    z_start, z_stop, x_start, x_stop = DEFAULT_ROI_ZX
    dx = config.DOMAIN_LENGTH / config.NX
    dz = config.DOMAIN_HEIGHT / config.NZ
    return (
        x_start * dx,
        x_stop * dx,
        z_start * dz,
        z_stop * dz,
    )


def _plot_boundary_axis(axis, boundary, common_cell_mask):
    axis.imshow(
        _masked_boundary_rgba(boundary, common_cell_mask),
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        extent=_image_extent(),
    )
    axis.set_xticks(())
    axis.set_yticks(())


def _load(result_directory):
    result_directory = Path(result_directory)
    with (result_directory / "reports/report.json").open(
        "r",
        encoding="utf-8",
    ) as stream:
        report = json.load(stream)
    states = np.load(result_directory / "numpy/states.npz")
    sensitivity = np.load(result_directory / "numpy/sensitivity.npz")
    common = np.load(
        result_directory / "numpy/atlas_common_melt_mask.npy"
    ).astype(bool)
    return report, states, sensitivity, common


def _plot_constant_atlas(
    report,
    states,
    common,
    figure_directory,
):
    powers = [float(value) for value in report["powers_w"]]
    y_indices = (8, 16, 23)
    figure, axes = plt.subplots(
        len(y_indices),
        len(powers),
        figsize=(7.2, 2.55),
        constrained_layout=True,
    )
    z_start, z_stop, _, _ = DEFAULT_ROI_ZX
    for row, y_index in enumerate(y_indices):
        common_section = common[z_start:z_stop, y_index, :]
        for column, power in enumerate(powers):
            key = f"seed1_const_{power:g}_hard_boundary"
            axis = axes[row, column]
            _plot_boundary_axis(
                axis,
                states[key][y_index],
                common_section,
            )
            if row == 0:
                axis.text(
                    0.5,
                    1.05,
                    f"{power:g} W",
                    transform=axis.transAxes,
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    color=DARK,
                )
            if column == 0:
                axis.text(
                    -0.11,
                    0.5,
                    rf"$y={y_index}$",
                    transform=axis.transAxes,
                    fontsize=8,
                    ha="right",
                    va="center",
                    color=DARK,
                )
    _panel_label(axes[0, 0], "a")
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "constant_power_hard_atlas",
    )


def _constant_case_map(report):
    return {
        case["name"]: case
        for case in report["cases"]
        if case["seed"] == 1 and case["schedule_kind"] == "constant"
    }


def _plot_common_summary(report, figure_directory):
    powers = np.asarray(report["powers_w"], dtype=float)
    common_metrics = report["constant_common_melt_metrics"]
    cases = _constant_case_map(report)
    melt_fraction = np.asarray(
        [cases[f"seed1_const_{power:g}"]["melt_fraction"] for power in powers]
    )
    orientation_change = np.asarray(
        [
            common_metrics[f"{power:g}"]["orientation_change_fraction"]
            for power in powers
        ]
    )
    boundary_density = np.asarray(
        [
            common_metrics[f"{power:g}"]["boundary_edge_fraction_mean"]
            for power in powers
        ]
    )
    chord_x = np.asarray(
        [common_metrics[f"{power:g}"]["mean_chord_x"] for power in powers]
    )
    chord_z = np.asarray(
        [common_metrics[f"{power:g}"]["mean_chord_z"] for power in powers]
    )
    columnarity = np.asarray(
        [
            common_metrics[f"{power:g}"]["columnarity_ratio_z_over_x"]
            for power in powers
        ]
    )
    seed_data = report["seed_robustness"]

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(7.2, 4.4),
        constrained_layout=True,
    )
    line_kwargs = {
        "color": BLUE,
        "linewidth": 1.7,
        "marker": "o",
        "markersize": 4.2,
    }
    axes[0, 0].plot(powers, melt_fraction, **line_kwargs)
    axes[0, 0].set_xlabel("Power (W)")
    axes[0, 0].set_ylabel("Melted fraction")

    axes[0, 1].plot(powers, orientation_change, **line_kwargs)
    axes[0, 1].set_xlabel("Power (W)")
    axes[0, 1].set_ylabel("Changed fraction")
    axes[0, 1].set_ylim(0.0, 1.0)

    axes[0, 2].plot(powers, boundary_density, **line_kwargs)
    axes[0, 2].set_xlabel("Power (W)")
    axes[0, 2].set_ylabel("Boundary density")

    axes[1, 0].plot(
        powers,
        1.0e3 * chord_x,
        color=BLUE,
        linewidth=1.7,
        marker="o",
        markersize=4.2,
        label=r"$x$",
    )
    axes[1, 0].plot(
        powers,
        1.0e3 * chord_z,
        color=ORANGE,
        linewidth=1.7,
        marker="s",
        markersize=4.0,
        label=r"$z$",
    )
    axes[1, 0].set_xlabel("Power (W)")
    axes[1, 0].set_ylabel("Mean chord (µm)")
    axes[1, 0].legend(loc="best")

    axes[1, 1].plot(powers, columnarity, **line_kwargs)
    axes[1, 1].set_xlabel("Power (W)")
    axes[1, 1].set_ylabel(r"Chord ratio $\ell_z/\ell_x$")

    power_effect = np.asarray(
        seed_data["power_effect_distances"],
        dtype=float,
    )
    seed_effect = np.asarray(
        seed_data["seed_effect_distances"],
        dtype=float,
    )
    positions = np.arange(2)
    width = 0.34
    axes[1, 2].bar(
        positions - width / 2,
        power_effect,
        width,
        color=BLUE,
        edgecolor=DARK,
        linewidth=0.8,
        label="Power",
    )
    axes[1, 2].bar(
        positions + width / 2,
        seed_effect,
        width,
        color=LIGHT_GRAY,
        edgecolor=DARK,
        linewidth=0.8,
        label="Seed",
    )
    axes[1, 2].set_xticks(positions, ("Seed 1", "Seed 2"))
    axes[1, 2].set_ylabel("Morphology distance")
    axes[1, 2].legend(loc="best")

    for label, axis in zip("abcdef", axes.reshape(-1)):
        _panel_label(axis, label)
        axis.set_xticks(powers if axis is not axes[1, 2] else positions)
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "common_remelt_summary",
    )


def _profile_for_case(states, case_name, seed, common):
    initial = states[f"seed{seed}_initial_orientation_ids"]
    orientation_ids = states[f"{case_name}_orientation_ids"]
    return local_morphology_profiles(
        orientation_ids,
        initial,
        common,
    )["orientation_change_fraction"]


def _plot_step_programmability(
    report,
    states,
    common,
    figure_directory,
):
    endpoint = report["selected_endpoint_pair"]
    low = float(endpoint["first_power_w"])
    high = float(endpoint["second_power_w"])
    case_labels = (
        (f"const_{low:g}", f"{low:g} W"),
        (f"step_{low:g}_to_{high:g}", f"{low:g}→{high:g} W"),
        (f"step_{high:g}_to_{low:g}", f"{high:g}→{low:g} W"),
        (f"const_{high:g}", f"{high:g} W"),
    )
    y_index = config.NY // 2
    z_start, z_stop, _, _ = DEFAULT_ROI_ZX
    common_section = common[z_start:z_stop, y_index, :]

    figure = plt.figure(
        figsize=(7.2, 4.7),
        constrained_layout=True,
    )
    grid = figure.add_gridspec(4, 4, height_ratios=(0.55, 0.55, 1.0, 1.0))
    image_axes = np.empty((2, 4), dtype=object)
    for row, seed in enumerate((1, 2)):
        for column, (suffix, label) in enumerate(case_labels):
            axis = figure.add_subplot(grid[row, column])
            image_axes[row, column] = axis
            key = f"seed{seed}_{suffix}_hard_boundary"
            _plot_boundary_axis(
                axis,
                states[key][y_index],
                common_section,
            )
            if row == 0:
                axis.text(
                    0.5,
                    1.05,
                    label,
                    transform=axis.transAxes,
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="bottom",
                    color=DARK,
                )
            if column == 0:
                axis.text(
                    -0.11,
                    0.5,
                    f"Seed {seed}",
                    transform=axis.transAxes,
                    fontsize=8,
                    ha="right",
                    va="center",
                    color=DARK,
                )

    x_coordinates = (
        np.arange(config.NX, dtype=float) + 0.5
    ) * config.DOMAIN_LENGTH / config.NX
    switch_x = config.X_START + config.VELOCITY * config.T_OFF / 2.0
    profile_axes = []
    for seed, row in ((1, 2), (2, 3)):
        axis = figure.add_subplot(grid[row, :])
        profile_axes.append(axis)
        profiles = {
            label: _profile_for_case(
                states,
                f"seed{seed}_{suffix}",
                seed,
                common,
            )
            for suffix, label in case_labels
        }
        for label, color, style, width in (
            (f"{low:g} W", GRAY, "--", 1.1),
            (f"{high:g} W", DARK, ":", 1.2),
            (f"{low:g}→{high:g} W", BLUE, "-", 1.8),
            (f"{high:g}→{low:g} W", ORANGE, "-", 1.8),
        ):
            axis.plot(
                x_coordinates,
                profiles[label],
                color=color,
                linestyle=style,
                linewidth=width,
                label=label,
            )
        axis.axvline(
            switch_x,
            color=RED,
            linewidth=1.0,
            linestyle="--",
        )
        axis.set_xlim(0.0, config.DOMAIN_LENGTH)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel("Changed fraction")
        axis.text(
            0.01,
            0.90,
            f"Seed {seed}",
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            color=DARK,
            va="top",
        )
    profile_axes[0].legend(ncol=4, loc="lower center")
    profile_axes[-1].set_xlabel(r"$x$ (mm)")

    _panel_label(image_axes[0, 0], "a")
    _panel_label(profile_axes[0], "b")
    _panel_label(profile_axes[1], "c")
    _style_axes(list(image_axes.reshape(-1)) + profile_axes)
    _save_all(
        figure,
        figure_directory / "step_programmability",
    )


def _plot_sensitivity(report, sensitivity, figure_directory):
    matrix = np.asarray(sensitivity["sensitivity"], dtype=float)
    x_coordinates = np.asarray(sensitivity["x_coordinates"], dtype=float)
    expected = np.asarray(sensitivity["expected_centers"], dtype=float)
    centroids = np.asarray(sensitivity["sensitivity_centroids"], dtype=float)
    diagonal_mass = np.asarray(
        sensitivity["diagonal_mass_fraction"],
        dtype=float,
    )
    hard_disagreement = np.asarray(
        sensitivity["hard_disagreement"],
        dtype=float,
    )
    singular_values = np.asarray(
        sensitivity["normalized_singular_values"],
        dtype=float,
    )
    row_scale = np.max(np.abs(matrix), axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_scale,
        out=np.zeros_like(matrix),
        where=row_scale > 0.0,
    )

    figure = plt.figure(
        figsize=(7.2, 4.8),
        constrained_layout=True,
    )
    grid = figure.add_gridspec(2, 2, width_ratios=(1.7, 1.0))
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
    ]
    image = axes[0].imshow(
        normalized,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        extent=(
            x_coordinates[0],
            x_coordinates[-1],
            -0.5,
            matrix.shape[0] - 0.5,
        ),
    )
    axes[0].set_xlabel(r"$x$ (mm)")
    axes[0].set_ylabel("Power bin")
    axes[0].set_yticks(np.arange(matrix.shape[0]))
    colorbar = figure.colorbar(image, ax=axes[0], fraction=0.04, pad=0.02)
    colorbar.set_label("Normalized sensitivity")

    minimum = min(float(np.nanmin(expected)), float(np.nanmin(centroids)))
    maximum = max(float(np.nanmax(expected)), float(np.nanmax(centroids)))
    axes[1].plot(
        (minimum, maximum),
        (minimum, maximum),
        color=GRAY,
        linestyle="--",
        linewidth=1.1,
    )
    axes[1].scatter(
        expected,
        centroids,
        s=28,
        color=BLUE,
        edgecolor=DARK,
        linewidth=0.6,
        zorder=3,
    )
    axes[1].set_xlabel("Expected center (mm)")
    axes[1].set_ylabel("Sensitivity center (mm)")

    bins = np.arange(matrix.shape[0])
    axes[2].plot(
        bins,
        diagonal_mass,
        color=BLUE,
        marker="o",
        linewidth=1.7,
        markersize=4.0,
        label="Local mass",
    )
    axes[2].plot(
        bins,
        hard_disagreement,
        color=ORANGE,
        marker="s",
        linewidth=1.7,
        markersize=4.0,
        label="Hard change",
    )
    axes[2].set_xlabel("Power bin")
    axes[2].set_ylabel("Fraction")
    axes[2].set_xticks(bins)
    axes[2].legend(loc="best")

    modes = np.arange(1, singular_values.size + 1)
    axes[3].plot(
        modes,
        singular_values,
        color=TEAL,
        marker="o",
        linewidth=1.7,
        markersize=4.0,
    )
    axes[3].set_xlabel("Mode")
    axes[3].set_ylabel("Normalized singular value")
    axes[3].set_xticks(modes)
    axes[3].set_ylim(0.0, 1.05)

    for label, axis in zip("abcd", axes):
        _panel_label(axis, label)
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "power_bin_sensitivity",
    )


def _relative_change(first, second):
    return float((second - first) / first)


def _write_conclusion(report, report_directory):
    selected = report["selected_endpoint_pair"]
    low = f"{selected['first_power_w']:g}"
    high = f"{selected['second_power_w']:g}"
    low_metrics = report["constant_common_melt_metrics"][low]
    high_metrics = report["constant_common_melt_metrics"][high]
    step = report["step_programmability"]["by_seed"]
    matched_to_swapped_ratios = {}
    margins = {}
    for seed, values in step.items():
        matched_to_swapped_ratios[seed] = {
            "low_to_high": (
                values["low_to_high_swapped_distance"]
                / values["low_to_high_matched_distance"]
            ),
            "high_to_low": (
                values["high_to_low_swapped_distance"]
                / values["high_to_low_matched_distance"]
            ),
        }
        margins[seed] = {
            "low_to_high": values["low_to_high_programmability_margin"],
            "high_to_low": values["high_to_low_programmability_margin"],
        }
    conclusion = {
        "capability_boundary": {
            "thermal_and_state_control": "strong",
            "gross_shape_class_control": "modest",
            "spatial_programmability_of_orientation_domains": "demonstrated",
            "new_equiaxed_grain_generation": "not_supported_by_this_model",
            "capability_level": (
                "Level 3 for spatial programming of existing orientation-domain "
                "reconstruction; Level 1-2 for gross morphology-class diversity"
            ),
        },
        "selected_endpoint_powers_w": [
            selected["first_power_w"],
            selected["second_power_w"],
        ],
        "common_remelt_cells": selected["common_melt_cells"],
        "hard_orientation_disagreement": selected[
            "hard_orientation_disagreement"
        ],
        "common_remelt_relative_changes": {
            "boundary_density": _relative_change(
                low_metrics["boundary_edge_fraction_mean"],
                high_metrics["boundary_edge_fraction_mean"],
            ),
            "mean_chord_x": _relative_change(
                low_metrics["mean_chord_x"],
                high_metrics["mean_chord_x"],
            ),
            "mean_chord_z": _relative_change(
                low_metrics["mean_chord_z"],
                high_metrics["mean_chord_z"],
            ),
            "columnarity_ratio_z_over_x": _relative_change(
                low_metrics["columnarity_ratio_z_over_x"],
                high_metrics["columnarity_ratio_z_over_x"],
            ),
        },
        "power_to_seed_morphology_effect_ratio": report[
            "seed_robustness"
        ]["power_to_seed_effect_ratio"],
        "step_matched_to_swapped_distance_ratios": (
            matched_to_swapped_ratios
        ),
        "step_programmability_margins": margins,
        "sensitivity_localization_correlation": report["sensitivity"][
            "localization_correlation"
        ],
        "sensitivity_mean_diagonal_mass_fraction": report["sensitivity"][
            "mean_diagonal_mass_fraction"
        ],
        "sensitivity_participation_rank": report["sensitivity"][
            "participation_rank"
        ],
        "interpretation": (
            "Power robustly controls where the existing orientation field is "
            "reconstructed, but the explicit boundary-density and directional "
            "chord statistics change only modestly. The reduced model therefore "
            "does not yet demonstrate two distinctly equiaxed and columnar "
            "morphology classes."
        ),
    }
    with (report_directory / "capability_conclusion.json").open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(conclusion, stream, indent=2)
    return conclusion


def validate_result(result_directory):
    result_directory = Path(result_directory)
    required = (
        "reports/report.json",
        "reports/cases.csv",
        "reports/endpoint_pairs.csv",
        "reports/sensitivity_bins.csv",
        "numpy/states.npz",
        "numpy/profiles.npz",
        "numpy/power_schedules.npz",
        "numpy/thermal.npz",
        "numpy/sensitivity.npz",
        "numpy/atlas_common_melt_mask.npy",
    )
    missing = [
        relative
        for relative in required
        if not (result_directory / relative).is_file()
    ]
    if missing:
        raise ValueError(f"missing result files: {missing}")
    with (result_directory / "reports/report.json").open(
        "r",
        encoding="utf-8",
    ) as stream:
        report = json.load(stream)
    if report["optimizer_updates"] != 0 or report["vgg_used"]:
        raise ValueError("capability audit must remain forward-only and VGG-free")
    if report["jax_backend"] != "gpu":
        raise ValueError("formal capability audit did not run on a GPU")
    return report


def run(result_directory):
    result_directory = Path(result_directory)
    report = validate_result(result_directory)
    report, states, sensitivity, common = _load(result_directory)
    figure_directory = result_directory / "figures"
    figure_directory.mkdir(parents=True, exist_ok=True)
    _set_style()
    _plot_constant_atlas(report, states, common, figure_directory)
    _plot_common_summary(report, figure_directory)
    _plot_step_programmability(
        report,
        states,
        common,
        figure_directory,
    )
    _plot_sensitivity(report, sensitivity, figure_directory)
    conclusion = _write_conclusion(
        report,
        result_directory / "reports",
    )
    print(f"rendered figures in {figure_directory.resolve()}", flush=True)
    print(
        conclusion["capability_boundary"]["capability_level"],
        flush=True,
    )
    return conclusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    options = parser.parse_args()
    run(options.result_dir)


if __name__ == "__main__":
    main()
