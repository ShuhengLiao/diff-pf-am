"""Render local-only diagnostics for one completed orthogonal VGG design run."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.vgg_design.orthogonal_experiment import (
    PLANE_NAMES,
    validate_result_directory,
)


FORMATS = ("svg", "pdf", "png")
DARK = "#171717"
COLORS = {
    "target": "#171717",
    "initial": "#7A7A7A",
    "best": "#0072B2",
    "final": "#D55E00",
    "vgg": "#009E73",
    "dice": "#CC79A7",
    "xz": "#0072B2",
    "yz": "#D55E00",
    "xy": "#009E73",
    "feature": "#56B4E9",
    "style": "#E69F00",
}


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
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.labelcolor": DARK,
            "axes.edgecolor": DARK,
            "axes.grid": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.fontsize": 8,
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
        for spine in axis.spines.values():
            spine.set_color(DARK)
    apply_relative_frame_style(flat)


def _positive(values):
    return np.maximum(np.asarray(values), np.finfo(float).tiny)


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


def _plot_power_and_history(result_directory, figure_directory):
    with np.load(result_directory / "numpy/power.npz") as power:
        time_ms = power["time"] * 1.0e3
        power_values = {
            name: power[name].copy()
            for name in ("target", "initial", "best", "final")
        }
    history = np.genfromtxt(
        result_directory / "reports/loss_history.csv",
        delimiter=",",
        names=True,
    )
    history = np.atleast_1d(history)
    iteration = history["iteration"].astype(int)

    figure, axes = plt.subplots(
        5,
        1,
        figsize=(7.2, 10.6),
        constrained_layout=True,
    )
    for name, label, width in (
        ("target", "Target", 2.0),
        ("initial", "Initial", 1.3),
        ("best", "Best", 1.8),
        ("final", "Final", 1.4),
    ):
        axes[0].plot(
            time_ms,
            power_values[name],
            color=COLORS[name],
            linewidth=width,
            label=label,
        )
    axes[0].set_ylabel("Power (W)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].legend(ncol=4, loc="best")

    for field, label, color, width in (
        ("total", "Total", COLORS["target"], 1.8),
        ("vgg", "VGG", COLORS["vgg"], 1.5),
        ("dice", "Dice", COLORS["dice"], 1.5),
    ):
        axes[1].semilogy(
            iteration,
            _positive(history[field]),
            color=color,
            linewidth=width,
            label=label,
        )
    axes[1].set_ylabel("Loss")
    axes[1].set_xlabel("Iteration")
    axes[1].legend(ncol=3, loc="best")

    for plane in PLANE_NAMES:
        axes[2].semilogy(
            iteration,
            _positive(history[f"{plane}_total"]),
            color=COLORS[plane],
            linewidth=1.5,
            label=plane.upper(),
        )
    axes[2].set_ylabel("Plane loss")
    axes[2].set_xlabel("Iteration")
    axes[2].legend(ncol=3, loc="best")

    for field, label, color in (
        ("shallow_feature", "Feature", COLORS["feature"]),
        ("shallow_style", "Gram", COLORS["style"]),
    ):
        axes[3].semilogy(
            iteration,
            _positive(history[field]),
            color=color,
            linewidth=1.5,
            label=label,
        )
    axes[3].set_ylabel("VGG terms")
    axes[3].set_xlabel("Iteration")
    axes[3].legend(ncol=2, loc="best")

    axes[4].semilogy(
        iteration,
        _positive(history["gradient_norm"]),
        color=COLORS["target"],
        linewidth=1.3,
    )
    axes[4].set_ylabel("Gradient norm")
    axes[4].set_xlabel("Iteration")
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "power_loss_components",
    )


def _plot_per_slice_metrics(result_directory, figure_directory):
    with np.load(
        result_directory / "numpy/per_slice_vgg.npz"
    ) as source:
        vgg = {key: source[key].copy() for key in source.files}
    with np.load(
        result_directory / "numpy/per_slice_metrics.npz"
    ) as source:
        metrics = {key: source[key].copy() for key in source.files}

    figure, axes = plt.subplots(
        len(PLANE_NAMES),
        2,
        figsize=(9.2, 7.2),
        constrained_layout=True,
    )
    for row, plane in enumerate(PLANE_NAMES):
        sections = np.arange(
            vgg[f"best_soft_beta100_{plane}_total"].size
        )
        for state, label, color, marker in (
            ("initial_soft_beta100", "Initial soft", COLORS["initial"], "o"),
            ("best_soft_beta100", "Best soft", COLORS["best"], "s"),
            ("best_hard", "Best hard", COLORS["final"], "^"),
        ):
            axes[row, 0].plot(
                sections,
                vgg[f"{state}_{plane}_total"],
                color=color,
                linewidth=1.4,
                marker=marker,
                markersize=2.6,
                label=label,
            )
        axes[row, 0].set_ylabel(f"{plane.upper()} loss")
        axes[row, 0].set_xlabel("Slice index")
        axes[row, 0].set_ylim(bottom=0.0)

        for state, label, color, marker in (
            ("initial", "Initial hard", COLORS["initial"], "o"),
            ("best", "Best hard", COLORS["best"], "s"),
            ("final", "Final hard", COLORS["final"], "^"),
        ):
            axes[row, 1].plot(
                sections,
                metrics[f"{state}_{plane}_f1"],
                color=color,
                linewidth=1.4,
                marker=marker,
                markersize=2.6,
                label=label,
            )
        axes[row, 1].set_ylabel(f"{plane.upper()} F1")
        axes[row, 1].set_xlabel("Slice index")
        axes[row, 1].set_ylim(0.0, 1.0)
    axes[0, 0].legend(ncol=3, loc="best")
    axes[0, 1].legend(ncol=3, loc="best")
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "per_slice_metrics",
    )


def _image_axis(axis, image):
    axis.imshow(
        image,
        origin="lower",
        aspect="equal",
        interpolation="nearest",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
    )
    axis.set_xticks(())
    axis.set_yticks(())


def _plot_representative_boundaries(
    boundaries,
    plane,
    figure_directory,
):
    target = boundaries[f"target_hard_{plane}"]
    sections = np.rint(
        np.linspace(0, target.shape[0] - 1, 5)
    ).astype(int)
    columns = (
        ("target_hard", "Target hard"),
        ("initial_soft_beta100", "Initial soft"),
        ("initial_hard", "Initial hard"),
        ("best_soft_beta100", "Best soft"),
        ("best_hard", "Best hard"),
        ("final_soft_beta100", "Final soft"),
        ("final_hard", "Final hard"),
    )
    image_ratio = target.shape[1] / target.shape[2]
    figure, axes = plt.subplots(
        len(sections),
        len(columns),
        figsize=(14.2, max(3.0, 10.0 * image_ratio + 0.9)),
        constrained_layout=True,
    )
    for row, section in enumerate(sections):
        for column, (prefix, label) in enumerate(columns):
            axis = axes[row, column]
            _image_axis(
                axis,
                boundaries[f"{prefix}_{plane}"][section],
            )
            if row == 0:
                axis.set_title(label, pad=3.0)
            if column == 0:
                axis.set_ylabel(
                    f"{plane.upper()} {section}",
                    rotation=0,
                    labelpad=25,
                    va="center",
                )
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / f"representative_boundaries_{plane}",
    )


def _contact_grid(section_count):
    columns = 4
    rows = int(np.ceil(section_count / columns))
    return rows, columns


def _plot_contact_sheet(boundaries, plane, figure_directory):
    target = boundaries[f"target_hard_{plane}"]
    best_soft = boundaries[f"best_soft_beta100_{plane}"]
    best_hard = boundaries[f"best_hard_{plane}"]
    rows, columns = _contact_grid(target.shape[0])
    image_ratio = target.shape[1] / target.shape[2]
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(11.7, max(3.0, rows * 3.0 * image_ratio * 2.5)),
        constrained_layout=True,
    )
    axes = np.asarray(axes, dtype=object).reshape(rows, columns)
    height = target.shape[1]
    for section, axis in enumerate(axes.reshape(-1)):
        if section >= target.shape[0]:
            axis.set_visible(False)
            continue
        composite = np.concatenate(
            (
                target[section],
                best_soft[section],
                best_hard[section],
            ),
            axis=0,
        )
        axis.imshow(
            composite,
            origin="lower",
            aspect="equal",
            interpolation="nearest",
            cmap="gray_r",
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_title(f"{plane.upper()} {section}", pad=2.5)
        axis.set_xticks(())
        if section % columns == 0:
            axis.set_yticks(
                (0.5 * height, 1.5 * height, 2.5 * height),
                ("Target", "Best soft", "Best hard"),
            )
        else:
            axis.set_yticks(())
        for boundary in (height, 2 * height):
            axis.axhline(
                boundary - 0.5,
                color=DARK,
                linewidth=0.7,
            )
    _style_axes(
        [axis for axis in axes.reshape(-1) if axis.get_visible()]
    )
    _save_all(
        figure,
        figure_directory / f"boundary_contact_sheet_{plane}",
    )


def plot_orthogonal_results(result_directory):
    result = Path(result_directory)
    validate_result_directory(result)
    figure_directory = result / "figures"
    stems = (
        "power_loss_components",
        "per_slice_metrics",
        *(
            f"representative_boundaries_{plane}"
            for plane in PLANE_NAMES
        ),
        *(
            f"boundary_contact_sheet_{plane}"
            for plane in PLANE_NAMES
        ),
    )
    destinations = [
        figure_directory / f"{stem}.{extension}"
        for stem in stems
        for extension in FORMATS
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing figure files: "
            f"{existing}"
        )
    figure_directory.mkdir(exist_ok=True)
    _set_style()
    _plot_power_and_history(result, figure_directory)
    _plot_per_slice_metrics(result, figure_directory)
    with np.load(result / "numpy/boundaries.npz") as source:
        boundaries = {
            key: source[key].copy()
            for key in source.files
        }
    for plane in PLANE_NAMES:
        _plot_representative_boundaries(
            boundaries,
            plane,
            figure_directory,
        )
        _plot_contact_sheet(
            boundaries,
            plane,
            figure_directory,
        )
    return destinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    options = parser.parse_args()
    for path in plot_orthogonal_results(options.result_dir):
        print(path)


if __name__ == "__main__":
    main()
