"""Render local-only diagnostics from one completed VGG design result."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


FIGURE_STEMS = (
    "power_loss_beta",
    "per_slice_vgg",
    "representative_boundaries",
    "boundary_contact_sheet",
)
FORMATS = ("svg", "pdf", "png")
DARK = "#171717"
COLORS = {
    "target": "#171717",
    "initial": "#7A7A7A",
    "best": "#0072B2",
    "final": "#D55E00",
    "soft": "#0072B2",
    "soft100": "#009E73",
    "hard": "#D55E00",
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


def _plot_power_loss_beta(result_directory, figure_directory):
    power = np.load(result_directory / "numpy/power.npz")
    history = np.genfromtxt(
        result_directory / "reports/loss_history.csv",
        delimiter=",",
        names=True,
    )
    history = np.atleast_1d(history)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(7.2, 7.4),
        constrained_layout=True,
    )
    time_ms = power["time"] * 1.0e3
    for name, label, color, width in (
        ("target", "Target", COLORS["target"], 2.0),
        ("initial", "Initial", COLORS["initial"], 1.3),
        ("best", "Best", COLORS["best"], 1.8),
        ("final", "Final", COLORS["final"], 1.4),
    ):
        axes[0].plot(
            time_ms,
            power[name],
            color=color,
            linewidth=width,
            label=label,
        )
    axes[0].set_ylabel("Power (W)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].legend(ncol=4, loc="best")

    iteration = history["iteration"].astype(int)
    axes[1].semilogy(
        iteration,
        _positive(history["total"]),
        color=COLORS["target"],
        linewidth=1.8,
        label=r"$L_{\mathrm{total}}$",
    )
    axes[1].semilogy(
        iteration,
        _positive(history["style"]),
        color=COLORS["soft"],
        linewidth=1.5,
        label=r"$L_{\mathrm{style}}$",
    )
    axes[1].semilogy(
        iteration,
        _positive(history["content"]),
        color=COLORS["hard"],
        linewidth=1.5,
        label=r"$L_{\mathrm{content}}$",
    )
    axes[1].set_ylabel("Raw VGG loss")
    axes[1].set_xlabel("Iteration")
    axes[1].legend(ncol=3, loc="best")

    axes[2].step(
        iteration,
        history["beta"],
        where="post",
        color=COLORS["target"],
        linewidth=1.8,
    )
    axes[2].set_ylabel(r"$\beta$")
    axes[2].set_xlabel("Iteration")
    axes[2].set_yticks((10, 20, 50, 100))
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "power_loss_beta",
    )


def _plot_per_slice_vgg(result_directory, figure_directory):
    values = np.load(result_directory / "numpy/per_slice_vgg.npz")
    sections = np.arange(values["best_hard_total"].size)
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(7.2, 7.0),
        constrained_layout=True,
        sharex=True,
    )
    for axis, component, label in zip(
        axes,
        ("total", "style", "content"),
        (
            r"$L_{\mathrm{total}}$",
            r"$L_{\mathrm{style}}$",
            r"$L_{\mathrm{content}}$",
        ),
    ):
        axis.plot(
            sections,
            values[f"best_soft_objective_{component}"],
            color=COLORS["soft"],
            linewidth=1.7,
            marker="o",
            markersize=3.0,
            label=r"Best soft, $\beta_{\mathrm{best}}$",
        )
        axis.plot(
            sections,
            values[f"best_soft_beta100_{component}"],
            color=COLORS["soft100"],
            linewidth=1.5,
            marker="s",
            markersize=2.8,
            label=r"Best soft, $\beta=100$",
        )
        axis.plot(
            sections,
            values[f"best_hard_{component}"],
            color=COLORS["hard"],
            linewidth=1.5,
            marker="^",
            markersize=3.0,
            label="Best hard",
        )
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0.0)
    axes[0].legend(ncol=3, loc="best")
    axes[-1].set_xlabel(r"$y$ slice index")
    axes[-1].set_xticks(np.arange(0, sections.size, 4))
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "per_slice_vgg",
    )


def _image_axis(axis, image):
    axis.imshow(
        image,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="gray_r",
        vmin=0.0,
        vmax=1.0,
    )
    axis.set_box_aspect(128.0 / 880.0)
    axis.set_xticks(())
    axis.set_yticks(())


def _plot_representative_boundaries(
    result_directory,
    figure_directory,
):
    values = np.load(result_directory / "numpy/boundaries.npz")
    sections = np.rint(
        np.linspace(0, values["target_hard"].shape[0] - 1, 5)
    ).astype(int)
    columns = (
        ("target_hard", "Target hard"),
        ("initial_soft_beta100", r"Initial soft, $\beta=100$"),
        ("initial_hard", "Initial hard"),
        (
            "best_soft_objective",
            r"Best soft, $\beta_{\mathrm{best}}$",
        ),
        ("best_soft_beta100", r"Best soft, $\beta=100$"),
        ("best_hard", "Best hard"),
        ("final_soft_beta100", r"Final soft, $\beta=100$"),
        ("final_hard", "Final hard"),
    )
    figure, axes = plt.subplots(
        len(sections),
        len(columns),
        figsize=(15.5, 3.0),
        constrained_layout=True,
    )
    for row, section in enumerate(sections):
        for column, (key, label) in enumerate(columns):
            axis = axes[row, column]
            _image_axis(axis, values[key][section])
            if row == 0:
                axis.set_title(label, pad=3.0)
            if column == 0:
                axis.set_ylabel(
                    rf"$y={section}$",
                    rotation=0,
                    labelpad=19,
                    va="center",
                )
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "representative_boundaries",
    )


def _plot_contact_sheet(result_directory, figure_directory):
    values = np.load(result_directory / "numpy/boundaries.npz")
    target = values["target_hard"]
    best_soft = values["best_soft_objective"]
    best_soft100 = values["best_soft_beta100"]
    best_hard = values["best_hard"]
    best_beta = float(values["best_objective_beta"])
    figure, axes = plt.subplots(
        8,
        4,
        figsize=(11.7, 11.5),
        constrained_layout=True,
    )
    height = target.shape[1]
    labels = (
        "Target hard",
        rf"Soft, $\beta={best_beta:g}$",
        r"Soft, $\beta=100$",
        "Hard",
    )
    for section, axis in enumerate(axes.reshape(-1)):
        composite = np.concatenate(
            (
                target[section],
                best_soft[section],
                best_soft100[section],
                best_hard[section],
            ),
            axis=0,
        )
        axis.imshow(
            composite,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="gray_r",
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_box_aspect(4.0 * 128.0 / 880.0)
        axis.set_title(rf"$y={section}$", pad=2.5)
        axis.set_xticks(())
        if section % 4 == 0:
            axis.set_yticks(
                (0.5 * height, 1.5 * height, 2.5 * height, 3.5 * height),
                labels,
            )
        else:
            axis.set_yticks(())
        for boundary in (height, 2 * height, 3 * height):
            axis.axhline(
                boundary - 0.5,
                color=DARK,
                linewidth=0.7,
            )
    _style_axes(axes)
    _save_all(
        figure,
        figure_directory / "boundary_contact_sheet",
    )


def plot_results(result_directory):
    from src.pf.vgg_design.experiment import validate_result_directory

    result = Path(result_directory)
    validate_result_directory(result)
    figure_directory = result / "figures"
    destinations = [
        figure_directory / f"{stem}.{extension}"
        for stem in FIGURE_STEMS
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
    _plot_power_loss_beta(result, figure_directory)
    _plot_per_slice_vgg(result, figure_directory)
    _plot_representative_boundaries(result, figure_directory)
    _plot_contact_sheet(result, figure_directory)
    return destinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    options = parser.parse_args()
    for path in plot_results(options.result_dir):
        print(path)


if __name__ == "__main__":
    main()
