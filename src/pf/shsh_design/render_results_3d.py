"""Render three-plane SHSH design results from compact local artifacts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pf.shsh_design.plotting import (
    _frame,
    _set_style,
    plot_power,
)
from src.pf.shsh_design.render_results import _ipf_z_colors, _read_history


PLANES = ("xz", "yz", "xy")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
COMPONENTS = (
    ("correlations", "$S$", "#0072B2"),
    ("variogram", "$\\gamma^3$", "#D55E00"),
    ("variation", "$V$", "#009E73"),
)


def _save_figure(figure, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_orthogonal_ipf_sections(visualization, stem):
    _set_style()
    colors = _ipf_z_colors(visualization["quaternions"])
    columns = ("initial", "target", "designed")
    column_labels = ("Initial", "Target", "Designed")
    axis_symbols = {
        "xz": ("$x$", "$z$"),
        "yz": ("$y$", "$z$"),
        "xy": ("$x$", "$y$"),
    }
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(7.2, 5.4),
        constrained_layout=True,
    )
    for row, plane in enumerate(PLANES):
        horizontal, vertical = axis_symbols[plane]
        for column, (state, column_label) in enumerate(
            zip(columns, column_labels)
        ):
            axis = axes[row, column]
            orientation_ids = visualization[f"{state}_{plane}"]
            axis.imshow(
                colors[np.asarray(orientation_ids)],
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            if row == 0:
                axis.set_title(column_label, fontweight="bold")
            axis.set_xlabel(horizontal)
            axis.set_ylabel(vertical)
            axis.tick_params(
                bottom=False,
                left=False,
                labelbottom=False,
                labelleft=False,
            )
            _frame(axis)
    _save_figure(fig, stem)


def plot_orthogonal_loss(history, stem):
    _set_style()
    iterations = np.asarray([row["iteration"] for row in history])
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.2),
        constrained_layout=True,
    )

    total_axis = axes[0, 0]
    total_values = np.maximum(
        np.asarray([row["total"] for row in history]),
        1.0e-12,
    )
    total_axis.plot(
        iterations,
        total_values,
        color="#111111",
        linewidth=1.9,
    )
    if np.max(total_values) / np.min(total_values) > 10.0:
        total_axis.set_yscale("log")
    total_axis.set_xlabel("Iteration")
    total_axis.set_ylabel("$L$")
    _frame(total_axis)

    for axis, plane in zip(axes.flat[1:], PLANES):
        plane_values = []
        for component, label, color in COMPONENTS:
            values = np.maximum(
                np.asarray(
                    [row[f"{plane}_{component}"] for row in history]
                ),
                1.0e-12,
            )
            plane_values.append(values)
            axis.plot(
                iterations,
                values,
                color=color,
                linewidth=1.7,
                label=label,
            )
        plane_values = np.concatenate(plane_values)
        if np.max(plane_values) / np.min(plane_values) > 10.0:
            axis.set_yscale("log")
        axis.axhline(
            1.0,
            color="#777777",
            linewidth=1.0,
            linestyle="--",
        )
        axis.set_xlabel("Iteration")
        axis.set_ylabel(f"$L_{{{plane}}}$")
        axis.legend(loc="best", ncol=3)
        _frame(axis)
    _save_figure(fig, stem)


def render_stage(stage_directory):
    stage_directory = Path(stage_directory)
    numpy_directory = stage_directory / "numpy"
    report_directory = stage_directory / "reports"
    figure_directory = stage_directory / "figures"
    visualization = np.load(numpy_directory / "visualization_3d.npz")
    power = np.load(numpy_directory / "power.npz")
    history = _read_history(report_directory / "loss_history.csv")

    plot_orthogonal_ipf_sections(
        visualization,
        figure_directory / "ipf_orthogonal_sections",
    )
    plot_power(
        power["time"],
        power["target"],
        power["designed"],
        figure_directory / "power_recovery",
    )
    plot_orthogonal_loss(
        history,
        figure_directory / "loss_convergence_3d",
    )
    print(f"rendered {figure_directory.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    options = parser.parse_args()
    root = options.result_directory
    if (root / "numpy" / "visualization_3d.npz").exists():
        stage_directories = [root]
    else:
        stage_directories = sorted(
            path
            for path in root.iterdir()
            if (path / "numpy" / "visualization_3d.npz").exists()
        )
    if not stage_directories:
        raise FileNotFoundError(
            f"no compact three-plane artifacts found under {root}"
        )
    for stage_directory in stage_directories:
        render_stage(stage_directory)


if __name__ == "__main__":
    main()
