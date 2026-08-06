"""Compare an intuitive ideal CET schematic with the actual centerline x-z section.

Core conclusion: the current model is strongly equiaxed-dominant, but residual
substrate-connected columnar paths remain compared with an ideal blocked CET.

Figure contract:
    Archetype: schematic-led composite.
    Panel a: ideal CET topology.
    Panel b: unmodified centerline x-z masks from the final 3D simulation.
    Backend: Python/matplotlib.
    Final size: 183 x 88 mm.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.plot_yang2021_radius12_overlap_cross_section import (
    _apply_relative_frame,
)


WIDTH_MM = 183.0
HEIGHT_MM = 88.0
OUTSIDE = 0
REMELTED_DIFFUSE = 1
COLUMNAR = 2
EQUIAXED = 3
OUTSIDE_COLOR = "#FFFFFF"
DIFFUSE_COLOR = "#D9D9D9"
COLUMNAR_COLOR = "#B64342"
EQUIAXED_COLOR = "#33B5A5"
LIQUID_COLOR = "#EAF6F8"
EDGE_COLOR = "#272727"


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.edgecolor": EDGE_COLOR,
            "axes.labelcolor": EDGE_COLOR,
            "xtick.color": EDGE_COLOR,
            "ytick.color": EDGE_COLOR,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
        }
    )


def _draw_ideal_cet(ax):
    ax.set_facecolor(LIQUID_COLOR)
    ax.add_patch(
        mpatches.Rectangle(
            (0.0, 0.0),
            200.0,
            20.0,
            facecolor="#C9C9C9",
            edgecolor=EDGE_COLOR,
            linewidth=0.8,
        )
    )
    boundaries = np.linspace(0.0, 200.0, 9)
    tops = (92.0, 99.0, 88.0, 103.0, 94.0, 101.0, 90.0, 97.0)
    column_colors = ("#963E3E", "#B64342", "#CE6D65")
    for index, (left, right, top) in enumerate(
        zip(boundaries[:-1], boundaries[1:], tops)
    ):
        mid = 0.5 * (left + right)
        polygon = mpatches.Polygon(
            (
                (left, 20.0),
                (right, 20.0),
                (right - 1.8, top - 4.0),
                (mid, top + 5.0),
                (left + 1.8, top - 4.0),
            ),
            closed=True,
            facecolor=column_colors[index % len(column_colors)],
            edgecolor=EDGE_COLOR,
            linewidth=0.85,
        )
        ax.add_patch(polygon)

    equiaxed_colors = ("#248C82", "#33B5A5", "#77D7D1")
    centers = (
        (14, 112), (42, 116), (70, 111), (98, 117),
        (126, 112), (154, 117), (184, 113),
        (27, 139), (57, 142), (87, 138), (117, 143),
        (147, 139), (176, 143),
    )
    for index, (center_x, center_z) in enumerate(centers):
        radius_x = 17.0 if center_z < 125.0 else 18.5
        radius_z = 16.0
        angles = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
        modulation = 1.0 + 0.08 * np.sin(3.0 * angles + 0.7 * index)
        points = np.column_stack(
            (
                center_x + radius_x * modulation * np.cos(angles),
                center_z + radius_z * modulation * np.sin(angles),
            )
        )
        ax.add_patch(
            mpatches.Polygon(
                points,
                closed=True,
                facecolor=equiaxed_colors[index % len(equiaxed_colors)],
                edgecolor=EDGE_COLOR,
                linewidth=0.85,
            )
        )
    ax.text(
        8.0,
        190.0,
        "Ideal CET",
        ha="left",
        va="top",
        fontsize=7.4,
        color=EDGE_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0, "alpha": 0.92},
    )
    ax.annotate(
        "Columnar front blocked",
        xy=(100.0, 96.0),
        xytext=(100.0, 168.0),
        ha="center",
        va="center",
        fontsize=6.5,
        color=EDGE_COLOR,
        arrowprops={"arrowstyle": "-|>", "color": EDGE_COLOR, "linewidth": 0.9},
    )


def _actual_section(data, y_index):
    ever_liquid = np.asarray(data["ever_liquid"], dtype=bool)
    track_solid = np.asarray(data["track_solid"], dtype=bool)
    equiaxed = np.asarray(data["equiaxed"], dtype=bool)
    columnar = np.asarray(data["columnar"], dtype=bool)
    if not (
        ever_liquid.shape
        == track_solid.shape
        == equiaxed.shape
        == columnar.shape
        == (100, 100, 100)
    ):
        raise ValueError("expected four 100 x 100 x 100 masks")
    if np.any(equiaxed & columnar):
        raise ValueError("equiaxed and columnar masks overlap")
    section = np.zeros((100, 100), dtype=np.uint8)
    section[ever_liquid[:, y_index, :]] = REMELTED_DIFFUSE
    section[columnar[:, y_index, :]] = COLUMNAR
    section[equiaxed[:, y_index, :]] = EQUIAXED
    track = track_solid[:, y_index, :]
    track_count = int(np.count_nonzero(track))
    return section, {
        "track_solid_cell_count": track_count,
        "equiaxed_share": float(
            np.count_nonzero(equiaxed[:, y_index, :]) / max(track_count, 1)
        ),
        "columnar_share": float(
            np.count_nonzero(columnar[:, y_index, :]) / max(track_count, 1)
        ),
    }


def plot(input_path, out_dir, y_index):
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not 0 <= int(y_index) < 100:
        raise ValueError("y_index lies outside the saved domain")
    with np.load(input_path) as data:
        section, metrics = _actual_section(data, int(y_index))

    _configure_style()
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white"
    )
    left = fig.add_axes((0.075, 0.16, 0.39, 0.69))
    right = fig.add_axes((0.555, 0.16, 0.39, 0.69))
    _draw_ideal_cet(left)

    cmap = mcolors.ListedColormap(
        (OUTSIDE_COLOR, DIFFUSE_COLOR, COLUMNAR_COLOR, EQUIAXED_COLOR)
    )
    norm = mcolors.BoundaryNorm(np.arange(-0.5, 4.5, 1.0), cmap.N)
    right.imshow(
        section,
        origin="lower",
        extent=(0.0, 200.0, 0.0, 200.0),
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        aspect="equal",
        rasterized=True,
    )
    right.text(
        8.0,
        190.0,
        "Current model",
        ha="left",
        va="top",
        fontsize=7.4,
        color=EDGE_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0, "alpha": 0.92},
    )

    for label, ax in zip(("a", "b"), (left, right)):
        ax.set_xlim(0.0, 200.0)
        ax.set_ylim(0.0, 200.0)
        ax.set_xticks((0, 50, 100, 150, 200))
        ax.set_yticks((0, 50, 100, 150, 200))
        ax.set_xlabel(r"$x$ (µm)", labelpad=2.0)
        ax.grid(False)
        ax.text(
            -0.12,
            1.035,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=EDGE_COLOR,
        )
    left.set_ylabel(r"$z$ (µm)", labelpad=2.0)
    right.set_yticklabels([])

    handles = (
        mpatches.Patch(
            facecolor=EQUIAXED_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.5,
            label="Equiaxed",
        ),
        mpatches.Patch(
            facecolor=COLUMNAR_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.5,
            label="Columnar",
        ),
        mpatches.Patch(
            facecolor=DIFFUSE_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.5,
            label="Remelted, diffuse",
        ),
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.5,
    )
    _apply_relative_frame(left, fig)
    _apply_relative_frame(right, fig)

    base = out_dir / "yang2021_radius12_ideal_vs_current_xz"
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)
    return {
        "y_index": int(y_index),
        "y_um": (int(y_index) + 0.5) * 2.0,
        **metrics,
        "outputs": [
            str(base.with_suffix(".svg")),
            str(base.with_suffix(".pdf")),
            str(base.with_suffix(".png")),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--y-index", type=int, default=50)
    arguments = parser.parse_args()
    print(plot(arguments.input, arguments.out_dir, arguments.y_index))


if __name__ == "__main__":
    main()
