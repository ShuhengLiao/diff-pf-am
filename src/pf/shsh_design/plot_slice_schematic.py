"""Draw the x-z slicing and descriptor-aggregation schematic."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np


NX = 96
NY = 32
NZ = 24
ROI_Z_START = 3
DISPLAY_SLICE = 16

DARK = "#202124"
NEUTRAL = "#A7ADB4"
SLICE_BLUE = "#56B4E9"
ROI_BLUE = "#0072B2"
ACCENT = "#D55E00"


def _set_style():
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 9,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _project(x, y, z):
    return np.asarray((x + 0.78 * y, z + 0.48 * y))


def _slice_polygon(y, z_start=0, z_stop=NZ):
    return np.stack(
        (
            _project(0, y, z_start),
            _project(NX, y, z_start),
            _project(NX, y, z_stop),
            _project(0, y, z_stop),
        )
    )


def _arrow(axis, start, stop, color=DARK, linewidth=1.4):
    axis.add_patch(
        FancyArrowPatch(
            start,
            stop,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=linewidth,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _draw_volume(axis):
    for y in range(NY - 1, -1, -1):
        axis.add_patch(
            Polygon(
                _slice_polygon(y),
                closed=True,
                facecolor=SLICE_BLUE,
                edgecolor=NEUTRAL,
                linewidth=0.45,
                alpha=0.035,
            )
        )

    highlighted = _slice_polygon(DISPLAY_SLICE)
    axis.add_patch(
        Polygon(
            highlighted,
            closed=True,
            facecolor=SLICE_BLUE,
            edgecolor=ROI_BLUE,
            linewidth=1.8,
            alpha=0.27,
        )
    )
    axis.add_patch(
        Polygon(
            _slice_polygon(DISPLAY_SLICE, ROI_Z_START, NZ),
            closed=True,
            facecolor=SLICE_BLUE,
            edgecolor=ROI_BLUE,
            linewidth=1.6,
            alpha=0.48,
        )
    )
    axis.add_patch(
        Polygon(
            _slice_polygon(DISPLAY_SLICE, 0, ROI_Z_START),
            closed=True,
            facecolor="#D8DADD",
            edgecolor=NEUTRAL,
            linewidth=0.8,
            alpha=0.82,
        )
    )

    corners = {
        "000": _project(0, 0, 0),
        "x00": _project(NX, 0, 0),
        "0y0": _project(0, NY - 1, 0),
        "xy0": _project(NX, NY - 1, 0),
        "00z": _project(0, 0, NZ),
        "x0z": _project(NX, 0, NZ),
        "0yz": _project(0, NY - 1, NZ),
        "xyz": _project(NX, NY - 1, NZ),
    }
    for first, second in (
        ("000", "x00"),
        ("000", "0y0"),
        ("000", "00z"),
        ("x00", "xy0"),
        ("x00", "x0z"),
        ("0y0", "xy0"),
        ("0y0", "0yz"),
        ("00z", "x0z"),
        ("00z", "0yz"),
        ("xy0", "xyz"),
        ("x0z", "xyz"),
        ("0yz", "xyz"),
    ):
        points = np.stack((corners[first], corners[second]))
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=DARK,
            linewidth=1.15,
            zorder=20,
        )

    _arrow(axis, (-2, -4), (NX - 2, -4))
    axis.text(
        NX / 2 - 2,
        -7.2,
        "$x$ (96 cells)",
        ha="center",
        va="top",
        color=DARK,
        fontsize=10,
    )
    _arrow(axis, (-5, -1), (-5, NZ - 1))
    axis.text(
        -8.5,
        NZ / 2 - 1,
        "$z$ (24 cells)",
        ha="center",
        va="center",
        rotation=90,
        color=DARK,
        fontsize=10,
    )
    y_start = _project(NX + 4, 0, 0)
    y_stop = _project(NX + 4, NY - 1, 0)
    _arrow(axis, y_start, y_stop)
    axis.text(
        *(0.5 * (y_start + y_stop) + np.asarray((4.5, -1.0))),
        "$y$ (32 cells)",
        ha="left",
        va="center",
        rotation=31,
        color=DARK,
        fontsize=10,
    )

    roi_anchor = _project(NX * 0.58, DISPLAY_SLICE, NZ * 0.72)
    axis.annotate(
        "Descriptor ROI\n$96\\times21$ cells",
        xy=roi_anchor,
        xytext=(62, 54),
        ha="center",
        va="bottom",
        color=ROI_BLUE,
        fontsize=10,
        fontweight="bold",
        arrowprops={
            "arrowstyle": "-|>",
            "color": ROI_BLUE,
            "linewidth": 1.4,
        },
    )
    slice_anchor = _project(7, DISPLAY_SLICE, 18)
    axis.annotate(
        "Highlighted slice: $y=16$",
        xy=slice_anchor,
        xytext=(-1, 44),
        ha="left",
        va="bottom",
        color=DARK,
        fontsize=9.5,
        arrowprops={
            "arrowstyle": "-|>",
            "color": DARK,
            "linewidth": 1.2,
        },
    )
    all_anchor = _project(NX, 26, 8)
    axis.annotate(
        "32 parallel $x$–$z$ slices",
        xy=all_anchor,
        xytext=(104, 34),
        ha="left",
        va="center",
        color=DARK,
        fontsize=10,
        fontweight="bold",
        arrowprops={
            "arrowstyle": "-|>",
            "color": DARK,
            "linewidth": 1.3,
        },
    )

    axis.text(
        0.0,
        1.0,
        "a",
        transform=axis.transAxes,
        ha="left",
        va="top",
        color=DARK,
        fontsize=12,
        fontweight="bold",
    )
    axis.set_xlim(-13, 137)
    axis.set_ylim(-10, 61)
    axis.set_aspect("equal")
    axis.axis("off")


def _draw_aggregation(axis):
    y_positions = (0.70, 0.52, 0.34)
    labels = ("$y=0$", "$y=16$", "$y=31$")
    descriptor_labels = ("$D_0$", "$D_{16}$", "$D_{31}$")
    colors = (NEUTRAL, ROI_BLUE, NEUTRAL)
    for center_y, label, descriptor_label, color in zip(
        y_positions,
        labels,
        descriptor_labels,
        colors,
    ):
        axis.add_patch(
            Rectangle(
                (0.08, center_y - 0.065),
                0.34,
                0.13,
                facecolor=SLICE_BLUE,
                edgecolor=color,
                linewidth=1.5,
                alpha=0.35 if color == ROI_BLUE else 0.16,
            )
        )
        axis.text(
            0.25,
            center_y,
            label,
            ha="center",
            va="center",
            color=DARK,
            fontsize=9.5,
        )
        axis.text(
            0.50,
            center_y,
            descriptor_label,
            ha="left",
            va="center",
            color=DARK,
            fontsize=11,
        )
        _arrow(
            axis,
            (0.43, center_y),
            (0.48, center_y),
            color=color,
            linewidth=1.2,
        )
    axis.text(
        0.25,
        0.43,
        "$\\vdots$",
        ha="center",
        va="center",
        color=DARK,
        fontsize=14,
    )

    _arrow(axis, (0.62, 0.52), (0.74, 0.52), color=ACCENT, linewidth=1.7)
    axis.text(
        0.77,
        0.52,
        "$\\overline{D}=\\frac{1}{32}\\sum_{y=0}^{31}D_y$",
        ha="left",
        va="center",
        color=DARK,
        fontsize=11.5,
    )
    axis.text(
        0.08,
        0.84,
        "All slices contribute to the optimization loss",
        ha="left",
        va="center",
        color=DARK,
        fontsize=10,
        fontweight="bold",
    )
    axis.plot(
        (0.08, 1.37),
        (0.20, 0.20),
        color=NEUTRAL,
        linewidth=0.9,
    )
    axis.add_patch(
        Rectangle(
            (0.08, 0.055),
            0.21,
            0.085,
            facecolor=SLICE_BLUE,
            edgecolor=ROI_BLUE,
            linewidth=1.4,
            alpha=0.35,
        )
    )
    axis.text(
        0.33,
        0.097,
        "IPF preview uses $y=16$ only",
        ha="left",
        va="center",
        color=DARK,
        fontsize=9.5,
    )
    axis.text(
        0.0,
        1.0,
        "b",
        transform=axis.transAxes,
        ha="left",
        va="top",
        color=DARK,
        fontsize=12,
        fontweight="bold",
    )
    axis.set_xlim(0, 1.45)
    axis.set_ylim(0, 1)
    axis.axis("off")


def draw(output_stem):
    _set_style()
    figure = plt.figure(figsize=(7.2, 3.55), constrained_layout=True)
    grid = figure.add_gridspec(1, 2, width_ratios=(1.55, 1.0))
    _draw_volume(figure.add_subplot(grid[0, 0]))
    _draw_aggregation(figure.add_subplot(grid[0, 1]))

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_stem", type=Path)
    options = parser.parse_args()
    draw(options.output_stem)
    print(options.output_stem.resolve())


if __name__ == "__main__":
    main()
