"""Plot orientation boundaries and corrected operational-CET topology in x-z.

Core conclusion: the orientation-resolved equiaxed field forms a sustained
24 um band after columnar connectivity is recomputed without paths through
equiaxed cells.

Figure contract:
    Archetype: image plate + quantification.
    Panel a: IPF-z orientation grains at the centerline x-z section.
    Panel b: corrected equiaxed/columnar lineage on the same section.
    Panel c: corrected lineage presence projected through y with the CET band.
    Backend: Python/matplotlib.
    Final size: 183 x 78 mm.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.plot_yang2021_radius12_orientation_lineage_xz import (
    _boundary_segments,
    _image,
    _lineage_projection,
    _lineage_section,
    _orientation_image,
)
from src.pf.tasks.plot_yang2021_radius12_overlap_cross_section import (
    _apply_relative_frame,
)


WIDTH_MM = 183.0
HEIGHT_MM = 78.0
EDGE_COLOR = "#272727"
OUTSIDE_COLOR = "#FFFFFF"
DIFFUSE_COLOR = "#D9D9D9"
EQUIAXED_COLOR = "#33B5A5"
COLUMNAR_COLOR = "#B64342"
BOTH_COLOR = "#7651A8"
CELL_UM = 2.0


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.0,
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


def plot(input_path, report_path, out_dir, y_index=50):
    input_path = Path(input_path)
    report_path = Path(report_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_path) as data:
        dominant = np.asarray(data["dominant"], dtype=np.int16)
        ever_liquid = np.asarray(data["ever_liquid"], dtype=bool)
        track_solid = np.asarray(data["track_solid"], dtype=bool)
        equiaxed = np.asarray(data["equiaxed"], dtype=bool)
        columnar = np.asarray(data["operational_columnar"], dtype=bool)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    band = report["operational_topology"]["passing_band_x_um"]
    if band is None:
        band = []
    if not 0 <= int(y_index) < dominant.shape[1]:
        raise ValueError("y_index lies outside the saved domain")
    y_index = int(y_index)

    dominant_section = dominant[:, y_index, :]
    liquid_section = ever_liquid[:, y_index, :]
    solid_section = track_solid[:, y_index, :]
    equiaxed_section = equiaxed[:, y_index, :]
    columnar_section = columnar[:, y_index, :]
    orientation_rgb = _orientation_image(
        dominant_section, solid_section, liquid_section
    )
    boundaries = _boundary_segments(dominant_section, solid_section)
    lineage = _lineage_section(
        equiaxed_section, columnar_section, liquid_section
    )
    projection = _lineage_projection(
        equiaxed, columnar, track_solid, ever_liquid
    )

    _configure_style()
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white"
    )
    axes = (
        fig.add_axes((0.055, 0.18, 0.275, 0.68)),
        fig.add_axes((0.365, 0.18, 0.275, 0.68)),
        fig.add_axes((0.675, 0.18, 0.275, 0.68)),
    )
    _image(axes[0], orientation_rgb)
    section_cmap = mcolors.ListedColormap(
        (OUTSIDE_COLOR, DIFFUSE_COLOR, EQUIAXED_COLOR, COLUMNAR_COLOR)
    )
    _image(
        axes[1],
        lineage,
        cmap=section_cmap,
        norm=mcolors.BoundaryNorm(np.arange(-0.5, 4.5, 1.0), section_cmap.N),
    )
    projection_cmap = mcolors.ListedColormap(
        (
            OUTSIDE_COLOR,
            DIFFUSE_COLOR,
            EQUIAXED_COLOR,
            COLUMNAR_COLOR,
            BOTH_COLOR,
        )
    )
    _image(
        axes[2],
        projection,
        cmap=projection_cmap,
        norm=mcolors.BoundaryNorm(
            np.arange(-0.5, 5.5, 1.0), projection_cmap.N
        ),
    )
    for ax in axes[:2]:
        ax.add_collection(
            LineCollection(
                boundaries,
                colors=EDGE_COLOR,
                linewidths=0.28,
                alpha=0.95,
                rasterized=False,
            )
        )
    if len(band) == 2:
        band_start, band_stop = (float(value) for value in band)
        for x_um in (band_start, band_stop):
            axes[2].axvline(
                x_um,
                color=EDGE_COLOR,
                linewidth=0.8,
                linestyle=(0, (3.0, 2.0)),
                zorder=4,
            )
        axes[2].annotate(
            f"{band_stop - band_start:.0f} µm CET band",
            xy=((band_start + band_stop) * 0.5, 158.0),
            xytext=((band_start + band_stop) * 0.5, 158.0),
            ha="center",
            va="center",
            fontsize=6.2,
            color=EDGE_COLOR,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6, "alpha": 0.92},
        )

    labels = (
        "IPF-z orientation",
        f"Corrected lineage at y = {(y_index + 0.5) * CELL_UM:.0f} µm",
        "Corrected lineage through y",
    )
    for panel, label, ax in zip(("a", "b", "c"), labels, axes):
        ax.set_xlim(0.0, 200.0)
        ax.set_ylim(0.0, 200.0)
        ax.set_xticks((0, 50, 100, 150, 200))
        ax.set_yticks((0, 50, 100, 150, 200))
        ax.set_xlabel(r"$x$ (µm)", labelpad=2.0)
        ax.grid(False)
        ax.text(
            7.0,
            191.0,
            label,
            ha="left",
            va="top",
            fontsize=6.25,
            color=EDGE_COLOR,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.7, "alpha": 0.92},
        )
        ax.text(
            -0.13,
            1.035,
            panel,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=EDGE_COLOR,
        )
        _apply_relative_frame(ax, fig)
    axes[0].set_ylabel(r"$z$ (µm)", labelpad=2.0)
    for ax in axes[1:]:
        ax.set_yticklabels([])

    handles = (
        mpatches.Patch(
            facecolor=EQUIAXED_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.45,
            label="Equiaxed only",
        ),
        mpatches.Patch(
            facecolor=COLUMNAR_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.45,
            label="Connected columnar",
        ),
        mpatches.Patch(
            facecolor=BOTH_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.45,
            label="Both across y",
        ),
        mpatches.Patch(
            facecolor=DIFFUSE_COLOR,
            edgecolor=EDGE_COLOR,
            linewidth=0.45,
            label="Remelted, diffuse",
        ),
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.995),
        ncol=4,
        frameon=False,
        handlelength=1.15,
        columnspacing=1.2,
    )

    base = out_dir / "yang2021_radius12_operational_cet_xz"
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)
    return {
        "y_index": y_index,
        "y_um": (y_index + 0.5) * CELL_UM,
        "passing_band_x_um": band,
        "outputs": [
            str(base.with_suffix(".svg")),
            str(base.with_suffix(".pdf")),
            str(base.with_suffix(".png")),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--y-index", type=int, default=50)
    arguments = parser.parse_args()
    print(
        plot(
            arguments.input,
            arguments.report,
            arguments.out_dir,
            arguments.y_index,
        )
    )


if __name__ == "__main__":
    main()
