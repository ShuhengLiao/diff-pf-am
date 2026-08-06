"""Show hard orientation boundaries and the residual columnar topology in x-z.

Core conclusion: many orientation-resolved equiaxed regions occupy the track,
but columnar lineage remains at other y positions and therefore escapes a
single centerline x-z view.

Figure contract:
    Archetype: image plate + quantification.
    Panel a: IPF-z orientation map at the centerline x-z section.
    Panel b: equiaxed/columnar lineage on the same section with hard boundaries.
    Panel c: lineage presence projected through y; purple means that equiaxed
             and columnar cells occur at different y positions for that x-z.
    Backend: Python/matplotlib.
    Final size: 183 x 78 mm.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src.pf.orientations import build_orientation_bank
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


def _orientation_image(dominant, track_solid, ever_liquid):
    colors = np.asarray(build_orientation_bank(30, seed=1).ipf_z_colors)
    image = np.ones((*dominant.shape, 3), dtype=float)
    image[ever_liquid] = mcolors.to_rgb(DIFFUSE_COLOR)
    image[track_solid] = colors[dominant[track_solid]]
    return image


def _boundary_segments(dominant, track_solid):
    segments = []
    different_x = (
        track_solid[:, :-1]
        & track_solid[:, 1:]
        & (dominant[:, :-1] != dominant[:, 1:])
    )
    for z_index, x_index in np.argwhere(different_x):
        x_um = (x_index + 1) * CELL_UM
        segments.append(
            ((x_um, z_index * CELL_UM), (x_um, (z_index + 1) * CELL_UM))
        )
    different_z = (
        track_solid[:-1, :]
        & track_solid[1:, :]
        & (dominant[:-1, :] != dominant[1:, :])
    )
    for z_index, x_index in np.argwhere(different_z):
        z_um = (z_index + 1) * CELL_UM
        segments.append(
            ((x_index * CELL_UM, z_um), ((x_index + 1) * CELL_UM, z_um))
        )
    return segments


def _lineage_section(equiaxed, columnar, ever_liquid):
    section = np.zeros(equiaxed.shape, dtype=np.uint8)
    section[ever_liquid] = 1
    section[equiaxed] = 2
    section[columnar] = 3
    return section


def _lineage_projection(equiaxed, columnar, track_solid, ever_liquid):
    equiaxed_any = np.any(equiaxed, axis=1)
    columnar_any = np.any(columnar, axis=1)
    solid_any = np.any(track_solid, axis=1)
    projection = np.zeros(equiaxed_any.shape, dtype=np.uint8)
    projection[np.any(ever_liquid, axis=1)] = 1
    projection[equiaxed_any & ~columnar_any] = 2
    projection[columnar_any & ~equiaxed_any] = 3
    projection[equiaxed_any & columnar_any] = 4
    projection[solid_any & ~(equiaxed_any | columnar_any)] = 1
    return projection


def _connected_orientation_regions(dominant, mask, minimum_cells=4):
    structure = np.asarray(((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8)
    count = 0
    for orientation in np.unique(dominant[mask]):
        labels, _ = ndimage.label(
            mask & (dominant == orientation), structure=structure
        )
        areas = np.bincount(labels.ravel())[1:]
        count += int(np.count_nonzero(areas >= minimum_cells))
    return count


def _image(ax, array, *, cmap=None, norm=None):
    ax.imshow(
        array,
        origin="lower",
        extent=(0.0, 200.0, 0.0, 200.0),
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        aspect="equal",
        rasterized=True,
    )


def plot(input_path, out_dir, y_index):
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not 0 <= int(y_index) < 100:
        raise ValueError("y_index lies outside the saved domain")
    with np.load(input_path) as data:
        dominant = np.asarray(data["dominant"], dtype=np.int16)
        ever_liquid = np.asarray(data["ever_liquid"], dtype=bool)
        track_solid = np.asarray(data["track_solid"], dtype=bool)
        equiaxed = np.asarray(data["equiaxed"], dtype=bool)
        columnar = np.asarray(data["columnar"], dtype=bool)
    expected = (100, 100, 100)
    if not all(
        array.shape == expected
        for array in (dominant, ever_liquid, track_solid, equiaxed, columnar)
    ):
        raise ValueError("expected five 100 x 100 x 100 arrays")
    if np.any(equiaxed & columnar):
        raise ValueError("equiaxed and columnar masks overlap")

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

    labels = (
        "IPF-z orientation",
        f"Lineage at y = {(y_index + 0.5) * CELL_UM:.0f} µm",
        "Lineage through y",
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
            fontsize=6.4,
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
            label="Columnar only",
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
        columnspacing=1.25,
    )

    base = out_dir / "yang2021_radius12_orientation_lineage_xz"
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)

    equiaxed_regions = _connected_orientation_regions(
        dominant_section, equiaxed_section, minimum_cells=4
    )
    columnar_regions = _connected_orientation_regions(
        dominant_section, columnar_section, minimum_cells=4
    )
    return {
        "y_index": y_index,
        "y_um": (y_index + 0.5) * CELL_UM,
        "equiaxed_connected_orientation_regions_ge_4_cells": equiaxed_regions,
        "columnar_connected_orientation_regions_ge_4_cells": columnar_regions,
        "hard_boundary_segment_count": len(boundaries),
        "projection_both_xz_cell_count": int(np.count_nonzero(projection == 4)),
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
