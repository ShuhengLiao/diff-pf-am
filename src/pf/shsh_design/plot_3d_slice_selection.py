"""Visualize the selected xz, yz, and xy section families."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from src.pf.shsh_design import config
from src.pf.shsh_design.descriptors_3d import make_slice_indices


COLORS = {
    "xz": "#0072B2",
    "yz": "#D55E00",
    "xy": "#009E73",
}


def _set_style():
    mpl.rcParams.update(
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
            "font.size": 11,
            "axes.labelsize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _cuboid_edges(x_bounds, y_bounds, z_bounds):
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    z0, z1 = z_bounds
    corners = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    )
    pairs = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    return [(corners[start], corners[stop]) for start, stop in pairs]


def _plane_vertices(plane, position, roi):
    z_start, z_stop, x_start, x_stop = roi
    if plane == "xz":
        return [
            (x_start, position, z_start),
            (x_stop, position, z_start),
            (x_stop, position, z_stop),
            (x_start, position, z_stop),
        ]
    if plane == "yz":
        return [
            (position, 0, z_start),
            (position, config.NY, z_start),
            (position, config.NY, z_stop),
            (position, 0, z_stop),
        ]
    if plane == "xy":
        return [
            (x_start, 0, position),
            (x_stop, 0, position),
            (x_stop, config.NY, position),
            (x_start, config.NY, position),
        ]
    raise ValueError(f"unknown plane {plane!r}")


def _global_positions(plane, local_indices, roi):
    z_start, _, x_start, _ = roi
    if plane == "xz":
        return np.asarray(local_indices)
    if plane == "yz":
        return x_start + np.asarray(local_indices)
    if plane == "xy":
        return z_start + np.asarray(local_indices)
    raise ValueError(f"unknown plane {plane!r}")


def _draw_selection_markers(
    axis,
    plane,
    full_positions,
    diagnostic_positions,
    roi,
    color,
):
    z_start, _, _, x_stop = roi
    if plane == "xz":
        full_xyz = (np.full_like(full_positions, x_stop), full_positions, z_start)
        diagnostic_xyz = (
            np.full_like(diagnostic_positions, x_stop),
            diagnostic_positions,
            z_start,
        )
    elif plane == "yz":
        full_xyz = (full_positions, np.full_like(full_positions, config.NY), z_start)
        diagnostic_xyz = (
            diagnostic_positions,
            np.full_like(diagnostic_positions, config.NY),
            z_start,
        )
    else:
        full_xyz = (
            np.zeros_like(full_positions),
            np.zeros_like(full_positions),
            full_positions,
        )
        diagnostic_xyz = (
            np.zeros_like(diagnostic_positions),
            np.zeros_like(diagnostic_positions),
            diagnostic_positions,
        )
    axis.scatter(
        *full_xyz,
        color="#B8B8B8",
        s=16,
        depthshade=False,
    )
    axis.scatter(
        *diagnostic_xyz,
        color=color,
        edgecolor="#111111",
        linewidth=0.25,
        s=30,
        depthshade=False,
    )


def _save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_plane_selection(plane, roi, output_stem):
    _set_style()
    shape = (
        config.NZ,
        config.NY,
        config.NX,
        config.NUM_ORIENTATIONS,
    )
    diagnostic = make_slice_indices(shape, roi, full=False)
    full = make_slice_indices(shape, roi, full=True)
    diagnostic_positions = _global_positions(
        plane,
        getattr(diagnostic, plane),
        roi,
    )
    full_positions = _global_positions(
        plane,
        getattr(full, plane),
        roi,
    )
    representative = diagnostic_positions[len(diagnostic_positions) // 2]
    color = COLORS[plane]

    fig = plt.figure(figsize=(7.2, 4.8), constrained_layout=True)
    axis = fig.add_subplot(111, projection="3d")
    for start, stop in _cuboid_edges(
        (0, config.NX),
        (0, config.NY),
        (0, config.NZ),
    ):
        axis.plot(
            [start[0], stop[0]],
            [start[1], stop[1]],
            [start[2], stop[2]],
            color="#9A9A9A",
            linewidth=1.0,
        )
    for start, stop in _cuboid_edges(
        (roi[2], roi[3]),
        (0, config.NY),
        (roi[0], roi[1]),
    ):
        axis.plot(
            [start[0], stop[0]],
            [start[1], stop[1]],
            [start[2], stop[2]],
            color="#111111",
            linewidth=1.5,
        )

    polygon = Poly3DCollection(
        [_plane_vertices(plane, representative, roi)],
        facecolor=color,
        edgecolor=color,
        linewidth=1.6,
        alpha=0.35,
    )
    axis.add_collection3d(polygon)
    _draw_selection_markers(
        axis,
        plane,
        full_positions,
        diagnostic_positions,
        roi,
        color,
    )

    plane_label = {
        "xz": "$x$-$z$ sections",
        "yz": "$y$-$z$ sections",
        "xy": "$x$-$y$ sections",
    }[plane]
    axis.text2D(
        0.03,
        0.95,
        plane_label,
        transform=axis.transAxes,
        fontsize=15,
        fontweight="bold",
        color="#111111",
    )
    axis.set_xlabel("$x$ cell", labelpad=8)
    axis.set_ylabel("$y$ cell", labelpad=8)
    axis.set_zlabel("$z$ cell", labelpad=8)
    axis.set_xlim(0, config.NX)
    axis.set_ylim(0, config.NY)
    axis.set_zlim(0, config.NZ)
    axis.set_xticks((0, 48, 96))
    axis.set_yticks((0, 16, 32))
    axis.set_zticks((0, 3, 12, 24))
    axis.set_box_aspect((config.NX, config.NY, config.NZ))
    axis.view_init(elev=24, azim=-58)
    axis.grid(False)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="#B8B8B8",
            markeredgecolor="#B8B8B8",
            markersize=5,
            label=f"Formal: {len(full_positions)}",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor=color,
            markeredgecolor="#111111",
            markersize=6,
            label=f"Diagnostic: {len(diagnostic_positions)}",
        ),
        Line2D(
            [],
            [],
            color=color,
            linewidth=5,
            alpha=0.55,
            label=f"Shown: {int(representative)}",
        ),
    ]
    axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.91),
    )
    _save(fig, output_stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    roi = (3, 24, 0, 96)
    for plane in ("xz", "yz", "xy"):
        plot_plane_selection(
            plane,
            roi,
            options.output_dir / f"{plane}_slice_selection",
        )
        print(
            (options.output_dir / f"{plane}_slice_selection.png").resolve()
        )


if __name__ == "__main__":
    main()
