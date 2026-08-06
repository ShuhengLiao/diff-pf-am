"""Plot a fixed-slice time sequence of one epitaxial owner entering the melt pool."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


DEFAULT_STEPS = (3500, 4000, 5000, 7000)
DEFAULT_OWNER_ID = 60267
DEFAULT_Y_INDEX = 72
DEFAULT_SPACING_UM = 2.0
DEFAULT_CROP_Z = (43, 80)
DEFAULT_CROP_X = (20, 64)

COLORS = {
    "unrecovered": "#FFFFFF",
    "other_solid": "#D9D9D9",
    "other_track_solid": "#EEEAE2",
    "liquid": "#CFE6F3",
    "mother": "#28536B",
    "descendant": "#E07A2D",
    "frame": "#202020",
    "track": "#383838",
    "liquid_front": "#2C7FB8",
}


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.edgecolor": COLORS["frame"],
            "axes.linewidth": 0.8,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _centroid(mask, crop_z, crop_x, spacing_um):
    coordinates = np.argwhere(mask[crop_z[0] : crop_z[1], crop_x[0] : crop_x[1]])
    if coordinates.size == 0:
        return None
    z_index, x_index = np.mean(coordinates, axis=0)
    return (
        (crop_x[0] + x_index + 0.5) * spacing_um,
        (crop_z[0] + z_index + 0.5) * spacing_um,
    )


def plot(
    input_npz,
    output_dir,
    *,
    owner_id=DEFAULT_OWNER_ID,
    y_index=DEFAULT_Y_INDEX,
    steps=DEFAULT_STEPS,
    spacing_um=DEFAULT_SPACING_UM,
):
    input_npz = Path(input_npz)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_npz) as data:
        frame_steps = np.asarray(data["frame_steps"], dtype=np.int32)
        owners = np.asarray(data["owner"], dtype=np.int32)
        solid = np.asarray(data["solid"], dtype=bool)
        fully_liquid = np.asarray(data["fully_liquid"], dtype=bool)
        zeta_liquid = np.asarray(data["zeta_liquid"], dtype=bool)

    if owners.ndim != 4 or owners.shape[1:] != solid.shape[1:]:
        raise ValueError("owner and solid frames must be matching 3D time series")
    if not 0 <= int(y_index) < owners.shape[2]:
        raise ValueError("y_index is outside the stored domain")
    frame_index = {int(step): index for index, step in enumerate(frame_steps)}
    missing = [int(step) for step in steps if int(step) not in frame_index]
    if missing:
        raise ValueError(f"requested frames are absent: {missing}")

    crop_z = DEFAULT_CROP_Z
    crop_x = DEFAULT_CROP_X
    final_track = fully_liquid[-1, :, y_index, :]
    source_rows = []
    for index, step in enumerate(frame_steps):
        same_owner = (owners[index, :, y_index, :] == int(owner_id)) & solid[
            index, :, y_index, :
        ]
        source_rows.append(
            {
                "step": int(step),
                "time_us": float(step * 0.2),
                "owner_id": int(owner_id),
                "y_um": float(y_index * spacing_um),
                "mother_side_cells": int(np.count_nonzero(same_owner & ~final_track)),
                "remelted_descendant_cells": int(
                    np.count_nonzero(same_owner & final_track)
                ),
                "current_liquid_cells": int(
                    np.count_nonzero(zeta_liquid[index, :, y_index, :])
                ),
            }
        )
    if source_rows[-1]["remelted_descendant_cells"] == 0:
        raise RuntimeError("selected owner has no final descendants in the fixed slice")

    _configure_style()
    figure = plt.figure(figsize=(7.2, 4.55), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        len(steps),
        height_ratios=(2.7, 1.0),
        left=0.075,
        right=0.985,
        bottom=0.13,
        top=0.86,
        wspace=0.08,
        hspace=0.34,
    )
    image_axes = [figure.add_subplot(grid[0, column]) for column in range(len(steps))]
    count_axis = figure.add_subplot(grid[1, :])
    cmap = ListedColormap(
        [
            COLORS["unrecovered"],
            COLORS["other_solid"],
            COLORS["other_track_solid"],
            COLORS["liquid"],
            COLORS["mother"],
            COLORS["descendant"],
        ]
    )
    extent = (
        crop_x[0] * spacing_um,
        crop_x[1] * spacing_um,
        crop_z[0] * spacing_um,
        crop_z[1] * spacing_um,
    )
    panel_letters = "abcd"
    for panel, (axis, step) in enumerate(zip(image_axes, steps)):
        index = frame_index[int(step)]
        owner_slice = owners[index, :, y_index, :]
        solid_slice = solid[index, :, y_index, :]
        liquid_slice = zeta_liquid[index, :, y_index, :]
        same_owner = (owner_slice == int(owner_id)) & solid_slice
        categories = np.zeros(owner_slice.shape, dtype=np.uint8)
        categories[solid_slice] = 1
        categories[solid_slice & final_track] = 2
        categories[liquid_slice] = 3
        categories[same_owner & ~final_track] = 4
        categories[same_owner & final_track] = 5
        axis.imshow(
            categories[crop_z[0] : crop_z[1], crop_x[0] : crop_x[1]],
            cmap=cmap,
            vmin=-0.5,
            vmax=5.5,
            interpolation="nearest",
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        track_crop = final_track[crop_z[0] : crop_z[1], crop_x[0] : crop_x[1]]
        axis.contour(
            track_crop,
            levels=(0.5,),
            colors=(COLORS["track"],),
            linewidths=0.75,
            linestyles="--",
            origin="lower",
            extent=extent,
        )
        liquid_crop = liquid_slice[crop_z[0] : crop_z[1], crop_x[0] : crop_x[1]]
        if np.any(liquid_crop) and np.any(~liquid_crop):
            axis.contour(
                liquid_crop,
                levels=(0.5,),
                colors=(COLORS["liquid_front"],),
                linewidths=0.9,
                origin="lower",
                extent=extent,
            )
        axis.text(
            0.04,
            0.95,
            f"{panel_letters[panel]}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=COLORS["frame"],
        )
        axis.text(
            0.96,
            0.95,
            f"{step * 0.2:.0f} µs",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=7.0,
            color=COLORS["frame"],
        )
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_xlabel(r"$x$ (µm)")
        if panel == 0:
            axis.set_ylabel(r"$z$ (µm)")
        else:
            axis.set_yticklabels([])

        if panel == 0:
            mother_point = _centroid(same_owner & ~final_track, crop_z, crop_x, spacing_um)
            descendant_point = _centroid(
                same_owner & final_track, crop_z, crop_x, spacing_um
            )
            if mother_point is not None:
                axis.annotate(
                    "Mother",
                    xy=mother_point,
                    xytext=(extent[0] + 4.0, extent[3] - 10.0),
                    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": COLORS["frame"]},
                    fontsize=6.5,
                    color=COLORS["frame"],
                )
            if descendant_point is not None:
                axis.annotate(
                    "First descendants",
                    xy=descendant_point,
                    xytext=(extent[0] + 24.0, extent[2] + 8.0),
                    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": COLORS["frame"]},
                    fontsize=6.5,
                    color=COLORS["frame"],
                )

    handles = [
        Patch(facecolor=COLORS["mother"], label="Mother side, owner 60267"),
        Patch(facecolor=COLORS["descendant"], label="Remelted descendants, same owner"),
        Patch(facecolor=COLORS["liquid"], label="Current liquid"),
        mpl.lines.Line2D(
            [],
            [],
            color=COLORS["track"],
            linestyle="--",
            linewidth=0.8,
            label="Fully remelted boundary",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.98),
        ncol=4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.3,
    )

    times = np.asarray([row["time_us"] for row in source_rows])
    descendants = np.asarray([row["remelted_descendant_cells"] for row in source_rows])
    count_axis.plot(
        times,
        descendants,
        color=COLORS["descendant"],
        linewidth=1.8,
    )
    selected_indices = [frame_index[int(step)] for step in steps]
    count_axis.scatter(
        times[selected_indices],
        descendants[selected_indices],
        s=24,
        color=COLORS["descendant"],
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    for letter, index in zip(panel_letters, selected_indices):
        count_axis.annotate(
            letter,
            (times[index], descendants[index]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.0,
            fontweight="bold",
        )
    count_axis.set_xlabel("Time (µs)")
    count_axis.set_ylabel("Same-owner cells")
    count_axis.set_xlim(0.0, float(np.max(times)))
    count_axis.set_ylim(0.0, max(1.0, 1.08 * float(np.max(descendants))))
    count_axis.grid(False)

    apply_relative_frame_style([*image_axes, count_axis])
    stem = output_dir / "clean_algebraic_owner_propagation"
    figure.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    _write_csv(output_dir / "clean_algebraic_owner_propagation_source.csv", source_rows)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--owner-id", type=int, default=DEFAULT_OWNER_ID)
    parser.add_argument("--y-index", type=int, default=DEFAULT_Y_INDEX)
    arguments = parser.parse_args()
    plot(
        arguments.input_npz,
        arguments.output_dir,
        owner_id=arguments.owner_id,
        y_index=arguments.y_index,
    )


if __name__ == "__main__":
    main()
