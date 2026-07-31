"""Plot actual target sections for the three orthogonal plane families."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from orix import plot
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d


DARK = "#17191C"


def _set_style():
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_name = next(
        name
        for name in ("Arial", "Helvetica", "DejaVu Sans")
        if name in available_fonts
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_name,
            "mathtext.it": f"{font_name}:italic",
            "mathtext.bf": f"{font_name}:bold",
            "mathtext.fallback": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.linewidth": 1.1,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _ipf_z_colors(quaternions):
    orientations = Orientation(np.asarray(quaternions))
    color_key = plot.IPFColorKeyTSL(
        symmetry.Oh,
        Vector3d((0.0, 0.0, 1.0)),
    )
    return np.asarray(color_key.orientation2color(orientations))


def _frame(axis):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)
        spine.set_color(DARK)
    axis.tick_params(
        bottom=False,
        left=False,
        top=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )


def _save(figure, output_stem):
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


def _draw_montage(
    images,
    indices,
    colors,
    index_symbol,
    horizontal_symbol,
    vertical_symbol,
    rows,
    columns,
    figsize,
    output_stem,
):
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=figsize,
        constrained_layout=True,
        squeeze=False,
    )
    for panel, axis in enumerate(axes.flat):
        if panel >= len(indices):
            axis.set_visible(False)
            continue
        axis.imshow(
            colors[images[panel]],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        axis.text(
            0.035,
            0.93,
            f"${index_symbol}={int(indices[panel])}$",
            transform=axis.transAxes,
            ha="left",
            va="top",
            color=DARK,
            fontsize=8,
            fontweight="bold",
            bbox={
                "boxstyle": "square,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )
        row, column = divmod(panel, columns)
        if row == rows - 1:
            axis.set_xlabel(f"${horizontal_symbol}$")
        if column == 0:
            axis.set_ylabel(f"${vertical_symbol}$")
        _frame(axis)
    _save(figure, output_stem)


def draw(data_path, output_directory):
    _set_style()
    data = np.load(data_path)
    orientation_ids = np.asarray(data["orientation_ids"])
    colors = _ipf_z_colors(data["quaternions"])
    z_start, z_stop, x_start, x_stop = map(int, data["roi_zx"])

    y_indices = np.asarray(data["xz_display_y_indices"], dtype=np.int32)
    x_indices = np.asarray(data["yz_descriptor_x_indices"], dtype=np.int32)
    z_indices = np.asarray(data["xy_descriptor_z_indices"], dtype=np.int32)
    output_directory = Path(output_directory)

    xz_images = np.stack(
        [
            orientation_ids[z_start:z_stop, y_index, x_start:x_stop]
            for y_index in y_indices
        ]
    )
    _draw_montage(
        xz_images,
        y_indices,
        colors,
        "y",
        "x",
        "z",
        4,
        4,
        (7.2, 4.75),
        output_directory / "target_xz_16_slices",
    )

    yz_images = np.stack(
        [
            orientation_ids[z_start:z_stop, :, x_index]
            for x_index in x_indices
        ]
    )
    _draw_montage(
        yz_images,
        x_indices,
        colors,
        "x",
        "y",
        "z",
        4,
        4,
        (7.2, 5.8),
        output_directory / "target_yz_16_slices",
    )

    xy_images = np.stack(
        [
            orientation_ids[z_index, :, x_start:x_stop]
            for z_index in z_indices
        ]
    )
    _draw_montage(
        xy_images,
        z_indices,
        colors,
        "z",
        "x",
        "y",
        3,
        4,
        (7.2, 3.9),
        output_directory / "target_xy_12_slices",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path)
    parser.add_argument("output_directory", type=Path)
    options = parser.parse_args()
    draw(options.data_path, options.output_directory)
    print(options.output_directory.resolve())


if __name__ == "__main__":
    main()
