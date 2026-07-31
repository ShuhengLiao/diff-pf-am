"""Plot sixteen target x-z slices as a local 4-by-4 IPF image plate."""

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
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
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


def draw(data_path, output_stem):
    _set_style()
    data = np.load(data_path)
    orientation_ids = np.asarray(data["orientation_ids"])
    y_indices = np.asarray(data["y_indices"])
    if orientation_ids.shape[0] != 16:
        raise ValueError(
            f"expected 16 target slices, got {orientation_ids.shape[0]}"
        )
    colors = _ipf_z_colors(data["quaternions"])

    figure, axes = plt.subplots(
        4,
        4,
        figsize=(7.2, 4.75),
        constrained_layout=True,
    )
    for index, (axis, y_index) in enumerate(
        zip(axes.flat, y_indices)
    ):
        axis.imshow(
            colors[orientation_ids[index]],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        axis.text(
            0.035,
            0.93,
            f"$y={int(y_index)}$",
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
        row, column = divmod(index, 4)
        if row == 3:
            axis.set_xlabel("$x$")
        if column == 0:
            axis.set_ylabel("$z$")
        _frame(axis)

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
    parser.add_argument("data_path", type=Path)
    parser.add_argument("output_stem", type=Path)
    options = parser.parse_args()
    draw(options.data_path, options.output_stem)
    print(options.output_stem.resolve())


if __name__ == "__main__":
    main()
