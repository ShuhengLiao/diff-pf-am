"""Plot one final y-z section from the normalized-overlap CET probe.

Core conclusion: the representative section is equiaxed-dominant and spans
the track width, while a substrate-connected columnar skeleton still reaches
too high for the strict CET criterion.

Figure contract:
    Archetype: image plate + quantification in the legend.
    Backend: Python/matplotlib.
    Final size: 89 x 82 mm.
    Source integrity: one unmodified x section from the saved full 3D masks.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


WIDTH_MM = 89.0
HEIGHT_MM = 82.0
OUTSIDE = 0
REMELTED_DIFFUSE = 1
COLUMNAR = 2
EQUIAXED = 3
COLORS = ("#FFFFFF", "#D9D9D9", "#B64342", "#33B5A5")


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
            "axes.edgecolor": "#272727",
            "axes.labelcolor": "#272727",
            "xtick.color": "#272727",
            "ytick.color": "#272727",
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


def _apply_relative_frame(ax, fig):
    fig.canvas.draw()
    bbox = ax.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.dpi_scale_trans.inverted()
    )
    frame_width = 0.011 * min(bbox.width, bbox.height) * 72.0
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#272727")
        spine.set_linewidth(frame_width)
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=False,
        right=False,
        width=0.72 * frame_width,
        length=2.7 * frame_width,
        color="#272727",
    )


def plot(input_path, out_dir, x_index):
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_path) as data:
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
    if not 0 <= int(x_index) < ever_liquid.shape[2]:
        raise ValueError("x_index lies outside the saved domain")
    if np.any(equiaxed & columnar):
        raise ValueError("equiaxed and columnar masks overlap")
    if np.any((equiaxed | columnar) & (~track_solid)):
        raise ValueError("lineage masks extend outside track_solid")

    section = np.zeros(ever_liquid.shape[:2], dtype=np.uint8)
    section[ever_liquid[:, :, x_index]] = REMELTED_DIFFUSE
    section[columnar[:, :, x_index]] = COLUMNAR
    section[equiaxed[:, :, x_index]] = EQUIAXED
    track = track_solid[:, :, x_index]
    track_count = int(np.count_nonzero(track))
    equiaxed_share = float(
        np.count_nonzero(equiaxed[:, :, x_index]) / max(track_count, 1)
    )
    columnar_share = float(
        np.count_nonzero(columnar[:, :, x_index]) / max(track_count, 1)
    )

    _configure_style()
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4),
        facecolor="white",
    )
    ax = fig.add_axes((0.18, 0.16, 0.76, 0.70))
    cmap = mcolors.ListedColormap(COLORS)
    norm = mcolors.BoundaryNorm(np.arange(-0.5, 4.5, 1.0), cmap.N)
    ax.imshow(
        section,
        origin="lower",
        extent=(0.0, 200.0, 0.0, 200.0),
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        aspect="equal",
        rasterized=True,
    )
    ax.set_xlim(0.0, 200.0)
    ax.set_ylim(0.0, 200.0)
    ax.set_xticks((0, 50, 100, 150, 200))
    ax.set_yticks((0, 50, 100, 150, 200))
    ax.set_xlabel(r"$y$ (µm)", labelpad=2.0)
    ax.set_ylabel(r"$z$ (µm)", labelpad=2.0)
    ax.grid(False)
    handles = (
        mpatches.Patch(
            facecolor=COLORS[EQUIAXED],
            edgecolor="#272727",
            linewidth=0.5,
            label=f"Equiaxed ({100.0 * equiaxed_share:.1f}%)",
        ),
        mpatches.Patch(
            facecolor=COLORS[COLUMNAR],
            edgecolor="#272727",
            linewidth=0.5,
            label=f"Columnar ({100.0 * columnar_share:.1f}%)",
        ),
        mpatches.Patch(
            facecolor=COLORS[REMELTED_DIFFUSE],
            edgecolor="#272727",
            linewidth=0.5,
            label="Remelted, diffuse",
        ),
    )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=2,
        frameon=False,
        handlelength=1.15,
        handleheight=0.8,
        columnspacing=1.2,
        borderaxespad=0.0,
        labelspacing=0.4,
    )
    _apply_relative_frame(ax, fig)

    base = out_dir / "yang2021_radius12_overlap_x97um_section"
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)
    return {
        "x_index": int(x_index),
        "x_um": (int(x_index) + 0.5) * 2.0,
        "track_solid_cell_count": track_count,
        "equiaxed_share": equiaxed_share,
        "columnar_share": columnar_share,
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
    parser.add_argument("--x-index", type=int, default=48)
    arguments = parser.parse_args()
    print(plot(arguments.input, arguments.out_dir, arguments.x_index))


if __name__ == "__main__":
    main()
