"""Compare unmasked and solid-masked orientation IDs on one x-z section."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from figures.icces_figs.plot_style import apply_relative_frame_style


ORIENTATION_COLORS = (
    "#355C9A",
    "#527CB8",
    "#7699C8",
    "#9CB3D3",
    "#BFD0DF",
    "#B33A3A",
    "#CB5245",
    "#DB735A",
    "#E39478",
    "#EAB39B",
    "#8E5A9E",
    "#A979B3",
    "#C19AC7",
    "#6E8C62",
    "#8EAA78",
    "#B2BE91",
    "#B78046",
    "#CE9A63",
    "#DDB684",
    "#E8CDA8",
)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def render(input_path, output_dir):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(input_path) as arrays:
        dominant = np.asarray(arrays["dominant_orientation_id"])
        masked = np.asarray(arrays["orientation_id"])
        spacing_um = float(arrays["spacing_um"])
        y_index = int(arrays["y_index"])
    if dominant.shape != masked.shape or dominant.ndim != 2:
        raise ValueError("orientation sections must be matching two-dimensional arrays")

    nz, nx = dominant.shape
    extent = (0.0, nx * spacing_um, 0.0, nz * spacing_um)
    cmap = ListedColormap(("#FFFFFF",) + ORIENTATION_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, 21.5, 1.0), cmap.N)

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(183.0 / 25.4, 88.0 / 25.4),
        constrained_layout=True,
    )
    panel_data = (
        (dominant, r"Unmasked: $\arg\max_i\eta_i + 1$"),
        (masked, r"Solid-masked: 0 where $q<0.5$"),
    )
    image = None
    for panel_label, axis, (values, title) in zip("ab", axes, panel_data):
        image = axis.imshow(
            values,
            origin="lower",
            interpolation="nearest",
            aspect="equal",
            extent=extent,
            cmap=cmap,
            norm=norm,
        )
        axis.set_ylabel(r"$z$ (µm)")
        axis.set_title(title, pad=3.0)
        axis.text(
            0.008,
            0.94,
            panel_label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#202020",
        )
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel(r"$x$ (µm)")
    figure.suptitle(
        f"Center $x$–$z$ section at $y={(y_index + 0.5) * spacing_um:.0f}$ µm",
        fontsize=8.0,
    )
    colorbar = figure.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.08,
        pad=0.08,
        ticks=(0, 1, 5, 10, 15, 20),
        aspect=45,
    )
    colorbar.set_label("Orientation ID")
    colorbar.ax.tick_params(direction="in", width=0.6, length=2.0)
    colorbar.outline.set_linewidth(0.7)

    apply_relative_frame_style(axes)
    base = output_dir / "ss316l_orientation_id_comparison"
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    print(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.input, arguments.output_dir)


if __name__ == "__main__":
    main()
