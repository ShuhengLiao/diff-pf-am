"""Plot columnar, equiaxed, and CET evidence from one compact-sphere run."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage


COLUMNAR_COLOR = "#4C78A8"
EQUIAXED_COLOR = "#E69F00"
BOUNDARY_COLOR = "#202020"
OTHER_COLOR = "#D9D9D9"


def _grain_boundary(dominant, solid):
    boundary = np.zeros_like(solid, dtype=bool)
    boundary[:, 1:] |= solid[:, 1:] & solid[:, :-1] & (
        dominant[:, 1:] != dominant[:, :-1]
    )
    boundary[1:, :] |= solid[1:, :] & solid[:-1, :] & (
        dominant[1:, :] != dominant[:-1, :]
    )
    return boundary


def _largest_component_crop(mask, margin=10):
    labels, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("no equiaxed component is visible in the selected slice")
    sizes = np.bincount(labels.reshape(-1))
    component = labels == (1 + np.argmax(sizes[1:]))
    z_index, x_index = np.where(component)
    return (
        slice(max(int(z_index.min()) - margin, 0), min(int(z_index.max()) + margin + 1, mask.shape[0])),
        slice(max(int(x_index.min()) - margin, 0), min(int(x_index.max()) + margin + 1, mask.shape[1])),
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in",
        top=False,
        right=False,
        color=BOUNDARY_COLOR,
        width=0.8,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(BOUNDARY_COLOR)
        spine.set_linewidth(0.88)


def _category_map(columnar, equiaxed, track_solid):
    category = np.zeros(track_solid.shape, dtype=np.uint8)
    category[track_solid] = 1
    category[columnar] = 2
    category[equiaxed] = 3
    return category


def plot(npz_path, report_path, output_base):
    npz_path = Path(npz_path)
    report_path = Path(report_path)
    output_base = Path(output_base)
    outputs = [output_base.with_suffix(suffix) for suffix in (".png", ".svg", ".pdf")]
    if any(path.exists() for path in outputs):
        raise FileExistsError(f"refusing to overwrite an existing figure at {output_base}")
    output_base.parent.mkdir(parents=True, exist_ok=True)

    fields = np.load(npz_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    spacing_z, spacing_y, spacing_x = report["grid_spacing_um_zyx"]
    phi = fields["phi"]
    ever_liquid = fields["ever_liquid"].astype(bool)
    track_solid = ever_liquid & (phi >= 0.99)
    equiaxed = fields["equiaxed"].astype(bool) & track_solid
    columnar = fields["columnar"].astype(bool) & track_solid
    dominant = fields["dominant"]

    equiaxed_by_y = np.sum(equiaxed, axis=(0, 2))
    slice_y = int(np.argmax(equiaxed_by_y))
    y_um = (slice_y + 0.5) * spacing_y
    category = _category_map(
        columnar[:, slice_y, :],
        equiaxed[:, slice_y, :],
        track_solid[:, slice_y, :],
    )
    boundary = _grain_boundary(
        dominant[:, slice_y, :], track_solid[:, slice_y, :]
    )
    crop_z, crop_x = _largest_component_crop(equiaxed[:, slice_y, :])

    nz, ny, nx = phi.shape
    x_edges = np.arange(nx + 1) * spacing_x
    z_edges = np.arange(nz + 1) * spacing_z
    x_centers = (np.arange(nx) + 0.5) * spacing_x
    category_cmap = ListedColormap(
        ["#FFFFFF", OTHER_COLOR, COLUMNAR_COLOR, EQUIAXED_COLOR]
    )

    equiaxed_count_x = np.sum(equiaxed, axis=(0, 1))
    classified_count_x = np.sum(equiaxed | columnar, axis=(0, 1))
    equiaxed_share_x = np.divide(
        equiaxed_count_x,
        classified_count_x,
        out=np.zeros_like(equiaxed_count_x, dtype=float),
        where=classified_count_x > 0,
    )
    overall_equiaxed = float(
        np.count_nonzero(equiaxed)
        / max(np.count_nonzero(equiaxed | columnar), 1)
    )

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    figure = plt.figure(figsize=(7.2, 4.8), facecolor="white")
    layout = figure.add_gridspec(
        2,
        2,
        width_ratios=(1.12, 1.0),
        height_ratios=(1.0, 0.92),
        wspace=0.34,
        hspace=0.38,
    )
    full_axis = figure.add_subplot(layout[:, 0])
    zoom_axis = figure.add_subplot(layout[0, 1])
    fraction_axis = figure.add_subplot(layout[1, 1])

    full_axis.imshow(
        category,
        origin="lower",
        interpolation="nearest",
        cmap=category_cmap,
        vmin=0,
        vmax=3,
        extent=(x_edges[0], x_edges[-1], z_edges[0], z_edges[-1]),
        aspect="equal",
    )
    full_axis.contour(
        x_centers,
        (np.arange(nz) + 0.5) * spacing_z,
        boundary.astype(float),
        levels=(0.5,),
        colors=(BOUNDARY_COLOR,),
        linewidths=0.28,
    )
    full_axis.set_xlabel(r"Scan direction, $x$ ($\mu$m)")
    full_axis.set_ylabel(r"Build direction, $z$ ($\mu$m)")
    full_axis.text(
        0.02,
        0.98,
        rf"$y={y_um:.0f}\,\mu\mathrm{{m}}$",
        transform=full_axis.transAxes,
        ha="left",
        va="top",
        color=BOUNDARY_COLOR,
    )
    full_axis.legend(
        handles=(
            Patch(facecolor=COLUMNAR_COLOR, edgecolor="none", label="Columnar"),
            Patch(facecolor=EQUIAXED_COLOR, edgecolor="none", label="Equiaxed"),
            Line2D(
                (0,),
                (0,),
                color=BOUNDARY_COLOR,
                linewidth=0.8,
                label="Grain boundary",
            ),
        ),
        loc="lower left",
        frameon=False,
        fontsize=7,
    )

    z0, z1 = crop_z.start, crop_z.stop
    x0, x1 = crop_x.start, crop_x.stop
    zoom_axis.imshow(
        category[crop_z, crop_x],
        origin="lower",
        interpolation="nearest",
        cmap=category_cmap,
        vmin=0,
        vmax=3,
        extent=(x_edges[x0], x_edges[x1], z_edges[z0], z_edges[z1]),
        aspect="equal",
    )
    zoom_axis.contour(
        x_centers[x0:x1],
        (np.arange(z0, z1) + 0.5) * spacing_z,
        boundary[crop_z, crop_x].astype(float),
        levels=(0.5,),
        colors=(BOUNDARY_COLOR,),
        linewidths=0.45,
    )
    zoom_axis.set_xlabel(r"$x$ ($\mu$m)")
    zoom_axis.set_ylabel(r"$z$ ($\mu$m)")
    fraction_axis.axhspan(0.5, 1.0, color=EQUIAXED_COLOR, alpha=0.10)
    fraction_axis.axhline(0.5, color=BOUNDARY_COLOR, linestyle=":", linewidth=1.0)
    fraction_axis.axhline(0.1, color="#777777", linestyle="--", linewidth=1.0)
    fraction_axis.plot(
        x_centers,
        equiaxed_share_x,
        color=EQUIAXED_COLOR,
        linewidth=1.8,
        label=f"Current run (overall {overall_equiaxed * 100:.1f}%)",
    )
    fraction_axis.set_xlim(x_edges[0], x_edges[-1])
    fraction_axis.set_ylim(0.0, 1.0)
    fraction_axis.set_xlabel(r"$x$ ($\mu$m)")
    fraction_axis.set_ylabel("Equiaxed share")
    fraction_axis.text(
        x_edges[-1] - 3.0,
        0.515,
        "Equiaxed-dominant",
        ha="right",
        va="bottom",
        color=BOUNDARY_COLOR,
        fontsize=7,
    )
    fraction_axis.text(
        x_edges[-1] - 3.0,
        0.115,
        "Stage E minimum",
        ha="right",
        va="bottom",
        color="#666666",
        fontsize=7,
    )
    fraction_axis.legend(loc="upper left", frameon=False, fontsize=7)

    for label, axis in zip(("a", "b", "c"), (full_axis, zoom_axis, fraction_axis)):
        _style_axis(axis)
        axis.text(
            -0.14,
            1.04,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=9,
            color=BOUNDARY_COLOR,
        )

    figure.savefig(outputs[0], dpi=600, bbox_inches="tight")
    figure.savefig(outputs[1], bbox_inches="tight")
    figure.savefig(outputs[2], bbox_inches="tight")
    plt.close(figure)

    source_data = output_base.with_name(output_base.name + "_source_data.npz")
    if source_data.exists():
        raise FileExistsError(f"refusing to overwrite {source_data}")
    np.savez_compressed(
        source_data,
        slice_y=np.asarray(slice_y, dtype=np.int32),
        y_um=np.asarray(y_um, dtype=float),
        category_xz=category,
        grain_boundary_xz=boundary,
        x_um=x_centers,
        equiaxed_share_x=equiaxed_share_x,
        overall_equiaxed_share=np.asarray(overall_equiaxed, dtype=float),
    )
    return {
        "slice_y": slice_y,
        "y_um": y_um,
        "overall_equiaxed_share": overall_equiaxed,
        "maximum_local_equiaxed_share": float(np.max(equiaxed_share_x)),
        "outputs": [str(path) for path in outputs],
        "source_data": str(source_data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(plot(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
