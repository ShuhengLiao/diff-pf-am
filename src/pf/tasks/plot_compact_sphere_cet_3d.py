"""Render columnar and equiaxed lineages from a compact-sphere 3D field."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pyvista as pv


COLUMNAR_COLOR = "#4C78A8"
EQUIAXED_COLOR = "#E69F00"
FRAME_COLOR = "#222222"


def _surface(mask, spacing_zyx):
    spacing_z, spacing_y, spacing_x = spacing_zyx
    nz, ny, nx = mask.shape
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(spacing_x, spacing_y, spacing_z),
        origin=(spacing_x / 2.0, spacing_y / 2.0, spacing_z / 2.0),
    )
    grid.point_data["mask"] = mask.astype(np.float32).reshape(-1)
    return grid.contour((0.5,), scalars="mask")


def _add_frame_axes(plotter):
    plotter.add_bounding_box(
        color=FRAME_COLOR,
        line_width=1.0,
        opacity=0.45,
        render_lines_as_tubes=False,
    )
    plotter.add_axes(
        line_width=3,
        color=FRAME_COLOR,
        x_color=FRAME_COLOR,
        y_color=FRAME_COLOR,
        z_color=FRAME_COLOR,
        xlabel="x",
        ylabel="y",
        zlabel="z",
        viewport=(0.01, 0.01, 0.15, 0.15),
    )


def render(npz_path, report_path, output_base):
    npz_path = Path(npz_path)
    report_path = Path(report_path)
    output_base = Path(output_base)
    outputs = [output_base.with_suffix(suffix) for suffix in (".png", ".svg", ".pdf")]
    if any(path.exists() for path in outputs):
        raise FileExistsError(f"refusing to overwrite an existing figure at {output_base}")
    output_base.parent.mkdir(parents=True, exist_ok=True)

    fields = np.load(npz_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    spacing_zyx = tuple(float(value) for value in report["grid_spacing_um_zyx"])
    spacing_z, spacing_y, spacing_x = spacing_zyx
    phi = fields["phi"]
    ever_liquid = fields["ever_liquid"].astype(bool)
    track_solid = ever_liquid & (phi >= 0.99)
    equiaxed = fields["equiaxed"].astype(bool) & track_solid
    columnar = fields["columnar"].astype(bool) & track_solid

    equiaxed_by_y = np.sum(equiaxed, axis=(0, 2))
    slice_y = int(np.argmax(equiaxed_by_y))
    half_width_cells = max(1, int(round(13.0 / spacing_y)))
    slab_start = max(slice_y - half_width_cells, 0)
    slab_stop = min(slice_y + half_width_cells + 1, equiaxed.shape[1])
    slab_columnar = np.zeros_like(columnar)
    slab_equiaxed = np.zeros_like(equiaxed)
    slab_columnar[:, slab_start:slab_stop, :] = columnar[:, slab_start:slab_stop, :]
    slab_equiaxed[:, slab_start:slab_stop, :] = equiaxed[:, slab_start:slab_stop, :]

    full_columnar_surface = _surface(columnar, spacing_zyx)
    full_equiaxed_surface = _surface(equiaxed, spacing_zyx)
    slab_columnar_surface = _surface(slab_columnar, spacing_zyx)
    slab_equiaxed_surface = _surface(slab_equiaxed, spacing_zyx)

    nz, ny, nx = equiaxed.shape
    plotter = pv.Plotter(
        shape=(1, 2),
        off_screen=True,
        window_size=(2400, 1180),
        border=False,
    )
    plotter.set_background("white")

    plotter.subplot(0, 0)
    plotter.add_mesh(
        full_columnar_surface,
        color=COLUMNAR_COLOR,
        opacity=0.16,
        smooth_shading=False,
        ambient=0.45,
        diffuse=0.65,
    )
    plotter.add_mesh(
        full_equiaxed_surface,
        color=EQUIAXED_COLOR,
        opacity=0.98,
        smooth_shading=False,
        ambient=0.35,
        diffuse=0.75,
        specular=0.08,
    )
    _add_frame_axes(plotter)

    plotter.subplot(0, 1)
    plotter.add_mesh(
        slab_columnar_surface,
        color=COLUMNAR_COLOR,
        opacity=0.42,
        smooth_shading=False,
        ambient=0.45,
        diffuse=0.65,
    )
    plotter.add_mesh(
        slab_equiaxed_surface,
        color=EQUIAXED_COLOR,
        opacity=1.0,
        smooth_shading=False,
        ambient=0.35,
        diffuse=0.75,
        specular=0.08,
    )
    _add_frame_axes(plotter)
    slab_y0 = slab_start * spacing_y
    slab_y1 = slab_stop * spacing_y

    camera = [
        (355.0, -380.0, 285.0),
        (100.0, 100.0, 125.0),
        (0.0, 0.0, 1.0),
    ]
    plotter.subplot(0, 0)
    plotter.camera_position = camera
    plotter.camera.zoom(1.08)
    plotter.subplot(0, 1)
    plotter.camera_position = camera
    plotter.camera.zoom(1.08)
    rendered = plotter.screenshot(return_img=True, scale=2)
    plotter.close()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(7.2, 3.55), facecolor="white")
    axis.imshow(rendered)
    axis.set_axis_off()
    figure.text(
        0.012,
        0.975,
        "a",
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=9,
        color=FRAME_COLOR,
    )
    figure.text(
        0.035,
        0.975,
        r"full $200\,\mu\mathrm{m}$ cube",
        ha="left",
        va="top",
        fontsize=8,
        color=FRAME_COLOR,
    )
    figure.text(
        0.510,
        0.975,
        "b",
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=9,
        color=FRAME_COLOR,
    )
    figure.text(
        0.533,
        0.975,
        rf"cutaway: $y={slab_y0:.0f}\mathrm{{-}}{slab_y1:.0f}\,\mu\mathrm{{m}}$",
        ha="left",
        va="top",
        fontsize=8,
        color=FRAME_COLOR,
    )
    figure.legend(
        handles=(
            Patch(facecolor=COLUMNAR_COLOR, edgecolor="none", label="Columnar"),
            Patch(facecolor=EQUIAXED_COLOR, edgecolor="none", label="Equiaxed"),
        ),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    figure.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    figure.savefig(outputs[0], dpi=600, bbox_inches="tight", pad_inches=0.01)
    figure.savefig(outputs[1], bbox_inches="tight", pad_inches=0.01)
    figure.savefig(outputs[2], bbox_inches="tight", pad_inches=0.01)
    plt.close(figure)

    return {
        "slice_y": slice_y,
        "slab_y_um": [slab_y0, slab_y1],
        "columnar_cells": int(np.count_nonzero(columnar)),
        "equiaxed_cells": int(np.count_nonzero(equiaxed)),
        "outputs": [str(path) for path in outputs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(render(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
