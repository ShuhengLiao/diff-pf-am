"""Render the independent Yang2021 CET owner-history probe in 3D."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.ambbench_case0 import DT, L
from src.pf.nucleation.grain_ids import stable_seed_rgb


FPS = 10
FRAME_SIZE_IN = (8.0, 4.5)
FRAME_DPI = 300
CUTAWAY_Y_FRACTION = 0.5
SURFACE_STRUCTURE = ndimage.generate_binary_structure(3, 1)
LIQUID_COLOR = "#9ed9e8"
EPITAXIAL_COLOR = "#9a5757"
FAILED_COLOR = "#e8902f"
EDGE_COLOR = "#252525"


def _configure_plotting():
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
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _surface_coordinates(mask, max_points):
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return np.empty((0, 3), dtype=np.int32)
    eroded = ndimage.binary_erosion(mask, structure=SURFACE_STRUCTURE)
    coordinates = np.argwhere(mask & ~eroded)
    if coordinates.shape[0] > max_points:
        indices = np.linspace(
            0, coordinates.shape[0] - 1, max_points, dtype=np.int64
        )
        coordinates = coordinates[indices]
    return coordinates


def _physical_xyz(coordinates, shape):
    if not coordinates.size:
        return np.empty((0, 3), dtype=np.float64)
    scale_zyx = L * 1000.0 / np.asarray(shape, dtype=np.float64)
    physical_zyx = (coordinates + 0.5) * scale_zyx
    return physical_zyx[:, (2, 1, 0)]


def _cutaway(mask):
    mask = np.asarray(mask, dtype=bool).copy()
    y_stop = int(np.ceil(mask.shape[1] * CUTAWAY_Y_FRACTION))
    mask[:, y_stop:, :] = False
    return mask


def _draw_box(axis, extent_um, cutaway_y_um):
    low, high = 0.0, extent_um
    vertices = {
        (x, y, z): (x, y, z)
        for x in (low, high)
        for y in (low, high)
        for z in (low, high)
    }
    for start in vertices:
        for dimension in range(3):
            end = list(start)
            end[dimension] = high if start[dimension] == low else low
            end = tuple(end)
            if start < end:
                axis.plot(
                    (start[0], end[0]),
                    (start[1], end[1]),
                    (start[2], end[2]),
                    color=EDGE_COLOR,
                    linewidth=0.75,
                    alpha=0.72,
                    zorder=0,
                )
    for x0, x1, z0, z1 in (
        (low, high, low, low),
        (low, high, high, high),
        (low, low, low, high),
        (high, high, low, high),
    ):
        axis.plot(
            (x0, x1),
            (cutaway_y_um, cutaway_y_um),
            (z0, z1),
            color="#555555",
            linewidth=0.7,
            linestyle="--",
            alpha=0.65,
            zorder=0,
        )


def _scatter_mask(
    axis,
    mask,
    shape,
    *,
    color,
    max_points,
    size,
    alpha,
    colors=None,
):
    coordinates = _surface_coordinates(_cutaway(mask), max_points)
    xyz = _physical_xyz(coordinates, shape)
    if not xyz.size:
        return 0
    point_colors = color
    if colors is not None:
        point_colors = colors[tuple(coordinates.T)]
    axis.scatter(
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        c=point_colors,
        s=size,
        alpha=alpha,
        marker="s",
        linewidths=0.0,
        depthshade=False,
        rasterized=True,
    )
    return int(coordinates.shape[0])


def _frame_figure(data, frame_index, *, figure_size=FRAME_SIZE_IN):
    shape = data["solid"].shape[1:]
    step = int(data["frame_steps"][frame_index])
    solid = data["solid"][frame_index].astype(bool)
    liquid = data["liquid"][frame_index].astype(bool)
    ever_liquid = data["ever_liquid"][frame_index].astype(bool)
    descendant = data["descendant"][frame_index].astype(bool)
    qualified = data["qualified_descendant"][frame_index].astype(bool)
    owner_id = data["owner_id"][frame_index].astype(np.int32)

    track_liquid = liquid & ever_liquid
    epitaxial = solid & ever_liquid & ~descendant
    failed = descendant & ~qualified
    owner_colors = stable_seed_rgb(owner_id).astype(np.float32) / 255.0

    figure = plt.figure(figsize=figure_size, facecolor="white")
    axis = figure.add_subplot(111, projection="3d", proj_type="ortho")
    axis.set_facecolor("white")
    extent_um = L * 1000.0
    cutaway_y_um = extent_um * CUTAWAY_Y_FRACTION

    rendered_counts = {
        "liquid": _scatter_mask(
            axis,
            track_liquid,
            shape,
            color=LIQUID_COLOR,
            max_points=6500,
            size=3.0,
            alpha=0.20,
        ),
        "epitaxial": _scatter_mask(
            axis,
            epitaxial,
            shape,
            color=EPITAXIAL_COLOR,
            max_points=6500,
            size=3.2,
            alpha=0.34,
        ),
        "history_gate_failed": _scatter_mask(
            axis,
            failed,
            shape,
            color=FAILED_COLOR,
            max_points=7500,
            size=4.0,
            alpha=0.80,
        ),
        "qualified_owner": _scatter_mask(
            axis,
            qualified,
            shape,
            color="#178f96",
            max_points=11000,
            size=4.2,
            alpha=0.96,
            colors=owner_colors,
        ),
    }
    _draw_box(axis, extent_um, cutaway_y_um)

    axis.set_xlim(0.0, extent_um)
    axis.set_ylim(0.0, extent_um)
    axis.set_zlim(0.0, extent_um)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    axis.view_init(elev=24.0, azim=-56.0, roll=0.0)
    axis.set_xlabel(r"$x$ (µm)", labelpad=8)
    axis.set_ylabel(r"$y$ (µm)", labelpad=8)
    axis.set_zlabel(r"$z$ (µm)", labelpad=8)
    axis.set_xticks((0.0, 100.0, 200.0))
    axis.set_yticks((0.0, 100.0, 200.0))
    axis.set_zticks((0.0, 100.0, 200.0))
    axis.grid(False)
    for pane_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
        pane_axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        pane_axis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
    axis.tick_params(colors=EDGE_COLOR, width=0.9, length=3.0, pad=1.5)

    qualified_count = int(np.count_nonzero(qualified))
    failed_count = int(np.count_nonzero(failed))
    owner_count = int(np.unique(owner_id[owner_id > 0]).size)
    figure.text(
        0.035,
        0.955,
        f"t = {step * DT * 1e6:.0f} µs    step = {step}",
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=EDGE_COLOR,
    )
    figure.text(
        0.965,
        0.955,
        (
            f"Qualified cells: {qualified_count:,}    "
            f"Gate-failed cells: {failed_count:,}    "
            f"Owners: {owner_count}"
        ),
        ha="right",
        va="top",
        fontsize=10,
        color=EDGE_COLOR,
    )
    figure.text(
        0.035,
        0.895,
        f"3D cutaway: 0 ≤ y ≤ {cutaway_y_um:.0f} µm",
        ha="left",
        va="top",
        fontsize=10,
        color=EDGE_COLOR,
    )
    handles = (
        Patch(
            facecolor=LIQUID_COLOR,
            edgecolor="#5f9ead",
            alpha=0.45,
            label="Liquid (ζ < 0.5)",
        ),
        Patch(
            facecolor=EPITAXIAL_COLOR,
            edgecolor="#633a3a",
            alpha=0.55,
            label="Epitaxial / other solid",
        ),
        Line2D(
            (0,),
            (0,),
            marker="s",
            markersize=7,
            markerfacecolor="#249b92",
            markeredgecolor="#334f76",
            linestyle="none",
            label="Qualified nucleus owners",
        ),
        Patch(
            facecolor=FAILED_COLOR,
            edgecolor="#9b5b19",
            label="Nucleated; history gate failed",
        ),
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor=EDGE_COLOR,
        framealpha=1.0,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.14, top=0.90)
    return figure, rendered_counts


def _encode_video(frames_dir, animation_dir, fps):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the animation")
    pattern = str(frames_dir / "frame_%04d.png")
    mp4_path = animation_dir / "seed00_cet_3d_owner_history.mp4"
    webm_path = animation_dir / "seed00_cet_3d_owner_history.webm"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "28",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(webm_path),
        ],
        check=True,
    )
    return mp4_path, webm_path


def render(input_dir, fps=FPS):
    _configure_plotting()
    input_dir = Path(input_dir)
    numpy_path = input_dir / "numpy" / "seed00_cet_3d_frames.npz"
    animation_dir = input_dir / "animations"
    frames_dir = animation_dir / "owner_history_frames"
    figures_dir = input_dir / "figures"
    reports_dir = input_dir / "reports"
    for directory in (animation_dir, frames_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    existing_frames = tuple(frames_dir.glob("frame_*.png"))
    if existing_frames:
        raise FileExistsError(f"refusing to overwrite frames in {frames_dir}")

    with np.load(numpy_path) as archive:
        data = {name: np.asarray(archive[name]) for name in archive.files}
    required = {
        "frame_steps",
        "solid",
        "liquid",
        "ever_liquid",
        "descendant",
        "owner_id",
        "qualified_descendant",
    }
    missing = required - data.keys()
    if missing:
        raise KeyError(f"missing animation arrays: {sorted(missing)}")
    frame_count = int(data["frame_steps"].size)
    if any(data[name].shape[0] != frame_count for name in required - {"frame_steps"}):
        raise ValueError("animation arrays have inconsistent frame counts")

    rendered_rows = []
    for frame_index in range(frame_count):
        figure, rendered_counts = _frame_figure(data, frame_index)
        frame_path = frames_dir / f"frame_{frame_index:04d}.png"
        figure.savefig(
            frame_path,
            dpi=FRAME_DPI,
            facecolor="white",
            bbox_inches=None,
        )
        plt.close(figure)
        rendered_rows.append(
            {
                "frame": frame_index,
                "step": int(data["frame_steps"][frame_index]),
                "rendered_surface_points": rendered_counts,
            }
        )
        print(
            json.dumps(
                {
                    "rendered_frame": frame_index + 1,
                    "frame_count": frame_count,
                    "step": int(data["frame_steps"][frame_index]),
                }
            ),
            flush=True,
        )

    mp4_path, webm_path = _encode_video(frames_dir, animation_dir, fps)
    key_frame_indices = {
        "growth": int(np.argmin(np.abs(data["frame_steps"] - 5000))),
        "final": frame_count - 1,
    }
    static_paths = {}
    for label, frame_index in key_frame_indices.items():
        figure, _ = _frame_figure(
            data, frame_index, figure_size=(7.2, 4.6)
        )
        base = figures_dir / f"seed00_cet_3d_owner_{label}"
        paths = {
            "png": base.with_suffix(".png"),
            "pdf": base.with_suffix(".pdf"),
            "svg": base.with_suffix(".svg"),
        }
        figure.savefig(paths["png"], dpi=600, facecolor="white")
        figure.savefig(paths["pdf"], facecolor="white")
        figure.savefig(paths["svg"], facecolor="white")
        plt.close(figure)
        static_paths[label] = {key: str(value) for key, value in paths.items()}

    report = {
        "task": "3D CET pre-event history and unique-owner animation",
        "input": str(numpy_path),
        "frame_count": frame_count,
        "fps": int(fps),
        "cutaway_y_fraction": CUTAWAY_Y_FRACTION,
        "cutaway_is_visual_only": True,
        "all_displayed_counts_are_full_volume": True,
        "surface_point_sampling_is_visual_only": True,
        "qualified_definition": "pre-owner-event min(q)<0.1 and min(zeta)<0.05",
        "mp4": str(mp4_path),
        "webm": str(webm_path),
        "static": static_paths,
        "frames": rendered_rows,
    }
    report_path = reports_dir / "seed00_cet_3d_animation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--fps", type=int, default=FPS)
    args = parser.parse_args()
    render(args.input_dir, fps=args.fps)


if __name__ == "__main__":
    main()
