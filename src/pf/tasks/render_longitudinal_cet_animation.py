"""Render a longitudinal IPF section showing inherited and nucleated growth."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.gaussian_nucleation.ambbench_case0 import DT, L
from src.pf.nucleation.grain_ids import (
    BACKGROUND_ID,
    FIRST_MERGED_GROUP_ID,
    initialize_lineage_tracking,
    update_lineage_ids,
)
from src.pf.orientations import build_orientation_bank


FPS = 12
FRAME_DPI = 300
FIGURE_SIZE = (7.2, 3.6)
LIQUID_RGB = np.asarray([0.88, 0.95, 0.97])
NEW_COLOR = "#c43c70"
INTERFACE_COLOR = "#087e8b"
INHERITED_COLOR = "#526d8c"
OUTSIDE_COLOR = "#ffffff"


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
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _orientation_boundary(orientation, solid):
    boundary = np.zeros(orientation.shape, dtype=bool)
    horizontal = (
        solid[:, 1:]
        & solid[:, :-1]
        & (orientation[:, 1:] != orientation[:, :-1])
    )
    vertical = (
        solid[1:, :]
        & solid[:-1, :]
        & (orientation[1:, :] != orientation[:-1, :])
    )
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    return boundary


def _ipf_image(orientation, solid, colors):
    image = np.asarray(colors[orientation], dtype=np.float32).copy()
    image[~solid] = LIQUID_RGB
    image[_orientation_boundary(orientation, solid)] *= 0.18
    return image


def _origin_classes(owner, solid, ever_liquid):
    new_lineage = solid & (
        (owner > 0) | (owner <= FIRST_MERGED_GROUP_ID)
    )
    inherited = solid & (owner == BACKGROUND_ID)
    classes = np.zeros(owner.shape, dtype=np.uint8)
    classes[ever_liquid] = 1
    classes[ever_liquid & inherited] = 2
    classes[ever_liquid & new_lineage] = 3
    return classes, new_lineage


def _add_binary_contour(axis, mask, color, width):
    if np.any(mask) and np.any(~mask):
        axis.contour(
            mask.astype(np.float32),
            levels=(0.5,),
            colors=(color,),
            linewidths=(width,),
            origin="lower",
            extent=(0.0, L * 1000.0, 0.0, L * 1000.0),
        )


def _draw_frame(
    orientation,
    solid,
    owner,
    ever_liquid,
    colors,
    frame_step,
    section_y_um,
):
    _configure_plotting()
    extent_um = (0.0, L * 1000.0, 0.0, L * 1000.0)
    classes, new_lineage = _origin_classes(
        owner, solid, ever_liquid
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        sharex=True,
        sharey=True,
    )
    axes[0].imshow(
        _ipf_image(orientation, solid, colors),
        origin="lower",
        interpolation="nearest",
        extent=extent_um,
    )
    _add_binary_contour(
        axes[0], solid, INTERFACE_COLOR, width=1.5
    )
    _add_binary_contour(
        axes[0], new_lineage, NEW_COLOR, width=1.6
    )
    class_cmap = ListedColormap(
        (
            OUTSIDE_COLOR,
            mpl.colors.to_hex(LIQUID_RGB),
            INHERITED_COLOR,
            NEW_COLOR,
        )
    )
    axes[1].imshow(
        classes,
        origin="lower",
        interpolation="nearest",
        extent=extent_um,
        cmap=class_cmap,
        vmin=-0.5,
        vmax=3.5,
    )
    figure.legend(
        handles=(
            Line2D(
                (0,),
                (0,),
                color=INTERFACE_COLOR,
                linewidth=2.0,
                label="Solid–liquid interface",
            ),
            Line2D(
                (0,),
                (0,),
                color=NEW_COLOR,
                linewidth=2.0,
                label="Nucleated outline",
            ),
            Patch(
                facecolor=INHERITED_COLOR,
                label="Inherited / epitaxial",
            ),
            Patch(facecolor=NEW_COLOR, label="Nucleated lineage"),
            Patch(
                facecolor=mpl.colors.to_hex(LIQUID_RGB),
                edgecolor="#8aa8b0",
                label="Liquid",
            ),
            Patch(
                facecolor=OUTSIDE_COLOR,
                edgecolor="#888888",
                label="Outside melt history",
            ),
        ),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#333333",
    )

    for panel, axis in zip(("a", "b"), axes):
        axis.set_xlim(extent_um[:2])
        axis.set_ylim(extent_um[2:])
        axis.set_xlabel(r"$x$ (µm)")
        axis.text(
            -0.11,
            1.03,
            panel,
            transform=axis.transAxes,
            fontsize=15,
            fontweight="bold",
        )
    axes[0].set_ylabel(r"$z$ (µm)")
    figure.text(
        0.5,
        0.985,
        (
            f"t = {frame_step * DT * 1e6:.1f} µs"
            f"    step = {frame_step}"
            f"    y = {section_y_um:.1f} µm"
        ),
        ha="center",
        va="top",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.02, 0.17, 1.0, 0.94), w_pad=1.4)
    apply_relative_frame_style(axes)
    return figure, classes, new_lineage


def _encode_video(frames_dir, animation_dir, fps):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the animation")
    input_pattern = str(frames_dir / "frame_%04d.png")
    mp4_path = animation_dir / "longitudinal_cet_ipf.mp4"
    webm_path = animation_dir / "longitudinal_cet_ipf.webm"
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
            input_pattern,
            "-vf",
            "scale=1600:800:flags=lanczos",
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
            input_pattern,
            "-vf",
            "scale=1600:800:flags=lanczos",
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "24",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(webm_path),
        ],
        check=True,
    )
    return mp4_path, webm_path


def render(input_dir, out_dir, fps=FPS):
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    frames_dir = out_dir / "animations" / "longitudinal_frames"
    animation_dir = out_dir / "animations"
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    for directory in (
        frames_dir,
        animation_dir,
        figures_dir,
        reports_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    numpy_dir = input_dir / "numpy"
    orientation_frames = np.load(
        numpy_dir / "dominant_orientation_frames.npy",
        mmap_mode="r",
    )
    solid_frames = np.load(
        numpy_dir / "solid_frames.npy",
        mmap_mode="r",
    )
    liquid_frames = np.load(
        numpy_dir / "liquid_interval_frames.npy",
        mmap_mode="r",
    )
    with np.load(numpy_dir / "nucleation_events.npz") as events:
        frame_steps = events["frame_steps"].astype(np.int32)
        nucleus_id_grid = events["nucleus_id_grid"].astype(np.int32)
        seed_table = events["seed_table"].astype(np.int32)
    with (
        input_dir / "reports" / "forward_report.json"
    ).open(encoding="utf-8") as stream:
        forward_report = json.load(stream)
    if not (
        orientation_frames.shape
        == solid_frames.shape
        == liquid_frames.shape
    ):
        raise ValueError("trajectory frame arrays have inconsistent shapes")
    if frame_steps.size != orientation_frames.shape[0]:
        raise ValueError("frame count and frame_steps disagree")

    ever_liquid = np.any(liquid_frames.astype(bool), axis=0)
    section_y = int(
        np.argmax(np.count_nonzero(ever_liquid, axis=(0, 2)))
    )
    ever_liquid_section = ever_liquid[:, section_y, :]
    section_y_um = float(
        (section_y + 0.5)
        * L
        * 1000.0
        / orientation_frames.shape[2]
    )
    max_seed_id = int(seed_table[:, 0].max(initial=0))
    seed_birth_step = np.full(max_seed_id + 1, -1, dtype=np.int32)
    if seed_table.size:
        seed_birth_step[seed_table[:, 0]] = seed_table[:, 1]
    nucleus_birth_step = np.full(
        nucleus_id_grid.shape, -1, dtype=np.int32
    )
    nucleus_mask = nucleus_id_grid > 0
    nucleus_birth_step[nucleus_mask] = seed_birth_step[
        nucleus_id_grid[nucleus_mask]
    ]
    num_orientations = int(forward_report["num_orientations"])
    if int(orientation_frames.max()) >= num_orientations:
        raise ValueError("orientation frame contains an invalid ID")
    colors = build_orientation_bank(
        num_orientations, seed=1
    ).ipf_z_colors
    state = initialize_lineage_tracking(
        orientation_frames[0],
        solid_frames[0].astype(bool),
    )
    previous_step = -1
    metric_rows = []

    for frame_index, frame_step in enumerate(frame_steps):
        if frame_index == 0:
            owner = state["owner"]
        else:
            new_nucleus_ids = np.where(
                (nucleus_birth_step > previous_step)
                & (nucleus_birth_step <= frame_step),
                nucleus_id_grid,
                0,
            )
            owner = update_lineage_ids(
                state,
                orientation_frames[frame_index],
                solid_frames[frame_index].astype(bool),
                new_nucleus_ids,
                previous_invalid=liquid_frames[frame_index].astype(
                    bool
                ),
            )
        orientation_section = np.asarray(
            orientation_frames[frame_index, :, section_y, :]
        )
        solid_section = np.asarray(
            solid_frames[frame_index, :, section_y, :],
            dtype=bool,
        )
        owner_section = owner[:, section_y, :]
        figure, classes, new_lineage = _draw_frame(
            orientation_section,
            solid_section,
            owner_section,
            ever_liquid_section,
            colors,
            int(frame_step),
            section_y_um,
        )
        frame_path = frames_dir / f"frame_{frame_index:04d}.png"
        figure.savefig(
            frame_path,
            dpi=FRAME_DPI,
            bbox_inches=None,
            facecolor="white",
        )
        if frame_index == frame_steps.size - 1:
            figure.savefig(
                figures_dir / "longitudinal_cet_final.png",
                dpi=600,
                bbox_inches="tight",
                facecolor="white",
            )
            figure.savefig(
                figures_dir / "longitudinal_cet_final.svg",
                bbox_inches="tight",
                facecolor="white",
            )
            figure.savefig(
                figures_dir / "longitudinal_cet_final.pdf",
                bbox_inches="tight",
                facecolor="white",
            )
        plt.close(figure)

        track_solid = solid_section & ever_liquid_section
        nucleated_count = int(
            np.count_nonzero(new_lineage & ever_liquid_section)
        )
        inherited_count = int(
            np.count_nonzero(classes == 2)
        )
        liquid_count = int(np.count_nonzero(classes == 1))
        metric_rows.append(
            {
                "frame": frame_index,
                "step": int(frame_step),
                "time_microseconds": float(
                    frame_step * DT * 1e6
                ),
                "inherited_track_cells": inherited_count,
                "nucleated_track_cells": nucleated_count,
                "liquid_track_cells": liquid_count,
                "nucleated_fraction_of_track_solid": float(
                    nucleated_count
                    / max(np.count_nonzero(track_solid), 1)
                ),
            }
        )
        print(
            f"section frame={frame_index:03d}/"
            f"{frame_steps.size - 1:03d} "
            f"step={int(frame_step):04d} "
            f"new={nucleated_count} inherited={inherited_count} "
            f"liquid={liquid_count}",
            flush=True,
        )
        previous_step = int(frame_step)

    mp4_path, webm_path = _encode_video(
        frames_dir, animation_dir, fps
    )
    with (
        reports_dir / "longitudinal_cet_metrics.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=tuple(metric_rows[0])
        )
        writer.writeheader()
        writer.writerows(metric_rows)
    report = {
        "model": "Gaussian diffuse-sphere longitudinal CET diagnostic",
        "input_dir": str(input_dir),
        "section": {
            "plane": "x-z",
            "fixed_axis": "y",
            "fixed_index": section_y,
            "fixed_coordinate_um": section_y_um,
            "selection_rule": (
                "fixed-y section with the largest ever-liquid area"
            ),
            "ever_liquid_cell_count": int(
                np.count_nonzero(ever_liquid_section)
            ),
        },
        "frame_count": int(frame_steps.size),
        "fps": int(fps),
        "final": metric_rows[-1],
        "interpretation_limits": [
            (
                "Inherited/epitaxial labels identify lineage origin, not "
                "a morphology-based columnar-grain classification."
            ),
            (
                "IPF colors use 30 discrete orientations, so adjacent grains "
                "with the same orientation ID are not separable."
            ),
            (
                "The nucleated fraction is a section-level CET proxy, not a "
                "validated experimental CET fraction."
            ),
        ],
        "artifacts": {
            "mp4": str(mp4_path),
            "webm": str(webm_path),
            "final_png": str(
                figures_dir / "longitudinal_cet_final.png"
            ),
            "final_svg": str(
                figures_dir / "longitudinal_cet_final.svg"
            ),
            "final_pdf": str(
                figures_dir / "longitudinal_cet_final.pdf"
            ),
            "metrics_csv": str(
                reports_dir / "longitudinal_cet_metrics.csv"
            ),
        },
    }
    with (
        reports_dir / "longitudinal_cet_report.json"
    ).open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=FPS)
    arguments = parser.parse_args()
    if arguments.fps <= 0:
        parser.error("--fps must be positive")
    render(arguments.input_dir, arguments.out_dir, arguments.fps)


if __name__ == "__main__":
    main()
