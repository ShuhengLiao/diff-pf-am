"""Render an honest animation from saved single-nucleus survival snapshots."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.gaussian_nucleation.ambbench_case0 import DT


CELL_SIZE_UM = 2.0
FRAMES_PER_STATE = 18
FPS = 12
FIGURE_SIZE = (7.2, 3.7)
PLATE_SIZE = (7.2, 4.2)
ANIMATION_RENDER_SCALE = 180
DESCENDANT_COLOR = "#c43c70"
SUPPORT_COLOR = "#d18b1f"
INTERFACE_COLOR = "#087e8b"
TEXT_COLOR = "#202124"
Q_CMAP = LinearSegmentedColormap.from_list(
    "liquid_to_solid", ("#f4fbfc", "#c7e3e8", "#526d8c")
)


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
            "font.size": 9,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load_case(path):
    data = np.load(path)
    site = np.asarray(data["site_coordinate_zyx"], dtype=int)
    support = np.asarray(data["written_support"], dtype=bool).reshape((100, 100, 100))
    return {
        "steps": np.asarray(data["relative_steps"], dtype=int),
        "descendant": np.asarray(data["descendant_xz"], dtype=bool),
        "q": np.asarray(data["q_xz"], dtype=float),
        "control_q": np.asarray(data["control_q_xz"], dtype=float),
        "support_xz": support[:, site[1], :],
        "site": site,
    }


def _crop_bounds(site):
    z, _, x = site
    return (
        max(0, x - 20),
        min(100, x + 21),
        max(0, z - 20),
        min(100, z + 15),
    )


def _crop(array, bounds):
    x0, x1, z0, z1 = bounds
    return array[z0:z1, x0:x1]


def _extent(bounds):
    x0, x1, z0, z1 = bounds
    return (
        x0 * CELL_SIZE_UM,
        x1 * CELL_SIZE_UM,
        z0 * CELL_SIZE_UM,
        z1 * CELL_SIZE_UM,
    )


def _overlay_descendants(axis, mask, extent):
    rgba = np.zeros((*mask.shape, 4), dtype=float)
    rgba[..., :3] = mpl.colors.to_rgb(DESCENDANT_COLOR)
    rgba[..., 3] = 0.90 * mask
    axis.imshow(
        rgba,
        origin="lower",
        interpolation="nearest",
        extent=extent,
    )


def _add_contour(axis, mask_or_field, level, color, width, extent, linestyle="solid"):
    values = np.asarray(mask_or_field, dtype=float)
    if values.min() < level < values.max():
        axis.contour(
            values,
            levels=(level,),
            colors=(color,),
            linewidths=(width,),
            linestyles=(linestyle,),
            origin="lower",
            extent=extent,
        )


def _draw_panel(axis, case, frame_index, bounds, title, compact_count=False):
    extent = _extent(bounds)
    q = _crop(case["q"][frame_index], bounds)
    descendant = _crop(case["descendant"][frame_index], bounds)
    support = _crop(case["support_xz"], bounds)
    image = axis.imshow(
        q,
        origin="lower",
        interpolation="nearest",
        extent=extent,
        cmap=Q_CMAP,
        vmin=0.0,
        vmax=1.0,
    )
    _add_contour(axis, q, 0.5, INTERFACE_COLOR, 1.3, extent)
    _add_contour(axis, support, 0.5, SUPPORT_COLOR, 1.1, extent, "dashed")
    _overlay_descendants(axis, descendant, extent)
    axis.set_xlim(extent[:2])
    axis.set_ylim(extent[2:])
    axis.set_title(title, color=TEXT_COLOR, fontsize=11, pad=7)
    axis.set_xlabel(r"$x$ (μm)")
    axis.set_ylabel(r"$z$ (μm)")
    count = int(descendant.sum())
    count_text = f"Descendants: {count}" if compact_count else f"Section descendants: {count} cells"
    axis.text(
        0.04,
        0.95,
        count_text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        color=TEXT_COLOR,
        fontsize=9,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
            "pad": 2.5,
        },
    )
    return image


def _legend_handles():
    return (
        Patch(facecolor=DESCENDANT_COLOR, label="Connected target descendants"),
        Line2D((0,), (0,), color=INTERFACE_COLOR, linewidth=1.8, label=r"$q=0.5$ interface"),
        Line2D(
            (0,),
            (0,),
            color=SUPPORT_COLOR,
            linewidth=1.6,
            linestyle="--",
            label="Initial written support",
        ),
    )


def _render_animation_frame(current, yang, frame_index, bounds, output_path):
    _configure_plotting()
    step = int(current["steps"][frame_index])
    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharex=True, sharey=True)
    image = _draw_panel(axes[0], current, frame_index, bounds, "Current D3 parameters")
    _draw_panel(axes[1], yang, frame_index, bounds, "Yang 2021 grain-boundary parameters")
    axes[1].set_ylabel("")
    figure.text(
        0.5,
        0.975,
        f"Saved model snapshot (discrete; no interpolation)   +{step} steps / {step * DT * 1e6:.0f} μs after implantation",
        ha="center",
        va="top",
        fontsize=11,
        color=TEXT_COLOR,
    )
    figure.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=TEXT_COLOR,
        fontsize=8.5,
    )
    colorbar = figure.colorbar(image, ax=axes, fraction=0.027, pad=0.025)
    colorbar.set_label(r"Solid fraction $q$", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    figure.subplots_adjust(left=0.075, right=0.90, bottom=0.20, top=0.88, wspace=0.16)
    apply_relative_frame_style(axes)
    figure.savefig(output_path, dpi=ANIMATION_RENDER_SCALE, facecolor="white")
    plt.close(figure)


def _render_plate(current, yang, bounds, output_stem):
    _configure_plotting()
    figure, axes = plt.subplots(2, 4, figsize=PLATE_SIZE, sharex=True, sharey=True)
    image = None
    for row, (case, row_label) in enumerate(
        ((current, "Current D3"), (yang, "Yang 2021"))
    ):
        for column, step in enumerate(case["steps"]):
            image = _draw_panel(
                axes[row, column],
                case,
                column,
                bounds,
                f"+{int(step)} steps\n{step * DT * 1e6:.0f} μs",
                compact_count=True,
            )
            axes[row, column].set_xlabel(r"$x$ (μm)" if row == 1 else "")
            axes[row, column].set_ylabel(
                f"{row_label}\n$z$ (μm)" if column == 0 else ""
            )
    figure.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=TEXT_COLOR,
        fontsize=8,
    )
    colorbar_axis = figure.add_axes((0.925, 0.255, 0.016, 0.49))
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label(r"Solid fraction $q$", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    figure.suptitle("Saved model snapshots: single-nucleus survival", y=0.975, fontsize=11)
    figure.subplots_adjust(left=0.11, right=0.90, bottom=0.18, top=0.84, wspace=0.09, hspace=0.35)
    apply_relative_frame_style(axes.ravel())
    figure.savefig(output_stem.with_suffix(".svg"), facecolor="white")
    figure.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(output_stem.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(figure)


def _encode_animation(frames_dir, animation_dir):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the animation")
    pattern = str(frames_dir / "frame_%04d.png")
    mp4_path = animation_dir / "current_model_single_nucleus.mp4"
    gif_path = animation_dir / "current_model_single_nucleus.gif"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(FPS),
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
            str(FPS),
            "-i",
            pattern,
            "-vf",
            "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
            str(gif_path),
        ],
        check=True,
    )
    return mp4_path, gif_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    current_path = args.input_dir / "numpy/current_d3/d3_yang2021_interface_compact_q0p9_site03.npz"
    yang_path = args.input_dir / "numpy/yang2021_exact/d3_yang2021_interface_compact_q0p9_site03.npz"
    current = _load_case(current_path)
    yang = _load_case(yang_path)
    if not np.array_equal(current["steps"], yang["steps"]):
        raise ValueError("Current and Yang snapshots do not share the same relative steps")
    if not np.array_equal(current["site"], yang["site"]):
        raise ValueError("Current and Yang snapshots do not share the same site")

    figure_dir = args.output_dir / "figures"
    animation_dir = args.output_dir / "animations"
    report_dir = args.output_dir / "reports"
    frame_dir = args.output_dir / "frames"
    for directory in (figure_dir, animation_dir, report_dir, frame_dir):
        directory.mkdir(parents=True, exist_ok=True)

    bounds = _crop_bounds(current["site"])
    plate_stem = figure_dir / "current_model_single_nucleus_keyframes"
    _render_plate(current, yang, bounds, plate_stem)
    frame_number = 0
    for frame_index in range(len(current["steps"])):
        frame_path = frame_dir / f"state_{frame_index:02d}.png"
        _render_animation_frame(current, yang, frame_index, bounds, frame_path)
        for _ in range(FRAMES_PER_STATE):
            shutil.copyfile(frame_path, frame_dir / f"frame_{frame_number:04d}.png")
            frame_number += 1
    mp4_path, gif_path = _encode_animation(frame_dir, animation_dir)

    source_report = json.loads((args.input_dir / "reports/report.json").read_text())
    full_counts = {
        case["case"]: case["descendant_visible_cell_count"]
        for case in source_report["cases"]
    }
    report = {
        "task": "actual current-model single-nucleus capability animation",
        "source_result": str(args.input_dir.resolve()),
        "source_type": "saved model snapshots",
        "field_interpolation": False,
        "snapshot_steps": current["steps"].tolist(),
        "snapshot_times_us": [float(step * DT * 1e6) for step in current["steps"]],
        "site_coordinate_zyx": current["site"].tolist(),
        "crop_index_bounds_x0_x1_z0_z1": [int(value) for value in bounds],
        "current_section_descendant_counts": current["descendant"].sum(axis=(1, 2)).astype(int).tolist(),
        "yang_section_descendant_counts": yang["descendant"].sum(axis=(1, 2)).astype(int).tolist(),
        "full_3d_descendant_counts": full_counts,
        "interpretation": {
            "current_d3": "inserted nucleus is gone by +50 steps",
            "yang2021_exact": "descendants remain at +500 steps but shrink below the initial visible volume",
            "strict_cet": False,
            "reason": "single-site survival is not a continuous equiaxed band or columnar blocking",
        },
        "artifacts": {
            "mp4": str(mp4_path.resolve()),
            "gif": str(gif_path.resolve()),
            "plate_png": str(plate_stem.with_suffix(".png").resolve()),
            "plate_svg": str(plate_stem.with_suffix(".svg").resolve()),
            "plate_pdf": str(plate_stem.with_suffix(".pdf").resolve()),
        },
    }
    (report_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
