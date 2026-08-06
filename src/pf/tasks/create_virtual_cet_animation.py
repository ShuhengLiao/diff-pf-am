"""Create a conceptual side-by-side animation of failed and successful CET.

The animation is deliberately synthetic.  It explains the topology of a
columnar-to-equiaxed transition and is not presented as phase-field output.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


FIGURE_SIZE = (7.2, 4.4)
FRAMES = 72
FPS = 12
MP4_RENDER_SCALE = 180
GIF_RENDER_SCALE = 125
DOMAIN_UM = 200.0

LIQUID_COLOR = "#eaf6f8"
MUSHY_COLOR = "#cfe8e8"
SUBSTRATE_COLOR = "#d8d8d8"
FRAME_COLOR = "#20252b"
INTERFACE_COLOR = "#087e8b"
FAILED_NUCLEUS_COLOR = "#c95a78"
CET_SIGNAL_COLOR = "#b72f62"
COLUMN_COLORS = (
    "#7d96ad",
    "#9aacc0",
    "#708ba7",
    "#afbdca",
    "#607f9d",
    "#91a7ba",
    "#7691aa",
    "#a4b5c4",
)
EQUIAXED_COLORS = np.asarray(
    [
        mpl.colors.to_rgba(value)
        for value in (
            "#c95a78",
            "#d98065",
            "#d3a448",
            "#8eae76",
            "#649c98",
            "#7f8fbd",
            "#9d78ad",
            "#bd6e91",
            "#d58b55",
            "#bea14f",
            "#78a47f",
            "#5d979e",
            "#7883b0",
            "#9878a4",
            "#bd6680",
        )
    ],
    dtype=np.float32,
)

COLUMN_BOUNDARIES = np.asarray(
    [0.0, 23.0, 49.0, 73.0, 99.0, 125.0, 151.0, 176.0, 200.0]
)
COLUMN_TIP_OFFSETS = np.asarray([2.0, -3.0, 4.0, -1.0, 3.0, -4.0, 1.0, -2.0])

FAILED_CENTERS = np.asarray(
    [
        (22.0, 101.0),
        (48.0, 112.0),
        (76.0, 95.0),
        (103.0, 126.0),
        (132.0, 105.0),
        (158.0, 121.0),
        (184.0, 99.0),
    ]
)
FAILED_ACTIVATION = np.asarray([0.25, 0.30, 0.34, 0.38, 0.42, 0.47, 0.51])

EQUIAXED_CENTERS = np.asarray(
    [
        (11.0, 108.0),
        (38.0, 111.0),
        (65.0, 107.0),
        (92.0, 113.0),
        (119.0, 108.0),
        (146.0, 112.0),
        (173.0, 108.0),
        (195.0, 113.0),
        (24.0, 136.0),
        (53.0, 132.0),
        (81.0, 139.0),
        (110.0, 134.0),
        (139.0, 138.0),
        (168.0, 133.0),
        (193.0, 139.0),
    ]
)
EQUIAXED_ACTIVATION = np.asarray(
    [0.24, 0.27, 0.29, 0.31, 0.34, 0.36, 0.39, 0.41,
     0.35, 0.38, 0.40, 0.43, 0.45, 0.48, 0.50]
)
EQUIAXED_FINAL_RADII = np.asarray(
    [22.0, 21.0, 23.0, 22.0, 23.0, 22.0, 22.0, 21.0,
     21.0, 22.0, 21.0, 23.0, 21.0, 22.0, 21.0]
)


def _configure_plotting():
    mpl.rcParams.update(
        {
            "font.family": "Hiragino Sans GB",
            "font.sans-serif": [
                "Hiragino Sans GB",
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
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def _smoothstep(values):
    values = np.clip(values, 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def _stage_text(progress):
    if progress < 0.24:
        return "柱状晶从已凝固基底外延生长"
    if progress < 0.48:
        return "液相前方出现等轴晶核"
    if progress < 0.72:
        return "关键分岔：萎缩消失，还是存活长大"
    return "只有连续等轴带截停柱状前沿，才叫 CET"


def _columnar_height(progress, cet):
    unrestricted = 24.0 + 158.0 * _smoothstep(progress)
    if not cet:
        return unrestricted
    return min(unrestricted, 101.0)


def _draw_thermal_background(axis, front_height):
    axis.set_facecolor(LIQUID_COLOR)
    axis.axhspan(0.0, 20.0, color=SUBSTRATE_COLOR, zorder=0)
    axis.axhspan(
        max(20.0, front_height - 7.0),
        min(DOMAIN_UM, front_height + 8.0),
        color=MUSHY_COLOR,
        alpha=0.72,
        zorder=0.5,
    )


def _draw_columnar_grains(axis, progress, cet):
    front = _columnar_height(progress, cet)
    _draw_thermal_background(axis, front)
    for index, (left, right) in enumerate(
        zip(COLUMN_BOUNDARIES[:-1], COLUMN_BOUNDARIES[1:])
    ):
        middle = 0.5 * (left + right)
        tip = np.clip(front + COLUMN_TIP_OFFSETS[index], 20.0, DOMAIN_UM)
        shoulder = max(20.0, tip - 8.0)
        polygon = Polygon(
            (
                (left, 20.0),
                (right, 20.0),
                (right - 1.5, shoulder),
                (middle, tip),
                (left + 1.5, shoulder),
            ),
            closed=True,
            facecolor=COLUMN_COLORS[index],
            edgecolor=FRAME_COLOR,
            linewidth=0.8,
            zorder=2,
        )
        axis.add_patch(polygon)
    axis.plot(
        COLUMN_BOUNDARIES,
        np.full_like(COLUMN_BOUNDARIES, 20.0),
        color=FRAME_COLOR,
        linewidth=0.9,
        zorder=3,
    )
    return front


def _draw_failed_nuclei(axis, progress, front):
    for center, activation in zip(FAILED_CENTERS, FAILED_ACTIVATION):
        life = (progress - activation) / 0.24
        if life <= 0.0 or life >= 1.0 or center[1] <= front + 3.0:
            continue
        radius = 9.0 * np.sin(np.pi * life)
        axis.add_patch(
            Circle(
                center,
                radius,
                facecolor=FAILED_NUCLEUS_COLOR,
                edgecolor=FRAME_COLOR,
                linewidth=0.9,
                alpha=0.92,
                zorder=5,
            )
        )


def _equiaxed_rgba(progress, pixels=360):
    coordinates = np.linspace(0.0, DOMAIN_UM, pixels)
    x_grid, z_grid = np.meshgrid(coordinates, coordinates)
    dx = x_grid[None, :, :] - EQUIAXED_CENTERS[:, 0, None, None]
    dz = z_grid[None, :, :] - EQUIAXED_CENTERS[:, 1, None, None]
    distances = np.sqrt(dx * dx + dz * dz)
    growth = _smoothstep(
        (progress - EQUIAXED_ACTIVATION) / 0.38
    )
    radii = EQUIAXED_FINAL_RADII * growth
    normalized = np.where(
        radii[:, None, None] > 0.0,
        distances / np.maximum(radii[:, None, None], 1.0e-6),
        np.inf,
    )
    labels = np.argmin(normalized, axis=0)
    mask = np.min(normalized, axis=0) <= 1.0
    rgba = np.zeros((pixels, pixels, 4), dtype=np.float32)
    rgba[mask] = EQUIAXED_COLORS[labels[mask]]
    boundary = np.zeros(mask.shape, dtype=bool)
    horizontal = mask[:, 1:] & mask[:, :-1] & (
        labels[:, 1:] != labels[:, :-1]
    )
    vertical = mask[1:, :] & mask[:-1, :] & (
        labels[1:, :] != labels[:-1, :]
    )
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    rgba[boundary, :3] = mpl.colors.to_rgb(FRAME_COLOR)
    rgba[boundary, 3] = 1.0
    return rgba


def _draw_equiaxed_grains(axis, progress):
    rgba = _equiaxed_rgba(progress)
    axis.imshow(
        rgba,
        origin="lower",
        extent=(0.0, DOMAIN_UM, 0.0, DOMAIN_UM),
        interpolation="nearest",
        zorder=5,
    )


def _draw_gradient_arrow(axis):
    axis.annotate(
        "",
        xy=(188.0, 39.0),
        xytext=(188.0, 177.0),
        arrowprops={"arrowstyle": "-|>", "color": FRAME_COLOR, "lw": 1.25},
        zorder=8,
    )
    axis.text(184.0, 181.0, "高温", ha="right", va="bottom", fontsize=8)
    axis.text(184.0, 35.0, "低温", ha="right", va="top", fontsize=8)
    axis.text(191.0, 108.0, r"$G$", ha="left", va="center", fontsize=11)


def _format_axis(axis, panel, label):
    axis.set_xlim(0.0, DOMAIN_UM)
    axis.set_ylim(0.0, DOMAIN_UM)
    axis.set_xticks((0, 50, 100, 150, 200))
    axis.set_yticks((0, 50, 100, 150, 200))
    axis.tick_params(direction="in", top=False, right=False)
    axis.set_xlabel(r"$x$ (μm)")
    axis.text(
        0.035,
        0.955,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color=FRAME_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2.5},
        zorder=12,
    )
    axis.text(
        -0.12,
        1.015,
        panel,
        transform=axis.transAxes,
        fontsize=14,
        fontweight="bold",
        color=FRAME_COLOR,
    )


def _draw_scene(axes, progress):
    for axis in axes:
        axis.clear()
    left_front = _draw_columnar_grains(axes[0], progress, cet=False)
    _draw_failed_nuclei(axes[0], progress, left_front)
    _draw_gradient_arrow(axes[0])
    _format_axis(axes[0], "a", "有晶核，但没有 CET")

    _draw_columnar_grains(axes[1], progress, cet=True)
    _draw_equiaxed_grains(axes[1], progress)
    _format_axis(axes[1], "b", "等轴晶成带并阻挡：CET")
    axes[0].set_ylabel(r"$z$ (μm)")
    axes[1].tick_params(labelleft=False)


def _build_figure():
    _configure_plotting()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        sharex=True,
        sharey=True,
    )
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.22, top=0.86, wspace=0.14)
    stage = figure.text(
        0.5,
        0.965,
        "",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=FRAME_COLOR,
    )
    explanation = figure.text(
        0.5,
        0.045,
        "出现晶核 → 存活长大 → 相互搭接 → 截停柱状前沿",
        ha="center",
        va="center",
        fontsize=10.5,
        color=FRAME_COLOR,
    )
    _draw_scene(axes, 0.0)
    apply_relative_frame_style(axes)
    return figure, axes, stage, explanation


def create_animation(out_dir, frames=FRAMES, fps=FPS):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    figures_dir = out_dir / "figures"
    animations_dir = out_dir / "animations"
    reports_dir = out_dir / "reports"
    for directory in (figures_dir, animations_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    figure, axes, stage, _ = _build_figure()

    def update(frame_index):
        progress = frame_index / max(frames - 1, 1)
        _draw_scene(axes, progress)
        stage.set_text(_stage_text(progress))
        apply_relative_frame_style(axes)
        return (*axes, stage)

    animation = FuncAnimation(
        figure,
        update,
        frames=frames,
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
    )
    mp4_path = animations_dir / "virtual_cet_concept.mp4"
    gif_path = animations_dir / "virtual_cet_concept.gif"
    animation.save(
        mp4_path,
        writer=FFMpegWriter(
            fps=fps,
            codec="libx264",
            bitrate=3200,
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ),
        dpi=MP4_RENDER_SCALE,
    )
    animation.save(gif_path, writer=PillowWriter(fps=fps), dpi=GIF_RENDER_SCALE)

    plt.close(figure)
    static_figure, static_axes, static_stage, _ = _build_figure()
    _draw_scene(static_axes, 1.0)
    static_stage.set_text(_stage_text(1.0))
    apply_relative_frame_style(static_axes)
    static_prefix = figures_dir / "virtual_cet_final_state"
    static_figure.savefig(static_prefix.with_suffix(".svg"), bbox_inches="tight")
    static_figure.savefig(static_prefix.with_suffix(".pdf"), bbox_inches="tight")
    static_figure.savefig(
        static_prefix.with_suffix(".png"), dpi=600, bbox_inches="tight"
    )
    plt.close(static_figure)

    report = {
        "task": "conceptual CET teaching animation",
        "synthetic": True,
        "quantitative_simulation": False,
        "core_conclusion": (
            "nucleation alone is not CET; surviving equiaxed grains must grow, "
            "impinge, and form a band that blocks the columnar front"
        ),
        "frames": int(frames),
        "fps": int(fps),
        "duration_seconds": float(frames / fps),
        "domain_um": DOMAIN_UM,
        "outputs": {
            "mp4": str(mp4_path),
            "gif": str(gif_path),
            "svg": str(static_prefix.with_suffix(".svg")),
            "pdf": str(static_prefix.with_suffix(".pdf")),
            "png": str(static_prefix.with_suffix(".png")),
        },
    }
    (reports_dir / "animation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--fps", type=int, default=FPS)
    arguments = parser.parse_args()
    create_animation(arguments.out_dir, arguments.frames, arguments.fps)


if __name__ == "__main__":
    main()
