"""Render a Yang-2021-style 3-layer by 3-track nucleation-site figure."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


DEFAULT_OUTPUT = Path(
    "data/local_results/yang2021_figure_reproduction/figures/"
    "nucleation_sites_3x3.png"
)
CYAN = "#31e6ee"
MAGENTA = "#df28f4"


def _capsule_mask(xx, yy, zz, axis, transverse, height, radius=0.105):
    lower, upper = 0.14, 0.86
    if axis == "x":
        axial = xx
        cross = ((yy - transverse) / radius) ** 2 + (
            (zz - height) / (0.72 * radius)
        ) ** 2
    else:
        axial = yy
        cross = ((xx - transverse) / radius) ** 2 + (
            (zz - height) / (0.72 * radius)
        ) ** 2
    axial_distance = np.maximum(lower - axial, 0.0) + np.maximum(
        axial - upper, 0.0
    )
    return cross + (axial_distance / radius) ** 2 <= 1.0


def make_demo_data(seed=7, shape=(32, 48, 96)):
    nz, ny, nx = shape
    z, y, x = np.meshgrid(
        (np.arange(nz) + 0.5) / nz,
        (np.arange(ny) + 0.5) / ny,
        (np.arange(nx) + 0.5) / nx,
        indexing="ij",
    )
    melted = np.zeros((3, 3, nz, ny, nx), dtype=bool)
    seeds = np.zeros_like(melted)
    rng = np.random.default_rng(seed)
    layer_heights = (0.23, 0.50, 0.77)
    track_offsets = (0.27, 0.50, 0.73)

    for layer in range(3):
        axis = "x" if layer % 2 == 0 else "y"
        for track in range(3):
            mask = _capsule_mask(
                x,
                y,
                z,
                axis=axis,
                transverse=track_offsets[track],
                height=layer_heights[layer],
            )
            melted[layer, track] = mask
            candidates = np.flatnonzero(mask)
            count = min(70 + 8 * layer + 5 * track, candidates.size)
            chosen = rng.choice(candidates, size=count, replace=False)
            seeds[layer, track].flat[chosen] = True
    return melted, seeds


def load_data(path):
    with np.load(path) as data:
        melted = np.asarray(data["melted_masks"], dtype=bool)
        seeds = np.asarray(data["seed_masks"], dtype=bool)
    expected_prefix = (3, 3)
    if melted.shape[:2] != expected_prefix or melted.ndim != 5:
        raise ValueError(
            "melted_masks must have shape (3, 3, nz, ny, nx)"
        )
    if seeds.shape != melted.shape:
        raise ValueError("seed_masks must have the same shape as melted_masks")
    return melted, seeds


def _normalized_points(mask):
    nz, ny, nx = mask.shape
    z, y, x = np.nonzero(mask)
    return (
        (x + 0.5) / nx,
        (y + 0.5) / ny,
        (z + 0.5) / nz,
    )


def _draw_box(ax):
    vertices = np.asarray(
        [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ],
        dtype=float,
    )
    edges = (
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    for first, second in edges:
        points = vertices[[first, second]]
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color="#777777",
            linewidth=0.65,
        )


def _draw_3d_panel(ax, melted, seeds, rng, max_melt_points):
    mx, my, mz = _normalized_points(melted)
    sx, sy, sz = _normalized_points(seeds)
    if mx.size > max_melt_points:
        keep = rng.choice(mx.size, size=max_melt_points, replace=False)
        mx, my, mz = mx[keep], my[keep], mz[keep]
    ax.scatter(
        mx,
        my,
        mz,
        s=1.0,
        c=CYAN,
        alpha=0.10,
        edgecolors="none",
        depthshade=False,
    )
    ax.scatter(
        sx,
        sy,
        sz,
        s=5.0,
        c=MAGENTA,
        alpha=0.95,
        edgecolors="none",
        depthshade=False,
    )
    _draw_box(ax)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_zlim(0.0, 1.0)
    ax.set_box_aspect((1.45, 1.0, 0.62))
    ax.view_init(elev=25, azim=-55)
    ax.set_axis_off()


def _projection(container, bounds, image, horizontal, vertical, title):
    axis = container.inset_axes(bounds)
    axis.imshow(
        image,
        origin="lower",
        cmap=ListedColormap(["white", CYAN]),
        interpolation="nearest",
        vmin=0,
        vmax=1,
        aspect="auto",
        alpha=0.72,
    )
    axis.scatter(horizontal, vertical, s=4.0, c=MAGENTA, edgecolors="none")
    axis.set_title(title, fontsize=10, fontweight="bold", pad=2)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.8)


def _draw_projection_column(container, melted, seeds):
    nz, ny, nx = melted.shape
    z, y, x = np.nonzero(seeds)
    _projection(
        container,
        (0.09, 0.69, 0.82, 0.25),
        melted.any(axis=0),
        (x + 0.5) / nx * (nx - 1),
        (y + 0.5) / ny * (ny - 1),
        "XY",
    )
    _projection(
        container,
        (0.09, 0.38, 0.82, 0.20),
        melted.any(axis=1),
        (x + 0.5) / nx * (nx - 1),
        (z + 0.5) / nz * (nz - 1),
        "XZ",
    )
    _projection(
        container,
        (0.09, 0.08, 0.82, 0.20),
        melted.any(axis=2),
        (y + 0.5) / ny * (ny - 1),
        (z + 0.5) / nz * (nz - 1),
        "YZ",
    )
    container.add_patch(
        Rectangle(
            (0.02, 0.02),
            0.96,
            0.96,
            transform=container.transAxes,
            fill=False,
            color="black",
            linestyle="--",
            linewidth=1.2,
        )
    )
    container.set_axis_off()


def render(melted, seeds, output, max_melt_points=7000, seed=7, dpi=200):
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(13.2, 9.0), facecolor="white")
    grid = fig.add_gridspec(
        3,
        4,
        width_ratios=(1.0, 1.0, 1.0, 0.68),
        left=0.09,
        right=0.98,
        top=0.92,
        bottom=0.05,
        wspace=0.02,
        hspace=0.02,
    )
    axes = np.empty((3, 3), dtype=object)
    panel_labels = tuple("abcdefghi")
    for layer in range(3):
        for track in range(3):
            axis = fig.add_subplot(grid[layer, track], projection="3d")
            axes[layer, track] = axis
            _draw_3d_panel(
                axis,
                melted[layer, track],
                seeds[layer, track],
                rng,
                max_melt_points,
            )
            axis.text2D(
                0.02,
                0.91,
                f"({panel_labels[layer * 3 + track]})",
                transform=axis.transAxes,
                fontsize=13,
                fontweight="bold",
            )

    for track, title in enumerate(("1st track", "2nd track", "3rd track")):
        position = axes[0, track].get_position()
        fig.text(
            0.5 * (position.x0 + position.x1),
            0.94,
            title,
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
        )
    for layer, title in enumerate(("1st layer", "2nd layer", "3rd layer")):
        position = axes[layer, 0].get_position()
        fig.text(
            0.072,
            0.5 * (position.y0 + position.y1),
            title,
            ha="center",
            va="center",
            rotation=90,
            fontsize=13,
            fontweight="bold",
        )

    projection_container = fig.add_subplot(grid[:, 3])
    _draw_projection_column(
        projection_container, melted[-1, -1], seeds[-1, -1]
    )

    for track in (0, 1):
        left = axes[0, track].get_position().x1
        right = axes[0, track + 1].get_position().x0
        x = 0.5 * (left + right)
        fig.add_artist(
            Line2D(
                (x, x),
                (0.065, 0.92),
                transform=fig.transFigure,
                color="black",
                linestyle="--",
                linewidth=1.1,
            )
        )
    for layer in (0, 1):
        upper = axes[layer, 0].get_position().y0
        lower = axes[layer + 1, 0].get_position().y1
        y = 0.5 * (upper + lower)
        fig.add_artist(
            Line2D(
                (0.09, axes[layer, 2].get_position().x1),
                (y, y),
                transform=fig.transFigure,
                color="#1747ff",
                linestyle=(0, (5, 4)),
                linewidth=1.25,
            )
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "NPZ containing bool arrays melted_masks and seed_masks with shape "
            "(3, 3, nz, ny, nx); omit to render deterministic demo data"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-melt-points", type=int, default=7000)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    namespace = parse_args()
    if namespace.output.exists() and not namespace.overwrite:
        raise SystemExit(
            f"output exists; pass --overwrite to replace it: {namespace.output}"
        )
    if namespace.input is None:
        melted, seeds = make_demo_data(namespace.seed)
    else:
        melted, seeds = load_data(namespace.input)
    render(
        melted,
        seeds,
        namespace.output,
        max_melt_points=namespace.max_melt_points,
        seed=namespace.seed,
        dpi=namespace.dpi,
    )
    print(f"saved {namespace.output}")


if __name__ == "__main__":
    main()
