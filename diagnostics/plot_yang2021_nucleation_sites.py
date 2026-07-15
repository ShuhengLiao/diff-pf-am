"""Render three orthogonal views of one-layer, one-track nucleation sites."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.pf.calibration.ambbench_case0 import LIQUIDUS_TEMPERATURE, model_config
from src.pf.config import ModelParameters
from src.pf.nucleation.common import nucleation_intensity


DEFAULT_OUTPUT = Path(
    "data/local_results/yang2021_figure_reproduction/figures/"
    "nucleation_sites_sections.png"
)
CYAN = "#31e6ee"
MAGENTA = "#df28f4"
DEFAULT_RATE_SCALE = 1e-3
DEFAULT_EXPOSURE_STEPS = 3500


def _capsule_profile(xx, yy, zz, axis, transverse, height, radius=0.105):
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
    distance = np.sqrt(cross + (axial_distance / radius) ** 2)
    return distance <= 1.0, distance


def make_nucleation_data(
    seed=7,
    shape=(50, 100, 150),
    rate_scale=DEFAULT_RATE_SCALE,
    exposure_steps=DEFAULT_EXPOSURE_STEPS,
):
    nz, ny, nx = shape
    z, y, x = np.meshgrid(
        (np.arange(nz) + 0.5) / nz,
        (np.arange(ny) + 0.5) / ny,
        (np.arange(nx) + 0.5) / nx,
        indexing="ij",
    )
    melted, distance = _capsule_profile(
        x,
        y,
        z,
        axis="x",
        transverse=0.5,
        height=0.5,
    )
    seeds = np.zeros_like(melted)
    rng = np.random.default_rng(seed)
    config = model_config()
    parameters = ModelParameters(
        m_g=2.4e-4,
        kappa_g=2.77e-9,
        rate_scale=rate_scale,
    )
    local_undercooling = np.clip(
        20.0 + 65.0 * distance[melted] ** 1.5,
        1e-6,
        None,
    )
    temperature = LIQUIDUS_TEMPERATURE - local_undercooling
    intensity, _ = nucleation_intensity(temperature, parameters, config)
    probability = -np.expm1(-np.asarray(intensity) * exposure_steps)
    selected = rng.random(probability.shape) < probability
    seeds.flat[np.flatnonzero(melted)[selected]] = True
    return melted, seeds


def load_data(path):
    with np.load(path) as data:
        melted = np.asarray(data["melted_masks"], dtype=bool)
        seeds = np.asarray(data["seed_masks"], dtype=bool)
    if melted.ndim != 3:
        raise ValueError("melted_masks must have shape (nz, ny, nx)")
    if seeds.shape != melted.shape:
        raise ValueError("seed_masks must have the same shape as melted_masks")
    return melted, seeds


def render(melted, seeds, output, dpi=200):
    nz, ny, nx = melted.shape
    z, y, x = np.nonzero(seeds)
    melted_z, melted_y, melted_x = np.nonzero(melted)
    dimensions = (0.30, 0.20, 0.10)
    x_seed = (x + 0.5) / nx * dimensions[0]
    y_seed = (y + 0.5) / ny * dimensions[1]
    z_seed = (z + 0.5) / nz * dimensions[2]
    keep = np.linspace(
        0,
        melted_x.size - 1,
        min(melted_x.size, 8000),
        dtype=np.int64,
    )
    x_melted = (melted_x[keep] + 0.5) / nx * dimensions[0]
    y_melted = (melted_y[keep] + 0.5) / ny * dimensions[1]
    z_melted = (melted_z[keep] + 0.5) / nz * dimensions[2]
    panels = (
        ("XY", melted.any(axis=0), x_seed, y_seed, dimensions[0], dimensions[1]),
        ("XZ", melted.any(axis=1), x_seed, z_seed, dimensions[0], dimensions[2]),
        ("YZ", melted.any(axis=2), y_seed, z_seed, dimensions[1], dimensions[2]),
    )
    fig = plt.figure(figsize=(15.5, 3.8), facecolor="white")
    grid = fig.add_gridspec(1, 4, width_ratios=(1.15, 1.0, 1.0, 0.8))
    axis_3d = fig.add_subplot(grid[0], projection="3d")
    axis_3d.scatter(
        x_melted,
        y_melted,
        z_melted,
        s=1.0,
        c=CYAN,
        alpha=0.10,
        edgecolors="none",
        depthshade=False,
    )
    axis_3d.scatter(
        x_seed,
        y_seed,
        z_seed,
        s=10.0,
        c=MAGENTA,
        edgecolors="none",
        depthshade=False,
    )
    axis_3d.set_xlim(0.0, dimensions[0])
    axis_3d.set_ylim(0.0, dimensions[1])
    axis_3d.set_zlim(0.0, dimensions[2])
    axis_3d.set_box_aspect(dimensions)
    axis_3d.view_init(elev=24, azim=-55)
    axis_3d.set_title("3D", fontsize=14, fontweight="bold")
    axis_3d.set_xticks([])
    axis_3d.set_yticks([])
    axis_3d.set_zticks([])
    axis_3d.grid(False)
    for pane in (axis_3d.xaxis.pane, axis_3d.yaxis.pane, axis_3d.zaxis.pane):
        pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        pane.set_edgecolor("#777777")
    axes = [fig.add_subplot(grid[index]) for index in range(1, 4)]
    cmap = ListedColormap(["white", CYAN])
    for axis, panel in zip(axes, panels):
        title, image, horizontal, vertical, width, height = panel
        axis.imshow(
            image,
            origin="lower",
            extent=(0.0, width, 0.0, height),
            cmap=cmap,
            interpolation="nearest",
            vmin=0,
            vmax=1,
            alpha=0.75,
            aspect="equal",
        )
        axis.scatter(horizontal, vertical, s=10.0, c=MAGENTA, edgecolors="none")
        axis.set_title(title, fontsize=14, fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color("#777777")
            spine.set_linewidth(0.8)
    fig.tight_layout(w_pad=2.5)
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
            "(nz, ny, nx); omit to sample the current IN718 CNT law"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rate-scale", type=float, default=DEFAULT_RATE_SCALE)
    parser.add_argument(
        "--exposure-steps", type=int, default=DEFAULT_EXPOSURE_STEPS
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    namespace = parse_args()
    report_path = namespace.output.with_suffix(".json")
    existing = [
        path for path in (namespace.output, report_path) if path.exists()
    ]
    if existing and not namespace.overwrite:
        raise SystemExit(
            "output exists; pass --overwrite to replace it: "
            + ", ".join(str(path) for path in existing)
        )
    if namespace.input is None:
        if namespace.rate_scale <= 0.0:
            raise ValueError("--rate-scale must be positive")
        if namespace.exposure_steps <= 0:
            raise ValueError("--exposure-steps must be positive")
        melted, seeds = make_nucleation_data(
            namespace.seed,
            rate_scale=namespace.rate_scale,
            exposure_steps=namespace.exposure_steps,
        )
    else:
        melted, seeds = load_data(namespace.input)
    render(melted, seeds, namespace.output, dpi=namespace.dpi)
    report_path.write_text(
        json.dumps(
            {
                "source": "input masks" if namespace.input else "IN718 CNT sampling",
                "rate_scale": None if namespace.input else namespace.rate_scale,
                "m_g": None if namespace.input else 2.4e-4,
                "kappa_g": None if namespace.input else 2.77e-9,
                "nucleation_parameter_dependency": ["rate_scale"],
                "exposure_steps": (
                    None if namespace.input else namespace.exposure_steps
                ),
                "liquidus_temperature_K": LIQUIDUS_TEMPERATURE,
                "melted_cell_count": int(melted.sum()),
                "nucleation_site_count": int(seeds.sum()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"saved {namespace.output}")
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
