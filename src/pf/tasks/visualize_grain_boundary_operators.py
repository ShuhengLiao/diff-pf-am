"""Visualize local differential operators on aligned grain-boundary maps."""

import argparse
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, hsv_to_rgb
import numpy as onp


DEFAULT_STATE_NPZ = Path(
    "data/local_results/pf/vgg_single_st_unmasked_beta_schedule_i300/"
    "numpy/final_state_summary.npz"
)
DEFAULT_OUTPUT = DEFAULT_STATE_NPZ.parent.parent / "figures/boundary_operator_overview.png"
GAUSSIAN_SIGMA = 0.5
GAUSSIAN_RADIUS = 2
GRADIENT_EPSILON = 1e-6
GRADIENT_THRESHOLD = 0.05
RANGE_TOLERANCE = 1e-5

SOBEL_X = jnp.asarray(
    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
    dtype=jnp.float32,
) / 8.0
SOBEL_Y = jnp.asarray(
    [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
    dtype=jnp.float32,
) / 8.0
LAPLACIAN = jnp.asarray(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=jnp.float32,
)


def correlate2d_reflect(image, kernel):
    """Apply a small 2-D correlation kernel with reflect padding."""
    values = jnp.asarray(image)
    weights = jnp.asarray(kernel, dtype=values.dtype)
    if values.ndim != 2 or weights.ndim != 2:
        raise ValueError("image and kernel must both be two-dimensional")
    if weights.shape[0] % 2 == 0 or weights.shape[1] % 2 == 0:
        raise ValueError("kernel dimensions must be odd")

    row_radius = weights.shape[0] // 2
    column_radius = weights.shape[1] // 2
    padded = jnp.pad(
        values,
        ((row_radius, row_radius), (column_radius, column_radius)),
        mode="reflect",
    )
    result = jnp.zeros_like(values)
    height, width = values.shape
    for row in range(weights.shape[0]):
        for column in range(weights.shape[1]):
            result = result + weights[row, column] * padded[
                row : row + height, column : column + width
            ]
    return result


def gaussian_kernel(sigma=GAUSSIAN_SIGMA, radius=GAUSSIAN_RADIUS, dtype=jnp.float32):
    """Return a normalized square Gaussian kernel."""
    sigma = float(sigma)
    radius = int(radius)
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if radius < 1:
        raise ValueError("radius must be positive")
    coordinates = jnp.arange(-radius, radius + 1, dtype=dtype)
    yy, xx = jnp.meshgrid(coordinates, coordinates, indexing="ij")
    kernel = jnp.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / jnp.sum(kernel)


def compute_boundary_operators(
    boundary,
    sigma=GAUSSIAN_SIGMA,
    epsilon=GRADIENT_EPSILON,
):
    """Compute differentiable local operators for one 2-D boundary map."""
    values = jnp.asarray(boundary)
    if values.ndim != 2:
        raise ValueError(f"boundary must be two-dimensional, got shape {values.shape}")

    if float(sigma) == 0.0:
        smoothed = values
    else:
        smoothed = correlate2d_reflect(
            values,
            gaussian_kernel(sigma=sigma, dtype=values.dtype),
        )
    gradient_x = correlate2d_reflect(smoothed, SOBEL_X)
    gradient_y = correlate2d_reflect(smoothed, SOBEL_Y)
    gradient_magnitude = jnp.sqrt(
        gradient_x**2 + gradient_y**2 + float(epsilon)
    )
    orientation = jnp.mod(jnp.arctan2(gradient_y, gradient_x), jnp.pi)
    laplacian = correlate2d_reflect(smoothed, LAPLACIAN)

    normal_x = gradient_x / gradient_magnitude
    normal_y = gradient_y / gradient_magnitude
    curvature = correlate2d_reflect(normal_x, SOBEL_X) + correlate2d_reflect(
        normal_y, SOBEL_Y
    )
    return {
        "boundary": values,
        "smoothed": smoothed,
        "gradient_x": gradient_x,
        "gradient_y": gradient_y,
        "gradient_magnitude": gradient_magnitude,
        "orientation": orientation,
        "laplacian": laplacian,
        "curvature": curvature,
    }


def load_aligned_boundaries(state_npz):
    """Load and validate experimental, soft, and hard aligned ROI maps."""
    state_npz = Path(state_npz)
    keys = ("experimental_roi", "soft_roi", "hard_roi")
    with onp.load(state_npz) as state:
        missing = [key for key in keys if key not in state.files]
        if missing:
            raise ValueError(f"{state_npz} is missing required arrays: {missing}")
        images = {
            "Experimental": onp.asarray(state["experimental_roi"], dtype=onp.float32),
            "Simulated soft": onp.asarray(state["soft_roi"], dtype=onp.float32),
            "Simulated hard": onp.asarray(state["hard_roi"], dtype=onp.float32),
        }

    shapes = {image.shape for image in images.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"all boundary maps must have one common 2-D shape, got {shapes}")
    for label, image in images.items():
        if not onp.isfinite(image).all():
            raise ValueError(f"{label} contains non-finite values")
        minimum = float(image.min())
        maximum = float(image.max())
        if minimum < -RANGE_TOLERANCE or maximum > 1.0 + RANGE_TOLERANCE:
            raise ValueError(
                f"{label} must be in [0, 1] within tolerance; "
                f"observed [{minimum}, {maximum}]"
            )
        images[label] = onp.clip(image, 0.0, 1.0)
    return images


def _shared_absolute_limit(results, key, active_only=False):
    values = []
    for result in results.values():
        array = result[key]
        if active_only:
            array = array[result["gradient_magnitude"] >= GRADIENT_THRESHOLD]
        if array.size:
            values.append(onp.abs(array).max())
    return max(float(max(values, default=0.0)), onp.finfo(onp.float32).eps)


def _orientation_rgb(result, gradient_limit):
    active = result["gradient_magnitude"] >= GRADIENT_THRESHOLD
    hue = result["orientation"] / onp.pi
    saturation = active.astype(onp.float32)
    value = onp.where(
        active,
        onp.clip(result["gradient_magnitude"] / gradient_limit, 0.0, 1.0),
        0.0,
    )
    return hsv_to_rgb(onp.stack([hue, saturation, value], axis=-1))


def render_operator_overview(images, output_path):
    """Render the shared-scale 3-by-8 grain-boundary operator overview."""
    results = {
        label: {
            key: onp.asarray(value)
            for key, value in compute_boundary_operators(image).items()
        }
        for label, image in images.items()
    }
    gradient_limit = _shared_absolute_limit(results, "gradient_magnitude")
    signed_limits = {
        key: _shared_absolute_limit(
            results,
            key,
            active_only=(key == "curvature"),
        )
        for key in ("gradient_x", "gradient_y", "laplacian", "curvature")
    }

    columns = (
        ("boundary", "Boundary"),
        ("smoothed", "Smoothed boundary"),
        ("gradient_x", "Gx"),
        ("gradient_y", "Gy"),
        ("gradient_magnitude", "|grad B|"),
        ("orientation", "Normal orientation"),
        ("laplacian", "Laplacian"),
        ("curvature", "Curvature"),
    )
    figure, axes = plt.subplots(
        len(results),
        len(columns),
        figsize=(25, 9),
        constrained_layout=True,
    )
    mappables = {}
    signed_cmap = plt.get_cmap("coolwarm").copy()
    curvature_cmap = plt.get_cmap("coolwarm").copy()
    curvature_cmap.set_bad("white")

    for row, (label, result) in enumerate(results.items()):
        for column, (key, title) in enumerate(columns):
            axis = axes[row, column]
            if key in ("boundary", "smoothed"):
                artist = axis.imshow(
                    result[key], cmap="gray", vmin=0.0, vmax=1.0, origin="upper"
                )
            elif key in signed_limits:
                image = result[key]
                cmap = signed_cmap
                if key == "curvature":
                    active = result["gradient_magnitude"] >= GRADIENT_THRESHOLD
                    image = onp.ma.masked_where(~active, image)
                    cmap = curvature_cmap
                limit = signed_limits[key]
                artist = axis.imshow(
                    image,
                    cmap=cmap,
                    vmin=-limit,
                    vmax=limit,
                    origin="upper",
                )
            elif key == "gradient_magnitude":
                artist = axis.imshow(
                    result[key],
                    cmap="magma",
                    vmin=0.0,
                    vmax=gradient_limit,
                    origin="upper",
                )
            else:
                artist = axis.imshow(
                    _orientation_rgb(result, gradient_limit), origin="upper"
                )
            mappables[key] = artist
            if row == 0:
                axis.set_title(title, fontsize=12)
            if column == 0:
                axis.set_ylabel(label, fontsize=12)
            axis.set_xticks([])
            axis.set_yticks([])

    for column, (key, _) in enumerate(columns):
        if key == "orientation":
            colorbar_artist = ScalarMappable(
                norm=Normalize(vmin=0.0, vmax=180.0),
                cmap="hsv",
            )
            ticks = [0, 45, 90, 135, 180]
        else:
            colorbar_artist = mappables[key]
            ticks = None
        colorbar = figure.colorbar(
            colorbar_artist,
            ax=axes[:, column],
            location="bottom",
            fraction=0.05,
            pad=0.02,
            ticks=ticks,
        )
        if key == "orientation":
            colorbar.set_label("normal angle (degrees, modulo 180)")
    figure.suptitle(
        "Grain-boundary local operators, unmasked simulation "
        f"(Gaussian sigma={GAUSSIAN_SIGMA} px, reflect padding)",
        fontsize=15,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize local operators on aligned grain-boundary maps."
    )
    parser.add_argument("--state-npz", type=Path, default=DEFAULT_STATE_NPZ)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    namespace = parse_args()
    images = load_aligned_boundaries(namespace.state_npz)
    render_operator_overview(images, namespace.output)
    print(namespace.output.resolve())


if __name__ == "__main__":
    main()
