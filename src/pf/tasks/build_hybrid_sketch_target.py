"""Combine an existing Neper tessellation and sketch; no physics evaluation.

Run from the repository root with --production-target path/to/winner_target.npz.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.pf.calibration.boundary import EDGE_CENTERED_RENDERER, render_boundary_edges


DATA = Path("data/sketch_target")
NEPER = Path("data/local_results/20260809_133422_ss316l_synthetic_morphology_targets/numpy/equiaxed_small.npz")


def binary_image(image, size):
    gray = image.convert("L")
    if gray.size != size:
        gray = gray.resize(size, Image.Resampling.LANCZOS)
    return np.where(np.asarray(gray) <= 128, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-target", type=Path, required=True)
    args = parser.parse_args()
    outputs = [DATA / name for name in ("neper_small_equiaxed_base.png",
               "sketch_hybrid_target_processed.png", "sketch_hybrid_target_comparison.png")]
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    with np.load(args.production_target, allow_pickle=False) as target:
        height, width = target["boundary"].shape
        extent = target["boundary_extent_xz_um"].astype(float)
        np.testing.assert_array_equal(target["shape"], (height, width))
    with np.load(NEPER, allow_pickle=False) as source:
        ids = source["grain_ids_xz"]
        assert ids.ndim == 2 and np.all(ids > 0)
    # Reuse production edge-centered line widths; include all real grain edges.
    boundary = np.asarray(render_boundary_edges((ids[:, 1:] != ids[:, :-1]).astype(np.float32),
        (ids[1:, :] != ids[:-1, :]).astype(np.float32), renderer=EDGE_CENTERED_RENDERER))
    donor_native = Image.fromarray(np.rint(255 * (1 - boundary[::-1])).astype(np.uint8))
    donor = binary_image(donor_native, (width, height))
    Image.fromarray(donor).save(outputs[0])
    sketch_path = DATA / "sketch_grain_boundary_target_processed.png"
    with Image.open(sketch_path) as image:
        sketch = binary_image(image, (width, height))
    # Both PNGs are top-down. This edge-centered raster includes z endpoints.
    z = np.linspace(extent[3], extent[2], height)
    neper_weight = np.clip((54.0 - z) / 4.0, 0, 1)[:, None]
    with Image.open(outputs[0]) as image:
        donor = np.asarray(image)
    blend = neper_weight * donor + (1 - neper_weight) * sketch
    hybrid = np.where(blend <= 128, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(hybrid[z <= 50], donor[z <= 50])
    np.testing.assert_array_equal(hybrid[z >= 54], sketch[z >= 54])
    np.testing.assert_array_equal(np.unique(hybrid), [0, 255])
    Image.fromarray(hybrid).save(outputs[1])
    with Image.open(outputs[1]) as saved:
        np.testing.assert_array_equal(np.asarray(saved), hybrid)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = font_manager.FontProperties(fname=font_manager.findfont("Arial")).get_name()
    plt.rcParams.update({"font.family": font, "font.size": 10,
        "mathtext.fontset": "custom", "mathtext.rm": font,
        "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold"})
    fig, axes = plt.subplots(3, 1, figsize=(9, 6))
    for ax, pixels, label in zip(axes, (sketch, donor, hybrid),
            ("Original Sketch", "Neper Small Equiaxed", "Hybrid Target"), strict=True):
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, origin="upper",
                  extent=extent, interpolation="nearest", aspect="equal")
        ax.set_title(label, loc="left")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(outputs[2], dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"sketch={sketch_path}; Neper archive={NEPER}; donor PNG={outputs[0]}")
    print(f"production shape (H,W)={(height, width)}; hybrid size (W,H)={(width, height)}")
    print(f"z<=50 rows={np.flatnonzero(z <= 50)[[0,-1]].tolist()}; blend=50..54 um")
    print(f"unique={np.unique(hybrid).tolist()}; hybrid={outputs[1]}; comparison={outputs[2]}")


if __name__ == "__main__":
    main()
