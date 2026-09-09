"""Prepare the inspected sketch PNG; run from the repository root.

Example: .venv/bin/python -m src.pf.tasks.preprocess_sketch_target \
    --production-target path/to/winner_target.npz
The PNG keeps its displayed orientation (CET at top), without a vertical flip.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


DATA_DIR = Path("data/sketch_target")
# The inspected 2172 x 724 source has a three-pixel rectangular outer frame.
FRAME_PX = 3


def otsu_threshold(gray):
    """Maximize between-class variance over the 256 grayscale levels."""
    counts = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    weight = np.cumsum(counts)
    moment = np.cumsum(counts * np.arange(256))
    denominator = weight * (weight[-1] - weight)
    score = np.zeros(256)
    valid = denominator > 0
    score[valid] = (moment[-1] * weight[valid] - moment[valid] * weight[-1]) ** 2 / denominator[valid]
    return int(np.argmax(score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-target", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "sketch_grain_boundary_target_raw.png")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "sketch_grain_boundary_target_processed.png")
    parser.add_argument("--crop-white-margins", action="store_true",
                        help="Crop the non-white (<245) bounding box with 1 px padding instead of the V1 frame")
    parser.add_argument("--crop-output", type=Path, help="Optionally save the grayscale crop before resizing")
    args = parser.parse_args()
    raw_path, output_path = args.input, args.output
    for path in (output_path, args.crop_output):
        if path is not None and (path.exists() or path == raw_path):
            raise FileExistsError(path)
    if args.crop_output == output_path:
        raise ValueError("Crop and processed output paths must differ")
    with np.load(args.production_target, allow_pickle=False) as target:
        height, width = target["boundary"].shape
        np.testing.assert_array_equal(target["shape"], (height, width))
    with Image.open(raw_path) as source:
        raw_size = source.size
        # Composite transparency onto white before discarding alpha, if present.
        if "A" in source.getbands() or "transparency" in source.info:
            rgba = source.convert("RGBA")
            source = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        gray = source.convert("L")
    if args.crop_white_margins:
        # Near-white AI background texture is not morphology. No interior filtering.
        rows, cols = np.where(np.asarray(gray) < 245)
        if rows.size == 0:
            raise ValueError("No grain-boundary content found")
        box = (max(0, int(cols.min()) - 1), max(0, int(rows.min()) - 1),
               min(raw_size[0], int(cols.max()) + 2), min(raw_size[1], int(rows.max()) + 2))
    else:
        if raw_size != (2172, 724):
            raise ValueError("This fixed frame crop is only for the inspected 2172 x 724 sketch")
        box = (FRAME_PX, FRAME_PX, raw_size[0] - FRAME_PX, raw_size[1] - FRAME_PX)
    gray = gray.crop(box)
    print(f"crop box (left, top, right, bottom): {box}; size: {gray.size}; aspect: {gray.width / gray.height:.6f}")
    if args.crop_output is not None:
        gray.save(args.crop_output)
    gray = np.asarray(gray.resize((width, height), Image.Resampling.LANCZOS))
    threshold = otsu_threshold(gray)
    binary = np.where(gray <= threshold, 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(np.unique(binary), [0, 255])
    Image.fromarray(binary).save(output_path)
    with Image.open(output_path) as saved:
        np.testing.assert_array_equal(np.asarray(saved), binary)
    print(f"raw: {raw_path}; size (width, height): {raw_size}")
    print(f"production shape (height, width): {(height, width)}")
    print(f"processed: {output_path}; size (width, height): {(width, height)}")
    print(f"Otsu threshold: {threshold}; unique values: {np.unique(binary).tolist()}")


if __name__ == "__main__":
    main()
