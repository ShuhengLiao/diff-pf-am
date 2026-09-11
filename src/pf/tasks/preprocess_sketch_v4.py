"""Prepare V4 for human review without running the phase-field model.

Run from the repository root with --input pointing to the approved source PNG.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.pf.tasks.preprocess_sketch_target import otsu_threshold
from src.pf.tasks.stochastic_gradient.sketch_full_domain import validate_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sketch_target"))
    parser.add_argument("--reference-target", type=Path,
                        default=Path("data/sketch_target/sketch_target_full_domain_0_520.npz"))
    args = parser.parse_args()
    stem = "sketch_target_v4_full_domain_101x521"
    paths = {
        "source": args.output_dir / "sketch_target_v4_source.png",
        "png": args.output_dir / f"{stem}.png",
        "target": args.output_dir / f"{stem}.npz",
        "nearest4x": args.output_dir / f"{stem}_nearest4x.png",
    }
    for path in paths.values():
        if path.exists() or path.resolve() == args.input.resolve():
            raise FileExistsError(path)

    with np.load(args.reference_target, allow_pickle=False) as reference:
        archive = {key: reference[key].copy() for key in reference.files}
    validate_target(archive)
    height, width = archive["boundary"].shape
    np.testing.assert_array_equal(2 * archive["shape_zyx"][[0, 2]] + 1,
                                  [height, width])
    source_bytes = args.input.read_bytes()
    with Image.open(args.input) as source:
        source_mode = source.mode
        # Same alpha handling and grayscale conversion as the old preprocessor.
        if "A" in source.getbands() or "transparency" in source.info:
            rgba = source.convert("RGBA")
            source = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        gray = source.convert("L")
        original = np.asarray(gray)
        resized = np.asarray(gray.resize((width, height), Image.Resampling.LANCZOS))
    threshold = otsu_threshold(resized)
    pixels = np.where(resized <= threshold, 0, 255).astype(np.uint8)
    # PNG is top-down. The native WD boundary has row zero at z=0 and 1=boundary.
    boundary = np.ascontiguousarray((pixels[::-1] == 0).astype(np.float32))
    archive["boundary"] = boundary
    statistics = dict(
        source_shape=list(original.shape), source_mode=source_mode,
        processed_shape=list(boundary.shape), processed_dtype=str(boundary.dtype),
        otsu_threshold=threshold,
        source_black_fraction=float(np.mean(original <= threshold)),
        processed_black_fraction=float(np.mean(pixels == 0)),
        black_fraction_definition="source grayscale <= automatic Otsu threshold; processed PNG == 0",
        processed_min=float(boundary.min()), processed_max=float(boundary.max()),
        png_min=int(pixels.min()), png_max=int(pixels.max()),
        blank_outer_edges=dict(top=bool(np.all(pixels[0] == 255)),
                              bottom=bool(np.all(pixels[-1] == 255)),
                              left=bool(np.all(pixels[:, 0] == 255)),
                              right=bool(np.all(pixels[:, -1] == 255))),
    )
    archive["provenance_json"] = np.asarray(json.dumps(dict(
        source_png=str(args.input.resolve()), source_copy=str(paths["source"].resolve()),
        reference_target=str(args.reference_target.resolve()),
        transform="grayscale; one Lanczos resize to 521x101; automatic Otsu",
        crop=False, padding=False, morphology_edit=False,
        row_convention="NPZ row zero z=0; PNG CET at top; WD prepare flips native rows",
        nearest_display_scale=4, **statistics,
    )))
    validate_target(archive)
    assert np.isfinite(boundary).all()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with paths["source"].open("xb") as stream:
        stream.write(source_bytes)
    with paths["png"].open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG")
    with paths["target"].open("xb") as stream:
        np.savez_compressed(stream, **archive)

    # The enlarged display must be built from the actual saved PNG.
    with Image.open(paths["png"]) as saved_image:
        saved_pixels = np.asarray(saved_image)
        enlarged = saved_image.resize((4 * width, 4 * height), Image.Resampling.NEAREST)
    with paths["nearest4x"].open("xb") as stream:
        enlarged.save(stream, format="PNG")
    with np.load(paths["target"], allow_pickle=False) as saved:
        validate_target(saved)
        assert np.isfinite(saved["boundary"]).all()
        for key in archive:
            np.testing.assert_array_equal(saved[key], archive[key])
        expected = (255 * (1 - saved["boundary"][::-1])).astype(np.uint8)
        np.testing.assert_array_equal(saved_pixels, expected)
    np.testing.assert_array_equal(saved_pixels, pixels)
    with Image.open(paths["nearest4x"]) as saved:
        np.testing.assert_array_equal(np.asarray(saved),
                                      np.repeat(np.repeat(saved_pixels, 4, axis=0), 4, axis=1))
    assert paths["source"].read_bytes() == source_bytes == args.input.read_bytes()
    print(json.dumps(dict(**statistics, validation="passed",
                          paths={key: str(path.resolve()) for key, path in paths.items()}), indent=2))


if __name__ == "__main__":
    main()
