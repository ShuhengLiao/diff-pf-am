"""PNG adapter for the production boundary convention; no image processing."""
import json

import numpy as np
from PIL import Image


def load_target(path, expected_shape):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError("Expected the already processed grayscale PNG")
        pixels = np.asarray(image)
    if pixels.shape != tuple(expected_shape):
        raise ValueError(f"Sketch {pixels.shape} differs from production {expected_shape}")
    np.testing.assert_array_equal(np.unique(pixels), [0, 255])
    # Production boundary is 1 at boundaries, 0 in interiors, with row 0 at z=0.
    # The unchanged WD prepare() flips native z rows into top-down image order.
    boundary = np.ascontiguousarray((1 - pixels.astype(np.float32) / 255)[::-1])
    return dict(boundary=boundary, provenance_json=np.asarray(json.dumps(dict(
        png=str(path), loader="black pixel -> boundary=1; top-down PNG -> native z rows",
        morphology_modified=False))))


def verify_wd_target(visual, path, output_dir):
    """Render the exact pre-VGG input using the standard black-boundary display."""
    prepared = visual.prepare(visual.torch.tensor(visual.target_boundary)).detach().cpu().numpy()
    with Image.open(path) as image:
        pixels = np.asarray(image)
    expected = 1 - pixels.astype(np.float32) / 255
    np.testing.assert_array_equal(prepared, np.broadcast_to(expected, (1, 3, *pixels.shape)))
    destination = output_dir / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    # Numeric 1 denotes a boundary; render it black, as in the production plotter.
    rendered = np.rint(255 * (1 - prepared[0, 0])).astype(np.uint8)
    Image.fromarray(rendered).save(destination / "wd_target_tensor.png")
    np.testing.assert_array_equal(rendered, pixels)
    print(json.dumps(dict(event="sketch_target_check", passed=True,
        tensor_shape=list(prepared.shape), target_image_shape=list(pixels.shape),
        numeric_polarity="boundary=1, interior=0", display_polarity="black boundary, white interior",
        orientation="CET top; fine grains bottom; exact PNG equality after WD prepare",
        density_enabled=visual.density_enabled)), flush=True)
