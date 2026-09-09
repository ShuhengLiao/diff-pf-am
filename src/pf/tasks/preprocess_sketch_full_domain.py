"""Map the frozen binary V2 Sketch to the complete simulation boundary raster."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def build_target(source, source_state):
    with Image.open(source) as image:
        assert image.mode == 'L'
        pixels = np.asarray(image)
    np.testing.assert_array_equal(np.unique(pixels), [0, 255])
    with np.load(source_state, allow_pickle=False) as state:
        shape = state['shape_zyx']
        spacing = state['spacing_mm']
        expected_old = state['boundary'].shape
    assert pixels.shape == expected_old
    # Production edge-centered raster: two pixels per native cell plus one edge.
    height, width = (2 * shape[[0, 2]] + 1).tolist()
    np.testing.assert_array_equal((height, width), (101, 521))
    extent = np.asarray([0., shape[2]*spacing[2]*1000,
                         0., shape[0]*spacing[0]*1000])
    np.testing.assert_allclose(extent, [0, 520, 0, 100], rtol=0, atol=1e-4)
    boundary = 1 - pixels.astype(np.float32)/255
    resized = np.asarray(Image.fromarray(boundary).resize(
        (width, height), Image.Resampling.BILINEAR))
    top_down = (resized >= .5).astype(np.float32)
    # Native row zero is z=0; existing WD prepare() flips it back for VGG.
    native = np.ascontiguousarray(top_down[::-1])
    provenance = dict(source_png=str(source.resolve()), source_state=str(source_state.resolve()),
        source_shape=list(pixels.shape), target_shape=[height, width],
        transform='bilinear float32 resize then boundary >= 0.5',
        crop=False, padding=False, morphology_edit=False,
        row_convention='NPZ row zero z=0; PNG CET at top; WD prepare flips native rows')
    archive = dict(schema_version=np.asarray(1, np.int32),
        schema_name=np.asarray('binary_sketch_full_domain_target'),
        boundary=native, target_locked=np.asarray(True),
        boundary_extent_xz_um=np.asarray([0., 520., 0., 100.]),
        shape_zyx=shape, spacing_mm=spacing, vgg_vertical_flip=np.asarray(True),
        provenance_json=np.asarray(json.dumps(provenance)))
    return archive, pixels, np.rint(255*(1-top_down)).astype(np.uint8)


def comparison(old, new, destination):
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 10, 'axes.grid': False})
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.2))
    for ax, pixels, label, extent in zip(axes, (old, new),
            ('Old Sketch Target', 'Full-domain Sketch Target'),
            ((8, 506, 0, 100), (0, 520, 0, 100)), strict=True):
        ax.imshow(pixels[::-1], origin='lower', cmap='gray', vmin=0, vmax=255,
                  extent=extent, interpolation='nearest', aspect='equal')
        ax.set(xlabel='x (µm)', ylabel='z (µm)', yticks=(0, 50, 100))
        ax.set_title(label, loc='left', fontsize=10)
    fig.tight_layout()
    apply_relative_frame_style(axes)
    fig.savefig(destination, dpi=600, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--source-state', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    stem = args.output_dir/'sketch_target_full_domain_0_520'
    paths = [stem.with_suffix('.npz'), stem.with_suffix('.png'),
             args.output_dir/'sketch_target_full_domain_comparison.png']
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    target, old, png = build_target(args.input, args.source_state)
    np.savez_compressed(paths[0], **target)
    Image.fromarray(png).save(paths[1])
    with np.load(paths[0], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['boundary'], target['boundary'])
        assert saved['boundary'].dtype == np.float32
        np.testing.assert_array_equal(np.unique(saved['boundary']), [0., 1.])
        np.testing.assert_array_equal(png, 255*(1-saved['boundary'][::-1]))
    np.testing.assert_array_equal(np.unique(png), [0, 255])
    comparison(old, png, paths[2])
    print(json.dumps(dict(source_shape=list(old.shape), target_shape=list(png.shape),
        target_dtype=str(target['boundary'].dtype), target_unique=np.unique(target['boundary']).tolist(),
        png_unique=np.unique(png).tolist(), threshold=.5, paths=[str(p.resolve()) for p in paths])))


if __name__ == '__main__':
    main()
