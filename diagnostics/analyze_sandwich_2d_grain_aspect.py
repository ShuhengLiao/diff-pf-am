"""Center-only 2D moment-equivalent grain aspect ratios from native labels.

Requires scikit-image. Segment full XZ images before centroid selection;
Target is the retained central_pulse donor, never the stitched Target image.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import skimage
from skimage.measure import label, regionprops_table

from diagnostics.analyze_sandwich_texture import read_npz, plot_style

STATES = ('Target', 'u0', 'u97')
TITLES = ('Target', 'Initial u0', 'Best u97')
COLORS = ('black', '#0072B2', '#E69F00')


def connected_grain_labels(orientation_labels):
    """Give every four-connected component a unique positive ID."""
    grains = np.zeros(orientation_labels.shape, dtype=np.int32)
    offset = 0
    for orientation in np.unique(orientation_labels):
        components = label(orientation_labels == orientation, connectivity=1)
        active = components > 0
        grains[active] = components[active] + offset
        offset += int(components.max())
    return grains


def grain_regionprops(grains, spacing=(2., 2.)):
    """Full-domain moments; physical centroids include the half-cell origin."""
    p = regionprops_table(grains, spacing=spacing, properties=(
        'label', 'area', 'centroid', 'axis_major_length', 'axis_minor_length',
        'orientation', 'equivalent_diameter_area'))
    edges = np.unique(np.concatenate((grains[0], grains[-1], grains[:, 0], grains[:, -1])))
    minor = p['axis_minor_length']
    ar = np.divide(p['axis_major_length'], minor, out=np.full(minor.shape, np.nan), where=minor > 0)
    return dict(grain_id=p['label'], area_um2=p['area'],
                equivalent_diameter_um=p['equivalent_diameter_area'],
                axis_major_length_um=p['axis_major_length'], axis_minor_length_um=minor,
                aspect_ratio=ar, centroid_x_um=p['centroid-1'] + spacing[1] / 2,
                centroid_z_um=p['centroid-0'] + spacing[0] / 2,
                orientation_angle=p['orientation'],
                touches_outer_boundary=np.isin(p['label'], edges),
                shape_valid=(p['area'] >= 4 * np.prod(spacing)) & np.isfinite(ar) & (minor > 0))


def select_grains_by_centroid(p, interval, scale=1., shift=0., include_outer_boundary=False):
    x = p['centroid_x_um'] * scale + shift
    center = (x >= interval[0]) & (x < interval[1])
    chosen = center & p['shape_valid']
    if not include_outer_boundary:
        chosen &= ~p['touches_outer_boundary']
    return chosen, center, x


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(reference, output_dir, include_outer_boundary=False):
    ref = read_npz(reference)
    bundle = read_npz(Path(str(ref['input_bundle'])))
    donor_index = list(bundle['roles']).index('central_pulse')
    np.testing.assert_allclose(ref['spacing_mm'], .002)
    np.testing.assert_allclose(bundle['spacing_mm'][donor_index], .002)
    np.testing.assert_array_equal(ref['states'][:3], STATES)
    maps = np.stack((bundle['labels_xz'][donor_index], *ref['labels_xz'][1:3]))
    assert maps.shape == (3, 50, 260)
    # Saved observation grid has a 1 um pitch, native centers a 2 um pitch.
    pitch = np.diff(ref['x_centers_um'])[0] / 2
    interval = ref['segment_boundaries_px'][1:3] * pitch
    scale = float(ref['scale_factors_xz'][1, 0])
    shift = float(ref['translations_xz_px'][1, 0]) * pitch - float(ref['donor_observation_extent_xz_um'][0]) * scale
    np.testing.assert_allclose(interval, [166., 351.])
    np.testing.assert_allclose([scale, shift], [1., 108.])
    if output_dir.exists():
        raise FileExistsError(output_dir)
    for folder in ('figures', 'csv', 'numpy'):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    arrays = dict(states=np.array(STATES), native_orientation_labels=maps,
                  center_interval_um=interval, spacing_zx_um=np.array([2., 2.]),
                  target_centroid_x_scale=scale, target_centroid_x_shift_um=shift,
                  reference=np.array(str(reference.resolve())), input_bundle=ref['input_bundle'],
                  target_source=np.array('central_pulse native donor labels'),
                  target_source_archive=bundle['source_archives'][donor_index],
                  skimage_version=np.array(skimage.__version__),
                  include_outer_boundary=np.bool_(include_outer_boundary),
                  filtering=np.array('4-connectivity; >=4 cells; finite minor>0; ' +
                                     ('include' if include_outer_boundary else 'exclude') + ' full-domain outer boundary'),
                  orientation_definition=np.array('shape ellipse angle in radians from array axis 0 (z), skimage convention'))
    rows, summaries, distributions, grain_maps, selections = [], [], [], [], []
    for i, state in enumerate(STATES):
        grains = connected_grain_labels(maps[i])
        p = grain_regionprops(grains)
        chosen, center, x = select_grains_by_centroid(p, interval, scale if i == 0 else 1., shift if i == 0 else 0.,
                                                        include_outer_boundary=include_outer_boundary)
        p['centroid_native_x_um'] = p['centroid_x_um'].copy()
        p['centroid_x_um'] = x
        ar = p['aspect_ratio'][chosen]
        assert ar.size and np.isfinite(ar).all() and (ar >= 1).all()
        distributions.append(ar)
        grain_maps.append(grains)
        selections.append(p['grain_id'][chosen])
        for key, value in p.items():
            arrays[f'{state}_{key}'] = value
        arrays[f'{state}_selected'] = chosen
        for j in np.flatnonzero(chosen):
            rows.append(dict(state=state, **{k: v[j] for k, v in p.items()}))
        summaries.append(dict(state=state, grain_count=len(ar), median=np.median(ar), mean=np.mean(ar),
                              p10=np.percentile(ar, 10), p90=np.percentile(ar, 90), maximum=ar.max(),
                              center_before_filter=int(center.sum()),
                              center_touching_outer_boundary=int((center & p['touches_outer_boundary']).sum()),
                              center_small_or_degenerate=int((center & ~p['shape_valid']).sum())))
    # One fixed shared grid based on all three observed ranges; no clipping.
    combined = np.concatenate(distributions)
    bins = np.linspace(combined.min(), combined.max(), 21)
    pmf = np.stack([np.histogram(a, bins)[0] / len(a) for a in distributions])
    np.testing.assert_allclose(pmf.sum(axis=1), 1)
    arrays.update(grain_labels=np.stack(grain_maps), histogram_bin_edges=bins, histogram_probability=pmf)
    np.savez_compressed(output_dir / 'numpy/center_grain_aspect.npz', **arrays)
    restored = read_npz(output_dir / 'numpy/center_grain_aspect.npz')
    for k, v in arrays.items():
        np.testing.assert_array_equal(restored[k], v)
    write_csv(output_dir / 'csv/center_grain_properties.csv', rows)
    write_csv(output_dir / 'csv/center_aspect_summary.csv', summaries)
    plot_style()
    import matplotlib.pyplot as plt
    for kind in ('hist', 'cdf'):
        fig, ax = plt.subplots(figsize=(6.4, 4.3), layout='constrained')
        for i, a in enumerate(distributions):
            if kind == 'hist':
                ax.stairs(pmf[i], bins, color=COLORS[i], label=TITLES[i], linewidth=1.5)
            else:
                ax.step(np.r_[1., np.sort(a)], np.r_[0., np.arange(1, len(a)+1)/len(a)],
                        where='post', color=COLORS[i], label=TITLES[i], linewidth=1.5)
        ax.set(xlabel='2D grain aspect ratio', ylabel='Probability per bin' if kind == 'hist' else 'Cumulative probability', xlim=(1, bins[-1]))
        ax.legend(frameon=False)
        fig.savefig(output_dir / f'figures/center_aspect_ratio_{kind}.png', dpi=600)
        plt.close(fig)
    plot_segmentation_check(grain_maps, selections, interval, shift,
                            output_dir / 'figures/center_grain_segmentation_check.png', ref,
                            read_npz(Path(str(ref['target_archive'])), ('boundary', 'boundary_extent_xz_um')))
    for row in summaries:
        print(row)


def target_component_view(grains, selected, colors, reference):
    """Map donor component colors to its constructed Center; display only.

    Components and their moments remain those of the full native donor.
    Other donors are deliberately not assigned central_pulse grain IDs.
    """
    mapped = grains[reference['donor_native_z_index'],
                    reference['donor_native_x_index'][None, :]]
    visible = ((reference['target_donor_index_x'][None, :] == 1)
               & np.isin(mapped, selected))
    rgb = np.full((*mapped.shape, 3), .93)
    rgb[visible] = colors[mapped[visible]]
    return rgb, visible


def plot_segmentation_check(grain_maps, selections, interval, shift, path, reference, target):
    """Use the constructed design Target background and its saved donor mapping."""
    plot_style()
    import matplotlib.pyplot as plt
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER
    # Shared display coordinates; full-domain segmentation is unchanged.
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.4), layout='constrained')
    rng = np.random.default_rng(0)
    for i, grains in enumerate(grain_maps):
        offset = shift if i == 0 else 0.
        extent = (offset, offset + 520, 0, 100)
        boundary = np.asarray(hard_boundary_from_ids(
            grains, boundary_renderer=EDGE_CENTERED_RENDERER))
        if i == 0:
            extent = tuple(target['boundary_extent_xz_um'])
            axes[0, i].imshow(1 - target['boundary'], cmap='gray', origin='lower',
                              extent=extent, interpolation='nearest', vmin=0, vmax=1)
        else:
            axes[0, i].imshow(1 - boundary, cmap='gray', origin='lower', extent=extent,
                              interpolation='nearest', vmin=0, vmax=1)
        colors = rng.uniform(.2, .95, (int(grains.max()) + 1, 3))
        if i == 0:
            rgb, _ = target_component_view(grains, selections[i], colors, reference)
        else:
            rgb = colors[grains]
            rgb[~np.isin(grains, selections[i])] = .93
        axes[1, i].imshow(rgb, origin='lower', extent=extent, interpolation='nearest')
        displayed_boundary = target['boundary'] if i == 0 else boundary
        overlay = np.zeros((*displayed_boundary.shape, 4))
        overlay[..., 3] = displayed_boundary
        axes[1, i].imshow(overlay, origin='lower', extent=extent, interpolation='nearest')
        axes[0, i].set_title(TITLES[i])
        for ax in axes[:, i]:
            for edge in interval:
                ax.axvline(edge, color='#cc3377', linestyle='--', linewidth=1)
            ax.set(xlabel='Sandwich x (µm)', ylabel='z (µm)',
                   xlim=(0, 520), ylim=(0, 100), xticks=np.arange(0, 501, 100))
    axes[0, 0].set_ylabel('Morphology\nz (µm)')
    axes[1, 0].set_ylabel('Selected components\nz (µm)')
    axes[1, 0].set_title('Center display; shapes fitted on full donor', fontsize=9)
    fig.savefig(path, dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--include-outer-boundary', action='store_true',
                        help='Include observed components touching full-domain boundaries')
    args = parser.parse_args()
    run(args.reference, args.output_dir, args.include_outer_boundary)
