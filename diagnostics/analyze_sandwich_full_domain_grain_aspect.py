"""Full-XZ Sandwich aspect ratios, pooling the three constructed donor regions.

Fit components on full native donor images, then use frozen centroid ownership
within the three construction segments. Candidates use every valid full-XZ
component. Outer-boundary components are included; no Center ROI or seam mask.
"""
import argparse
from pathlib import Path

import numpy as np
import skimage

from diagnostics.analyze_sandwich_2d_grain_aspect import (
    connected_grain_labels, grain_regionprops, select_grains_by_centroid,
    read_npz, write_csv, plot_style, STATES, TITLES, COLORS,
)


def full_domain_properties(ref, bundle):
    """Return full donor moments and globally unique constructed Target IDs."""
    cuts = np.asarray(ref['segment_boundaries_px'], float).copy()
    # Final observation index 520 is the physical right edge, not x=521 um.
    cuts[-1] = 520.
    np.testing.assert_array_equal(cuts, [0., 166., 351., 520.])
    np.testing.assert_allclose(ref['scale_factors_xz'], 1.)
    shifts = ref['translations_xz_px'][:, 0] - ref['donor_observation_extent_xz_um'][0]
    donor_names = ('mild_cosine', 'central_pulse', 'constant_300')
    tables, maps, offset = [], [], 0
    for i, donor in enumerate(donor_names):
        source_index = list(bundle['roles']).index(donor)
        grains = connected_grain_labels(bundle['labels_xz'][source_index])
        p = grain_regionprops(grains)
        chosen, owned, x = select_grains_by_centroid(
            p, cuts[i:i+2], shift=shifts[i], include_outer_boundary=True)
        p['source_grain_id'] = p['grain_id'].copy()
        p['grain_id'] = p['grain_id'] + offset
        p['centroid_native_x_um'] = p['centroid_x_um'].copy()
        p['centroid_x_um'] = x
        p['source'] = np.full(len(x), donor)
        p['selected'] = chosen
        p['construction_owned'] = owned
        maps.append(grains + offset)
        tables.append(p)
        offset += int(grains.max())
    target_table = {k: np.concatenate([p[k] for p in tables]) for k in tables[0]}
    donor_maps = np.stack(maps)
    source_segment = ref['target_donor_index_x'][None, :]
    target_map = donor_maps[source_segment, ref['donor_native_z_index'],
                            ref['donor_native_x_index'][None, :]]
    all_tables, all_maps = [target_table], [target_map]
    for i, state in enumerate(STATES[1:], 1):
        grains = connected_grain_labels(ref['labels_xz'][i])
        p = grain_regionprops(grains)
        p['source_grain_id'] = p['grain_id'].copy()
        p['centroid_native_x_um'] = p['centroid_x_um'].copy()
        p['source'] = np.full(len(p['grain_id']), state)
        p['selected'] = p['shape_valid'].copy()
        p['construction_owned'] = np.ones(len(p['grain_id']), bool)
        all_tables.append(p)
        all_maps.append(grains)
    return all_tables, np.stack(all_maps), donor_maps


def plot_outputs(tables, maps, target, bins, probabilities, directory,
                 titles=TITLES, target_caption="Full target display; shapes fitted on source donors",
                 x_label="Sandwich x (µm)"):
    plot_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER

    distributions = [p['aspect_ratio'][p['selected']] for p in tables]
    for kind in ('hist', 'cdf'):
        fig, ax = plt.subplots(figsize=(6.4, 4.3), layout='constrained')
        for i, ar in enumerate(distributions):
            if kind == 'hist':
                ax.stairs(probabilities[i], bins, color=COLORS[i], label=titles[i], linewidth=1.5)
            else:
                ax.step(np.r_[1., np.sort(ar), bins[-1]],
                        np.r_[0., np.arange(1, len(ar)+1)/len(ar), 1.], where='post',
                        color=COLORS[i], label=titles[i], linewidth=1.5)
        ax.set(xlabel='2D grain aspect ratio', xlim=(1., bins[-1]),
               ylabel='Probability per bin' if kind == 'hist' else 'Cumulative probability')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.legend(frameon=False)
        fig.savefig(directory / f'full_domain_aspect_ratio_{kind}.png', dpi=600)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.4), layout='constrained')
    rng = np.random.default_rng(0)
    for i, (p, grains) in enumerate(zip(tables, maps)):
        boundary = target['boundary'] if i == 0 else np.asarray(
            hard_boundary_from_ids(grains, boundary_renderer=EDGE_CENTERED_RENDERER))
        axes[0, i].imshow(1-boundary, cmap='gray', origin='lower', extent=(0,520,0,100),
                          vmin=0, vmax=1, interpolation='nearest')
        colors = rng.uniform(.2, .95, (int(grains.max())+1, 3))
        rgb = colors[grains]
        rgb[~np.isin(grains, p['grain_id'][p['selected']])] = .93
        axes[1, i].imshow(rgb, origin='lower', extent=(0,520,0,100), interpolation='nearest')
        overlay = np.zeros((*boundary.shape, 4))
        overlay[..., 3] = boundary
        axes[1, i].imshow(overlay, origin='lower', extent=(0,520,0,100), interpolation='nearest')
        axes[0, i].set_title(titles[i])
        for ax in axes[:, i]:
            ax.set(xlabel=x_label, ylabel='z (µm)', xlim=(0,520), ylim=(0,100),
                   xticks=np.arange(0,501,100))
    axes[0, 0].set_ylabel('Morphology\nz (µm)')
    axes[1, 0].set_ylabel('Selected components\nz (µm)')
    if target_caption:
        axes[1, 0].set_title(target_caption, fontsize=9)
    fig.savefig(directory / 'full_domain_grain_segmentation_check.png', dpi=600)
    plt.close(fig)


def run(reference, output_dir):
    ref = read_npz(reference)
    bundle = read_npz(Path(str(ref['input_bundle'])))
    np.testing.assert_array_equal(ref['states'][:3], STATES)
    np.testing.assert_allclose(bundle['spacing_mm'], .002)
    np.testing.assert_allclose(ref['spacing_mm'], .002)
    assert ref['labels_xz'].shape == (4, 50, 260)
    target = read_npz(Path(str(ref['target_archive'])), ('boundary','boundary_extent_xz_um'))
    np.testing.assert_array_equal(target['boundary_extent_xz_um'], [0,520,0,100])
    tables, maps, donor_maps = full_domain_properties(ref, bundle)
    rows, summaries, distributions = [], [], []
    arrays = dict(states=np.array(STATES), grain_labels=maps, donor_grain_labels=donor_maps,
                  domain_xz_um=target['boundary_extent_xz_um'], spacing_zx_um=np.array([2.,2.]),
                  reference=np.array(str(reference.resolve())), input_bundle=ref['input_bundle'],
                  source_archives=bundle['source_archives'], skimage_version=np.array(skimage.__version__),
                  include_outer_boundary=np.bool_(True),
                  filtering=np.array('4-connectivity; >=4 cells; finite minor>0; no Center ROI; no seam mask'),
                  target_definition=np.array('Pooled full-donor shapes; centroid ownership by frozen construction segments'),
                  orientation_definition=np.array('shape ellipse angle in radians from array axis 0 (z)'))
    for state, p in zip(STATES, tables):
        keep = p['selected']
        ar = p['aspect_ratio'][keep]
        assert ar.size and np.isfinite(ar).all() and (ar >= 1.).all()
        distributions.append(ar)
        arrays.update({f'{state}_{k}':v for k,v in p.items()})
        for j in np.flatnonzero(keep):
            rows.append(dict(state=state, **{k:v[j] for k,v in p.items()}))
        summaries.append(dict(state=state, grain_count=len(ar), median=np.median(ar), mean=ar.mean(),
                              p10=np.percentile(ar,10), p90=np.percentile(ar,90), maximum=ar.max(),
                              before_shape_filter=int(p['construction_owned'].sum()),
                              included_source_boundary=int((keep & p['touches_outer_boundary']).sum())))
    combined = np.concatenate(distributions)
    bins = np.linspace(combined.min(), combined.max(), 21)
    probabilities = np.stack([np.histogram(ar,bins)[0]/len(ar) for ar in distributions])
    np.testing.assert_allclose(probabilities.sum(axis=1),1.)
    arrays.update(histogram_bin_edges=bins, histogram_probability=probabilities)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    for sub in ('figures','csv','numpy'):
        (output_dir/sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir/'numpy/full_domain_grain_aspect.npz', **arrays)
    restored = read_npz(output_dir/'numpy/full_domain_grain_aspect.npz')
    for key,value in arrays.items():
        np.testing.assert_array_equal(restored[key],value)
    write_csv(output_dir/'csv/full_domain_grain_properties.csv',rows)
    write_csv(output_dir/'csv/full_domain_aspect_summary.csv',summaries)
    plot_outputs(tables,maps,target,bins,probabilities,output_dir/'figures')
    for row in summaries:
        print(row)
    print('Target contributions:', {str(s):int(((tables[0]['source']==s)&tables[0]['selected']).sum())
                                     for s in np.unique(tables[0]['source'])})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference,args.output_dir)
