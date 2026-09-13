"""Recover full-XZ grain aspect ratios with the unchanged Sandwich definitions."""
import argparse
from pathlib import Path
import numpy as np
import skimage

from diagnostics.analyze_sandwich_2d_grain_aspect import (
    connected_grain_labels, grain_regionprops, read_npz, write_csv,
)
from diagnostics.analyze_sandwich_full_domain_grain_aspect import plot_outputs


def run(input_bundle, output_dir):
    bundle = read_npz(input_bundle)
    best = int(bundle['best_update'])
    states = ['Target', 'u0', f'u{best}']
    np.testing.assert_array_equal(bundle['states'], states)
    np.testing.assert_allclose(bundle['spacing_zx_um'], [2.,2.])
    np.testing.assert_array_equal(bundle['domain_xz_um'], [0,520,0,100])
    assert bundle['labels_xz'].shape == (3,50,260)
    rows, summaries, tables, maps, distributions = [], [], [], [], []
    arrays = dict(**bundle, input_bundle=np.array(str(input_bundle.resolve())),
                  skimage_version=np.array(skimage.__version__),
                  filtering=np.array('4-connectivity; >=4 cells; finite minor>0; include outer boundary; full XZ; no ROI'),
                  orientation_definition=np.array('shape ellipse angle in radians from array axis 0 (z)'))
    for state, labels in zip(states,bundle['labels_xz']):
        grains = connected_grain_labels(labels)
        p = grain_regionprops(grains)
        p['selected'] = p['shape_valid'].copy()
        ar = p['aspect_ratio'][p['selected']]
        assert ar.size and np.isfinite(ar).all() and (ar>=1).all()
        maps.append(grains);tables.append(p);distributions.append(ar)
        arrays.update({f'{state}_{k}':v for k,v in p.items()})
        for j in np.flatnonzero(p['selected']):
            rows.append(dict(state=state,**{k:v[j] for k,v in p.items()}))
        summaries.append(dict(state=state,grain_count=len(ar),median=np.median(ar),mean=ar.mean(),
                              p10=np.percentile(ar,10),p90=np.percentile(ar,90),maximum=ar.max(),
                              before_shape_filter=len(p['grain_id']),
                              included_source_boundary=int((p['selected']&p['touches_outer_boundary']).sum())))
    combined = np.concatenate(distributions)
    bins = np.linspace(combined.min(),combined.max(),21)
    probabilities = np.stack([np.histogram(ar,bins)[0]/len(ar) for ar in distributions])
    np.testing.assert_allclose(probabilities.sum(axis=1),1.)
    arrays.update(grain_labels=np.stack(maps),histogram_bin_edges=bins,histogram_probability=probabilities)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    for sub in ('numpy','csv','figures'):
        (output_dir/sub).mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output_dir/'numpy/full_domain_grain_aspect.npz',**arrays)
    restored = read_npz(output_dir/'numpy/full_domain_grain_aspect.npz')
    for k,v in arrays.items():
        np.testing.assert_array_equal(restored[k],v)
    write_csv(output_dir/'csv/full_domain_grain_properties.csv',rows)
    write_csv(output_dir/'csv/full_domain_aspect_summary.csv',summaries)
    plot_outputs(tables,maps,dict(boundary=bundle['target_boundary']),bins,probabilities,output_dir/'figures',
                 titles=('Target','Initial u0',f'Best u{best}'),target_caption=None,x_label='x (µm)')
    for row in summaries:
        print(row)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-bundle',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run(args.input_bundle,args.output_dir)
