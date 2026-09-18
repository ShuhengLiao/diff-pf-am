"""Offline native-grain segmentation and equal-case MTEX AR distributions."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.io import savemat
from skimage.measure import label

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
from diagnostics.analyze_sandwich_2d_grain_aspect import (
    connected_grain_labels, grain_regionprops,
)

DATA = ROOT / 'data'
NATIVE = DATA / 'ar/native'
STATES = ('Experimental', 'Initial', 'Calibrated')
AR_CAPTION = (
    '(c) Equal-case mean empirical CDFs of MTEX grain aspect ratio: each case '
    'is normalized by its selected grain count, then the five CDFs are averaged '
    'with equal weights. Full native grains are selected by centroid membership '
    'in the existing melt-pool ROI; the inset magnifies the unchanged steps. '
    'Experimental partitions are reconstructed from the native EBSD image '
    'boundaries with a uniform one-pixel gap repair, without image rescaling. '
)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def experimental_grains(rgb):
    """Close native black-line gaps by one pixel; assign the band to its seeds."""
    boundary = rgb.max(axis=-1) <= 60  # Existing ICCES native RGB threshold.
    repaired = ndi.binary_dilation(boundary, structure=np.ones((3, 3), dtype=bool))
    seeds, _ = ndi.label(~repaired)
    nearest = ndi.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
    # Nearest-pixel ties may leave diagonal-only islands: keep four-connectivity.
    return label(seeds[tuple(nearest)], connectivity=1, background=0).astype(np.int32)


def export():
    NATIVE.mkdir(parents=True, exist_ok=True)
    with np.load(DATA / 'plot_data.npz', allow_pickle=False) as saved:
        labels = saved['native_orientation_ids']
        masks = saved['melt_pool_masks']
        crops = saved['experimental_crop_boxes']
    assert labels.shape == (2, 5, 100, 100) and labels.max() < 30
    # Check saved native labels against the retained states, including update 27.
    metadata = json.loads((DATA / 'metadata.json').read_text())
    paths = metadata['source_paths']
    for i, state in enumerate(STATES[1:]):
        case0 = (REPO / paths['reference'] / 'reference_yz.npz' if i == 0 else
                 REPO / paths['restart'] / 'numpy/accepted_027.npz')
        archives = [case0] + [REPO / paths['cross_case'] / 'numpy' /
                              f'case{case}_{state.lower()}_yz.npz' for case in range(1, 5)]
        for case, path in enumerate(archives):
            with np.load(path, allow_pickle=False) as source:
                np.testing.assert_array_equal(labels[i, case], source['eta_yz'].argmax(-1))
    rows = []
    for state in STATES:
        for case in range(5):
            orientation = None
            background_ids = []
            if state == 'Experimental':
                with Image.open(REPO / f'data/ambench/EBSD/{case}.tif') as source:
                    rgb = np.asarray(source.convert('RGB'))
                top, bottom, left, right = crops[case]
                rgb = rgb[top:bottom, left:right]  # Remove only the archived black frame.
                grains = experimental_grains(rgb)
                # The white exterior above the specimen is not a grain, even
                # when its centroid falls inside the inherited display mask.
                background_ids = np.unique(grains[0, (rgb[0] == 255).all(axis=-1)])
                assert len(background_ids) == 1
            else:
                orientation = labels[STATES.index(state)-1, case]
                grains = connected_grain_labels(orientation)
            props = grain_regionprops(grains, spacing=(1., 1.))
            cx, cy = props['centroid_x_um'], props['centroid_z_um']
            if state == 'Experimental':
                # Inverse of ICCES's frame-crop-to-201-square display mapping.
                # Only the centroid is mapped; grain shape remains native.
                dx, dy = cx*201/grains.shape[1], cy*201/grains.shape[0]
            else:
                # ICCES expands each native cell to 2 pixels, then rotates 180°.
                dx, dy = 201-2*cx, 201-2*cy
            col = np.clip(np.floor(dx).astype(int), 0, 200)
            row = np.clip(np.floor(dy).astype(int), 0, 200)
            inside = masks[case, row, col]
            is_background = np.isin(props['grain_id'], background_ids)
            selected = inside & props['shape_valid'] & ~is_background
            source_ids = np.full(int(grains.max())+1, -1, dtype=int)
            if orientation is not None:
                source_ids[grains.ravel()] = orientation.ravel()
            for j, grain in enumerate(props['grain_id']):
                rows.append(dict(state=state, case=case, grain_id=int(grain),
                    orientation_id=int(source_ids[grain]),
                    cell_count=int(props['area_um2'][j]),
                    centroid_x_px=float(cx[j]), centroid_y_px=float(cy[j]),
                    display_x_px=float(dx[j]), display_y_px=float(dy[j]),
                    minor_axis_px=float(props['axis_minor_length_um'][j]),
                    touches_outer_boundary=int(props['touches_outer_boundary'][j]),
                    is_background=int(is_background[j]),
                    inside_roi=int(inside[j]), shape_valid=int(props['shape_valid'][j]),
                    selected=int(selected[j])))
            savemat(NATIVE / f'{state}_case{case}.mat', {'grain_labels': grains}, do_compression=True)
            print(f'{state} case {case}: {len(cx)} full grains; {inside.sum()} ROI centroids; '
                  f'{selected.sum()} pass the existing shape filter', flush=True)
    write_csv(DATA / 'ar/selection.csv', rows)


def summarize():
    rows = read_csv(DATA / 'ar/selection.csv')
    geometry = {}
    for state in STATES:
        for case in range(5):
            for item in read_csv(NATIVE / f'{state}_case{case}_geometry.csv'):
                geometry[(state, case, int(item['grain_id']))] = item
    for row in rows:
        item = geometry[(row['state'], int(row['case']), int(row['grain_id']))]
        assert int(row['cell_count']) == int(item['cell_count'])
        np.testing.assert_allclose([float(row['centroid_x_px']), float(row['centroid_y_px'])],
                                   [float(item['mtex_centroid_x_px']), float(item['mtex_centroid_y_px'])],
                                   rtol=0, atol=1e-4)  # Polygon sums at ~1200 px incur cancellation.
        row.update({key: item[key] for key in ('mtex_grain_id', 'aspect_ratio', 'area_px2')})
        if int(row['selected']):
            assert np.isfinite(float(row['aspect_ratio'])) and float(row['aspect_ratio']) >= 1
    write_csv(DATA / 'ar_grains.csv', rows)
    samples = [[np.sort([float(row['aspect_ratio']) for row in rows if row['state'] == state
                        and int(row['case']) == case and int(row['selected'])])
                for case in range(5)] for state in STATES]
    counts = np.array([[len(values) for values in cases] for cases in samples])
    assert (counts > 0).all()
    values = np.concatenate([value for cases in samples for value in cases])
    x = np.unique(np.r_[1., values, values.max()*1.02])
    cdfs = np.array([[np.searchsorted(value, x, side='right') / len(value)
                      for value in cases] for cases in samples])
    mean = cdfs.mean(axis=1)
    np.testing.assert_allclose(cdfs[:, :, -1], 1)
    assert (np.diff(cdfs, axis=-1) >= 0).all()
    np.savez_compressed(DATA / 'ar_cdf.npz', states=np.array(STATES), aspect_ratio=x,
                        case_cdf=cdfs, mean_cdf=mean, grain_counts=counts)
    meta_path = DATA / 'metadata.json'
    metadata = json.loads(meta_path.read_text())
    metadata['ar'] = dict(
        definition='MTEX 7.1.0 grain2d.aspectRatio, principalComponents of the complete native-grain boundary',
        segmentation='Simulation: four-connected components of original 30-channel orientation labels, before ROI selection. Experiment: original TIFF, archived black-frame crop only; RGB max <= 60, one-pixel 3x3 dilation to close line gaps including diagonal gaps, nearest-interior assignment of the boundary band; no resampling or ROI clipping.',
        selection='Full-grain native pixel centroid in the existing per-case ICCES ROI; >=4 native pixels, finite moment AR and minor axis >0, matching Fig.5/6; outer image-boundary grains retained and flagged. The pure-white exterior connected to the experimental top border is background, not a grain.',
        registration='Experimental centroids mapped from native frame crop to the archived 201-square ROI; simulation centroids mapped through ICCES 2x expansion and 180-degree rotation. Shape never measured on the display grid.',
        limitations='Experimental image-derived partitions depend on the one-pixel gap repair. Native raster pixels are treated as square; physical EBSD scale and independent registration are unconfirmed. Outer-image-boundary grains can be truncated by the available field of view.',
        averaging='Each case CDF is grain-count normalized; arithmetic mean of cases 0–4 evaluated at the union of every observed AR value with right-continuous steps. No pooled grains, interpolation or tail clipping.',
        grain_table='ar_grains.csv', plotting_data='ar_cdf.npz', states=list(STATES),
        roi_grains_before_filter=[[sum(r['state'] == state and int(r['case']) == case
                                      and int(r['inside_roi']) and not int(r['is_background'])
                                      for r in rows) for case in range(5)] for state in STATES],
        selected_counts=counts.tolist(), maximum_aspect_ratio=float(values.max()))
    caption = metadata['caption']
    metadata['caption'] = (caption[:caption.index('(c)')] + AR_CAPTION
                           + caption[caption.index('(d) Experimental'):])
    metadata['caption'] = metadata['caption'].replace(
        'Cases #1–#4 share the selected parameters without fitting.',
        'Case #0 is used for fitting; cases #1–#4 share the selected parameters without fitting.')
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+'\n')
    print('Selected counts:', dict(zip(STATES, counts.tolist())))
    print('Full observed AR range:', (float(values.min()), float(values.max())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('export', 'summarize'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    sentinel = DATA / ('ar/selection.csv' if args.stage == 'export' else 'ar_cdf.npz')
    if sentinel.exists() and not args.overwrite:
        raise FileExistsError(f'Use --overwrite to replace {sentinel}')
    {'export': export, 'summarize': summarize}[args.stage]()
