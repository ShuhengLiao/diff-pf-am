"""Strict native-grid ROI clipping and equal-case MTEX AR distributions."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.io import loadmat, savemat
from skimage.measure import label

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
from diagnostics.analyze_sandwich_2d_grain_aspect import (
    connected_grain_labels, grain_regionprops,
)

DATA = ROOT / 'data'
NATIVE = DATA / 'ar/native'
ROI = DATA / 'ar/roi'
STATES = ('Experimental', 'Initial', 'Calibrated')
AR_CAPTION = (
    '(c) Equal-case mean empirical CDFs of MTEX grain aspect ratio: each case '
    'is normalized by its selected grain count, then the five CDFs are averaged '
    'with equal weights. Native grain partitions are pixel-clipped to the '
    'existing melt-pool ROI, disconnected remnants are relabeled, and the '
    'same validity filter is applied after clipping; background is excluded. '
    'The inset magnifies the unchanged steps. '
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
    ROI.mkdir(parents=True, exist_ok=True)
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
            native_path = NATIVE / f'{state}_case{case}.mat'
            # Preserve the already reconstructed complete native partitions.
            grains = loadmat(native_path)['grain_labels'] if native_path.exists() else None
            if state == 'Experimental':
                with Image.open(REPO / f'data/ambench/EBSD/{case}.tif') as source:
                    rgb = np.asarray(source.convert('RGB'))
                top, bottom, left, right = crops[case]
                rgb = rgb[top:bottom, left:right]  # Remove only the archived black frame.
                if grains is None:
                    grains = experimental_grains(rgb)
                # The white exterior is background even where the inherited
                # display mask overlaps it.
                background_ids = np.unique(grains[0, (rgb[0] == 255).all(axis=-1)])
                assert len(background_ids) == 1
            else:
                orientation = labels[STATES.index(state)-1, case]
                if grains is None:
                    grains = connected_grain_labels(orientation)
            if not native_path.exists():
                savemat(native_path, {'grain_labels': grains}, do_compression=True)
            native_roi = map_roi(masks[case], grains.shape, state)
            clipped = label(np.where(native_roi & ~np.isin(grains, background_ids), grains, 0),
                            connectivity=1, background=0).astype(np.int32)
            assert not clipped[~native_roi].any()
            active = clipped > 0
            source_grains = np.zeros(int(clipped.max())+1, dtype=int)
            source_grains[clipped[active]] = grains[active]
            np.testing.assert_array_equal(source_grains[clipped[active]], grains[active])
            props = grain_regionprops(clipped, spacing=(1., 1.))
            cx, cy = props['centroid_x_um'], props['centroid_z_um']
            if state == 'Experimental':
                dx, dy = cx*201/grains.shape[1], cy*201/grains.shape[0]
            else:
                # ICCES expands each native cell to 2 pixels, then rotates 180°.
                dx, dy = 201-2*cx, 201-2*cy
            selected = props['shape_valid']
            source_ids = np.full(int(clipped.max())+1, -1, dtype=int)
            if orientation is not None:
                source_ids[clipped[active]] = orientation[active]
                np.testing.assert_array_equal(source_ids[clipped[active]], orientation[active])
            roi_edge = native_roi & ~ndi.binary_erosion(native_roi)
            edge_ids = np.unique(clipped[roi_edge])
            for j, grain in enumerate(props['grain_id']):
                rows.append(dict(state=state, case=case, grain_id=int(grain),
                    source_grain_id=int(source_grains[grain]),
                    orientation_id=int(source_ids[grain]),
                    cell_count=int(props['area_um2'][j]),
                    centroid_x_px=float(cx[j]), centroid_y_px=float(cy[j]),
                    display_x_px=float(dx[j]), display_y_px=float(dy[j]),
                    minor_axis_px=float(props['axis_minor_length_um'][j]),
                    touches_outer_boundary=int(props['touches_outer_boundary'][j]),
                    touches_roi_boundary=int(grain in edge_ids),
                    shape_valid=int(props['shape_valid'][j]),
                    selected=int(selected[j])))
            savemat(ROI / f'{state}_case{case}.mat',
                    {'grain_labels': clipped, 'roi_mask': native_roi,
                     'selected_grain_ids': props['grain_id'][selected],
                     'source_grain_ids': source_grains}, do_compression=True)
            print(f'{state} case {case}: {len(cx)} clipped components; '
                  f'{selected.sum()} pass the existing shape filter', flush=True)
    write_csv(DATA / 'ar/selection.csv', rows)
    plot_roi_check()


def map_roi(mask, shape, state):
    """Nearest ROI pixel at each native center, using the saved ICCES mapping."""
    height, width = shape
    if state == 'Experimental':
        row = np.floor((np.arange(height)+.5)*201/height).astype(int)
        col = np.floor((np.arange(width)+.5)*201/width).astype(int)
    else:
        # Native center c+.5 -> display coordinate 201-2*(c+.5).
        row, col = 200-2*np.arange(height), 200-2*np.arange(width)
    return mask[np.clip(row, 0, 200)[:, None], np.clip(col, 0, 200)[None, :]]


def plot_roi_check():
    """Native-aspect overlays of measured components and the inherited ROI."""
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    fig, axes = plt.subplots(3, 5, figsize=(12, 8))
    for i, state in enumerate(STATES):
        for case, ax in enumerate(axes[i]):
            saved = loadmat(ROI / f'{state}_case{case}.mat')
            grains, roi = saved['grain_labels'], saved['roi_mask'].astype(bool)
            measured = np.isin(grains, saved['selected_grain_ids'].ravel())
            assert not measured[~roi].any() and not measured[grains == 0].any()
            colors = plt.get_cmap('tab20')(np.arange(grains.max()+1) % 20 / 19)[:, :3]
            rgb = colors[grains]
            rgb[~measured] = 1.
            rgb[find_boundaries(grains, mode='inner') & measured] = .15
            # Display simulation in panel d's orientation, without rescaling.
            if state != 'Experimental':
                rgb, roi = np.rot90(rgb, 2), np.rot90(roi, 2)
            ax.imshow(rgb, interpolation='nearest')
            padded = np.pad(roi, 1)
            ax.contour(np.arange(padded.shape[1])-1, np.arange(padded.shape[0])-1,
                       padded, levels=[.5], colors=['#D62728'], linewidths=.6)
            ax.set(xlim=(-.5, roi.shape[1]-.5), ylim=(roi.shape[0]-.5, -.5),
                   xticks=[], yticks=[])
            if i == 0:
                ax.set_title(f'Case {case}')
            if case == 0:
                ax.set_ylabel(state)
    fig.tight_layout()
    fig.savefig(DATA / 'ar/roi_check.png', dpi=180)
    plt.close(fig)


def summarize():
    rows = read_csv(DATA / 'ar/selection.csv')
    geometry = {}
    for state in STATES:
        for case in range(5):
            for item in read_csv(ROI / f'{state}_case{case}_geometry.csv'):
                geometry[(state, case, int(item['grain_id']))] = item
    for row in rows:
        item = geometry[(row['state'], int(row['case']), int(row['grain_id']))]
        assert int(row['cell_count']) == int(item['cell_count'])
        np.testing.assert_allclose([float(row['centroid_x_px']), float(row['centroid_y_px'])],
                                   [float(item['mtex_centroid_x_px']), float(item['mtex_centroid_y_px'])],
                                   rtol=0, atol=1e-3)  # MTEX dummy-site jitter is <0.001 native px.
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
        definition='MTEX 7.1.0 grain2d.aspectRatio, principalComponents of each ROI-clipped native component boundary; calcGrains uses only positive-ID pixels and alpha=0 to prevent background filling.',
        segmentation='Preserved full native partitions in ar/native: simulation four-connected components of original 30-channel orientation labels; experiment original TIFF with archived black-frame crop, RGB max <=60, uniform one-pixel 3x3 dilation and nearest-interior assignment of the boundary band. No shape resampling.',
        selection='Strict pixelwise melt-pool ROI clipping on the native grid; outside pixels and experimental pure-white exterior are background (ID 0). Four-connected remnants of each original grain are relabeled separately. Apply >=4 native pixels, finite moment AR and minor axis >0 after clipping, matching the existing Fig.5/6 validity filter. Image- and ROI-boundary grains retained and flagged; no centroid selection.',
        registration='Nearest-neighbor mask lookup at every native pixel center. Experimental frame-crop coordinates map to the archived 201-square ROI; simulation coordinates use ICCES 2x expansion and 180-degree rotation. Only the mask is mapped; native grain pixel aspect ratio is unchanged.',
        limitations='Experimental image-derived partitions depend on the one-pixel gap repair. Native raster pixels are treated as square; physical EBSD scale and independent registration are unconfirmed. Outer-image-boundary grains can be truncated by the available field of view.',
        averaging='Each case CDF is grain-count normalized; arithmetic mean of cases 0–4 evaluated at the union of every observed AR value with right-continuous steps. No pooled grains, interpolation or tail clipping.',
        grain_table='ar_grains.csv', plotting_data='ar_cdf.npz', states=list(STATES),
        full_partitions='ar/native', statistical_partitions='ar/roi', roi_overlay='ar/roi_check.png',
        roi_grains_before_filter=[[sum(r['state'] == state and int(r['case']) == case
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
