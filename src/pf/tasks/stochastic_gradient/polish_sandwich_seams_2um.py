"""Small staged seam comparisons for the fixed B2-C4 donor composition."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from src.pf.tasks.stochastic_gradient.refine_sandwich_target_2um import (
    transformed_strip, compose, observation, style, show, save, write_csv,
)
from src.pf.tasks.stochastic_gradient.build_sandwich_target_2um import plot_density_archive

DONORS = ('mild_cosine', 'central_pulse', 'constant_300')
CURRENT = dict(left_splice=155, right_splice=345, middle_start=42, right_start=224, feather=6)


def construct(data, template, parameters):
    p = {**CURRENT, **parameters}
    cuts = [0, p['left_splice'], p['right_splice'], 499]
    segments = list(zip(cuts[:-1], cuts[1:]))
    starts = [74, p['middle_start'], p['right_start']]
    band = p['feather']
    if band not in (4, 6, 8) or any(hi <= lo for lo, hi in segments):
        raise ValueError('Expected ordered segments and a 4/6/8 px feather')
    boundaries, colors, masks, transforms = [], [], [], []
    for name, start, (lo, hi) in zip(DONORS, starts, segments, strict=True):
        d = data[name]
        spec = dict(source_window_xz_px=[start, start + hi-lo, 0, 100])
        strip, transform = transformed_strip(d['boundary'], spec, (lo, hi), band)
        rgb, _ = transformed_strip(d['morphology_rgb'], spec, (lo, hi), band)
        # Same categorical center-cell mapping used by the retained IPF renderer.
        zi = np.clip((np.arange(101)-1)//2, 0, 49)
        xi = np.clip((np.arange(521)-1)//2, 0, 259)
        mask = d['melted_xz'][zi[:, None], xi[None, :]][:, 8:507].astype(np.float32)
        projected, _ = transformed_strip(mask, spec, (lo, hi), band)
        boundaries.append(strip); colors.append(rgb); masks.append(projected); transforms.append(transform)
    hard, boundary = compose(boundaries, segments, band)
    hard_rgb, rgb = compose(colors, segments, band)
    hard_mask, _ = compose(masks, segments, band)
    fields = dict(template)
    fields.update(boundary=boundary, hard_boundary=hard,
        morphology_rgb_hard=hard_rgb, morphology_rgb_feathered=rgb,
        shape=np.asarray([101, 499], np.int32), fixed_observation_bbox=np.asarray(observation.BBOX, np.int32),
        boundary_beta=np.float32(10), boundary_extent_xz_um=np.asarray(observation.EXTENT), vgg_vertical_flip=np.bool_(True),
        segment_boundaries_px=np.asarray(cuts, np.int32), donor_names=np.asarray(DONORS),
        source_windows_xz_px=np.asarray([t['source_window_xz_px'] for t in transforms]),
        translations_xz_px=np.asarray([[t['translation_x_px'], 0.] for t in transforms]),
        scale_factors_xz=np.ones((3, 2), np.float64), feather_width_px=np.int32(band),
        source_archives=np.asarray([str(data[n]['source_archive']) for n in DONORS]),
        provenance_json=np.asarray(json.dumps(dict(parameters=p, transforms=transforms, donors=DONORS))),
        observation_note=np.asarray('Fixed B2-C4 donors, integer crop/translation and narrow crossfade only; no scaling or vertical shift.'))
    validate(fields)
    if not (hard_mask >= .5).any(axis=0).all():
        raise ValueError('Missing morphology-front support in a donor column')
    return fields, np.argmax(hard_mask >= .5, axis=0)


def validate(d):
    for key in ('boundary', 'hard_boundary'):
        if d[key].shape != (101, 499) or d[key].dtype != np.float32 or not np.isfinite(d[key]).all():
            raise ValueError('Invalid target boundary')
    np.testing.assert_array_equal(d['shape'], [101, 499])
    np.testing.assert_array_equal(d['fixed_observation_bbox'], [0, 50, 4, 253])
    np.testing.assert_array_equal(d['boundary_extent_xz_um'], [8, 506, 0, 100])
    np.testing.assert_array_equal(d['scale_factors_xz'], np.ones((3, 2)))
    np.testing.assert_array_equal(d['translations_xz_px'][:, 1], 0)
    np.testing.assert_array_equal(d['donor_names'], DONORS)
    if float(d['boundary_beta']) != 10 or not bool(d['vgg_vertical_flip']):
        raise ValueError('Changed observation semantics')
    if any(k in d for k in ('eta', 'q', 'P_active', 'P_visual', 'nucleation_history')):
        raise ValueError('Synthetic observation must not contain a physical process/state')
    outside = np.ones(499, bool)
    half = int(d['feather_width_px'])//2
    for seam in d['segment_boundaries_px'][1:-1]:
        outside[seam-half:seam+half] = False
    np.testing.assert_array_equal(d['boundary'][:, outside], d['hard_boundary'][:, outside])


def diagnostics(name, d, front):
    rows, profiles = [], []
    density = d['boundary'].mean(axis=0)
    square = np.square(d['boundary']).mean(axis=0)
    for side, seam in zip(('left', 'right'), d['segment_boundaries_px'][1:-1], strict=True):
        left = float(np.median(front[seam-10:seam-3]))
        right = float(np.median(front[seam+3:seam+10]))
        flank = np.concatenate([density[seam-12:seam-4], density[seam+4:seam+12]])
        rows.append(dict(candidate=name, seam=side, target_seam_px=int(seam),
            front_left_um=left, front_right_um=right, front_mismatch_um=abs(left-right),
            boundary_density_left=float(density[seam-12:seam-4].mean()),
            boundary_density_right=float(density[seam+4:seam+12].mean()),
            boundary_squared_mean=float(square[seam-12:seam+13].mean()),
            stripe_density_excess=float(density[seam-2:seam+3].max()-np.quantile(flank, .9))))
        for dx in range(-12, 13):
            profiles.append(dict(candidate=name, seam=side, offset_px=dx,
                density=float(density[seam+dx]), boundary_squared_mean=float(square[seam+dx]),
                front_height_um=int(front[seam+dx])))
    return rows, profiles


def sheet(items, key, destination, gray=False):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 1, figsize=(12, 2.25*len(items)))
    for ax, (name, d) in zip(np.atleast_1d(axes), items, strict=True):
        show(ax, d[key], name, gray)
    save(fig, axes, destination)


def run(donor_dir, previous, config, output):
    style()
    data = {n: observation.read(donor_dir/'numpy'/f'{n}.npz') for n in DONORS}
    template = observation.read(previous)
    validate(template)
    current, _ = construct(data, template, CURRENT)
    for key in ('boundary', 'hard_boundary', 'morphology_rgb_feathered'):
        np.testing.assert_array_equal(current[key], template[key])
    output.mkdir(parents=True, exist_ok=False)
    items, rows, profiles = [], [], []
    for name, parameters in config['candidates'].items():
        d, front = construct(data, template, parameters)
        items.append((name, d))
        dr, pr = diagnostics(name, d, front)
        rows.extend(dr); profiles.extend(pr)
    write_csv(output/'seam_metrics.csv', rows)
    write_csv(output/'seam_profiles.csv', profiles)
    (output/'config.json').write_text(json.dumps(config, indent=2))
    sheet(items, 'morphology_rgb_feathered', output/'morphology_comparison.png')
    sheet(items, 'boundary', output/'boundary_comparison.png', True)
    print(json.dumps(rows), flush=True)
    if not config.get('winner'):
        return
    winner = config['winner']
    d = dict(items)[winner]
    d['target_locked'] = np.bool_(True)
    final = output/'final'
    for sub in ('figures', 'numpy', 'reports'):
        (final/sub).mkdir(parents=True)
    target_path = final/'numpy/winner_target.npz'
    np.savez_compressed(target_path, **d)
    restored = observation.read(target_path)
    validate(restored)
    for key in ('boundary', 'hard_boundary', 'source_windows_xz_px', 'translations_xz_px'):
        np.testing.assert_array_equal(restored[key], d[key])
    if np.array_equal(restored['boundary'], restored['hard_boundary']):
        raise ValueError('Expected an actual feathered target, not the hard splice')
    sheet([(winner, restored)], 'morphology_rgb_feathered', final/'figures/final_morphology.png')
    sheet([(winner, restored)], 'boundary', final/'figures/final_soft_boundary.png', True)
    sheet([(winner+' hard splice', restored)], 'hard_boundary', final/'figures/hard_splice_reference.png', True)
    sheet(items, 'morphology_rgb_feathered', final/'figures/comparison_with_previous.png')
    sheet(items, 'boundary', final/'figures/boundary_comparison_with_previous.png', True)
    from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity
    visual = LocalWassersteinDensity(restored['boundary'][None])
    scores = []
    with visual.torch.no_grad():
        for reference, a in [('constant_300', data['constant_300']['boundary']), ('target_self', restored['boundary'])]:
            wd, density, scales = visual.raw_terms(visual.torch.tensor(a[None]))
            record = dict(reference=reference, wd=float(wd), density=float(density),
                boundary_mse=float(np.mean((a.astype(np.float64)-restored['boundary'])**2)))
            record.update({f'density_{s}px':float(v) for s,v in zip((5,15,31), scales, strict=True)})
            if not all(np.isfinite(v) for v in list(record.values())[1:]):
                raise ValueError('Nonfinite target sanity score')
            if reference == 'target_self' and any(v != 0 for v in list(record.values())[1:]):
                raise ValueError('Target self scores must be exactly zero')
            scores.append(record)
        maps = np.stack([m.numpy()[0,0] for m in visual.density_maps(visual.torch.tensor(restored['boundary'][None]))])
    # Retain diagnostic arrays with candidates; final contains only the requested target and plots.
    np.savez_compressed(output/'density_maps.npz', maps=maps, sizes_px=np.array([5,15,31]))
    plot_density_archive(output/'density_maps.npz', final/'figures/final_density_maps.png', winner)
    write_csv(final/'reports/metrics.csv', scores)
    provenance = dict(winner=winner, target_locked=True, parameters=config['candidates'][winner],
        donor_names=DONORS, source_windows_xz_px=restored['source_windows_xz_px'].tolist(),
        segment_boundaries_px=restored['segment_boundaries_px'].tolist(),
        x_translations_px=restored['translations_xz_px'][:,0].tolist(),
        scale_x=1, scale_z=1, z_shift=0, feather_width_px=int(restored['feather_width_px']),
        beta=10, roi=[0,50,4,253], shape=[101,499], extent_xz_um=[8,506,0,100],
        vertical_flip=True, source_archives=restored['source_archives'].tolist(),
        visual_selection=config.get('visual_selection'), seam_diagnostics=rows,
        diagnostic_definition='Front mismatch: medians at offsets -10:-3 and +3:+10 on hard-composed derived melt mask; squared boundary mean is image energy, not physical grain energy.',
        sanity=dict(final_feathered_boundary=True, exact_self_zero=True, finite=True, roundtrip=True,
                    previous_target_reproduced_exactly=True, pf_calls=0, backward_calls=0, optimizer_calls=0))
    (final/'reports/provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(scores), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donors', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.donors, args.previous, json.loads(args.config.read_text()), args.output_dir)
