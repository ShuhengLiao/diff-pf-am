"""Fixed B2-C4 seam comparisons and exact simulation-domain extension."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

DONORS = ('mild_cosine', 'central_pulse', 'constant_300')
CURRENT = dict(left_splice=155, right_splice=345, middle_start=42, right_start=224, feather=6)

IMAGE_FIELDS = ('boundary', 'hard_boundary', 'morphology_rgb_hard', 'morphology_rgb_feathered')


def extend_full_domain(old, donors):
    """Append real donor columns without resampling the locked observation."""
    np.testing.assert_array_equal(old['source_windows_xz_px'], [[74,232,0,100], [50,235,0,100], [227,383,0,100]])
    np.testing.assert_array_equal(old['segment_boundaries_px'], [0,158,343,499])
    np.testing.assert_array_equal(old['boundary_extent_xz_um'], [8,506,0,100])
    np.testing.assert_array_equal(old['scale_factors_xz'], np.ones((3,2)))
    np.testing.assert_array_equal(old['translations_xz_px'], [[-74,0],[108,0],[116,0]])
    np.testing.assert_array_equal(old['donor_names'], DONORS)
    if not bool(old['target_locked']) or int(old['feather_width_px']) != 4 or float(old['boundary_beta']) != 10:
        raise ValueError('Expected the locked 4 px feather target with beta=10')
    for name, source, start, lo, hi in zip(DONORS, old['source_archives'], (74,50,227), (0,158,343), (158,343,499), strict=True):
        if str(donors[f'{name}_source_archive']) != str(source):
            raise ValueError(f'Source archive changed: {name}')
        for field, reference in [('boundary','hard_boundary'), ('morphology_rgb','morphology_rgb_hard')]:
            a = donors[f'{name}_{field}']
            if a.shape[:2] != (101,499) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f'Invalid donor pixels: {name}/{field}')
            np.testing.assert_array_equal(a[:,start:start+hi-lo], old[reference][:,lo:hi])
    result = dict(old)
    for field in IMAGE_FIELDS:
        source_field = 'morphology_rgb' if field.startswith('morphology') else 'boundary'
        original = old[field]
        expected_shape = (101,499,3) if source_field == 'morphology_rgb' else (101,499)
        if original.shape != expected_shape or original.dtype != np.float32 or not np.isfinite(original).all():
            raise ValueError(f'Invalid locked array: {field}')
        left = donors[f'mild_cosine_{source_field}'][:,66:74]
        right = donors[f'constant_300_{source_field}'][:,383:397]
        result[field] = np.concatenate((left, original, right), axis=1)
        np.testing.assert_array_equal(result[field][:,8:507], original)
        np.testing.assert_array_equal(result[field][:,:8], left)
        np.testing.assert_array_equal(result[field][:,507:], right)
    provenance = dict(original=json.loads(str(old['provenance_json'])),
        operation='concatenate retained donor pixels; central arrays copied verbatim',
        left_source_columns=[66,74], right_source_columns=[383,397],
        old_target_columns_in_new=[8,507], donor_rasterization_commit='76017e5',
        source_index_space='retained 101x499 donor observation, not full simulation column index',
        pf_calls=0, backward_calls=0, optimizer_calls=0)
    result.update(schema_version=np.int32(3), shape=np.array([101,521], np.int32),
        fixed_observation_bbox=np.array([0,50,0,260], np.int32),
        boundary_extent_xz_um=np.array([0,520,0,100], np.float64),
        segment_boundaries_px=np.array([0,166,351,521], np.int32),
        source_windows_xz_px=np.array([[66,232,0,100],[50,235,0,100],[227,397,0,100]], np.int64),
        translations_xz_px=np.array([[-66,0],[116,0],[124,0]], np.float64),
        old_target_columns=np.array([8,507], np.int32),
        provenance_json=np.asarray(json.dumps(provenance)),
        observation_note=np.asarray('Simulation-full-domain extension; original 499 columns and internal feather copied exactly; no outer feather.'))
    return result


def write_full_domain(donor_path, previous, output):
    """Save lossless numeric arrays and native-size visual previews only."""
    from PIL import Image

    def read(path):
        with np.load(path, allow_pickle=False) as a:
            return {k:a[k] for k in a.files}

    old, donors = read(previous), read(donor_path)
    full = extend_full_domain(old, donors)
    name = 'sandwich_target_full_domain_0_520'
    paths = [output/'numpy'/f'{name}.npz', output/'figures'/f'{name}.png',
             output/'figures'/f'{name}_boundary.png',
             output/'figures/sandwich_target_full_domain_comparison.png']
    if any(p.exists() for p in paths):
        raise FileExistsError('Refusing to overwrite full-domain target outputs')
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    full['parent_target_archive'] = np.asarray(str(previous.resolve()))
    np.savez_compressed(paths[0], **full)
    restored = read(paths[0])
    for key in full:
        np.testing.assert_array_equal(restored[key], full[key])
        assert restored[key].dtype == full[key].dtype

    def pixels(a):
        return np.rint(np.clip(a[::-1],0,1)*255).astype(np.uint8)

    for path, values in [(paths[1], restored['morphology_rgb_feathered']),
                         (paths[2], 1-restored['boundary'])]:
        Image.fromarray(pixels(values)).save(path)
        np.testing.assert_array_equal(np.asarray(Image.open(path)), pixels(values))
        original = old['morphology_rgb_feathered'] if values.ndim == 3 else 1-old['boundary']
        np.testing.assert_array_equal(np.asarray(Image.open(path))[:,8:507], pixels(original))
    plot_full_domain_comparison(old, restored, paths[3])
    print(json.dumps(dict(old_shape=list(old['boundary'].shape), new_shape=list(restored['boundary'].shape),
        left_extension_shape=[101,8], right_extension_shape=[101,14],
        central_499_exact={k:bool(np.array_equal(old[k],restored[k][:,8:507])) for k in IMAGE_FIELDS},
        physical_extent=restored['boundary_extent_xz_um'].tolist(),
        npz_roundtrip=True, png_pixels_exact=True, outputs=[str(p.resolve()) for p in paths])), flush=True)


def plot_full_domain_comparison(old, restored, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style
    plt.rcParams.update({'font.family':'Arial', 'font.size':10, 'axes.grid':False,
        'xtick.direction':'in', 'ytick.direction':'in', 'mathtext.fontset':'custom',
        'mathtext.rm':'Arial', 'mathtext.it':'Arial:italic', 'mathtext.bf':'Arial:bold'})
    fig, axes = plt.subplots(2,1,figsize=(10,4.2), sharex=True)
    for ax, a, extent, label in zip(axes, (old,restored), ([8,506,0,100],[0,520,0,100]),
            ('Old target, x=8–506 µm','New full-domain target, x=0–520 µm'), strict=True):
        ax.imshow(a['morphology_rgb_feathered'], origin='lower', extent=extent, interpolation='nearest', aspect='equal')
        ax.set(xlim=(0,520), ylim=(0,100), ylabel='z (µm)', yticks=(0,50,100))
        ax.text(0,1.18,label,transform=ax.transAxes)
    for x in (8,506):
        axes[1].axvline(x,color='0.35',lw=.6,alpha=.6,ls='--')
    axes[1].set(xlabel='x (µm)', xticks=(0,8,100,200,300,400,506,520))
    # Closely spaced endpoint ticks retain markers but omit crowded labels.
    axes[1].set_xticklabels(('0','','100','200','300','400','','520'))
    for x, align in ((8,'left'),(506,'right')):
        axes[1].text(x,103,f'{x} µm',ha=align,va='bottom',fontsize=8,color='0.35')
    fig.tight_layout()
    apply_relative_frame_style(axes)
    fig.savefig(destination,dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def construct(data, template, parameters):
    from src.pf.tasks.stochastic_gradient.refine_sandwich_target_2um import transformed_strip, compose, observation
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
    from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as observation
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
    from src.pf.tasks.stochastic_gradient.collect_sandwich_donors_2um import show, save
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 1, figsize=(12, 2.25*len(items)))
    for ax, (name, d) in zip(np.atleast_1d(axes), items, strict=True):
        show(ax, d[key], name, gray)
    save(fig, axes, destination)


def run(donor_dir, previous, config, output):
    from src.pf.tasks.stochastic_gradient.refine_sandwich_target_2um import observation, style, write_csv
    from src.pf.tasks.stochastic_gradient.build_sandwich_target_2um import plot_density_archive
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
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--extend-full-domain', action='store_true')
    args = parser.parse_args()
    if args.extend_full_domain:
        write_full_domain(args.donors, args.previous, args.output_dir)
    else:
        if args.config is None:
            parser.error('--config is required for seam comparison')
        run(args.donors, args.previous, json.loads(args.config.read_text()), args.output_dir)
