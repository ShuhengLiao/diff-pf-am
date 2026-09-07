"""One 100/100 total value-and-gradient with frozen 300/300 normalization."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import diagnose_50w50w_wd_density_u0_2um as previous

from src.pf.tasks.stochastic_gradient.diagnose_150w150w_wd_density_u0_2um import physical_state

prior, wd, reference, base = previous.prior, previous.wd, previous.reference, previous.base


def spatial_terms(visual, boundary):
    """Attribute existing full-image terms by fixed x position; preserve their sum."""
    torch = visual.torch
    split = 249. / 499.  # Existing back-region start; native x=257 um.
    def parts(field):
        width = field.shape[-1]
        front = torch.clamp(split * width - torch.arange(width, dtype=field.dtype), 0., 1.)
        return torch.stack(((field * front).mean(), (field * (1.-front)).mean()))
    with torch.no_grad():
        x = torch.tensor(boundary[None])
        features = visual.model(visual.prepare(x), num_scales=3)
        wd_parts = torch.zeros(2)
        for f, target, (tm, tv), weights in zip(features, visual.target_features,
                visual.target_stats, visual.weights, strict=True):
            means, variances = visual.feature_wd.multi_level_stats(f)
            wd_parts += parts(weights[0] * (f-target).square())
            for level in range(5):
                distance = ((means[level]-tm[level]).square() +
                    (torch.sqrt(torch.clamp(variances[level], min=1e-8)) -
                     torch.sqrt(torch.clamp(tv[level], min=1e-8))).square())
                wd_parts += parts(weights[level+1] * distance)
        density_parts = torch.stack([parts((a-b).square()) for a,b in zip(
            visual.density_maps(x), visual.target_density, strict=True)]).mean(0)
        raw, density, _ = visual.raw_terms(x)
        np.testing.assert_allclose(float(wd_parts.sum()), float(raw), rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(float(density_parts.sum()), float(density), rtol=2e-6, atol=1e-9)
    rows = []
    for i, region in enumerate(('front','back')):
        w, d = float(wd_parts[i]), float(density_parts[i])
        rows.append(dict(region=region, wd_raw_contribution=w, density_raw_contribution=d,
                         wd_normalized_contribution=w/visual.scales['wd0'],
                         density_normalized_contribution=d/visual.scales['density0']))
    return rows


def run(args):
    import jax
    import jax.numpy as jnp

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('FP32 GPU execution required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('physical GPU1 required')
    ref_cfg, control, _, target, _ = prior.load_inputs(args.input_dir)
    scales_path = args.comparison_dir/'reports/normalization.json'
    scales = json.loads(scales_path.read_text())['scales']
    formal_cfg = json.loads((args.comparison_dir/'reports/run_config.json').read_text())
    if scales != formal_cfg['normalization']:
        raise RuntimeError('formal 300/300 normalization mismatch')
    visual = wd.LocalWassersteinDensity(target['boundary'][None], scales=scales)
    for key, value in ref_cfg['loss_settings'].items():
        if visual.metadata[key] != value:
            raise RuntimeError(f'changed loss setting: {key}')
    q0 = np.full(12, 100./700., np.float32)
    power = np.float32(700.) * (control['basis_matrix'].astype(np.float32) @ q0)
    np.testing.assert_allclose(power, 100., rtol=0, atol=1e-4)
    cfg = dict(source_commit=args.source_commit, reference_commit=prior.REFERENCE_COMMIT,
               physical_gpu=1, initial=dict(seed=2, power_W=100., q=q0.tolist()),
               physics=reference.PHYSICS, controller=dict(dof=12, power_scale_W=700.),
               target_archive=str((args.input_dir/'forward/numpy/target.npz').resolve()),
               comparison_directory=str(args.comparison_dir), reference50_directory=str(args.reference50_dir), reference150_directory=str(args.reference150_dir),
               loss=dict(fixed_bbox=list(reference.BBOX), boundary_beta=10., vertical_flip=True,
                         formula='WD/WD0_300 + density/density0_300'),
               normalization=scales, normalization_source=str(scales_path),
               optimizer_updates=0, visual_loss=visual.metadata,
               versions=dict(jax=jax.__version__, torch=visual.torch.__version__))
    base._atomic_json(args.output_dir/'reports/run_config.json', cfg)
    exp = prior.build_experiment(args, target, control, q0, visual, ref_cfg)
    cfg['source_metadata'] = exp['source_metadata']
    base._atomic_json(args.output_dir/'reports/run_config.json', cfg)
    wd.event('u0_total_value_gradient_started', normalization=scales)
    result, seconds = base._run_compiled(exp['gradient_compiled'], jnp.asarray(q0))
    (value, aux), gradient = jax.device_get(result)
    if gradient.shape != (12,) or gradient.dtype != np.float32 or not np.isfinite(gradient).all():
        raise RuntimeError('invalid total q gradient')
    # Save the sole value-and-gradient primal; thermal-only Tmax does not run PF.
    state, row = wd.capture(args, exp, visual, 0, q0, value, aux, seconds, wd.thermal_functions(exp), gradient)
    prior.save_morphology(args, exp, state, aux['eta'], 'initial')
    liquidus = float(target['liquidus_temperature'])
    metric_target = dict(target, maximum_temperature_xz=target['maximum_temperature'].reshape(reference.SHAPE)[:, 50])
    row.update(prior.independent_metrics(state, state['boundary'], metric_target, target['boundary'], cfg,
                                        control['fitted_power_W']))
    row.update(physical_state(args.output_dir, state, liquidus))
    np.testing.assert_allclose(value, float(aux['wd_raw'])/scales['wd0'] + float(aux['density_raw'])/scales['density0'], rtol=1e-6)
    if visual.scales != scales:
        raise RuntimeError('normalization changed during evaluation')
    current, arrays = previous.direction(gradient, q0, control)
    arrays['dP_fit'] = control['fitted_power_W'].astype(np.float64) - 100.
    current['cosine_power_to_fit'] = previous.cosine(arrays['dP_down'], arrays['dP_fit'])
    base._atomic_savez(args.output_dir/'numpy/u0_gradient.npz', q=q0, power_W=np.asarray(aux['power_W']),
                       basis_matrix=control['basis_matrix'], q_fit200=control['q_fit'],
                       P_fit200=control['fitted_power_W'], **arrays)
    base._atomic_json(args.output_dir/'reports/primal.json', row)
    base._atomic_csv(args.output_dir/'reports/states.csv', [row], tuple(row))
    wd.event('u0_total_gradient_complete', seconds=seconds, **current,
             **{k: row[k] for k in ('maximum_temperature_K','full_melted_cells','melt_area_xz_um2','fired','target_melt_iou')})
    directions, physical = [], {}
    for label, root, initial_W in (('50/50', args.reference50_dir, 50.),
                                   ('100/100', args.output_dir, 100.),
                                   ('150/150', args.reference150_dir, 150.),
                                   ('300/300', args.comparison_dir, 300.)):
        retained_gradient = wd.read(root/'numpy/u0_gradient.npz')
        retained_state = wd.read(root/'numpy/u00.npz')
        d, da = previous.direction(retained_gradient['gradient_q'], retained_gradient['q'], control)
        d['cosine_power_to_fit'] = previous.cosine(da['dP_down'], control['fitted_power_W'].astype(np.float64)-initial_W)
        physical[label] = physical_state(root, retained_state, liquidus)
        metrics = prior.independent_metrics(retained_state, retained_state['boundary'], metric_target, target['boundary'], cfg, control['fitted_power_W'])
        physical[label].update({k: metrics[k] for k in ('target_melt_iou','geometry_dice_loss','boundary_mse')})
        d.update(initial=label, melt=physical[label]['melt'],
                 normalization='self_50' if initial_W == 50 else 'formal_300')
        directions.append(d)
    base._atomic_csv(args.output_dir/'reports/direction_comparison.csv', directions, tuple(directions[0]))
    image_report, image_arrays = previous.image_gradients(visual, wd.read(args.output_dir/'numpy/u00.npz')['boundary'], scales)
    base._atomic_savez(args.output_dir/'numpy/image_gradients_100w100w.npz', **image_arrays)
    old_images = json.loads((args.reference50_dir/'reports/image_gradients.json').read_text())['300w300w']
    if old_images['scales'] != scales:
        raise RuntimeError('image comparison normalization mismatch')
    images = {'100w100w': image_report,
              '150w150w': json.loads((args.reference150_dir/'reports/image_gradients.json').read_text())['150w150w'],
              '300w300w': old_images}
    if images['150w150w']['scales'] != scales:
        raise RuntimeError('150 W image normalization mismatch')
    base._atomic_json(args.output_dir/'reports/image_gradients.json', images)
    regions = []
    for label, root in (('100/100', args.output_dir), ('150/150', args.reference150_dir),
                        ('300/300', args.comparison_dir)):
        terms = spatial_terms(visual, wd.read(root/'numpy/u00.npz')['boundary'])
        regions.extend(dict(initial=label, **term) for term in terms)
    region_report = dict(rows=regions, split_native_column=249, front_extent_x_um=[8,257],
        back_extent_x_um=[257,506], sum_matches_full_loss=True,
        method='Unchanged full-image WD weighted maps and density squared-error maps; fractional column overlap at each feature resolution.',
        limitation='Attribution by statistic location; receptive fields can cross the split. Not an independently cropped regional loss.',
        pf_calls=0)
    base._atomic_json(args.output_dir/'reports/region_contributions.json', region_report)
    base._atomic_csv(args.output_dir/'reports/region_contributions.csv', regions, tuple(regions[0]))
    summary = dict(complete=True, software_valid=True, standalone_pf_forward_calls=0,
                   pf_value_gradient_calls=1, optimizer_updates=0, value_gradient_seconds=seconds,
                   primal=row, gradient_q=gradient.tolist(), direction_comparison=directions,
                   physical_comparison=physical, image_gradients=images, region_contributions=region_report, normalization=scales,
                   gradient_norm_ratio_100_to_300=directions[1]['gradient_q_l2']/directions[3]['gradient_q_l2'],
                   q_gradient_cosine_100_vs_300=previous.cosine(gradient, wd.read(args.comparison_dir/'numpy/u0_gradient.npz')['gradient_q']),
                   note='50/50 uses different normalization; its gradient norm is only an order-of-magnitude reference.',
                   source_commit=args.source_commit)
    base._atomic_json(args.output_dir/'reports/summary.json', summary)
    wd.event('complete', **current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-dir', 'output-dir', 'comparison-dir', 'reference50-dir', 'reference150-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    args.physical_gpu, args.beta1 = 1, None
    for name in ('input_dir', 'output_dir', 'comparison_dir', 'reference50_dir', 'reference150_dir'):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
