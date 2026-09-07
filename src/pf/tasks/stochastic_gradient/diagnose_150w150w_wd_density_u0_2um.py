"""One 150/150 total value-and-gradient with frozen 300/300 normalization."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import diagnose_50w50w_wd_density_u0_2um as previous

prior, wd, reference, base = previous.prior, previous.wd, previous.reference, previous.base


def physical_state(root, state, liquidus):
    """Measure retained Tmax only, with cell-area accounting on the full center XZ."""
    with np.load(root/'numpy/morphology/u00.npz', allow_pickle=False) as archive:
        full = archive['maximum_temperature']
        full_max = float(full.max())
        full_melt = int(np.count_nonzero(full >= liquidus))
    melt_count = int(np.count_nonzero(state['maximum_temperature_xz'] >= liquidus))
    spacing = np.asarray(state['spacing_mm']) * 1000.
    return dict(maximum_temperature_K=full_max, liquidus_K=liquidus,
                full_melted_cells=full_melt, melted_xz_cells=melt_count,
                melt_area_xz_um2=float(melt_count * spacing[0] * spacing[2]),
                melt=bool(full_melt), fired=int(np.count_nonzero(state['fired'])),
                blocked=int(np.count_nonzero(state['blocked'])),
                **{k: np.asarray(state[k]).item() for k in reference.HEALTH})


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
    q0 = np.full(12, 150./700., np.float32)
    power = np.float32(700.) * (control['basis_matrix'].astype(np.float32) @ q0)
    np.testing.assert_allclose(power, 150., rtol=0, atol=1e-4)
    cfg = dict(source_commit=args.source_commit, reference_commit=prior.REFERENCE_COMMIT,
               physical_gpu=1, initial=dict(seed=2, power_W=150., q=q0.tolist()),
               physics=reference.PHYSICS, controller=dict(dof=12, power_scale_W=700.),
               target_archive=str((args.input_dir/'forward/numpy/target.npz').resolve()),
               comparison_directory=str(args.comparison_dir), reference50_directory=str(args.reference50_dir),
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
    arrays['dP_fit'] = control['fitted_power_W'].astype(np.float64) - 150.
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
                                   ('150/150', args.output_dir, 150.),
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
    base._atomic_savez(args.output_dir/'numpy/image_gradients_150w150w.npz', **image_arrays)
    old_images = json.loads((args.reference50_dir/'reports/image_gradients.json').read_text())['300w300w']
    if old_images['scales'] != scales:
        raise RuntimeError('image comparison normalization mismatch')
    images = {'150w150w': image_report, '300w300w': old_images}
    base._atomic_json(args.output_dir/'reports/image_gradients.json', images)
    summary = dict(complete=True, software_valid=True, standalone_pf_forward_calls=0,
                   pf_value_gradient_calls=1, optimizer_updates=0, value_gradient_seconds=seconds,
                   primal=row, gradient_q=gradient.tolist(), direction_comparison=directions,
                   physical_comparison=physical, image_gradients=images, normalization=scales,
                   gradient_norm_ratio_150_to_300=directions[1]['gradient_q_l2']/directions[2]['gradient_q_l2'],
                   q_gradient_cosine_150_vs_300=previous.cosine(gradient, wd.read(args.comparison_dir/'numpy/u0_gradient.npz')['gradient_q']),
                   note='50/50 uses different normalization; its gradient norm is only an order-of-magnitude reference.',
                   source_commit=args.source_commit)
    base._atomic_json(args.output_dir/'reports/summary.json', summary)
    wd.event('complete', **current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-dir', 'output-dir', 'comparison-dir', 'reference50-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    args.physical_gpu, args.beta1 = 1, None
    for name in ('input_dir', 'output_dir', 'comparison_dir', 'reference50_dir'):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
