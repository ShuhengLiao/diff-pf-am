"""One 50/50 forward and one total PF gradient against the frozen 600/200 Target."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import run_300w300w_wd_50step_2um as prior

wd, reference, base = prior.wd, prior.reference, prior.base


class U0NormalizedLoss(wd.LocalWassersteinDensity):
    def evaluate_torch(self, boundary):
        raw, density, components = self.raw_terms(boundary)
        if self.scales is None:
            self.freeze_scales(dict(wd0=float(raw.detach()), density0=float(density.detach())))
        wn, dn = raw / self.scales['wd0'], density / self.scales['density0']
        return wn + dn, dict(zip(self.names, (raw, wn, density, dn, *components), strict=True))


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator else None


def direction(gradient, q0, control):
    gradient = np.asarray(gradient, np.float64)
    dq = -gradient
    norm = float(np.linalg.norm(dq))
    unit = dq / norm if norm else np.zeros_like(dq)
    matrix = np.asarray(control['basis_matrix'], np.float32).astype(np.float64)
    dp, dp_unit = 700. * (matrix @ dq), 700. * (matrix @ unit)
    dq_fit = control['q_fit'].astype(np.float64) - q0
    dp_fit = control['fitted_power_W'].astype(np.float64) - 700. * (matrix @ q0)
    front, back = float(dp[:67].mean()), float(dp[67:].mean())
    report = dict(gradient_q_l2=norm, front_dP=front, back_dP=back,
                  front_minus_back_dP=front-back, front_unit_dP=float(dp_unit[:67].mean()),
                  back_unit_dP=float(dp_unit[67:].mean()),
                  front_minus_back_unit_dP=float(dp_unit[:67].mean()-dp_unit[67:].mean()),
                  cosine_q_to_fit=cosine(dq, dq_fit), dot_q_to_fit=float(dq @ dq_fit),
                  cosine_power_to_fit=cosine(dp, dp_fit),
                  same_sign_count=int(np.count_nonzero(dq*dq_fit > 0)),
                  opposite_sign_count=int(np.count_nonzero(dq*dq_fit < 0)),
                  zero_sign_count=int(np.count_nonzero(dq*dq_fit == 0)))
    arrays = dict(gradient_q=gradient.astype(np.float32), dq_down=dq, dq_unit=unit,
                  dP_down=dp, dP_unit=dp_unit, dq_fit=dq_fit, dP_fit=dp_fit)
    return report, arrays


def image_gradients(visual, boundary, scales):
    torch = visual.torch
    x = torch.tensor(boundary[None], requires_grad=True)
    raw, density, _ = visual.raw_terms(x)
    gw = torch.autograd.grad(raw, x, retain_graph=True)[0].detach().numpy()
    gd = torch.autograd.grad(density, x)[0].detach().numpy()
    wn, dn = gw/scales['wd0'], gd/scales['density0']
    total = wn + dn
    norm = lambda a: float(np.linalg.norm(a.astype(np.float64)))
    report = dict(raw_wd=float(raw.detach()), raw_density=float(density.detach()), scales=scales,
                  raw_wd_norm=norm(gw), raw_density_norm=norm(gd),
                  normalized_wd_norm=norm(wn), normalized_density_norm=norm(dn),
                  normalized_total_norm=norm(total),
                  density_to_wd_norm_ratio=norm(dn)/norm(wn) if norm(wn) else None,
                  raw_density_to_wd_norm_ratio=norm(gd)/norm(gw) if norm(gw) else None,
                  cosine_wd_density=cosine(wn, dn), cosine_total_wd=cosine(total, wn))
    return report, dict(gI_WD_raw=gw, gI_density_raw=gd, gI_WD=wn, gI_density=dn, gI_total=total)


def run(args):
    import jax
    import jax.numpy as jnp

    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('FP32 GPU execution required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        raise RuntimeError('physical GPU1 required')
    ref_cfg, control, _, target, _ = prior.load_inputs(args.input_dir)
    q0 = np.full(12, 50./700., np.float32)
    power = np.float32(700.) * (control['basis_matrix'].astype(np.float32) @ q0)
    np.testing.assert_allclose(power, 50., rtol=0, atol=1e-4)
    visual = U0NormalizedLoss(target['boundary'][None])
    for key, value in ref_cfg['loss_settings'].items():
        if visual.metadata[key] != value:
            raise RuntimeError(f'changed loss setting: {key}')
    cfg = dict(source_commit=args.source_commit, reference_commit=prior.REFERENCE_COMMIT,
               physical_gpu=1, initial=dict(seed=2, power_W=50., q=q0.tolist()),
               physics=reference.PHYSICS, controller=dict(dof=12, power_scale_W=700.),
               target_archive=str((args.input_dir/'forward/numpy/target.npz').resolve()),
               comparison_directory=str(args.comparison_dir),
               loss=dict(fixed_bbox=list(reference.BBOX), boundary_beta=10., vertical_flip=True,
                         formula='WD/WD0_50 + density/density0_50'),
               optimizer_updates=0, visual_loss=visual.metadata)
    base._atomic_json(args.output_dir/'reports/run_config.json', cfg)
    exp = prior.build_experiment(args, target, control, q0, visual, ref_cfg)
    q = jnp.asarray(q0)
    wd.event('u0_forward_started')
    result, seconds = base._run_compiled(exp['forward_compiled'], q)
    value, aux = jax.device_get(result)
    state, row = wd.capture(args, exp, visual, 0, q, value, aux, seconds, wd.thermal_functions(exp))
    metric_target = dict(target, maximum_temperature_xz=target['maximum_temperature'].reshape(reference.SHAPE)[:, 50])
    row.update(prior.independent_metrics(state, state['boundary'], metric_target, target['boundary'], cfg,
                                        control['fitted_power_W']))
    row.update(melted_xz_cells=int(np.count_nonzero(state['maximum_temperature_xz'] >= target['liquidus_temperature'])),
               maximum_temperature_K=float(state['maximum_temperature_xz'].max()),
               boundary_l2=float(np.linalg.norm(state['boundary'].astype(np.float64))))
    prior.save_morphology(args, exp, state, aux['eta'], 'initial')
    cfg.update(normalization=visual.scales, source_metadata=exp['source_metadata'])
    base._atomic_json(args.output_dir/'reports/run_config.json', cfg)
    base._atomic_json(args.output_dir/'reports/forward.json', row)
    base._atomic_json(args.output_dir/'reports/normalization.json', visual.scales)
    base._atomic_csv(args.output_dir/'reports/states.csv', [row], tuple(row))
    np.testing.assert_allclose([value, aux['wd_normalized'], aux['density_normalized']], [2., 1., 1.], rtol=1e-5)
    wd.event('u0_forward_complete', **row)
    del aux, result
    wd.event('u0_total_value_gradient_started')
    result, seconds = base._run_compiled(exp['gradient_compiled'], q)
    (value, aux), gradient = jax.device_get(result)
    if gradient.shape != (12,) or gradient.dtype != np.float32 or not np.isfinite(gradient).all():
        raise RuntimeError('invalid total q gradient')
    if not bool(aux['finite']) or any(int(aux[k]) for k in reference.HEALTH[1:]):
        raise RuntimeError('invalid backward forward PF health')
    np.testing.assert_allclose(aux['rectangular_boundary'], state['boundary'], rtol=0, atol=1e-6)
    np.testing.assert_allclose(value, 2., rtol=1e-5)
    current, arrays = direction(gradient, q0, control)
    # The requested Fit delta is relative to exactly 50 W, independent of FP32 roundoff.
    arrays['dP_fit'] = control['fitted_power_W'].astype(np.float64) - 50.
    current['cosine_power_to_fit'] = cosine(arrays['dP_down'], arrays['dP_fit'])
    base._atomic_savez(args.output_dir/'numpy/u0_gradient.npz', q=q0, power_W=power,
                       basis_matrix=control['basis_matrix'], q_fit200=control['q_fit'],
                       P_fit200=control['fitted_power_W'], **arrays)
    old_gradient = wd.read(args.comparison_dir/'numpy/u0_gradient.npz')
    old, _ = direction(old_gradient['gradient_q'], old_gradient['q'], control)
    old['initial'], current['initial'] = '300/300', '50/50'
    old['loss'] = current['loss'] = 'WD+density'
    old_wd, _ = direction(wd.read(args.component_dir/'q_gradients.npz')['WD'], old_gradient['q'], control)
    old_wd.update(initial='300/300', loss='WD-only')
    comparison = [old, old_wd, current]
    base._atomic_csv(args.output_dir/'reports/direction_comparison.csv', comparison, tuple(old))
    wd.event('u0_total_gradient_complete', seconds=seconds, **current)
    # CPU image-space derivatives only; neither call constructs another PF backward.
    images = {}
    images['50w50w'], image_arrays = image_gradients(
        visual, wd.read(args.output_dir/'numpy/u00.npz')['boundary'], visual.scales)
    base._atomic_savez(args.output_dir/'numpy/image_gradients_50w50w.npz', **image_arrays)
    retained = wd.read(args.component_dir/'image_gradients.npz')
    scales = json.loads((args.comparison_dir/'reports/normalization.json').read_text())['scales']
    gw, gd, gt = retained['WD'], retained['density'], retained['total']
    norm = lambda a: float(np.linalg.norm(a.astype(np.float64)))
    images['300w300w'] = dict(source=str(args.component_dir/'image_gradients.npz'), scales=scales,
        raw_wd=scales['wd0'], raw_density=scales['density0'],
        raw_wd_norm=norm(gw)*scales['wd0'], raw_density_norm=norm(gd)*scales['density0'],
        normalized_wd_norm=norm(gw), normalized_density_norm=norm(gd), normalized_total_norm=norm(gt),
        density_to_wd_norm_ratio=norm(gd)/norm(gw),
        raw_density_to_wd_norm_ratio=norm(gd)*scales['density0']/(norm(gw)*scales['wd0']),
        cosine_wd_density=cosine(gw, gd), cosine_total_wd=cosine(gt, gw))
    base._atomic_savez(args.output_dir/'numpy/image_gradients_300w300w.npz',
                       gI_WD=gw, gI_density=gd, gI_total=gt)
    summary = dict(complete=True, software_valid=True, normalization_forward_calls=1,
                   pf_value_gradient_calls=1, optimizer_updates=0, backward_seconds=seconds,
                   forward=row, direction_comparison=comparison, image_gradients=images,
                   q_gradient_cosine_50_vs_300=cosine(gradient, old_gradient['gradient_q']),
                   image_total_cosine_50_vs_300=cosine(
                       wd.read(args.output_dir/'numpy/image_gradients_50w50w.npz')['gI_total'],
                       wd.read(args.output_dir/'numpy/image_gradients_300w300w.npz')['gI_total']),
                   source_commit=args.source_commit)
    base._atomic_json(args.output_dir/'reports/summary.json', summary)
    base._atomic_json(args.output_dir/'reports/image_gradients.json', images)
    wd.event('complete', **current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input-dir', 'output-dir', 'comparison-dir', 'component-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    args.physical_gpu, args.beta1 = 1, None  # Reused builder only logs beta1; no optimizer is built.
    for name in ('input_dir', 'output_dir', 'comparison_dir', 'component_dir'):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
