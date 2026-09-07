"""Audit the frozen 2 um WD+density objective; never construct an optimizer."""
from __future__ import annotations

import argparse
import ast
import csv
import inspect
import json
import os
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import run_300w300w_wd_50step_2um as production

base, wd, reference = production.base, production.wd, production.reference


def event(name, **values):
    print(json.dumps(dict(event=name, **values), allow_nan=False), flush=True)


def load(args):
    config, control, _, target, _ = production.load_inputs(args.input_dir)
    sources = {150: args.source150, 300: args.source300}
    configs = {power: json.loads((root / 'reports/run_config.json').read_text())
               for power, root in sources.items()}
    for cfg in configs.values():
        if cfg['physics'] != reference.PHYSICS:
            raise RuntimeError('physical contract mismatch')
        if cfg['loss']['fixed_bbox'] != list(reference.BBOX):
            raise RuntimeError('ROI mismatch')
    if configs[150]['normalization'] != configs[300]['normalization']:
        raise RuntimeError('the source experiments do not share normalization')
    visual = wd.LocalWassersteinDensity(target['boundary'][None],
                                       scales=configs[300]['normalization'])
    for cfg in configs.values():
        if cfg['visual_loss'] != visual.metadata:
            raise RuntimeError('visual loss metadata mismatch')
    return config, control, target, visual, sources, configs


def baseline(args):
    import jax
    import jax.numpy as jnp

    config, control, target, visual, sources, configs = load(args)
    q0 = np.full(12, 150. / 700., np.float32)
    args.beta1 = None
    exp = production.build_experiment(args, target, control, q0, visual, config)
    for power in (150, 300):
        root = args.output_dir / f'{power}w'
        if (root / 'numpy/ad.npz').exists():
            raise FileExistsError(root / 'numpy/ad.npz')
        q = np.full(12, power / 700., np.float32)
        event('ad_started', power_W=power)
        result, seconds = base._run_compiled(exp['gradient_compiled'], jnp.asarray(q))
        (value, aux), gradient = jax.device_get(result)
        old = wd.read(sources[power] / 'numpy/u0_gradient.npz')
        np.testing.assert_array_equal(q, old['q'])
        np.testing.assert_allclose(gradient, old['gradient_q'], rtol=1e-4, atol=1e-6)
        kept = {k: np.asarray(v) for k, v in aux.items() if k != 'eta'}
        base._atomic_savez(root / 'numpy/ad.npz', q=q, gradient_q=gradient,
                           q_fit=control['q_fit'], basis_matrix=control['basis_matrix'],
                           loss=np.asarray(value), **kept)
        report = dict(loss=float(value), gradient_q=gradient.tolist(), seconds=seconds,
                      gradient_max_abs_error=float(np.max(np.abs(gradient - old['gradient_q']))),
                      fired=int(np.count_nonzero(aux['fired'])),
                      blocked=int(np.count_nonzero(aux['blocked'])),
                      source_config=configs[power], source_directory=str(sources[power]),
                      source_metadata=exp['source_metadata'],
                      thermal_kernel=exp['problem'].get('thermal_kernel', 'dense'),
                      pf_value_gradient_calls=1, optimizer_updates=0)
        base._atomic_json(root / 'reports/ad.json', report)
        event('ad_complete', power_W=power, loss=float(value), seconds=seconds,
              gradient_norm=float(np.linalg.norm(gradient)),
              historical_gradient_error=report['gradient_max_abs_error'])
        del result, aux, kept


def traced_scan(step, initial, n_steps, *, inner_steps, chunks_per_block):
    """The production three-level scan, retaining only each step's event rows."""
    import jax
    import jax.numpy as jnp

    one = jax.checkpoint(step, prevent_cse=True)

    @jax.checkpoint
    def inner(carry, first):
        return jax.lax.scan(one, carry, first + jnp.arange(inner_steps, dtype=jnp.int32))

    @jax.checkpoint
    def block(carry, first):
        return jax.lax.scan(inner, carry, first + jnp.arange(
            0, inner_steps * chunks_per_block, inner_steps, dtype=jnp.int32))

    block_size = inner_steps * chunks_per_block
    block_end = n_steps // block_size * block_size
    chunk_end = block_end + (n_steps - block_end) // inner_steps * inner_steps
    carry, pieces = initial, []
    for body, start, end, stride in ((block, 0, block_end, block_size),
                                   (inner, block_end, chunk_end, inner_steps),
                                   (one, chunk_end, n_steps, 1)):
        if end > start:
            carry, rows = jax.lax.scan(body, carry, jnp.arange(start, end, stride, dtype=jnp.int32))
            pieces.append(jax.tree.map(lambda x: x.reshape((end - start, -1)), rows))
    return carry, jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *pieces)


def instrumented_maker():
    """Add scan outputs to the actual function's AST without changing its math.

    No production file or imported function is modified. Baseline output parity
    is checked before the instrumented pure forwards enter a difference table.
    """
    from src.pf.gaussian_nucleation.hard_v2 import backward_solver as solver

    tree = ast.parse(inspect.getsource(solver.make_hard_v2_backward_forward))
    one = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'one_step')
    ret = one.body[-1]
    if not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.Tuple):
        raise RuntimeError('unexpected production one_step return')
    trace = ast.parse('''dict(
        event_id=leading_ids, tau=leading_tau, valid=leading_valid,
        exact=crossing[leading_ids], g0=g0_K[leading_ids], g1=g1_K[leading_ids],
        melt_margin=hard_state.melt_peak_margin_K[leading_ids],
        fired=state_events.fired[leading_ids] & ~hard_state.fired[leading_ids],
        resolved=state_events.resolved[leading_ids] & ~hard_state.resolved[leading_ids],
        blocked=blocked_events[leading_ids] & ~blocked[leading_ids])''', mode='eval').body
    ret.value = ast.Tuple(elts=[ret.value, trace], ctx=ast.Load())
    replaced_scan = replaced_result = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == '_three_level_rematerialized_scan'):
            node.value.func.id = 'traced_scan'
            node.targets = [ast.Tuple(elts=[ast.Name(id='final', ctx=ast.Store()),
                                           ast.Name(id='audit_trace', ctx=ast.Store())], ctx=ast.Store())]
            replaced_scan += 1
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            keys = [getattr(k, 'value', None) for k in node.value.keys]
            if 'exact_opportunity_count' in keys:
                node.value.keys.append(ast.Constant(value='audit_trace'))
                node.value.values.append(ast.Name(id='audit_trace', ctx=ast.Load()))
                replaced_result += 1
    if (replaced_scan, replaced_result) != (1, 1):
        raise RuntimeError('unexpected production scan/result structure')
    namespace = dict(vars(solver), traced_scan=traced_scan)
    exec(compile(ast.fix_missing_locations(tree), '<audit production event outputs>', 'exec'), namespace)
    return namespace['make_hard_v2_backward_forward']


def sparse_trace(trace):
    valid = np.asarray(trace['valid'])
    steps, slots = np.nonzero(valid)
    return dict(step=steps.astype(np.int32), slot=slots.astype(np.int32),
                **{k: np.asarray(v)[valid] for k, v in trace.items() if k != 'valid'})


def event_comparison(before, after):
    result = {}
    for kind in ('opportunity', 'exact', 'resolved', 'fired'):
        mask0 = np.ones(len(before['event_id']), bool) if kind == 'opportunity' else before[kind]
        mask1 = np.ones(len(after['event_id']), bool) if kind == 'opportunity' else after[kind]
        ids0, ids1 = before['event_id'][mask0], after['event_id'][mask1]
        result[kind + '_count'] = int(len(ids1))
        result[kind + '_identity_order_same'] = bool(np.array_equal(ids0, ids1))
        result[kind + '_set_same'] = bool(np.array_equal(np.unique(ids0), np.unique(ids1)))
        result[kind + '_step_same'] = bool(np.array_equal(ids0, ids1) and
            np.array_equal(before['step'][mask0], after['step'][mask1]))
        if np.array_equal(ids0, ids1):
            t0 = before['step'][mask0].astype(np.float64) + before['tau'][mask0]
            t1 = after['step'][mask1].astype(np.float64) + after['tau'][mask1]
            result[kind + '_aligned_quarter_grid_changes'] = int(np.count_nonzero(
                np.floor(t0 * 4) != np.floor(t1 * 4)))
        else:
            result[kind + '_aligned_quarter_grid_changes'] = None
        if kind in ('resolved', 'fired'):
            common, i0, i1 = np.intersect1d(ids0, ids1, return_indices=True)
            t0 = before['step'][mask0][i0].astype(np.float64) + before['tau'][mask0][i0]
            t1 = after['step'][mask1][i1].astype(np.float64) + after['tau'][mask1][i1]
            result[kind + '_max_time_change_steps'] = float(np.max(np.abs(t1 - t0))) if len(common) else 0.
            result[kind + '_quarter_grid_changes'] = int(np.count_nonzero(np.floor(t0 * 4) != np.floor(t1 * 4)))
            result[kind + '_added_ids'] = np.setdiff1d(ids1, ids0).tolist()
            result[kind + '_removed_ids'] = np.setdiff1d(ids0, ids1).tolist()
    return result


def direction_points(q, gradient, q_fit, epsilons):
    """Construct actual FP32 perturbations; do not clip or update parameters."""
    for name, raw in (('grad', -gradient.astype(np.float64)),
                      ('fit', q_fit.astype(np.float64) - q.astype(np.float64))):
        direction = raw / np.linalg.norm(raw)
        for epsilon in epsilons:
            perturbed = (q.astype(np.float64) + epsilon * direction).astype(np.float32)
            if not np.all((perturbed > 0) & (perturbed < 1)):
                raise ValueError('perturbation reaches a q clip boundary')
            yield name, epsilon, direction, perturbed


def forwards(args):
    import jax
    import jax.numpy as jnp
    from src.pf.tasks.stochastic_gradient.run_hard_v2_fixed_bbox_different_init_50step_2um import build_different_init_problems
    from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature, roi_soft_boundary

    config, control, target, visual, sources, configs = load(args)
    problem, _, provenance = build_different_init_problems(args.input_dir / 'seed2_raster.tesr')
    problem['temperature_for_process'] = make_differentiable_temperature(
        problem['centroids'], 134, kernel=problem.get('thermal_kernel', 'dense'),
        shape_zyx=reference.SHAPE, fixed_velocity_mm_per_s=700.)
    parameters = problem['parameters']._replace(mean_undercooling_K=8., std_undercooling_K=4.)
    primal = instrumented_maker()(problem, n_steps=14167, capacity=16, q_occ_max=.1,
        backward_kind='time_only', remat_mode='three_level', remat_chunk_steps=320,
        remat_inner_steps=32, remat_chunks_per_block=64, pf_integrator='custom_vjp',
        fixed_pf_parameters=parameters)
    roi = np.zeros(reference.SHAPE[::2], np.float32)
    z0, z1, x0, x1 = reference.BBOX
    roi[z0:z1, x0:x1] = 1.
    roi_device = jnp.asarray(roi)
    basis = jnp.asarray(control['basis_matrix'], jnp.float32)

    def objective(q):
        power = jnp.float32(700.) * (basis @ q)
        result = primal(power, parameters)
        eta_xz = result['eta'].reshape((*reference.SHAPE, -1))[:, 50]
        boundary = roi_soft_boundary(eta_xz, roi_device, reference.BBOX, beta=10.)
        loss, parts = visual.loss(boundary[None])
        return dict(loss=loss, **parts, boundary=boundary, power_W=power,
            audit_trace=result['audit_trace'],
            fired=result['state'].fired, blocked=result['blocked'],
            resolved=result['state'].resolved,
            melt_peak_margin=result['state'].melt_peak_margin_K,
            **{k: result[k] for k in (*reference.HEALTH, 'exact_opportunity_count',
                'guard_only_opportunity_count', 'maximum_opportunities')})

    event('compiling_traced_forward')
    compiled = jax.jit(objective).lower(jnp.full(12, 150. / 700., jnp.float32)).compile()
    if args.stage == 'extend':
        with (args.output_dir / 'reports/directional_derivatives.csv').open() as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = []
    for power in (150, 300):
        root = args.output_dir / f'{power}w'
        ad = wd.read(root / 'numpy/ad.npz')
        q, gradient = ad['q'], ad['gradient_q']
        points = list(direction_points(q, gradient, control['q_fit'], args.epsilons))
        if args.stage == 'extend':
            retained = wd.read(root / 'numpy/base.npz')
            for key in ('fired', 'blocked'):
                np.testing.assert_array_equal(retained[key], ad[key])
            baseline_trace = wd.read(root / 'numpy/base_events.npz')
            baseline_value = float(retained['loss'])
        else:
            points.insert(0, ('base', 0., np.zeros(12), q))
            baseline_trace = baseline_value = None
        for name, epsilon, direction, qp in points:
            label = 'base' if name == 'base' else f'{name}_{epsilon:.0e}'
            output = root / 'numpy' / f'{label}.npz'
            if output.exists():
                raise FileExistsError(output)
            event('pure_forward_started', power_W=power, point=label)
            result, seconds = base._run_compiled(compiled, jnp.asarray(qp))
            result = jax.device_get(result)
            trace = sparse_trace(result.pop('audit_trace'))
            value = float(result['loss'])
            if not bool(result['finite']) or any(int(result[k]) for k in reference.HEALTH[1:]):
                raise RuntimeError('invalid PF health')
            if len(trace['event_id']) != int(result['exact_opportunity_count'] + result['guard_only_opportunity_count']):
                raise RuntimeError('event recording lost opportunities')
            if int(trace['fired'].sum()) != int(result['fired'].sum()):
                raise RuntimeError('event recording lost fires')
            base._atomic_savez(output, q=qp, **result)
            base._atomic_savez(root / 'numpy' / f'{label}_events.npz', **trace)
            row = dict(power_W=power, direction=name, epsilon=epsilon, loss=value, seconds=seconds,
                       fired=int(result['fired'].sum()), blocked=int(result['blocked'].sum()),
                       melted_candidates=int(np.count_nonzero(result['melt_peak_margin'] >= 0)),
                       **{k: np.asarray(result[k]).item() for k in reference.HEALTH})
            if name == 'base':
                boundary_error = float(np.max(np.abs(result['boundary'] - ad['rectangular_boundary'])))
                row.update(ad_loss_difference=value - float(ad['loss']), ad_boundary_max_error=boundary_error)
                np.testing.assert_allclose(result['boundary'], ad['rectangular_boundary'], rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(value, ad['loss'], rtol=1e-6, atol=1e-6)
                for key in ('fired', 'blocked'):
                    np.testing.assert_array_equal(result[key], ad[key])
                baseline_trace, baseline_value = trace, value
            else:
                prediction = float(gradient.astype(np.float64) @ direction)
                actual_prediction = float(gradient.astype(np.float64) @ ((qp.astype(np.float64) - q) / epsilon))
                slope = (value - baseline_value) / epsilon
                comparison = event_comparison(baseline_trace, trace)
                base._atomic_json(root / 'reports' / f'{label}_events.json', comparison)
                row.update(predicted_slope=prediction, quantized_predicted_slope=actual_prediction,
                    actual_slope=slope, slope_ratio=slope / actual_prediction,
                    delta_loss=value - baseline_value,
                    max_power_change_W=float(np.max(np.abs(result['power_W'] - ad['power_W']))),
                    **{k: v for k, v in comparison.items() if not isinstance(v, list)})
            rows.append(row)
            fields = tuple(dict.fromkeys(k for r in rows for k in r))
            base._atomic_csv(args.output_dir / 'reports/directional_derivatives.csv', rows, fields)
            base._atomic_json(args.output_dir / 'reports/forward_progress.json', dict(
                complete=False, pure_pf_forward_calls=len(rows), pf_value_gradient_calls=2,
                optimizer_updates=0, last_point=row))
            event('pure_forward_complete', **row)
    base._atomic_json(args.output_dir / 'reports/forward_progress.json', dict(
        complete=True, pure_pf_forward_calls=len(rows), pf_value_gradient_calls=2,
        optimizer_updates=0, epsilons=sorted({float(r['epsilon']) for r in rows
                                            if float(r['epsilon']) > 0}), source_metadata=provenance))


def snapshot(args):
    """One original pure forward separates the PF response from its renderer."""
    import jax
    import jax.numpy as jnp
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary

    root = args.output_dir / '300w'
    destination = root / 'numpy/pullback_split.npz'
    if destination.exists():
        raise FileExistsError(destination)
    config, control, target, visual, sources, _ = load(args)
    ad = wd.read(root / 'numpy/ad.npz')
    point = wd.read(root / 'numpy/fit_1e-05.npz')
    args.beta1 = None
    exp = production.build_experiment(args, target, control, ad['q'], visual, config)
    event('snapshot_original_forward_started')
    result, seconds = base._run_compiled(exp['forward_compiled'], jnp.asarray(point['q']))
    value, aux = jax.device_get(result)
    eta1 = np.asarray(aux['eta']).reshape((*reference.SHAPE, -1))[:, 50].copy()
    with np.load(sources[300] / 'numpy/morphology/u00.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['q'], ad['q'])
        eta0 = archive['eta'].reshape((*reference.SHAPE, -1))[:, 50].copy()
    for key in ('fired', 'blocked'):
        np.testing.assert_array_equal(aux[key], point[key])
    roi = np.zeros(reference.SHAPE[::2], np.float32)
    z0, z1, x0, x1 = reference.BBOX
    roi[z0:z1, x0:x1] = 1.
    image_gradient = wd.read(root / 'numpy/image_cotangent.npz')['gradient'][0]
    renderer = jax.jit(lambda eta: roi_soft_boundary(eta, jnp.asarray(roi), reference.BBOX, beta=10.))
    boundary0, pullback = jax.vjp(renderer, jnp.asarray(eta0))
    eta_gradient = np.asarray(pullback(jnp.asarray(image_gradient))[0])
    boundary0 = np.asarray(boundary0)
    boundary1 = np.asarray(renderer(jnp.asarray(eta1)))
    epsilon = 1e-5
    report = dict(pure_pf_forward_calls=1, pf_backward_calls=0, seconds=seconds,
        epsilon=epsilon, scalar_loss=float(value), saved_scalar_loss=float(point['loss']),
        boundary0_max_error=float(np.max(np.abs(boundary0 - ad['rectangular_boundary']))),
        boundary1_max_error=float(np.max(np.abs(boundary1 - point['boundary']))),
        predicted_slope=float(ad['gradient_q'].astype(float) @ (point['q'].astype(float) - ad['q']) / epsilon),
        eta_cotangent_slope=float(np.sum(eta_gradient.astype(float) * (eta1.astype(float) - eta0)) / epsilon),
        boundary_cotangent_slope=float(np.sum(image_gradient.astype(float) * (boundary1.astype(float) - boundary0)) / epsilon),
        finite=bool(aux['finite']), **{k: int(aux[k]) for k in reference.HEALTH[1:]})
    base._atomic_savez(destination, eta0_xz=eta0, eta1_xz=eta1, eta_gradient=eta_gradient,
                       image_gradient=image_gradient, boundary0=boundary0, boundary1=boundary1,
                       q0=ad['q'], q1=point['q'])
    base._atomic_json(root / 'reports/pullback_split.json', report)
    # Retain the expensive primal before checking the offline renderer.
    np.testing.assert_allclose(boundary0, ad['rectangular_boundary'], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(boundary1, point['boundary'], rtol=1e-5, atol=1e-6)
    event('snapshot_complete', **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('baseline', 'forwards', 'extend', 'snapshot'), required=True)
    for name in ('input-dir', 'output-dir', 'source150', 'source300'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--physical-gpu', type=int, default=1)
    parser.add_argument('--epsilons', nargs='+', type=float)
    args = parser.parse_args()
    args.epsilons = args.epsilons or ([1e-5] if args.stage == 'extend' else [1e-4, 3e-4, 1e-3])
    import jax
    if jax.config.jax_enable_x64 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('original FP32 GPU execution is required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.physical_gpu):
        raise RuntimeError('physical GPU mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        {'baseline': baseline, 'forwards': forwards, 'extend': forwards, 'snapshot': snapshot}[args.stage](args)
    except Exception as exc:
        base._atomic_json(args.output_dir / 'reports' / f'{args.stage}_error.json',
                          dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
