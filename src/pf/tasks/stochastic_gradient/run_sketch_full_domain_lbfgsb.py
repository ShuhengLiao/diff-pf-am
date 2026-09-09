"""Fifty bounded WD-only updates on the complete simulation domain from u0."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from sketch_full_domain import (BOUNDARY_SHAPE, EXTENT, DOMAIN_STATEMENT,
    validate_target, full_boundary, make_visual, build_experiment, capture_state)

SETTINGS = dict(history_size=10, theta=1., use_gamma=True, maxiter=50,
                linesearch_init='increase', increase_factor=1.5, min_stepsize=1e-6,
                max_stepsize=1., tol=0., jit=False, implicit_diff=False,
                stop_if_linesearch_fails=True, restart_if_linesearch_fails=True)
SEARCH = dict(condition='armijo', maxiter=20, decrease_factor=.5,
              max_stepsize=1., c1=1e-4, tol=0., jit=False)


def make_solver(forward_only, production_value_and_grad):
    from jaxopt import BacktrackingLineSearch, LBFGSB

    search = BacktrackingLineSearch(fun=forward_only,
        value_and_grad=production_value_and_grad, **SEARCH)
    return LBFGSB(fun=forward_only, value_and_grad=production_value_and_grad,
                  linesearch=search, **SETTINGS)


def compiled_call(execute, compiled, q):
    """Native jit=False branches disable JIT; AOT executables need it enabled."""
    import jax

    with jax.disable_jit(False):
        return execute(compiled, q)


def save_checkpoint(run, path, q, state, config):
    """Archive the native state and dtypes; resume is outside this short run."""
    arrays = {f'state_{name}': np.asarray(getattr(state, name))
              for name in state._fields if getattr(state, name) is not None}
    arrays['q'] = np.asarray(q)
    schema = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()}
    run.base._atomic_savez(path, **arrays, schema_version=np.asarray(1, np.int32),
        schema_name=np.asarray('sketch_jaxopt_lbfgsb'),
        field_schema_json=np.asarray(json.dumps(schema)),
        configuration_json=np.asarray(json.dumps(config)))


def optimize(run, args, exp, visual, config, old):
    import jax
    import jax.numpy as jnp

    started = time.monotonic()
    np.testing.assert_array_equal(old['q'], np.full(100, .1875, np.float32))
    np.testing.assert_allclose(old['power_W'], 150., rtol=0, atol=1e-4)
    q = jnp.asarray(old['q'])
    bounds = (jnp.zeros_like(q), jnp.ones_like(q))
    state = None
    counts = dict(initialization_gradient=0, accepted_step_gradient=0,
                  trial_forward=0, trial_completed=0, image_backward=0,
                  thermal_slice=0, thermal_full=0)
    rows, steps, trials = [], [], []
    observed = {}
    summary = dict(stage='initializing', finished=False, complete=False,
                   accepted_updates=0, best_iteration=0, best_loss=1., best_raw_wd=None, domain_statement=DOMAIN_STATEMENT,
                   history_empty_at_start=True, stop_reason=None)
    original_torch_grad = visual.torch.autograd.grad

    def counted_torch_grad(*a, **kw):
        counts['image_backward'] += 1
        return original_torch_grad(*a, **kw)

    def gradients():
        return counts['initialization_gradient'] + counts['accepted_step_gradient']

    def persist():
        summary.update(counts=dict(counts, production_backward=gradients()),
                       wall_seconds=time.monotonic()-started)
        run.base._atomic_json(args.output_dir/'reports/summary.json', summary)
        for name, data in [('trajectory', rows), ('outer_iterations', steps), ('trials', trials)]:
            if data:
                run.base._atomic_csv(args.output_dir/f'reports/{name}.csv', data, tuple(data[0]))

    def check_q(candidate):
        x = np.asarray(candidate)
        if x.shape != (100,) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise RuntimeError('Invalid production q shape/dtype/value')
        if not ((x >= 0) & (x <= 1)).all():
            raise RuntimeError('STOP: LBFGSB candidate outside [0,1]')
        return x

    def check_result(value, aux):
        if not all(np.isfinite(np.asarray(a)).all() for a in
                   (value, aux['eta'], aux['boundary_full'], aux['power_W'],
                    aux['wd_raw'], aux['density_raw'])):
            raise RuntimeError('STOP: nonfinite production value or physical state')
        assert aux['boundary_full'].shape == BOUNDARY_SHAPE
        assert visual.freeze_count == 1
        np.testing.assert_allclose(value, float(aux['wd_raw'])/visual.scales['wd0'], rtol=1e-6, atol=1e-7)
        if np.min(aux['power_W']) < 0:
            raise RuntimeError('STOP: negative power')
        for key in run.reference.HEALTH:
            if key == 'finite':
                if not bool(aux[key]):
                    raise RuntimeError('STOP: invalid production state')
            elif np.any(np.asarray(aux[key]) != 0):
                raise RuntimeError(f'STOP: production health field {key}')

    def forward_only(candidate):
        x = check_q(candidate)
        counts['trial_forward'] += 1
        number = counts['trial_forward'] - observed['forward_before']
        if number > 2*SEARCH['maxiter']:
            raise RuntimeError('STOP: more than two bounded line searches requested')
        restart = number > SEARCH['maxiter']
        search_trial = number-SEARCH['maxiter'] if restart else number
        trials.append(dict(outer=observed['outer'], trial=number,
            search='restart' if restart else 'normal', search_trial=search_trial,
            stepsize=(1. if restart else observed['alpha0']) * .5**(search_trial-1), status='started',
            total_loss=None, wd_raw=None, density_raw=None,
            q_min=float(x.min()), q_max=float(x.max()), q38=float(x[37]),
            cumulative_trial_forward=counts['trial_forward'],
            cumulative_backward=gradients(), seconds=None))
        run.base._atomic_savez(args.output_dir/f'numpy/trial_w{observed["outer"]:02d}_{number}.npz', q=x)
        summary.update(stage='line_search', active_trial=number)
        persist()
        result, seconds = compiled_call(run.base._run_compiled, exp['forward_compiled'], candidate)
        value, aux = jax.device_get(result)
        check_result(value, aux)
        if counts['image_backward'] != gradients():
            raise RuntimeError('STOP: forward-only trial executed backward')
        counts['trial_completed'] += 1
        trials[-1].update(status='evaluated', total_loss=float(value),
                         wd_raw=float(aux['wd_raw']), density_raw=float(aux['density_raw']), seconds=seconds)
        observed['trial'] = (x.copy(), float(value))
        persist()
        return jnp.asarray(value)

    def production_value_and_grad(candidate):
        x = check_q(candidate)
        initial = state is None
        counts['initialization_gradient' if initial else 'accepted_step_gradient'] += 1
        summary['stage'] = 'initialization_gradient' if initial else 'accepted_point_gradient'
        persist()
        print(json.dumps(dict(stage=summary['stage'], outer=observed.get('outer', 0))), flush=True)
        result, seconds = compiled_call(run.base._run_compiled, exp['gradient_compiled'], candidate)
        (value, aux), gradient = jax.device_get(result)
        check_result(value, aux)
        if gradient.shape != x.shape or gradient.dtype != x.dtype or not np.isfinite(gradient).all():
            raise RuntimeError('STOP: invalid production gradient')
        if counts['image_backward'] != gradients():
            raise RuntimeError('STOP: production/Torch backward count mismatch')
        if not initial:
            trial_q, trial_value = observed['trial']
            np.testing.assert_array_equal(x, trial_q)
            np.testing.assert_allclose(value, trial_value, rtol=1e-6, atol=1e-7)
        observed['gradient_result'] = (value, aux, gradient, seconds)
        return jnp.asarray(value), jnp.asarray(gradient)

    def capture(index, incoming=None):
        value, aux, gradient, seconds = observed.pop('gradient_result')
        np.testing.assert_allclose(state.value, value, rtol=1e-6, atol=1e-7)
        saved, row = capture_state(run, exp, visual, index, q, state.value, aux, seconds, gradient)
        saved.update(label=np.asarray(f'w{index}'), state_role=np.asarray('accepted'),
                     source_update=np.asarray(0, np.int32))
        x, g = np.asarray(q), np.asarray(state.grad)
        eps = np.finfo(x.dtype).eps
        active = ((x <= eps) & (g > 0)) | ((x >= 1-eps) & (g < 0))
        improved = summary['best_raw_wd'] is None or float(aux['wd_raw']) < summary['best_raw_wd']
        if improved or index == 0:
            summary.update(best_loss=float(state.value), best_raw_wd=float(aux['wd_raw']), best_iteration=index)
        row.update(iteration=f'w{index}', q_min=float(x.min()), q_max=float(x.max()), q38=float(x[37]),
            active_bound_count=int(active.sum()), active_bound_reporting_tolerance=float(eps),
            near_bound_count=int(((x <= eps) | (x >= 1-eps)).sum()),
            projected_gradient_error=float(state.error),
            history_size=min(int(state.num_updates), SETTINGS['history_size']),
            positive_curvature_pairs=sum(int(s['pair_kept']) for s in steps),
            accepted_stepsize=None if incoming is None else incoming['accepted_stepsize'],
            forward_trials=0 if incoming is None else incoming['forward_trials'],
            curvature_sy=None if incoming is None else incoming['curvature_sy'],
            line_search_failed_before_accept=False if incoming is None else incoming['line_search_failed_before_accept'],
            history_reset=False if incoming is None else incoming['history_reset'],
            restart_trial_count=0 if incoming is None else incoming['restart_trial_count'],
            other_controls_delta_l2=0. if incoming is None else incoming['other_controls_delta_l2'],
            cumulative_trial_forward=counts['trial_forward'], cumulative_backward=gradients(),
            cumulative_objective_forward=counts['trial_forward']+gradients(),
            best_loss_so_far=summary['best_loss'], best_raw_wd_so_far=summary['best_raw_wd'],
            best_iteration_so_far=summary['best_iteration'],
            skipped_curvature_pairs=sum(int(s['accepted'] and not s['pair_kept']) for s in steps), wall_seconds=time.monotonic()-started)
        rows.append(row)
        run.base._atomic_savez(args.output_dir/f'numpy/w{index:02d}.npz', **saved)
        for name in ['latest'] + (['best'] if improved or index == 0 else []):
            save_checkpoint(run, args.output_dir/f'checkpoints/{name}.npz', q, state, config)
        summary.update(accepted_updates=index, final_loss=float(state.value),
                       final_raw_wd=float(aux['wd_raw']))
        persist()
        counts['thermal_full'] += 1
        maximum, _ = run.base._run_compiled(exp['full_maximum'], aux['power_W'])
        eta, maximum = np.asarray(aux['eta']), np.asarray(maximum).reshape(-1)
        assert eta.shape == (1300000, 20) and eta.dtype == maximum.dtype == np.float32
        assert np.isfinite(eta).all() and np.isfinite(maximum).all()
        saved['maximum_temperature_xz'] = maximum.reshape(exp['shape'])[:,50].copy()
        run.base._atomic_savez(args.output_dir/f'numpy/w{index:02d}.npz', **saved)
        for name in ['latest'] + (['w00'] if index == 0 else []) + (['best'] if improved or index == 0 else []):
            run.base._atomic_savez(args.output_dir/f'numpy/morphology/{name}.npz',
                **dict(saved, eta=eta, maximum_temperature=maximum,
                       state_role=np.asarray('initial' if name == 'w00' else
                                             'best' if name == 'best' else 'final')))
        summary.update(accepted_updates=index, final_loss=float(state.value), final_raw_wd=float(aux['wd_raw']),
                       skipped_curvature_pairs=sum(int(s['accepted'] and not s['pair_kept']) for s in steps),
                       history_size=row['history_size'], positive_curvature_pairs=sum(int(s['pair_kept']) for s in steps))
        persist()
        print(json.dumps(dict(iteration=f'w{index}', total=float(state.value),
                              best=summary['best_loss'], counts=counts)), flush=True)

    visual.torch.autograd.grad = counted_torch_grad
    try:
        solver = make_solver(forward_only, production_value_and_grad)
        state = solver.init_state(q, bounds)
        value, aux, _, _ = observed['gradient_result']
        np.testing.assert_allclose(value, 1., rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(aux['power_W'], 150., rtol=0, atol=1e-4)
        assert aux['boundary_full'].shape == BOUNDARY_SHAPE
        # Match the compiled production projection: eager FP32 primitives differ
        # by 1.0125e-6 even on the identical retained u0 eta (pixel 38, 326).
        reference_boundary = np.asarray(jax.jit(full_boundary)(jnp.asarray(old['eta_xz'])))
        np.testing.assert_allclose(aux['boundary_full'], reference_boundary, rtol=0, atol=1e-6)
        assert int(state.num_updates) == 0 and gradients() == 1 and visual.freeze_count == 1
        config['loss']['WD0_full'] = visual.scales['wd0']
        config['visual_loss'] = visual.metadata
        run.base._atomic_json(args.output_dir/'reports/config.json', config)
        summary['WD0_full'] = visual.scales['wd0']
        summary['initial_raw_wd'] = float(aux['wd_raw'])
        check = dict(source_update=0, q_exact=True, history_empty=True,
            candidate_shape=list(aux['boundary_full'].shape), target_shape=list(BOUNDARY_SHAPE),
            physical_extent_xz_um=list(EXTENT), WD0_full=visual.scales['wd0'],
            normalized_w0_loss=float(value), normalization_freeze_count=visual.freeze_count,
            full_boundary_max_abs_difference=float(np.max(np.abs(aux['boundary_full']-reference_boundary))),
            density_role='diagnostic_only', domain_statement=DOMAIN_STATEMENT)
        run.base._atomic_json(args.output_dir/'reports/w0_check.json', check)
        print(json.dumps(dict(stage='w0_check_passed', **check)), flush=True)
        capture(0)
        del aux
        for outer in range(1, 51):
            if float(state.error) <= solver.tol:
                summary['stop_reason'] = 'converged'
                break
            old_q, old_state = q, state
            before = gradients()
            alpha0 = 1. if float(state.stepsize) <= 1e-6 else min(1., 1.5*float(state.stepsize))
            observed.update(outer=outer, forward_before=counts['trial_forward'], alpha0=alpha0)
            summary.update(active_outer=outer, stage='line_search')
            persist()
            t0 = time.monotonic()
            candidate, next_state = solver.update(q, state, bounds)
            n = counts['trial_forward']-observed['forward_before']
            failed = bool(next_state.failed_linesearch)
            assert 1 <= n <= 2*SEARCH['maxiter']
            assert n-int(next_state.restart_trial_count) <= SEARCH['maxiter']
            assert gradients()-before == int(not failed)
            assert int(next_state.num_fun_eval) == counts['trial_forward']+gradients()
            assert int(next_state.num_grad_eval) == gradients()
            assert int(next_state.num_linesearch_iter) == counts['trial_forward']
            if not all(np.isfinite(np.asarray(a)).all() for a in
                       jax.tree_util.tree_leaves((candidate, next_state))):
                raise RuntimeError('STOP: nonfinite optimizer state')
            delta = np.asarray(candidate-old_q)
            sy = None if failed else float(jnp.vdot(candidate-old_q, next_state.grad-old_state.grad))
            step = dict(outer=outer, start_loss=float(old_state.value),
                total_loss=float(next_state.value), accepted=not failed,
                accepted_stepsize=None if failed else float(next_state.stepsize),
                forward_trials=n, new_gradients=gradients()-before, curvature_sy=sy,
                pair_kept=bool(not failed and sy > 0),
                line_search_failed_before_accept=bool(next_state.line_search_failed_before_accept),
                history_reset=bool(next_state.history_reset),
                restart_trial_count=int(next_state.restart_trial_count),
                q38_delta=float(delta[37]), other_controls_delta_l2=float(np.linalg.norm(np.delete(delta,37))),
                history_size=min(int(next_state.num_updates),10), seconds=time.monotonic()-t0)
            steps.append(step)
            q, state = candidate, next_state
            if failed:
                np.testing.assert_array_equal(q, old_q)
                for field in ('value','grad','iter_num','error'):
                    np.testing.assert_array_equal(getattr(state,field), getattr(old_state,field))
                assert int(state.num_updates) == 0 and float(state.theta) == SETTINGS['theta']
                np.testing.assert_array_equal(state.s_history, 0.)
                np.testing.assert_array_equal(state.y_history, 0.)
                summary.update(stage='stopped', stop_reason='fresh-direction line-search stall',
                               history_reset=bool(state.history_reset),
                               restart_trial_count=int(state.restart_trial_count))
                save_checkpoint(run, args.output_dir/'checkpoints/latest.npz', q, state, config)
                break
            trials[-1]['status'] = 'accepted'
            capture(outer, step)
        else:
            summary.update(complete=True, stop_reason='fifty_accepted_updates')
        final_path = args.output_dir/'numpy/morphology/final.npz'
        final_path.symlink_to('latest.npz')
        summary.update(stage='finished', finished=True)
        persist()
    except Exception as exc:
        if trials and trials[-1]['status'] == 'started':
            trials[-1]['status'] = 'error'
        summary.update(stage='error', finished=True, stop_reason='error', error=f'{type(exc).__name__}: {exc}')
        persist()
        raise
    finally:
        visual.torch.autograd.grad = original_torch_grad
        final_path = args.output_dir/'numpy/morphology/final.npz'
        if not final_path.is_symlink() and (final_path.parent/'latest.npz').exists():
            final_path.symlink_to('latest.npz')


def plot(run, args):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER

    paths = sorted((args.output_dir/'numpy').glob('w[0-9][0-9].npz'))
    if not paths:
        return
    figure_style()
    states = [run.mirror.read(p) for p in paths]
    if any('maximum_temperature_xz' not in s for s in states):
        raise RuntimeError('Incomplete thermal archive; do not omit an accepted state from plots')
    best = int(np.argmin([float(s['wd_raw']) for s in states]))
    target = run.mirror.read(args.target_archive)
    dest = args.output_dir/'figures'
    fig, axes = plt.subplots(3, 1, figsize=(8,5.4))
    for ax, state, label in zip(axes[:2], (states[0],states[best]),
                                ('Original Init',f'LBFGSB Best w{best}'), strict=True):
        ids = state['eta_xz'].argmax(-1)
        rgb = np.ones((*ids.shape, 3), np.float32)
        melted = state['maximum_temperature_xz'] >= state['liquidus_temperature']
        rgb[melted] = state['colors'][ids[melted]]
        ax.imshow(rgb, origin='lower', extent=EXTENT,
                  interpolation='nearest', aspect='equal')
        edges = np.asarray(hard_boundary_from_ids(ids, boundary_renderer=EDGE_CENTERED_RENDERER))
        black = np.zeros((*BOUNDARY_SHAPE,4),np.float32)
        black[...,3] = edges
        ax.imshow(black, origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
        ax.set_title(label,loc='left',fontsize=9)
    axes[2].imshow(1-target['boundary'], cmap='gray', vmin=0, vmax=1, origin='lower', extent=EXTENT,
                   interpolation='nearest', aspect='equal')
    axes[2].set_title('Sketch Target',loc='left',fontsize=9)
    for ax in axes:
        ax.set(xlim=(0,520),ylim=(0,100),xlabel='x (µm)',ylabel='z (µm)',
               xticks=(0,260,520),yticks=(0,50,100))
    save_figure(fig,axes,dest/'ipf_comparison.png')
    fig, axes = plt.subplots(2,1,figsize=(7,6))
    for ax,key,label in zip(axes,('wd_raw','wd_normalized'),('Full-domain WD','WD / WD0'),strict=True):
        ax.plot(range(len(states)),[float(s[key]) for s in states],marker='o')
        ax.set(xlabel='Accepted update',ylabel=label)
    save_figure(fig,axes,dest/'loss.png')
    control = run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig, ax = plt.subplots(figsize=(8,3.5))
    for i in sorted({0,best,len(states)-1}|set(range(10,len(states),10))):
        roles = [name for name, index in [('Initial 150 W',0),('Best',best),('Final',len(states)-1)] if index == i]
        label = '/'.join(roles) + f' (u{i})' if roles else f'u{i}'
        ax.plot(control['basis_tau'],states[i]['power_W'],label=label)
    ax.set(xlabel='Normalized scan time',ylabel='Power (W)',ylim=(0,800))
    ax.legend(frameon=False,ncol=6)
    save_figure(fig,[ax],dest/'power.png')


def main():
    import importlib
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','input-dir','target-archive','output-dir','jaxopt-source'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source-commit',required=True)
    parser.add_argument('--jaxopt-commit',required=True)
    parser.add_argument('--postprocess-only', action='store_true')
    parser.add_argument('--physical-gpu',type=int,default=0)
    args = parser.parse_args()
    started = time.monotonic()
    sys.path.insert(0, str(args.production_code.resolve()))
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    assert Path(run.__file__).resolve().is_relative_to(args.production_code.resolve())
    import jax, jaxopt, optax, torch
    assert Path(jaxopt.__file__).resolve().is_relative_to(args.jaxopt_source.resolve())
    if args.postprocess_only:
        plot(run, args)
        return
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.physical_gpu)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name in ('reports','numpy/morphology','checkpoints','figures'):
        (args.output_dir/name).mkdir(parents=True)
    source = json.loads((args.source_dir/'reports/run_config.json').read_text())
    old = run.mirror.read(args.source_dir/'numpy/u00.npz')
    with np.load(args.source_dir/'numpy/morphology/u00.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['q'], old['q'])
        shape = tuple(archive['shape_zyx'])
        old['eta_xz'] = archive['eta'].reshape((*shape, -1))[:, int(archive['xz_index'])].copy()
    np.testing.assert_array_equal(old['q'],run.mirror.initial_q(100))
    assert old['q'].dtype == np.float32 and int(old['update']) == 0
    assert source['physics'] == run.reference.PHYSICS
    assert source['initial']['seed'] == 2
    assert source['controller']['dof'] == 100
    assert source['controller']['mapping'] == 'P=800*(B@q)'
    target = run.mirror.read(args.target_archive)
    validate_target(target)
    visual = make_visual(run,target,args.output_dir/'reports/normalization.json')
    from PIL import Image
    prepared = visual.prepare(torch.tensor(target['boundary'][None])).detach().numpy()
    expected = np.broadcast_to(target['boundary'][::-1], (1, 3, *BOUNDARY_SHAPE))
    np.testing.assert_array_equal(prepared, expected)
    Image.fromarray(np.rint(255*(1-prepared[0, 0])).astype(np.uint8)).save(
        args.output_dir/'reports/wd_target_tensor.png')
    assert visual.scales is None and visual.freeze_count == 0

    config = dict(experiment_commit=args.source_commit,production_commit=source['source_commit'],
        production_base_commit=source['production_base_commit'],
        optimizer_reference_commit='6a8cab0',target_archive=str(args.target_archive),
        target_provenance=json.loads(str(target['provenance_json'])),
        source_dir=str(args.source_dir),source_state='Original Sketch u0',
        physical_gpu=args.physical_gpu,physics=source['physics'],controller=source['controller'],
        initial=source['initial'],jaxopt_import=str(Path(jaxopt.__file__).resolve()),
        jaxopt_commit=args.jaxopt_commit,visual_loss=visual.metadata,
        loss=dict(formula='WD_full/WD0_full',domain='simulation_full_domain',
            candidate_shape=list(BOUNDARY_SHAPE),target_shape=list(BOUNDARY_SHAPE),
            physical_extent_xz_um=list(EXTENT),density_role='diagnostic_only',
            WD0_full=None,normalization_source='single original u0 initialization callback'),
        runtime_versions=dict(jax=jax.__version__,jaxlib=__import__('jaxlib').__version__,
                              optax=optax.__version__,torch=torch.__version__),
        environment={k:os.environ.get(k) for k in ('JAX_ENABLE_X64','CUDA_VISIBLE_DEVICES',
            'XLA_PYTHON_CLIENT_PREALLOCATE','XLA_PYTHON_CLIENT_MEM_FRACTION','TF_GPU_ALLOCATOR')},
        optimizer=dict(kind='jaxopt_lbfgsb_armijo',bounds=[0.,1.],**SETTINGS,line_search=SEARCH))
    run.base._atomic_json(args.output_dir/'reports/config.json',config)
    print(json.dumps(dict(stage='building',domain_statement=DOMAIN_STATEMENT,
                          candidate_shape=list(BOUNDARY_SHAPE),target_shape=list(BOUNDARY_SHAPE))),flush=True)
    try:
        exp = build_experiment(run,args,target,visual)
        control = run.mirror.read(args.source_dir/'numpy/controller.npz')
        for key,value in exp['controls'].items():
            np.testing.assert_array_equal(value,control[key])
        run.base._atomic_savez(args.output_dir/'numpy/controller.npz',**control)
        try:
            optimize(run,args,exp,visual,config,old)
        finally:
            plot(run,args)
        path = args.output_dir/'reports/summary.json'
        summary = json.loads(path.read_text())
        summary.update(figures_complete=True,total_wall_seconds=time.monotonic()-started)
        run.base._atomic_json(path,summary)
    except Exception as exc:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json',
                             dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
