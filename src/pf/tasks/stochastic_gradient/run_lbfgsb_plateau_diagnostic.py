"""One fresh-history search and at most three real updates from a saved plateau."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from unified_full_domain import (BOUNDARY_SHAPE, EXTENT, validate_target,
    make_visual, build_experiment, capture_state)
from run_unified_full_domain_lbfgsb import SETTINGS, SEARCH, compiled_call, save_checkpoint


def restore_checkpoint(path):
    """Restore native optimizer arrays without evaluating the objective."""
    import jax.numpy as jnp
    from jaxopt._src.lbfgsb import LbfgsbState

    with np.load(path, allow_pickle=False) as archive:
        assert str(archive['schema_name']) == 'unified_jaxopt_lbfgsb'
        assert int(archive['schema_version']) == 1
        schema = json.loads(str(archive['field_schema_json']))
        arrays = {}
        for key, spec in schema.items():
            a = archive[key]
            assert list(a.shape) == spec['shape'] and str(a.dtype) == spec['dtype']
            assert np.isfinite(a).all(), key
            arrays[key] = jnp.asarray(a)
        q = arrays.pop('q')
        state = LbfgsbState(**{key.removeprefix('state_'): a for key, a in arrays.items()})
        config = json.loads(str(archive['configuration_json']))
    assert q.shape == state.grad.shape == (100,)
    assert q.dtype == state.grad.dtype == np.float32
    assert np.all((q >= 0) & (q <= 1))
    assert state.s_history.shape == state.y_history.shape == (10, 100)
    return q, state, config


def diagnose(run, args, exp, visual, q, state, config, plateau, raw_start):
    import jax
    import jax.numpy as jnp
    from jaxopt import BacktrackingLineSearch, LBFGSB
    from jaxopt._src.lbfgsb import _get_error
    from unified_target_figures import style, morphology, save

    started = time.monotonic()
    out = args.output_dir
    start_state = state
    current_raw = raw_start
    counts = dict(trial_forward=0, accepted_point_backward=0,
                  starting_backward=0, image_backward=0, thermal_only=0)
    rows, trials, directions = [], [], []
    observed = {}
    summary = dict(task=args.task, stage='restored', finished=False, accepted_updates=0,
        plateau_checkpoint=str(args.plateau_run/'output/checkpoints/latest.npz'),
        initial_raw_wd=raw_start, initial_normalized_wd=float(state.value),
        plateau_backward_raw_wd=float(plateau['wd_raw']), WD0_full=visual.scales['wd0'],
        gradient_reused=True, best_raw_wd=raw_start, best_update=0, stop_reason=None)

    def persist():
        summary.update(counts=dict(counts, objective_forward=counts['trial_forward']+
                       counts['accepted_point_backward']+counts['starting_backward']),
                       wall_seconds=time.monotonic()-started)
        run.base._atomic_json(out/'reports/summary.json', summary)
        for name, records in (('trajectory', rows), ('trials', trials), ('directions', directions)):
            if records:
                run.base._atomic_csv(out/f'reports/{name}.csv', records, tuple(records[0]))

    def check_q(candidate):
        x = np.asarray(candidate)
        assert x.shape == (100,) and x.dtype == np.float32 and np.isfinite(x).all()
        assert np.all((x >= 0) & (x <= 1))
        return x

    def check_result(value, aux):
        assert np.isfinite(value)
        for key in ('eta', 'boundary_full', 'power_W', 'wd_raw', 'density_raw'):
            assert np.isfinite(aux[key]).all(), key
        assert aux['boundary_full'].shape == BOUNDARY_SHAPE
        assert visual.freeze_count == 1
        for key in run.reference.HEALTH:
            assert bool(aux[key]) if key == 'finite' else np.all(aux[key] == 0), key
        np.testing.assert_allclose(float(value), float(aux['wd_raw'])/visual.scales['wd0'], rtol=1e-6, atol=1e-7)

    def forward(candidate):
        x = check_q(candidate)
        assert not np.array_equal(x, np.asarray(q)), 'zero step reached production'
        counts['trial_forward'] += 1
        assert counts['trial_forward'] <= 15
        observed['trial'].update(status='running')
        summary['stage'] = 'trial_forward'
        persist()
        result, seconds = compiled_call(run.base._run_compiled, exp['forward_compiled'], candidate)
        value, aux = jax.device_get(result)
        check_result(value, aux)
        assert counts['image_backward'] == counts['accepted_point_backward']
        observed['trial'].update(raw_wd=float(aux['wd_raw']), normalized_wd=float(value), seconds=seconds)
        observed['evaluated_q'] = x.copy()
        persist()
        return jnp.asarray(value)

    def backward(candidate):
        np.testing.assert_array_equal(candidate, observed['evaluated_q'])
        assert observed['trial']['raw_wd'] < current_raw
        assert observed['trial']['normalized_wd'] < float(state.value)
        counts['accepted_point_backward'] += 1
        assert counts['accepted_point_backward'] <= 3
        summary['stage'] = 'accepted_point_backward'
        persist()
        result, seconds = compiled_call(run.base._run_compiled, exp['gradient_compiled'], candidate)
        (value, aux), grad = jax.device_get(result)
        check_result(value, aux)
        assert grad.shape == (100,) and grad.dtype == np.float32 and np.isfinite(grad).all()
        assert counts['image_backward'] == counts['accepted_point_backward']
        np.testing.assert_allclose(value, observed['trial']['normalized_wd'], rtol=1e-6, atol=1e-7)
        observed['accepted_result'] = (aux, grad, seconds)
        return jnp.asarray(value), jnp.asarray(grad)

    class LoggedSearch(BacktrackingLineSearch):
        def update(self, stepsize, ls_state, params, *a, **kw):
            alpha = min(float(stepsize), self.max_stepsize)
            direction = kw.get('descent_direction', a[2] if len(a) > 2 else None)
            candidate = params + jnp.asarray(alpha, params.dtype)*direction
            x = check_q(candidate)
            record = dict(update=observed['update'], trial=int(ls_state.iter_num)+1,
                stepsize=alpha, q_changed=not np.array_equal(x, np.asarray(params)),
                delta_q_l2=float(np.linalg.norm(x-np.asarray(params))), raw_wd=None,
                normalized_wd=None, status='formed', rejection_reason=None,
                forward_count=0, backward_count=0, seconds=None)
            trials.append(record)
            observed['trial'] = record
            before = counts.copy()
            result = super().update(stepsize, ls_state, params, *a, **kw)
            s = result.state
            if bool(s.zero_step):
                record.update(status='zero_step', rejection_reason='zero_step')
            elif bool(s.done):
                record['status'] = 'accepted'
            else:
                record.update(status='rejected', rejection_reason=(
                    'equal_loss' if record['normalized_wd'] == float(ls_state.value_init)
                    else 'loss_not_decreased' if record['normalized_wd'] > float(ls_state.value_init)
                    else 'armijo_not_satisfied'))
            record.update(forward_count=counts['trial_forward']-before['trial_forward'],
                          backward_count=counts['accepted_point_backward']-before['accepted_point_backward'])
            print(json.dumps(dict(stage='trial_complete', **record)), flush=True)
            persist()
            return result

    search = LoggedSearch(fun=forward, value_and_grad=backward, **dict(SEARCH, maxiter=5))
    solver = LBFGSB(fun=forward, value_and_grad=backward, linesearch=search,
        **dict(SETTINGS, maxiter=3, restart_if_linesearch_fails=False))
    bounds = (jnp.zeros_like(q), jnp.ones_like(q))
    np.testing.assert_array_equal(_get_error(q, state.grad, *bounds), state.error)
    native_search = solver.run_ls

    def logged_search(alpha, params, **kwargs):
        p = np.asarray(kwargs['descent_direction'])
        x, g = np.asarray(params), np.asarray(kwargs['grad'])
        record = dict(update=observed['update'], initial_stepsize=min(float(alpha),1.),
            projected_gradient=float(state.error), direction_norm=float(np.linalg.norm(p)),
            g_dot_p=float(np.sum(g.astype(np.float64)*p.astype(np.float64))),
            active_bound_count=int(np.sum(((x == 0)&(g > 0))|((x == 1)&(g < 0)))),
            history_size=min(int(state.num_updates),10), theta=float(state.theta))
        directions.append(record)
        print(json.dumps(dict(stage='direction', **record)), flush=True)
        persist()
        return native_search(alpha, params, **kwargs)

    solver.run_ls = logged_search
    state = state._replace(s_history=jnp.zeros_like(state.s_history),
        y_history=jnp.zeros_like(state.y_history), num_updates=jnp.zeros_like(state.num_updates),
        theta=jnp.ones_like(state.theta), stepsize=jnp.ones_like(state.stepsize))
    assert int(state.num_updates) == 0 and float(state.theta) == 1.
    assert np.all(state.s_history == 0) and np.all(state.y_history == 0)
    for field in ('value','grad','iter_num','error'):
        np.testing.assert_array_equal(getattr(state,field),getattr(start_state,field))

    def trajectory(index, aux, accepted_raw, backward_raw, sy=None, alpha=None):
        x, g = np.asarray(q), np.asarray(state.grad)
        power = np.asarray(aux['power_W'])
        rows.append(dict(update=f'd{index}', raw_wd=accepted_raw, normalized_wd=float(state.value),
            backward_raw_wd=backward_raw, projected_gradient=float(state.error),
            q_min=float(x.min()), q_max=float(x.max()), power_min_W=float(power.min()),
            power_max_W=float(power.max()), power_mean_W=float(power.mean()),
            active_bound_count=int(np.sum(((x == 0)&(g > 0))|((x == 1)&(g < 0)))),
            history_size=min(int(state.num_updates),10), theta=float(state.theta),
            accepted_stepsize=alpha, curvature_sy=sy,
            cumulative_trial_forward=counts['trial_forward'],
            cumulative_backward=counts['accepted_point_backward'],
            wall_seconds=time.monotonic()-started,
            **{f'q_{i:02d}':float(v) for i,v in enumerate(x,1)}))

    trajectory(0, plateau, current_raw, float(plateau['wd_raw']))
    save_checkpoint(run,out/'checkpoints/fresh.npz',q,state,config)
    persist()
    original_grad = visual.torch.autograd.grad
    def counted_grad(*a, **kw):
        counts['image_backward'] += 1
        return original_grad(*a, **kw)
    visual.torch.autograd.grad = counted_grad
    last_saved = None
    try:
        for index in range(1,4):
            if float(state.error) == 0:
                summary['stop_reason'] = 'projected_gradient_zero'
                break
            observed['update'] = f'd{index}'
            candidate, next_state = solver.update(q,state,bounds)
            assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves((candidate,next_state)))
            if bool(next_state.failed_linesearch):
                np.testing.assert_array_equal(candidate, q)
                for field in ('value','grad','iter_num','s_history','y_history','num_updates'):
                    np.testing.assert_array_equal(getattr(next_state,field),getattr(state,field))
                state = next_state
                summary.update(stop_reason='fresh-history restart did not recover a descent step'
                    if index == 1 else 'continuation line-search stall',
                    failure_reason=trials[-1]['rejection_reason'])
                break
            assert int(next_state.iter_num-start_state.iter_num) == index
            assert not np.array_equal(candidate,q) and next_state.value < state.value
            sy = float(jnp.vdot(candidate-q,next_state.grad-state.grad))
            q,state = candidate,next_state
            current_raw = observed['trial']['raw_wd']
            aux,grad,seconds = observed.pop('accepted_result')
            trajectory(index,aux,current_raw,float(aux['wd_raw']),sy,float(state.stepsize))
            saved,_ = capture_state(run,exp,visual,index,q,state.value,aux,seconds,grad)
            saved.update(wd_raw=np.asarray(current_raw,np.float32),
                backward_raw_wd=np.asarray(aux['wd_raw']), source_update=np.asarray(int(start_state.iter_num),np.int32),
                state_role=np.asarray('accepted'))
            run.base._atomic_savez(out/f'numpy/d{index}.npz',**saved)
            save_checkpoint(run,out/'checkpoints/best.npz',q,state,config)
            save_checkpoint(run,out/f'checkpoints/d{index}.npz',q,state,config)
            last_saved = (saved, aux['eta'])
            summary.update(accepted_updates=index,best_update=index,best_raw_wd=current_raw)
            persist()
        else:
            summary['stop_reason'] = 'three_real_accepted_updates'
        assert int(state.num_fun_eval-start_state.num_fun_eval) == counts['trial_forward']+counts['accepted_point_backward']
        assert int(state.num_grad_eval-start_state.num_grad_eval) == counts['accepted_point_backward']
        assert int(state.num_linesearch_iter-start_state.num_linesearch_iter) == len(trials)
        save_checkpoint(run,out/'checkpoints/latest.npz',q,state,config)
        if last_saved is not None:
            saved,eta = last_saved
            counts['thermal_only'] += 1
            maximum,_ = run.base._run_compiled(exp['full_maximum'],saved['power_W'])
            maximum = np.asarray(maximum).reshape(-1)
            saved['maximum_temperature_xz'] = maximum.reshape(exp['shape'])[:,50].copy()
            run.base._atomic_savez(out/'numpy/morphology/best.npz',**dict(saved,
                eta=np.asarray(eta),maximum_temperature=maximum,state_role=np.asarray('best')))
            import matplotlib.pyplot as plt
            best = run.mirror.read(out/'numpy/morphology/best.npz')
            plateau_shape = run.mirror.read(args.plateau_run/'output/numpy/w50.npz')
            target = run.mirror.read(args.target_archive)
            style()
            fig,axes = plt.subplots(1,3,figsize=(14,2.35))
            for ax,data,label in zip(axes,(plateau_shape,best,target),('Plateau','Restart Best','Target'),strict=True):
                morphology(ax,data,label)
            save(fig,axes,out/'figures/plateau_restart_target.png')
        summary.update(stage='finished',finished=True,
            improvement_raw=raw_start-summary['best_raw_wd'],
            improvement_percent=100*(raw_start-summary['best_raw_wd'])/raw_start)
        persist()
    except Exception as exc:
        summary.update(stage='error',finished=True,stop_reason='numerical_or_execution_failure',
                       error=f'{type(exc).__name__}: {exc}')
        persist()
        raise
    finally:
        visual.torch.autograd.grad = original_grad
    print(json.dumps(summary),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plateau-run','output-dir','jaxopt-source'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--task',choices=('recover','mirror'),required=True)
    parser.add_argument('--experiment-commit',required=True)
    parser.add_argument('--jaxopt-commit',required=True)
    parser.add_argument('--physical-gpu',type=int,default=0)
    args = parser.parse_args()
    args.production_code = args.plateau_run/'production'
    args.source_dir = args.plateau_run/'source'
    args.input_dir = args.plateau_run/'inputs'
    args.target_archive = args.plateau_run/'target.npz'
    sys.path.insert(0,str(args.production_code.resolve()))
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    import jax,jaxopt
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.physical_gpu)
    assert Path(run.__file__).resolve().is_relative_to(args.production_code.resolve())
    assert Path(jaxopt.__file__).resolve().is_relative_to(args.jaxopt_source.resolve())
    checkpoint = args.plateau_run/'output/checkpoints/latest.npz'
    q,state,config = restore_checkpoint(checkpoint)
    assert config['task'] == args.task
    assert config['physics'] == run.reference.PHYSICS
    assert config['initial']['seed'] == 2
    assert config['controller']['dof'] == 100 and config['controller']['mapping'] == 'P=800*(B@q)'
    assert config['loss']['formula'] == 'WD_full/WD0_full'
    assert config['loss']['candidate_shape'] == config['loss']['target_shape'] == list(BOUNDARY_SHAPE)
    assert config['loss']['physical_extent_xz_um'] == list(EXTENT)
    plateau = run.mirror.read(args.plateau_run/'output/numpy/w50.npz')
    np.testing.assert_array_equal(q,plateau['q'])
    np.testing.assert_array_equal(state.grad,plateau['gradient_q'])
    old = run.mirror.read(args.source_dir/'numpy/u00.npz')
    np.testing.assert_array_equal(old['q'],np.full(100,.1875,np.float32))
    np.testing.assert_allclose(old['power_W'],150.,rtol=0,atol=1e-4)
    with (args.plateau_run/'output/reports/trials.csv').open() as stream:
        last = list(csv.DictReader(stream))[-1]
    assert last['status'] == 'accepted' and int(last['outer']) == int(state.iter_num) == 50
    trial_q = run.mirror.read(args.plateau_run/f'output/numpy/trial_w50_{last["trial"]}.npz')['q']
    np.testing.assert_array_equal(q,trial_q)
    assert float(state.value) == float(last['total_loss'])
    raw_start = float(last['wd_raw'])
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name in ('reports','checkpoints','numpy/morphology','figures'):
        (args.output_dir/name).mkdir(parents=True)
    shutil.copy2(checkpoint,args.output_dir/'checkpoints/plateau.npz')
    shutil.copy2(checkpoint,args.output_dir/'checkpoints/best.npz')
    (args.output_dir/'numpy/morphology/plateau.npz').symlink_to(args.plateau_run/'output/numpy/morphology/latest.npz')
    target = run.mirror.read(args.target_archive)
    validate_target(target)
    assert str(target['task']) == args.task
    visual = make_visual(run,target,args.output_dir/'reports/normalization.json')
    wd0 = config['loss']['WD0_full']
    visual.freeze_scales(dict(wd0=wd0,density0=1.))
    visual.freeze_count = 1
    run.base._atomic_json(args.output_dir/'reports/normalization.json',
        dict(WD0_full=wd0,source='restored original u0 normalization',recomputed=False))
    config.update(experiment_commit=args.experiment_commit,jaxopt_commit=args.jaxopt_commit,
        source_state='restored plateau u50',
        optimizer=dict(kind='jaxopt_lbfgsb_armijo',bounds=[0.,1.],
            **dict(SETTINGS,maxiter=3,restart_if_linesearch_fails=False),
            line_search=dict(SEARCH,maxiter=5)),
        jaxopt_import=str(Path(jaxopt.__file__).resolve()),
        diagnostic=dict(plateau_checkpoint=str(checkpoint),accepted_update_limit=3,
            trial_limit_per_direction=5,automatic_restart=False,starting_gradient_reused=True))
    run.base._atomic_json(args.output_dir/'reports/config.json',config)
    print(json.dumps(dict(stage='compiling',task=args.task,restored_raw_wd=raw_start,
        normalized_wd=float(state.value),starting_backward=0)),flush=True)
    exp = build_experiment(run,args,target,visual)
    diagnose(run,args,exp,visual,q,state,config,plateau,raw_start)


if __name__ == '__main__':
    main()
