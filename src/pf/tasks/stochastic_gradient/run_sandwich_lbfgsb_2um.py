"""Five cheap-Armijo JAXopt LBFGSB updates from the frozen Sandwich Adam u8."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

U8_LOSS = 1.8993297815322876
L1_LOSS = 1.855802297592163
S1_LOSS = 1.836893081665039
SETTINGS = dict(history_size=10, theta=1., use_gamma=True, maxiter=5,
                linesearch_init='increase', increase_factor=1.5, min_stepsize=1e-6,
                max_stepsize=1., tol=1e-3, jit=False, implicit_diff=False,
                stop_if_linesearch_fails=True)
SEARCH = dict(condition='armijo', maxiter=3, decrease_factor=.5,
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
        schema_name=np.asarray('sandwich_jaxopt_lbfgsb'),
        field_schema_json=np.asarray(json.dumps(schema)),
        configuration_json=np.asarray(json.dumps(config)))


def optimize(run, entry, args, exp, visual, config, old):
    import jax
    import jax.numpy as jnp

    started = time.monotonic()
    q = jnp.asarray(old['q'])
    bounds = (jnp.zeros_like(q), jnp.ones_like(q))
    state = None
    counts = dict(initialization_gradient=0, accepted_step_gradient=0,
                  trial_forward=0, trial_completed=0, image_backward=0,
                  thermal_slice=0, thermal_full=0)
    rows, steps, trials = [], [], []
    observed = {}
    summary = dict(stage='initializing', finished=False, complete=False,
                   accepted_updates=0, best_iteration=0, best_loss=U8_LOSS,
                   old_u8_loss=U8_LOSS, old_l1_loss=L1_LOSS, old_s1_loss=S1_LOSS,
                   history_empty_at_start=True, stop_reason=None)
    thermal = run.wd.thermal_functions(exp)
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
                   (value, aux['eta'], aux['rectangular_boundary'], aux['power_W'],
                    aux['wd_raw'], aux['density_raw'])):
            raise RuntimeError('STOP: nonfinite production value or physical state')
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
        if number > 3:
            raise RuntimeError('STOP: fourth line-search trial requested')
        trials.append(dict(outer=observed['outer'], trial=number,
            stepsize=observed['alpha0'] * .5**(number-1), status='started',
            total_loss=None, wd_raw=None, density_raw=None,
            q_min=float(x.min()), q_max=float(x.max()), q38=float(x[37]),
            cumulative_trial_forward=counts['trial_forward'],
            cumulative_backward=gradients(), seconds=None))
        run.base._atomic_savez(args.output_dir/f'numpy/trial_b{observed["outer"]:02d}_{number}.npz', q=x)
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
        counts['thermal_slice'] += 1
        saved, row = run.capture(args, exp, visual, index, q, state.value, aux,
                                 seconds, thermal, gradient, optimizer_state=None)
        saved.update(label=np.asarray(f'b{index}'), state_role=np.asarray('accepted'),
                     source_update=np.asarray(8, np.int32))
        (args.output_dir/f'numpy/u{index:02d}.npz').replace(args.output_dir/f'numpy/b{index:02d}.npz')
        run.base._atomic_savez(args.output_dir/f'numpy/b{index:02d}.npz', **saved)
        x, g = np.asarray(q), np.asarray(state.grad)
        eps = np.finfo(x.dtype).eps
        active = ((x <= eps) & (g > 0)) | ((x >= 1-eps) & (g < 0))
        improved = float(state.value) < summary['best_loss']
        if improved or index == 0:
            summary.update(best_loss=float(state.value), best_iteration=index)
        row.update(iteration=f'b{index}', q_min=float(x.min()), q_max=float(x.max()), q38=float(x[37]),
            active_bound_count=int(active.sum()), active_bound_reporting_tolerance=float(eps),
            near_bound_count=int(((x <= eps) | (x >= 1-eps)).sum()),
            projected_gradient_error=float(state.error),
            history_size=min(int(state.num_updates), SETTINGS['history_size']),
            positive_curvature_pairs=int(state.num_updates),
            accepted_stepsize=None if incoming is None else incoming['accepted_stepsize'],
            forward_trials=0 if incoming is None else incoming['forward_trials'],
            curvature_sy=None if incoming is None else incoming['curvature_sy'],
            other_controls_delta_l2=0. if incoming is None else incoming['other_controls_delta_l2'],
            cumulative_trial_forward=counts['trial_forward'], cumulative_backward=gradients(),
            cumulative_objective_forward=counts['trial_forward']+gradients(),
            beats_u8=float(state.value)<U8_LOSS, beats_l1=float(state.value)<L1_LOSS,
            beats_s1=float(state.value)<S1_LOSS, wall_seconds=time.monotonic()-started)
        rows.append(row)
        for name in ['latest'] + (['best'] if improved or index == 0 else []):
            save_checkpoint(run, args.output_dir/f'checkpoints/{name}.npz', q, state, config)
        counts['thermal_full'] += 1
        maximum, _ = run.base._run_compiled(exp['full_maximum'], aux['power_W'])
        eta, maximum = np.asarray(aux['eta']), np.asarray(maximum).reshape(-1)
        assert eta.shape == (1300000, 20) and eta.dtype == maximum.dtype == np.float32
        assert np.isfinite(eta).all() and np.isfinite(maximum).all()
        assert run.wd.geometry.temperature_parity(maximum.reshape(exp['shape'])[:, 50], saved['maximum_temperature_xz'])['passed']
        for name in ['latest'] + (['b00'] if index == 0 else []) + (['best'] if improved or index == 0 else []):
            run.base._atomic_savez(args.output_dir/f'numpy/morphology/{name}.npz',
                                  **dict(saved, eta=eta, maximum_temperature=maximum))
        summary.update(accepted_updates=index, final_loss=float(state.value),
                       history_size=row['history_size'], positive_curvature_pairs=int(state.num_updates))
        persist()
        print(json.dumps(dict(iteration=f'b{index}', total=float(state.value),
                              best=summary['best_loss'], counts=counts)), flush=True)

    visual.torch.autograd.grad = counted_torch_grad
    try:
        solver = make_solver(forward_only, production_value_and_grad)
        state = solver.init_state(q, bounds)
        value, aux, _, _ = observed['gradient_result']
        np.testing.assert_allclose(value, old['total_loss'], rtol=1e-5, atol=1e-6)
        check = entry.check_source_boundary(aux['rectangular_boundary'], old['boundary'])
        assert int(state.num_updates) == 0 and gradients() == 1
        run.base._atomic_json(args.output_dir/'reports/b0_check.json', dict(
            source_update=8, source_loss=float(old['total_loss']), actual_loss=float(value),
            loss_difference=float(value-old['total_loss']), q_exact=True, history_empty=True,
            normalization=visual.scales, **check))
        capture(0)
        del aux
        for outer in range(1, 6):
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
            assert 1 <= n <= 3
            assert gradients()-before == int(not failed)
            assert int(next_state.num_fun_eval) == counts['trial_forward']+gradients()
            assert int(next_state.num_grad_eval) == gradients()
            assert int(next_state.num_linesearch_iter) == counts['trial_forward']
            delta = np.asarray(candidate-old_q)
            sy = None if failed else float(jnp.vdot(candidate-old_q, next_state.grad-old_state.grad))
            step = dict(outer=outer, start_loss=float(old_state.value),
                total_loss=float(next_state.value), accepted=not failed,
                accepted_stepsize=None if failed else float(next_state.stepsize),
                forward_trials=n, new_gradients=gradients()-before, curvature_sy=sy,
                pair_kept=int(next_state.num_updates)>int(old_state.num_updates),
                q38_delta=float(delta[37]), other_controls_delta_l2=float(np.linalg.norm(np.delete(delta,37))),
                history_size=min(int(next_state.num_updates),10), seconds=time.monotonic()-t0)
            steps.append(step)
            q, state = candidate, next_state
            if failed:
                np.testing.assert_array_equal(q, old_q)
                summary.update(stage='stopped', stop_reason='line_search_failed')
                save_checkpoint(run, args.output_dir/'checkpoints/latest.npz', q, state, config)
                break
            trials[-1]['status'] = 'accepted'
            capture(outer, step)
        else:
            summary.update(complete=True, stop_reason='five_accepted_updates')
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


def plot(run, args):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as plots

    paths = sorted((args.output_dir/'numpy').glob('b[0-9][0-9].npz'))
    if not paths:
        return
    plots.style()
    states = [run.mirror.read(p) for p in paths]
    best = int(np.argmin([float(s['total_loss']) for s in states]))
    target = run.mirror.read(args.target_archive)
    original = run.mirror.read(args.source_dir/'u00.npz')
    dest = args.output_dir/'figures'
    plots.plate([original, states[0], states[best]],
        ['Original Init', 'Adam u8 / b0', f'LBFGSB Best b{best}'], target, dest/'ipf_comparison.png')
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(range(len(states)), [float(s['total_loss']) for s in states], marker='o', label='LBFGSB')
    for value, label, color, linestyle in [(U8_LOSS,'Adam u8','0.4','--'),
        (L1_LOSS,'Previous l1','#D55E00',':'), (S1_LOSS,'Previous s1','#009E73','-.')]:
        ax.axhline(value, label=label, color=color, ls=linestyle)
    ax.set(xlabel='Accepted update', ylabel='Loss', xticks=range(len(states)))
    ax.legend(frameon=False)
    plots.save_figure(fig, [ax], dest/'loss.png')
    control = run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i in sorted({0,best,len(states)-1} | {i for i in (1,2,3) if i<len(states)}):
        ax.plot(control['time_active_s']*1e6, states[i]['power_W'], label=f'b{i}')
    ax.set(xlabel='Scan time (µs)', ylabel='Power (W)', ylim=(0,800))
    ax.legend(frameon=False, ncol=6)
    plots.save_figure(fig, [ax], dest/'power.png')


def main():
    import run_sandwich_best_restart_2um as restart
    import run_sandwich_lbfgs_2um as entry

    p = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','input-dir','target-archive','output-dir','jaxopt-source'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--jaxopt-commit', required=True)
    p.add_argument('--optax-reference-commit', required=True)
    p.add_argument('--physical-gpu', type=int, default=0)
    args = p.parse_args()
    args.total_updates = 5
    started = time.monotonic()
    run = restart.load_production(args.production_code)
    import jax, jaxopt, optax, torch
    assert Path(jaxopt.__file__).resolve().is_relative_to(args.jaxopt_source.resolve())
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.physical_gpu)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ('reports','numpy/morphology','checkpoints','figures'):
        (args.output_dir/name).mkdir(parents=True)
    config, old = restart.source_state(run, args.source_dir)
    assert float(old['total_loss']) == U8_LOSS
    target = run.mirror.read(args.target_archive)
    run.sandwich.validate_target(target)
    visual = run.production.InitialNormalizedLoss(target['boundary'][None], args.output_dir/'reports/normalization.json')
    visual.freeze_scales(config['loss']['normalization'])
    assert visual.metadata == config['visual_loss']
    config.update(experiment_commit=args.source_commit, production_commit=restart.PRODUCTION_COMMIT,
        source_dir=str(args.source_dir), source_state='Adam u8', physical_gpu=args.physical_gpu,
        jaxopt_import=str(Path(jaxopt.__file__).resolve()), jaxopt_commit=args.jaxopt_commit,
        optax_reference_commit=args.optax_reference_commit,
        runtime_versions=dict(jax=jax.__version__, optax=optax.__version__, torch=torch.__version__),
        optimizer=dict(kind='jaxopt_lbfgsb_armijo', bounds=[0.,1.], **SETTINGS, line_search=SEARCH))
    run.base._atomic_json(args.output_dir/'reports/config.json', config)
    print(json.dumps(dict(stage='building', jaxopt_import=config['jaxopt_import'],
                          versions=config['runtime_versions'], source='Adam u8')), flush=True)
    try:
        exp = run.build_experiment(args, target, visual)
        control = run.mirror.read(args.source_dir/'controller.npz')
        for k, v in exp['controls'].items():
            np.testing.assert_array_equal(v, control[k])
        run.base._atomic_savez(args.output_dir/'numpy/controller.npz', **control)
        try:
            optimize(run, entry, args, exp, visual, config, old)
        finally:
            plot(run, args)
        path = args.output_dir/'reports/summary.json'
        summary = json.loads(path.read_text())
        summary.update(figures_complete=True, total_wall_seconds=time.monotonic()-started)
        run.base._atomic_json(path, summary)
    except Exception as exc:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(exc).__name__}: {exc}'))
        raise


if __name__ == '__main__':
    main()
