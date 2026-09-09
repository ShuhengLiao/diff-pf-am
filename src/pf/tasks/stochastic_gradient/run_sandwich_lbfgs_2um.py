"""Frozen Sandwich u8: native Optax L-BFGS, at most three value-only trials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

ADAM_BEST = 1.8938145637512207
SOURCE_BOUNDARY_ATOL = 1e-6
SETTINGS = dict(memory_size=10, learning_rate=None, scale_init_precond=True,
                max_backtracking_steps=2, actual_trial_limit=3, store_grad=False,
                decrease_factor=.5, slope_rtol=1e-4, increase_factor=1.5,
                max_learning_rate=1., atol=0., rtol=0.)


def check_source_boundary(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=SOURCE_BOUNDARY_ATOL)
    return dict(boundary_within_tolerance=True, boundary_atol=SOURCE_BOUNDARY_ATOL,
                boundary_rtol=0., boundary_max_abs=float(np.max(np.abs(actual-expected))))


def make_solver(observe_direction):
    import jax
    from jax.experimental import io_callback
    import optax

    search = optax.scale_by_backtracking_linesearch(
        max_backtracking_steps=2, decrease_factor=.5, store_grad=False)

    def update(direction, state, params, **kwargs):
        # Ordered observation returns the exact direction; native search is unchanged.
        direction = io_callback(observe_direction,
                                jax.ShapeDtypeStruct(direction.shape, direction.dtype),
                                direction, ordered=True)
        return search.update(direction, state, params, **kwargs)

    return optax.lbfgs(memory_size=10, linesearch=optax.GradientTransformationExtraArgs(
        search.init, update))



def trial_value_fn(objective, begin, finish):
    """Count/save the candidate before PF, including trials that fail inside PF/loss."""
    import jax
    from jax.experimental import io_callback

    def evaluate(candidate):
        candidate = io_callback(begin, jax.ShapeDtypeStruct(candidate.shape, candidate.dtype),
                                candidate, ordered=True)
        value, aux = objective(candidate)
        return io_callback(finish, jax.ShapeDtypeStruct((), value.dtype),
                           candidate, value, aux, ordered=True)
    return evaluate


def step_status(search_state, candidate):
    if not np.isfinite(float(search_state.value)) or not np.isfinite(candidate).all():
        return 'nonfinite'
    if float(search_state.info.decrease_error) > 0:
        return 'line_search_failed'
    if np.any(candidate < 0) or np.any(candidate > 1):
        return 'accepted_candidate_out_of_bounds'
    return 'accepted'


def save_checkpoint(path, q, state, iteration, loss, config):
    import jax
    leaves = jax.tree.leaves(state)
    arrays = {f'lbfgs_{i:02d}': np.asarray(v) for i, v in enumerate(leaves)}
    arrays.update(q=np.asarray(q), iteration=np.asarray(iteration, np.int32),
                  loss=np.asarray(loss, np.float32))
    schema = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()}
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, **arrays, schema_version=np.asarray(1, np.int32),
                            field_schema_json=np.asarray(json.dumps(schema)),
                            configuration_json=np.asarray(json.dumps(config)))
    path.with_suffix('.tmp').replace(path)
    restored_q, restored_state = read_checkpoint(path, state)
    np.testing.assert_array_equal(restored_q, q)
    for a, b in zip(jax.tree.leaves(restored_state), leaves, strict=True):
        np.testing.assert_array_equal(a, b)


def read_checkpoint(path, template):
    import jax
    with np.load(path, allow_pickle=False) as z:
        schema = json.loads(str(z['field_schema_json']))
        for k, spec in schema.items():
            assert list(z[k].shape) == spec['shape'] and str(z[k].dtype) == spec['dtype']
        leaves, tree = jax.tree.flatten(template)
        restored = []
        for i, v in enumerate(leaves):
            a = z[f'lbfgs_{i:02d}']
            assert a.shape == v.shape and a.dtype == v.dtype
            restored.append(jax.numpy.asarray(a, dtype=v.dtype))
        return z['q'], jax.tree.unflatten(tree, restored)


def plot(run, args):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as plots

    plots.style()
    states = [run.mirror.read(p) for p in sorted((args.output_dir/'numpy').glob('l[0-9][0-9].npz'))]
    if not states:
        return
    best = int(np.argmin([s['total_loss'] for s in states]))
    target = run.mirror.read(args.target_archive)
    initial = run.mirror.read(args.source_dir/'u00.npz')
    dest = args.output_dir/'figures'
    plots.plate([initial, states[0], states[best]],
                ['Original u0', 'L-BFGS l0 (old u8)', f'L-BFGS best l{best}'],
                target, dest/'ipf_comparison.png')
    plots.plate([states[-1]], [f'Last accepted l{len(states)-1}'], target, dest/'last_target.png')
    fig, ax = plt.subplots(figsize=(7, 3.5))
    adam = list(csv.DictReader(args.adam_trajectory.open()))
    ax.plot(range(len(adam)), [float(r['total_loss']) for r in adam], color='0.7', alpha=.6, label='Adam restart')
    ax.plot(range(len(states)), [float(s['total_loss']) for s in states], marker='o', label='L-BFGS')
    ax.axhline(float(states[0]['total_loss']), color='0.3', ls='--', label='Original best u8')
    ax.axhline(ADAM_BEST, color='#D55E00', ls=':', label='Adam best r1')
    ax.set(xlabel='Accepted update', ylabel='Loss', xticks=range(11))
    ax.legend(frameon=False)
    plots.save_figure(fig, [ax], dest/'loss.png')
    control = run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i in sorted({0, best, len(states)-1} | {i for i in (2, 5, 8, 10) if i < len(states)}):
        ax.plot(control['time_active_s']*1e6, states[i]['power_W'], label=f'l{i}')
    ax.set(xlabel='Scan time (µs)', ylabel='Power (W)', ylim=(0, 800))
    ax.legend(frameon=False, ncol=6)
    plots.save_figure(fig, [ax], dest/'power.png')


def optimize(run, args, visual, exp, config, old):
    import jax
    import jax.numpy as jnp
    from jax.experimental import io_callback
    import optax

    started = time.monotonic()
    counts = dict(trial_forward=0, trial_forward_completed=0, backward=0, image_backward=0,
                  compatibility_forward=0, thermal_slice=0, thermal_full=0)
    rows, trials, steps = [], [], []
    observed = dict(direction=None, last=None, outer=0, trial=0)
    original_torch_grad = visual.torch.autograd.grad

    def counted_torch_grad(*a, **kw):
        counts['image_backward'] += 1
        return original_torch_grad(*a, **kw)

    visual.torch.autograd.grad = counted_torch_grad

    def direction_observer(direction):
        observed['direction'] = np.asarray(direction).copy()
        run.base._atomic_savez(args.output_dir/f'numpy/direction_l{observed["outer"]:02d}.npz',
                               direction=observed['direction'], gradient_q=observed['gradient'])
        return np.asarray(direction)

    solver = make_solver(direction_observer)
    q = jnp.asarray(old['q'])
    optimizer_state = solver.init(q)
    thermal = run.wd.thermal_functions(exp)
    best_loss, best_index = float('inf'), 0
    summary = dict(complete=False, stage='compatibility', accepted_updates=0,
                   old_best_loss=float(old['total_loss']), adam_best_loss=ADAM_BEST)

    def persist():
        summary.update(counts=dict(counts), wall_seconds=time.monotonic()-started,
                       best_loss=best_loss, best_iteration=best_index)
        run.base._atomic_json(args.output_dir/'reports/summary.json', summary)
        if rows:
            run.base._atomic_csv(args.output_dir/'reports/trajectory.csv', rows, tuple(rows[0]))
        if trials:
            run.base._atomic_csv(args.output_dir/'reports/trials.csv', trials, tuple(trials[0]))
        if steps:
            run.base._atomic_csv(args.output_dir/'reports/outer_iterations.csv', steps, tuple(steps[0]))

    def begin_trial(candidate):
        counts['trial_forward'] += 1
        observed['trial'] += 1
        run.base._atomic_savez(args.output_dir/f'numpy/trial_l{observed["outer"]:02d}_{observed["trial"]:02d}.npz',
                               q=np.asarray(candidate))
        trials.append(dict(outer_iteration=observed['outer'], trial=observed['trial'],
                           status='started', total_loss=None, wd_raw=None, density_raw=None,
                           q_min=float(np.min(candidate)), q_max=float(np.max(candidate)),
                           cumulative_forward=counts['trial_forward'],
                           cumulative_backward=counts['backward'], wall_seconds=time.monotonic()-started))
        persist()
        return np.asarray(candidate)

    def observe_trial(candidate, value, aux):
        counts['trial_forward_completed'] += 1
        observed['last'] = (np.asarray(candidate).copy(), np.asarray(value),
                            jax.tree.map(lambda a: np.asarray(a).copy(), aux))
        trials[-1].update(status='completed', total_loss=float(value), wd_raw=float(aux['wd_raw']),
                          density_raw=float(aux['density_raw']), wall_seconds=time.monotonic()-started)
        persist()
        return np.asarray(value, np.float32)

    value_fn = trial_value_fn(exp['objective'], begin_trial, observe_trial)

    def capture(index, value, aux, seconds, gradient=None, incoming=None):
        nonlocal best_loss, best_index
        counts['thermal_slice'] += 1
        state, row = run.capture(args, exp, visual, index, q, value, aux, seconds,
                                 thermal, gradient, optimizer_state=None)
        state.update(label=np.asarray(f'l{index}'), source_update=np.asarray(8, np.int32),
                     lbfgs_iteration=np.asarray(index, np.int32), state_role=np.asarray('accepted'))
        (args.output_dir/f'numpy/u{index:02d}.npz').replace(args.output_dir/f'numpy/l{index:02d}.npz')
        run.base._atomic_savez(args.output_dir/f'numpy/l{index:02d}.npz', **state)
        improved = float(value) < best_loss
        if improved:
            best_loss, best_index = float(value), index
        row.update(iteration=f'l{index}', q_min=float(np.min(q)), q_max=float(np.max(q)),
                   beats_old_best=float(value) < float(old['total_loss']),
                   beats_adam_best=float(value) < ADAM_BEST,
                   accepted_step_size=None if incoming is None else incoming['step_size'],
                   forward_trials=0 if incoming is None else incoming['forward_trials'],
                   incoming_gradient_norm=None if incoming is None else incoming['gradient_norm'],
                   incoming_g_dot_p=None if incoming is None else incoming['g_dot_p'],
                   cumulative_forward=counts['trial_forward'], cumulative_backward=counts['backward'],
                   wall_seconds=time.monotonic()-started)
        rows.append(row)
        for name in ['latest'] + (['best'] if improved else []):
            save_checkpoint(args.output_dir/f'checkpoints/{name}.npz', q, optimizer_state, index, value, config)
        counts['thermal_full'] += 1
        maximum, _ = run.base._run_compiled(exp['full_maximum'], aux['power_W'])
        eta, maximum = np.asarray(aux['eta']), np.asarray(maximum).reshape(-1)
        assert eta.shape == (1300000, 20) and eta.dtype == maximum.dtype == np.float32
        assert np.isfinite(eta).all() and np.isfinite(maximum).all()
        parity = run.wd.geometry.temperature_parity(maximum.reshape(exp['shape'])[:, 50], state['maximum_temperature_xz'])
        assert parity['passed']
        full = dict(state, eta=eta, maximum_temperature=maximum)
        for name in ['latest'] + (['l00'] if index == 0 else []) + (['best'] if improved else []):
            run.base._atomic_savez(args.output_dir/f'numpy/morphology/{name}.npz', **full)
        summary.update(accepted_updates=index, stage='optimizing')
        persist()

    try:
        persist()
        # Same actual q; value-only compatibility probes are separate from the trial budget.
        baseline, _ = run.base._run_compiled(exp['forward_compiled'], q)
        counts['compatibility_forward'] += 1
        traceable = jax.jit(exp['objective'])
        probe, _ = run.base._run_compiled(traceable, q)
        counts['compatibility_forward'] += 1
        np.testing.assert_allclose(baseline[0], old['total_loss'], rtol=1e-5, atol=1e-6)
        for a, b in zip(jax.tree.leaves(baseline), jax.tree.leaves(probe), strict=True):
            np.testing.assert_array_equal(a, b)
        boundary_check = check_source_boundary(baseline[1]['rectangular_boundary'], old['boundary'])
        assert counts['image_backward'] == 0
        run.base._atomic_json(args.output_dir/'reports/l0_check.json', dict(
            source_update=8, fixed_normalization=visual.scales, history_empty=True,
            compiled_traceable_equal=True, **boundary_check,
            loss=float(baseline[0]), compatibility_image_backward=counts['image_backward']))
        del baseline, probe
        for outer in range(1, 11):
            t0 = time.monotonic()
            summary.update(active_outer=outer, stage='gradient')
            persist()
            before_image = counts['image_backward']
            counts['backward'] += 1
            result, seconds = run.base._run_compiled(exp['gradient_compiled'], q)
            (value, aux), gradient = jax.device_get(result)
            assert counts['image_backward']-before_image == 1
            if outer == 1:
                np.testing.assert_allclose(value, old['total_loss'], rtol=1e-5, atol=1e-6)
                capture(0, value, aux, seconds, gradient)
            else:
                np.testing.assert_allclose(value, rows[-1]['total_loss'], rtol=1e-6, atol=1e-7)
            del aux, result
            run.base._atomic_savez(args.output_dir/f'numpy/gradient_l{outer-1:02d}.npz',
                                   q=np.asarray(q), gradient_q=np.asarray(gradient), loss=np.asarray(value))
            if not np.isfinite(gradient).all():
                raise RuntimeError('Nonfinite production gradient')
            observed.update(outer=outer, trial=0, last=None, direction=None, gradient=np.asarray(gradient))
            summary['stage'] = 'line_search'
            persist()
            before_trial_image = counts['image_backward']
            updates, proposed_state = solver.update(jnp.asarray(gradient), optimizer_state, q,
                                                    value=jnp.asarray(value), grad=jnp.asarray(gradient), value_fn=value_fn)
            jax.block_until_ready((updates, proposed_state))
            jax.effects_barrier()
            search = proposed_state[-1]
            candidate = np.asarray(optax.apply_updates(q, updates))
            actual_trials = int(search.info.num_linesearch_steps)
            assert actual_trials == observed['trial'] and 1 <= actual_trials <= 3
            assert counts['image_backward'] == before_trial_image
            status = step_status(search, candidate)
            step = dict(outer_iteration=outer, from_iteration=outer-1, status=status,
                        start_loss=float(value), trial_loss=float(search.value),
                        step_size=float(search.learning_rate), forward_trials=actual_trials,
                        gradient_norm=float(np.linalg.norm(np.asarray(gradient, np.float64))),
                        g_dot_p=float(np.vdot(np.asarray(gradient, np.float64), observed['direction'])),
                        decrease_error=float(search.info.decrease_error),
                        q_min=float(candidate.min()), q_max=float(candidate.max()),
                        cumulative_forward=counts['trial_forward'], cumulative_backward=counts['backward'],
                        image_backward=counts['image_backward'], wall_seconds=time.monotonic()-t0)
            steps.append(step)
            run.base._atomic_savez(args.output_dir/f'numpy/step_l{outer:02d}.npz', q=np.asarray(q),
                                   gradient_q=np.asarray(gradient), direction=observed['direction'],
                                   proposed_q=candidate, updates=np.asarray(updates))
            print(json.dumps(step), flush=True)
            if status != 'accepted':
                summary.update(stage='stopped', stop_reason=status)
                persist()
                break
            trial_q, trial_value, trial_aux = observed['last']
            np.testing.assert_array_equal(candidate, trial_q)
            np.testing.assert_array_equal(search.value, trial_value)
            q, optimizer_state = jnp.asarray(candidate), proposed_state
            capture(outer, trial_value, trial_aux, time.monotonic()-t0, incoming=step)
            observed['last'] = None
        else:
            summary.update(stage='complete')
        summary['complete'] = summary['accepted_updates'] == 10
        summary['finished'] = True
        persist()
    except Exception as e:
        if trials and trials[-1]['status'] == 'started':
            trials[-1]['status'] = 'failed'
        summary.update(stage='error', finished=True, error=f'{type(e).__name__}: {e}')
        persist()
        raise
    finally:
        visual.torch.autograd.grad = original_torch_grad


def main():
    import run_sandwich_best_restart_2um as restart
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('production-code', 'source-dir', 'input-dir', 'target-archive', 'output-dir', 'adam-trajectory'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--physical-gpu', type=int, default=1)
    args = p.parse_args()
    launch_started = time.monotonic()
    run = restart.load_production(args.production_code)
    import jax
    import optax
    import os
    assert optax.__version__ == '0.2.8'
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(args.physical_gpu)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ('reports', 'numpy/morphology', 'checkpoints', 'figures'):
        (args.output_dir/name).mkdir(parents=True)
    config, old = restart.source_state(run, args.source_dir)
    target = run.mirror.read(args.target_archive)
    run.sandwich.validate_target(target)
    visual = run.production.InitialNormalizedLoss(target['boundary'][None], args.output_dir/'reports/normalization.json')
    visual.freeze_scales(config['loss']['normalization'])
    assert visual.metadata == config['visual_loss']
    config.update(experiment_commit=args.source_commit, production_commit=restart.PRODUCTION_COMMIT,
                  optimizer=dict(kind='optax_lbfgs_backtracking', optax_version=optax.__version__, **SETTINGS),
                  source_dir=str(args.source_dir), source_update=8, physical_gpu=args.physical_gpu,
                  source_boundary_check=dict(atol=SOURCE_BOUNDARY_ATOL, rtol=0.),
                  adam_trajectory=str(args.adam_trajectory))
    run.base._atomic_json(args.output_dir/'reports/config.json', config)
    try:
        exp = run.build_experiment(args, target, visual)
        assert 'objective' in exp
        control = run.mirror.read(args.source_dir/'controller.npz')
        for k, v in exp['controls'].items():
            np.testing.assert_array_equal(v, control[k])
        run.base._atomic_savez(args.output_dir/'numpy/controller.npz', **control)
        optimize(run, args, visual, exp, config, old)
        plot(run, args)
        summary_path = args.output_dir/'reports/summary.json'
        summary = json.loads(summary_path.read_text())
        summary.update(total_wall_seconds=time.monotonic()-launch_started, figures_complete=True)
        run.base._atomic_json(summary_path, summary)
    except Exception as e:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json', dict(error=f'{type(e).__name__}: {e}'))
        raise


if __name__ == '__main__':
    main()
