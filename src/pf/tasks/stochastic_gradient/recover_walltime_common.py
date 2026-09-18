"""Frozen Recover forward evaluations shared by the 2-hour BO, GA and FD runs."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

WD0 = 15.696443557739258
BUDGET_SECONDS = 7200.0
DIMENSION = 100


class TimeBudgetReached(Exception):
    """No further candidate may contribute to this run's result."""


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def initial_candidates():
    from scipy.stats import qmc
    points = qmc.Sobol(DIMENSION, scramble=True, seed=0).random_base2(5)[:19]
    return np.vstack([np.full(DIMENSION, .1875), points]).astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', type=Path, required=True)
    parser.add_argument('--target-archive', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--experiment-commit', required=True)
    return parser.parse_args()


def check_budget(ctx):
    if time.monotonic() - ctx['started'] >= ctx['budget']:
        raise TimeBudgetReached


def record_result(ctx, q, raw, elapsed, seconds):
    """Only completed in-budget evaluations can change the incumbent."""
    eligible = elapsed <= ctx['budget']
    improved = eligible and (ctx['best'] is None or raw < ctx['best'])
    if improved:
        ctx['best'] = raw
        ctx['best_evaluation'] = len(ctx['rows']) + 1
    row = dict(evaluation=len(ctx['rows']) + 1, wall_seconds=elapsed,
               evaluation_seconds=seconds, within_budget=eligible,
               raw_wd=raw, normalized_loss=raw / WD0,
               best_raw_wd=ctx['best'],
               best_normalized_loss=None if ctx['best'] is None else ctx['best'] / WD0)
    row.update({f'q_{i:03d}': float(v) for i, v in enumerate(q)})
    ctx['rows'].append(row)
    return row, improved


def setup(method, args, started):
    # The frozen production tree owns the physics; the script directory owns
    # this task's thin wrappers and unified_full_domain observation helper.
    sys.path.insert(0, str((args.baseline_run / 'production').resolve()))
    import jax
    from src.pf.tasks.stochastic_gradient import run_mirror_morphology_design_2um as run
    import unified_full_domain as full

    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / 'numpy/morphology').mkdir(parents=True)
    target = run.mirror.read(args.target_archive)
    full.validate_target(target)
    assert str(target['task']) == 'recover'
    visual = full.make_visual(run, target, out / 'normalization.json')
    visual.freeze_scales(dict(wd0=WD0, density0=1.))
    visual.freeze_count = 1
    args.input_dir = args.baseline_run / 'inputs'
    print(json.dumps(dict(stage='compiling_forward', method=method)), flush=True)
    compile_start = time.monotonic()
    exp = full.build_experiment(run, args, target, visual, compile_gradient=False)
    assert exp['gradient_compiled'] is None
    versions = {name: importlib.metadata.version(name)
                for name in ('numpy', 'scipy', 'jax', 'jaxlib', 'torch', 'torchvision',
                             {'bo': 'botorch', 'ga': 'pymoo', 'fd': 'petsc4py'}[method])}
    config = dict(task='recover', method=method, seed=0, budget_seconds=BUDGET_SECONDS,
                  dimension=DIMENSION, bounds=[0., 1.], q0=.1875,
                  mapping='P=800*(B@q)', WD0=WD0, loss='WD_full/WD0_full',
                  initial_candidates=20, initial_sampling='q0 plus 19 scrambled Sobol points, seed 0',
                  physics=run.reference.PHYSICS, source_metadata=exp['source_metadata'],
                  target=str(args.target_archive), baseline=str(args.baseline_run),
                  production_import=str(run.__file__), experiment_commit=args.experiment_commit,
                  physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'], versions=versions,
                  compile_seconds=time.monotonic() - compile_start,
                  timing='monotonic elapsed; includes imports, setup, compilation and all evaluations',
                  started_epoch=float(os.environ.get('RECOVER_STARTED_EPOCH', time.time() - (time.monotonic() - started))),
                  vgg_device='cpu', cpu_threads=4)
    if method == 'bo':
        config['algorithm'] = dict(model='SingleTaskGP default covariance and priors',
                                   acquisition='LogExpectedImprovement, minimize',
                                   output_transform='Standardize(m=1)', device='cpu',
                                   num_restarts=5, raw_samples=128, acquisition_maxiter=200)
    elif method == 'ga':
        config['algorithm'] = dict(name='pymoo GA', pop_size=20, n_offsprings=20,
                                   operators='library default SBX, PM, tournament and fitness survival',
                                   termination='wall time only', evaluations='sequential')
    else:
        config.update(initial_candidates=1, initial_sampling='q0')
        config['algorithm'] = dict(name='TAO BQNLS', gradient='coordinate finite differences',
                                   h=.001, boundary='backward near upper bound',
                                   denominator='actual signed FP32 displacement',
                                   evaluations='sequential', max_updates=100)
    write_json(out / 'config.json', config)
    candidates = np.full((1, DIMENSION), .1875, np.float32) if method == 'fd' else initial_candidates()
    run.base._atomic_savez(out / 'numpy/initial_candidates.npz', q=candidates,
                           schema_version=np.int32(1))
    return dict(args=args, run=run, full=full, exp=exp, visual=visual, config=config,
                started=started, budget=BUDGET_SECONDS, rows=[], best=None,
                best_evaluation=None, last=None)


def save_role(ctx, role, point):
    q, value, aux, row = point
    run, exp = ctx['run'], ctx['exp']
    state, _ = ctx['full'].capture_state(run, exp, ctx['visual'], row['evaluation'],
                                        q, value, aux, row['evaluation_seconds'], np.empty(0, np.float32))
    maximum, _ = run.base._run_compiled(exp['full_maximum'], state['power_W'])
    maximum = np.asarray(maximum).reshape(-1)
    eta = np.asarray(aux['eta'])
    assert eta.dtype == maximum.dtype == np.float32
    state.update(eta=eta, maximum_temperature=maximum,
                 maximum_temperature_xz=maximum.reshape(exp['shape'])[:, 50].copy(),
                 labels=eta.argmax(axis=-1).astype(np.int32),
                 state_role=np.asarray(role), state_label=np.asarray(role.title()),
                 label=np.asarray(role.title()), wall_seconds=np.float64(row['wall_seconds']),
                 source_commit=np.asarray(ctx['args'].experiment_commit))
    state['field_schema_json'] = np.asarray(json.dumps({
        k: dict(shape=list(np.asarray(v).shape), dtype=str(np.asarray(v).dtype))
        for k, v in state.items()}))
    run.base._atomic_savez(ctx['args'].output_dir / f'numpy/morphology/{role}.npz', **state)
    # Compact XZ archives are sufficient for local offline rendering.
    compact = {k: v for k, v in state.items() if k not in ('eta', 'maximum_temperature', 'labels', 'field_schema_json')}
    run.base._atomic_savez(ctx['args'].output_dir / f'numpy/{role}_xz.npz', **compact)


def evaluate(ctx, q):
    import jax
    import jax.numpy as jnp
    check_budget(ctx)
    q = np.asarray(q, np.float32)
    assert q.shape == (DIMENSION,) and np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
    start = time.monotonic()
    (value, aux), _ = ctx['run'].base._run_compiled(ctx['exp']['forward_compiled'], jnp.asarray(q))
    value, aux = jax.device_get((value, aux))
    completed = time.monotonic()
    raw = float(aux['wd_raw'])
    assert np.isfinite([float(value), raw]).all()
    for name in ctx['run'].reference.HEALTH:
        assert bool(aux[name]) if name == 'finite' else np.all(aux[name] == 0), name
    if not ctx['rows']:
        np.testing.assert_array_equal(q, np.full(DIMENSION, .1875, np.float32))
        np.testing.assert_allclose(raw, WD0, rtol=1.e-5, atol=1.e-6)
        print(json.dumps(dict(stage='q0_passed', raw_wd=raw, expected=WD0)), flush=True)
    row, improved = record_result(ctx, q, raw, completed - ctx['started'], completed - start)
    if ctx['config']['method'] == 'fd':
        row.update(evaluation_kind=ctx.get('evaluation_kind', 'center_or_line_search'),
                   fd_coordinate=ctx.get('fd_coordinate'))
    path = ctx['args'].output_dir / 'evaluations.csv'
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if len(ctx['rows']) == 1:
            writer.writeheader()
        writer.writerow(row)
    print(json.dumps({k: v for k, v in row.items() if not k.startswith('q_')}), flush=True)
    if row['within_budget']:
        point = (q.copy(), float(value), aux, row)
        ctx['last'] = point
        if len(ctx['rows']) == 1:
            save_role(ctx, 'initial', point)
        if improved:
            save_role(ctx, 'best', point)
    write_json(ctx['args'].output_dir / 'progress.json',
               {k: v for k, v in row.items() if not k.startswith('q_')})
    if not row['within_budget']:
        raise TimeBudgetReached
    return raw / WD0


def finish(ctx, reason, error=None):
    elapsed = time.monotonic() - ctx['started']
    if ctx['last'] is not None:
        save_role(ctx, 'final', ctx['last'])
    result = dict(method=ctx['config']['method'], finished=True, stop_reason=reason,
                  error=error, budget_seconds=ctx['budget'], wall_seconds=elapsed,
                  evaluations=len(ctx['rows']),
                  in_budget_evaluations=sum(r['within_budget'] for r in ctx['rows']),
                  best_evaluation=ctx['best_evaluation'], best_raw_wd=ctx['best'],
                  best_normalized_loss=None if ctx['best'] is None else ctx['best'] / WD0)
    write_json(ctx['args'].output_dir / 'summary.json', result)
    print(json.dumps(result), flush=True)
    return result


def execute(method, started, optimize):
    ctx = setup(method, parse_args(), started)
    try:
        optimize(ctx)
    except TimeBudgetReached:
        finish(ctx, 'wall_time_budget_reached')
    except Exception as exc:
        finish(ctx, 'error', repr(exc))
        raise
    else:
        finish(ctx, 'algorithm_stopped')
