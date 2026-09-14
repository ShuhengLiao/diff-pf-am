"""Frozen full-domain TAO BQNLS, including accepted-control warm restarts."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from mirror_d1_evaluator import Evaluator, write_json
from run_mirror_tao_diagnostic import solve_tao


def small_checkpoint(path, point):
    np.savez_compressed(path, q=point['q'], gradient=point['gradient'],
        value=np.asarray(point['value'], np.float32),
        raw_wd=np.asarray(point['raw_wd'], np.float32), schema_version=np.int32(1))


def read_q0_checkpoint(path, wd0):
    with np.load(path, allow_pickle=False) as saved:
        assert int(saved['schema_version']) == 1
        q = saved['q'].copy()
        assert q.shape == (100,) and q.dtype == np.float32
        assert float(saved['raw_wd']) == wd0
        np.testing.assert_array_equal(q, np.full(100, .1875, np.float32))
    return q


def configure_normalization(visual, baseline_wd0, fresh_target):
    """A replacement target freezes its own scale in the existing u0 callback."""
    if not fresh_target:
        visual.freeze_scales(dict(wd0=baseline_wd0, density0=1.))
        visual.freeze_count = 1


def read_restart_state(state_path, normalization_path):
    """Restore an accepted control and its original, frozen objective scale."""
    with np.load(state_path, allow_pickle=False) as data:
        state = {key: data[key].copy() for key in
                 ('q', 'gradient_q', 'wd_raw', 'wd_normalized', 'update')}
        assert int(data['schema_version']) == 1 and int(state['update']) > 0
        assert bool(data['finite'])
        for key in ('overflow_count', 'invalid_time_count', 'ordering_error_count'):
            assert np.all(data[key] == 0), key
    for key in ('q', 'gradient_q'):
        assert state[key].shape == (100,) and state[key].dtype == np.float32
        assert np.isfinite(state[key]).all()
    assert np.all((state['q'] >= 0) & (state['q'] <= 1))
    normalization = json.loads(Path(normalization_path).read_text())
    wd0 = normalization['WD0_full']
    assert np.isfinite(wd0) and wd0 > 0 and normalization['normalization_freeze_count'] == 1
    np.testing.assert_allclose(state['wd_normalized'], state['wd_raw']/wd0, rtol=1e-6, atol=1e-7)
    return state, normalization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('sketch', 'sandwich', 'recover', 'mirror'), required=True)
    parser.add_argument('--baseline-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--experiment-commit', required=True)
    parser.add_argument('--max-updates', type=int, default=50)
    parser.add_argument('--q0-checkpoint', type=Path)
    parser.add_argument('--restart-state', type=Path)
    parser.add_argument('--restart-normalization', type=Path)
    parser.add_argument('--target-archive', type=Path,
                        help='Replacement target; freeze WD0 at u0 unless restarting with its original scale')
    args = parser.parse_args()
    if bool(args.restart_state) != bool(args.restart_normalization):
        parser.error('--restart-state and --restart-normalization must be supplied together')
    if args.restart_state and args.q0_checkpoint:
        parser.error('Restart state and q0 checkpoint are mutually exclusive')
    assert args.max_updates > 0
    args.production_code = args.baseline_run/'production'
    args.source_dir = args.baseline_run/'source'
    args.input_dir = args.baseline_run/'inputs'
    fresh_target = args.target_archive is not None
    if fresh_target:
        assert args.task in ('sketch', 'sandwich'), 'Replacement target requires Sketch or Sandwich'
    else:
        args.target_archive = args.baseline_run/f'{args.task}_target_full_domain_0_520.npz'
    sys.path.insert(0, str(args.production_code.resolve()))
    # Preserve production import order; isolated NVIDIA libraries must be visible to JAX.
    from petsc4py import PETSc
    import jax
    import jax.numpy as jnp
    assert PETSc.Sys.getVersion() == (3, 25, 5)
    assert jax.devices()[0].platform == 'gpu' and not jax.config.jax_enable_x64
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    assert Path(run.__file__).resolve().is_relative_to(args.production_code.resolve())
    module = importlib.import_module(args.task+'_full_domain' if args.task in ('sketch', 'sandwich') else 'unified_full_domain')
    from run_unified_full_domain_lbfgsb import compiled_call

    config = json.loads((args.baseline_run/'output/reports/config.json').read_text())
    baseline_wd0 = config['loss']['WD0_full']
    wd0 = None if fresh_target else baseline_wd0
    restart = None
    q0_source = args.restart_state or args.q0_checkpoint or args.baseline_run/'output/numpy/w00.npz'
    if args.restart_state:
        restart, original_normalization = read_restart_state(args.restart_state, args.restart_normalization)
        q0, wd0 = restart['q'], original_normalization['WD0_full']
    elif args.q0_checkpoint:
        q0 = read_q0_checkpoint(q0_source, baseline_wd0)
    else:
        old = run.mirror.read(q0_source)
        q0 = old['q'].copy()
        assert int(old['update']) == 0 and float(old['wd_raw']) == baseline_wd0
        np.testing.assert_allclose(old['power_W'], 150., rtol=0, atol=1e-4)
    if restart is None:
        np.testing.assert_array_equal(q0, np.full(100, .1875, np.float32))
    prefix = 'r' if restart is not None else 'u'
    assert q0.dtype == np.float32
    assert config['physics'] == run.reference.PHYSICS
    assert config['controller']['mapping'] == 'P=800*(B@q)'
    assert config['loss']['formula'] == 'WD_full/WD0_full'
    assert config['loss']['candidate_shape'] == config['loss']['target_shape'] == [101, 521]
    target = run.mirror.read(args.target_archive)
    module.validate_target(target)
    provenance = json.loads(str(target['provenance_json'])) if 'provenance_json' in target else {}
    target_metadata = dict(target_source=provenance.get('source_png', str(args.target_archive)),
        target_shape=list(target['boundary'].shape) if args.task in ('sketch', 'sandwich') else config['loss']['target_shape'],
        target_dtype=str(target['boundary'].dtype) if args.task in ('sketch', 'sandwich') else None,
        fresh_target=fresh_target)
    print(json.dumps(dict(stage='target_loaded', target=str(args.target_archive),
        q0_source=str(q0_source), baseline_WD0=baseline_wd0, **target_metadata)), flush=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    for name in ('numpy/morphology', 'numpy/gradient', 'checkpoints', 'figures'):
        (out/name).mkdir(parents=True)
    visual = module.make_visual(run, target, out/'normalization.json')
    configure_normalization(visual, wd0 if restart is not None else baseline_wd0,
                            fresh_target and restart is None)
    if restart is not None:
        config['loss']['WD0_full'] = wd0
        config['loss']['normalization_source'] = str(args.restart_normalization)
        write_json(out/'normalization.json', dict(original_normalization,
            source=str(args.restart_normalization), restart_state=str(args.restart_state),
            target=str(args.target_archive), normalization_freeze_count=1))
    elif not fresh_target:
        write_json(out/'normalization.json', dict(WD0_full=wd0,
            source=str(args.baseline_run/'output/reports/normalization.json'), normalization_freeze_count=1))
    print(json.dumps(dict(stage='compiling', task=args.task, WD0=wd0)), flush=True)
    compile_start = time.monotonic()
    exp = module.build_experiment(run, args, target, visual)
    if restart is None:
        np.testing.assert_allclose(800*(exp['controls']['basis_matrix']@q0), 150., rtol=0, atol=1e-4)
    compile_seconds = time.monotonic()-compile_start
    run.base._atomic_savez(out/'numpy/controller.npz', **exp['controls'])
    counts = dict(initialization_G=1, thermal_only=0, thermal_seconds=0.)
    gradient_archives = []
    started = time.monotonic()

    def evaluate(q, need_gradient):
        result, seconds = compiled_call(run.base._run_compiled,
            exp['gradient_compiled' if need_gradient else 'forward_compiled'], jnp.asarray(q))
        result = jax.device_get(result)
        (value, aux), gradient = result if need_gradient else (result, None)
        assert aux['boundary_full'].shape == (101, 521) and visual.freeze_count == 1
        health = {key: np.asarray(aux[key]).tolist() for key in run.reference.HEALTH}
        for key in run.reference.HEALTH:
            healthy = bool(aux[key]) if key == 'finite' else np.all(aux[key] == 0)
            if not healthy:
                write_json(out/'failed_evaluation.json', dict(health=health,
                    failed_check=key, need_gradient=need_gradient))
                raise AssertionError(key)
        raw = float(aux['wd_raw'])
        assert np.isfinite([float(value), raw]).all()
        if need_gradient:
            assert gradient.shape == (100,) and gradient.dtype == np.float32 and np.isfinite(gradient).all()
            saved, _ = module.capture_state(run, exp, visual, 0, q, value, aux, seconds, gradient)
            path = out/f'numpy/gradient/g{len(gradient_archives):03d}.npz'
            run.base._atomic_savez(path, **dict(saved, eta=np.asarray(aux['eta']), state_role=np.asarray('evaluated')))
            gradient_archives.append((np.array(q, copy=True), path))
            return float(value), raw, np.asarray(gradient)
        return float(value), raw

    print(json.dumps(dict(stage='initialization_gradient', task=args.task, G=1, F=0)), flush=True)
    value, raw, grad = evaluate(q0, True)
    if fresh_target and restart is None:
        wd0 = visual.scales['wd0']
        config['loss']['WD0_full'] = wd0
        config['loss']['normalization_source'] = 'replacement target original u0 initialization callback'
        normalization = json.loads((out/'normalization.json').read_text())
        normalization.update(target=str(args.target_archive), q0_source=str(q0_source), **target_metadata)
        write_json(out/'normalization.json', normalization)
    np.testing.assert_allclose(raw, float(restart['wd_raw']) if restart is not None else wd0,
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(value, float(restart['wd_normalized']) if restart is not None else 1.,
                               rtol=1e-6, atol=1e-7)
    if restart is not None:
        np.testing.assert_allclose(grad, restart['gradient_q'], rtol=1e-5, atol=1e-7)
        print(json.dumps(dict(stage='restart_gradient_verified',
            maximum_absolute_difference=float(np.max(np.abs(grad-restart['gradient_q']))))), flush=True)
    e = Evaluator(lambda q:evaluate(q, False), lambda q:evaluate(q, True),
                  q0, value, raw, grad, out, max_f=None, max_g=None)
    e.g_count = 1
    e.started = started
    e.points[0].update(gradient_value=value, gradient_raw_wd=raw)
    e.metadata.update(task=args.task, WD0=wd0, baseline_run=str(args.baseline_run),
        q0_source=str(q0_source), state_prefix=prefix,
        continuation_method='warm restart with fresh TAO history' if restart is not None else 'continuous rerun from q0',
        target=str(args.target_archive), experiment_commit=args.experiment_commit,
        production_import=str(run.__file__), physics=config['physics'], loss=config['loss'],
        controller=config['controller'], compile_seconds=compile_seconds,
        initialization_G=1, starting_history='empty', numpy_version=np.__version__,
        jax_version=jax.__version__, torch_version=visual.torch.__version__, **target_metadata)
    if restart is not None:
        e.metadata.update(original_accepted_state=str(args.restart_state),
            original_update=int(restart['update']), original_u0=str(args.restart_state.parent/'u00.npz'),
            original_normalization=str(args.restart_normalization), original_WD0=wd0)
    write_json(out/'config.json', e.metadata)
    print(json.dumps(dict(stage='initialization_passed', task=args.task, raw_wd=raw,
        state_label=f'{prefix}0', normalized_wd=value, gradient_finite=True, G=1, F=0)), flush=True)
    best_raw, best_value, best_update = np.inf, np.inf, 0

    def on_model(evaluator, row):
        nonlocal best_raw, best_value, best_update
        point = evaluator.points[row['point_id']]
        index = row['model_update']
        improved = point['raw_wd'] < best_raw
        if improved:
            best_raw, best_value, best_update = point['raw_wd'], point['value'], index
        source = next(path for q, path in gradient_archives if np.array_equal(q, point['q']))
        saved = run.mirror.read(source)
        before = time.monotonic()
        maximum, _ = run.base._run_compiled(exp['full_maximum'], saved['power_W'])
        maximum = np.asarray(maximum).reshape(-1)
        assert maximum.dtype == np.float32 and np.isfinite(maximum).all()
        counts['thermal_only'] += 1
        counts['thermal_seconds'] += time.monotonic()-before
        saved.update(update=np.asarray(index, np.int32), total_loss=np.asarray(point['value'], np.float32),
            wd_raw=np.asarray(point['raw_wd'], np.float32), wd_normalized=np.asarray(point['value'], np.float32),
            state_role=np.asarray('initial' if index == 0 else 'accepted'),
            maximum_temperature_xz=maximum.reshape(exp['shape'])[:,50].copy())
        eta = saved.pop('eta')
        saved['state_label'] = np.asarray(f'{prefix}{index}')
        run.base._atomic_savez(out/f'numpy/{prefix}{index:02d}.npz', **saved)
        roles = ['final'] + ([f'{prefix}00'] if index == 0 else []) + ([f'{prefix}{index:02d}'] if index and index % 10 == 0 else []) + (['best'] if improved else [])
        for role in roles:
            state_role = 'initial' if role == f'{prefix}00' else role if role in ('best','final') else 'accepted'
            run.base._atomic_savez(out/f'numpy/morphology/{role}.npz', **dict(saved,
                eta=eta, maximum_temperature=maximum, state_role=np.asarray(state_role)))
            small_checkpoint(out/f'checkpoints/{role}.npz', point)
        x, g = point['q'], point['gradient']
        row.update(state_label=f'{prefix}{index}', best_raw_wd=best_raw, best_normalized_wd=best_value,
            best_update=best_update, projected_gradient=float(np.max(np.abs(x-np.clip(x-g, 0, 1)))),
            active_bounds=int(np.sum(((x <= 0) & (g > 0)) | ((x >= 1) & (g < 0)))),
            q_min=float(x.min()), q_max=float(x.max()),
            power_min=float(saved['power_W'].min()), power_max=float(saved['power_W'].max()),
            **counts)
        row.update({f'q_{i:03d}':float(v) for i,v in enumerate(x)})
        evaluator.metadata.update(best_update=best_update, **counts)
        write_json(out/'progress.json', dict(row, stage='model_complete'))

    # petsc4py lacks a getter for the in-progress step; use PETSc's public C API.
    import ctypes
    get_step = ctypes.CDLL(PETSc.__file__).TaoLineSearchGetStepLength
    get_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    get_step.restype = ctypes.c_int

    def save_trial(tao, point, need_gradient):
        step = ctypes.c_double()
        assert get_step(tao.getLineSearch().handle, ctypes.byref(step)) == 0
        native_q = point.getArray(readonly=True).copy()
        run.base._atomic_savez(out/'checkpoints/current_trial.npz',
            q=np.asarray(native_q, np.float32), native_q=native_q,
            step_length=np.float64(step.value), need_gradient=np.bool_(need_gradient),
            schema_version=np.int32(1))

    summary, models = solve_tao(e, max_updates=args.max_updates, on_model=on_model,
                               before_evaluate=save_trial)
    summary.update(best_update=best_update, improvement_percent=100*(raw-best_raw)/raw, **counts)
    from plot_full_domain_tao import plot_task, horizon_summary
    if args.max_updates > 50:
        summary.update(horizon_summary(models))
    write_json(out/'summary.json', summary)
    plot_task(out, args.task, args.target_archive)
    write_json(out/'complete.json', dict(finished=True, stop_reason=summary['stop_reason']))


if __name__ == '__main__':
    main()
