"""Small, exact-q32 cache around the frozen Mirror production evaluations."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class EvaluationBudgetReached(Exception):
    pass


class NoPhysicalDisplacement(Exception):
    pass


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def write_csv(path, rows):
    if rows:
        with Path(path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class Evaluator:
    def __init__(self, forward, gradient, q, value, raw_wd, grad, output=None,
                 max_f=30, max_g=5, variable_bounds=None):
        self.forward, self.gradient = forward, gradient
        bounds = (0., 1.) if variable_bounds is None else variable_bounds
        self.lower_bound = np.broadcast_to(np.asarray(bounds[0], np.float32), np.shape(q)).copy()
        self.upper_bound = np.broadcast_to(np.asarray(bounds[1], np.float32), np.shape(q)).copy()
        if not np.all(self.lower_bound < self.upper_bound):
            raise ValueError("Invalid optimizer bounds")
        self.max_f, self.max_g = max_f, max_g
        self.f_count = self.g_count = self.cache_hits = self.requests = 0
        self.started = time.monotonic()
        self.events = []
        self.points = [dict(q=np.asarray(q, np.float32).copy(), value=float(value),
                            raw_wd=float(raw_wd), gradient=np.asarray(grad).copy(),
                            gradient_value=None, gradient_raw_wd=None)]
        self.output = Path(output) if output is not None else None
        self.metadata = {}
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output/'checkpoints').mkdir(exist_ok=True)

    def find(self, q):
        x = np.asarray(q, dtype=np.float32).copy()
        for index, point in enumerate(self.points):
            if np.array_equal(x, point['q']):
                return index, point
        return None, None

    def _evaluate(self, q, need_gradient):
        x = np.asarray(q, dtype=np.float32).copy()
        if x.shape != self.points[0]['q'].shape or not np.isfinite(x).all():
            raise ValueError('Invalid production q32')
        if np.any((x < self.lower_bound) | (x > self.upper_bound)):
            raise ValueError('Optimizer supplied an out-of-bounds point')
        self.requests += 1
        index, point = self.find(x)
        hit = point is not None and (not need_gradient or point['gradient'] is not None)
        if not hit and ((self.max_g is not None and self.g_count >= self.max_g)
                        or (self.max_f is not None and self.f_count >= self.max_f)):
            raise EvaluationBudgetReached('evaluation_budget_reached')
        seconds = 0.
        gradient_value = gradient_raw = None
        kind = 'G' if need_gradient else 'F'
        if hit:
            self.cache_hits += 1
        else:
            if need_gradient:
                self.g_count += 1
            else:
                self.f_count += 1
            print(json.dumps(dict(stage='production_call', kind=kind,
                                  F=self.f_count, G=self.g_count)), flush=True)
            before = time.monotonic()
            result = self.gradient(x) if need_gradient else self.forward(x)
            seconds = time.monotonic()-before
            value, raw = float(result[0]), float(result[1])
            if not np.isfinite([value, raw]).all():
                raise FloatingPointError('Nonfinite production loss')
            if point is None:
                index = len(self.points)
                point = dict(q=x, value=value, raw_wd=raw, gradient=None,
                             gradient_value=None, gradient_raw_wd=None)
                self.points.append(point)
            if need_gradient:
                grad = np.asarray(result[2]).copy()
                if grad.shape != x.shape or not np.isfinite(grad).all():
                    raise FloatingPointError('Invalid production gradient')
                gradient_value, gradient_raw = value, raw
                point.update(gradient=grad, gradient_value=value, gradient_raw_wd=raw)
        event = dict(request=self.requests, evaluation=self.f_count+self.g_count,
                     kind=kind, cache_hit=hit, point_id=index,
                     normalized_wd=point['value'], raw_wd=point['raw_wd'],
                     gradient_value=gradient_value, gradient_raw_wd=gradient_raw,
                     F=self.f_count, G=self.g_count, seconds=seconds,
                     wall_seconds=time.monotonic()-self.started)
        event.update({f'q_{i:03d}': float(v) for i, v in enumerate(x)})
        self.events.append(event)
        if self.output:
            write_csv(self.output/'evaluations.csv', self.events)
        print(json.dumps({k:v for k,v in event.items() if not k.startswith('q_')}), flush=True)
        return point

    def value(self, q):
        return self._evaluate(q, False)['value']

    def value_and_grad(self, q):
        point = self._evaluate(q, True)
        return point['value'], point['gradient'].copy()

    def describe(self, q):
        index, point = self.find(q)
        assert point is not None and point['gradient'] is not None
        return dict(point_id=index, normalized_wd=point['value'], raw_wd=point['raw_wd'],
                    evaluation=self.f_count+self.g_count, F=self.f_count, G=self.g_count,
                    wall_seconds=time.monotonic()-self.started)

    def finish(self, models, reason, native):
        current = self.points[models[-1]['point_id']]
        best = min((self.points[m['point_id']] for m in models), key=lambda p:p['raw_wd'])
        evaluated = min(self.points, key=lambda p:p['raw_wd'])
        summary = dict(self.metadata, finished=True, stop_reason=reason, native=native,
                       max_F=self.max_f, max_G=self.max_g,
                       F=self.f_count, G=self.g_count, cache_hits=self.cache_hits,
                       callback_requests=self.requests, model_updates=len(models)-1,
                       initial_raw_wd=self.points[0]['raw_wd'],
                       current_raw_wd=current['raw_wd'], current_normalized_wd=current['value'],
                       model_best_raw_wd=best['raw_wd'], model_best_normalized_wd=best['value'],
                       evaluated_best_raw_wd=evaluated['raw_wd'],
                       evaluated_best_normalized_wd=evaluated['value'],
                       wall_seconds=time.monotonic()-self.started)
        if self.output:
            write_csv(self.output/'models.csv', models)
            for name, point in [('initial', self.points[0]), ('current', current),
                                ('model_best', best), ('evaluated_best', evaluated)]:
                np.savez_compressed(self.output/f'checkpoints/{name}.npz',
                    q=point['q'], gradient=point['gradient'] if point['gradient'] is not None
                    else np.empty(0, np.float32), value=np.asarray(point['value'], np.float32),
                    raw_wd=np.asarray(point['raw_wd'], np.float32), schema_version=np.int32(1))
            write_json(self.output/'summary.json', summary)
        print(json.dumps(summary), flush=True)
        return summary


def production_evaluator():
    """Restore d1 and compile the existing production, without an initial PF call."""
    parser = argparse.ArgumentParser()
    for name in ('source-run', 'd1-run', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--experiment-commit', required=True)
    args = parser.parse_args()
    args.production_code = args.source_run/'production'
    args.source_dir = args.source_run/'source'
    args.input_dir = args.source_run/'inputs'
    sys.path.insert(0, str(args.production_code.resolve()))
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    import jax
    import jax.numpy as jnp
    from unified_full_domain import validate_target, make_visual, build_experiment, capture_state
    from run_unified_full_domain_lbfgsb import compiled_call

    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    assert Path(run.__file__).resolve().is_relative_to(args.production_code.resolve())
    checkpoint = args.d1_run/'output/checkpoints/d1.npz'
    with np.load(checkpoint, allow_pickle=False) as data:
        q, grad, value = data['q'].copy(), data['state_grad'].copy(), data['state_value'].copy()
        config = json.loads(str(data['configuration_json']))
        schema = json.loads(str(data['field_schema_json']))
        for key in ('q', 'state_grad', 'state_value'):
            assert list(data[key].shape) == schema[key]['shape']
            assert str(data[key].dtype) == schema[key]['dtype']
    saved = run.mirror.read(args.d1_run/'output/numpy/d1.npz')
    np.testing.assert_array_equal(q, saved['q'])
    np.testing.assert_array_equal(grad, saved['gradient_q'])
    assert q.shape == grad.shape == (100,) and q.dtype == grad.dtype == np.float32
    assert np.isfinite(grad).all() and np.all((q >= 0) & (q <= 1))
    assert config['task'] == 'mirror' and config['physics'] == run.reference.PHYSICS
    assert config['initial']['seed'] == 2 and config['controller']['dof'] == 100
    assert config['controller']['mapping'] == 'P=800*(B@q)'
    assert config['loss']['formula'] == 'WD_full/WD0_full'
    assert config['loss']['candidate_shape'] == config['loss']['target_shape'] == [101, 521]
    target_path = args.source_run/'mirror_target_full_domain_0_520.npz'
    target = run.mirror.read(target_path)
    validate_target(target)
    wd0 = config['loss']['WD0_full']
    assert wd0 == 26.730371475219727
    assert float(value) == 0.9427273273468018
    assert float(saved['wd_raw']) == 25.199451446533203
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'numpy').mkdir()
    visual = make_visual(run, target, args.output_dir/'normalization.json')
    visual.freeze_scales(dict(wd0=wd0, density0=1.))
    visual.freeze_count = 1
    print(json.dumps(dict(stage='compiling', checkpoint=str(checkpoint), starting_F=0,
                          starting_G=0, raw_wd=float(saved['wd_raw']))), flush=True)
    before = time.monotonic()
    exp = build_experiment(run, args, target, visual)
    compile_seconds = time.monotonic()-before

    def evaluate(x, need_gradient):
        key = 'gradient_compiled' if need_gradient else 'forward_compiled'
        result, seconds = compiled_call(run.base._run_compiled, exp[key], jnp.asarray(x))
        result = jax.device_get(result)
        (f, aux), g = result if need_gradient else (result, np.empty(0, np.float32))
        assert aux['boundary_full'].shape == (101, 521) and visual.freeze_count == 1
        for health in run.reference.HEALTH:
            assert bool(aux[health]) if health == 'finite' else np.all(aux[health] == 0), health
        raw = float(aux['wd_raw'])
        if need_gradient or raw < min(p['raw_wd'] for p in evaluator.points):
            index = evaluator.f_count+evaluator.g_count
            archive, _ = capture_state(run, exp, visual, index, x, f, aux, seconds, g)
            archive.update(eta=np.asarray(aux['eta']), state_role=np.asarray('evaluated'),
                           evaluation_kind=np.asarray('G' if need_gradient else 'F'))
            run.base._atomic_savez(args.output_dir/f'numpy/evaluation_{index:03d}.npz', **archive)
        return (float(f), raw, np.asarray(g)) if need_gradient else (float(f), raw)

    evaluator = Evaluator(lambda x:evaluate(x, False), lambda x:evaluate(x, True),
                          q, value, saved['wd_raw'], grad, args.output_dir)
    evaluator.points[0].update(gradient_value=float(saved['wd_normalized']),
                               gradient_raw_wd=float(saved['backward_raw_wd']))
    evaluator.metadata.update(WD0=wd0, checkpoint=str(checkpoint), target=str(target_path),
        production_import=str(run.__file__), experiment_commit=args.experiment_commit,
        compile_seconds=compile_seconds, starting_F=0, starting_G=0,
        initial_gradient_value=float(saved['wd_normalized']),
        initial_gradient_raw_wd=float(saved['backward_raw_wd']),
        numpy_version=np.__version__, jax_version=jax.__version__,
        torch_version=visual.torch.__version__,
        physics=config['physics'], loss=config['loss'], controller=config['controller'])
    write_json(args.output_dir/'config.json', evaluator.metadata)
    return evaluator
