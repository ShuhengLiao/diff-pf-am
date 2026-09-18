"""Coordinate FD gradients for the historical Recover TAO BQNLS optimizer."""
import time

STARTED = time.monotonic()
import os
if 'RECOVER_STARTED_EPOCH' in os.environ:
    STARTED -= max(0., time.time() - float(os.environ['RECOVER_STARTED_EPOCH']))

import json
import numpy as np

import recover_walltime_common as common
from mirror_d1_evaluator import EvaluationBudgetReached, write_csv
from run_mirror_tao_diagnostic import solve_tao

H = .001


def perturb(q, coordinate):
    """The denominator is the displacement actually seen by the FP32 forward."""
    point = np.asarray(q, np.float32).copy()
    old = float(point[coordinate])
    step = H if old + H <= 1. else -H
    point[coordinate] = np.float32(old + step)
    displacement = float(point[coordinate]) - old
    assert displacement != 0. and 0. <= point[coordinate] <= 1.
    return point, displacement


class FDEvaluator:
    """Adapter for the existing TAO callbacks, with an exact FP32 loss cache."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.output = ctx['args'].output_dir
        self.metadata = ctx['config']
        self.points = []
        self.indices = {}
        self.gradients = []
        self.components = 0
        self.current_components = 0
        self.accepted_updates = 0

    def deadline(self):
        try:
            common.check_budget(self.ctx)
        except common.TimeBudgetReached as exc:
            raise EvaluationBudgetReached('wall_time_budget_reached') from exc

    def progress(self, **extra):
        value = dict(complete_gradients=len(self.gradients), fd_components=self.components,
                     current_gradient_components=self.current_components,
                     accepted_updates=self.accepted_updates, **extra)
        common.write_json(self.output / 'fd_progress.json', value)
        return value

    def value(self, q, kind='center_or_line_search', coordinate=None):
        self.deadline()
        q = np.asarray(q, np.float32)
        key = q.tobytes()
        if key not in self.indices:
            self.ctx.update(evaluation_kind=kind, fd_coordinate=coordinate)
            print(json.dumps(dict(stage='forward_start', kind=kind, coordinate=coordinate,
                                  evaluation=len(self.ctx['rows']) + 1)), flush=True)
            try:
                value = common.evaluate(self.ctx, q)
            except common.TimeBudgetReached as exc:
                raise EvaluationBudgetReached('wall_time_budget_reached') from exc
            self.indices[key] = len(self.points)
            self.points.append(dict(q=q.copy(), value=value, raw_wd=value * common.WD0,
                                    gradient=None))
        return self.points[self.indices[key]]['value']

    def value_and_grad(self, q):
        self.deadline()
        q = np.asarray(q, np.float32)
        value = self.value(q)
        point = self.points[self.indices[q.tobytes()]]
        if point['gradient'] is not None:
            return value, point['gradient'].copy()
        began = time.monotonic()
        gradient = np.empty(q.size, np.float64)
        self.current_components = 0
        self.progress(gradient_started_wall_seconds=began - self.ctx['started'])
        for i in range(q.size):
            self.deadline()
            trial, displacement = perturb(q, i)
            trial_value = self.value(trial, 'fd_perturbation', i)
            gradient[i] = (trial_value - value) / displacement
            self.components += 1
            self.current_components = i + 1
            self.progress()
        record = dict(gradient=len(self.gradients) + 1, components=q.size,
                      norm=float(np.linalg.norm(gradient)), zero_components=int(np.count_nonzero(gradient == 0)),
                      seconds=time.monotonic() - began, wall_seconds=time.monotonic() - self.ctx['started'],
                      finite=bool(np.isfinite(gradient).all()))
        # Save even an unusable full gradient before reporting the numerical issue.
        record['norm'] = record['norm'] if np.isfinite(record['norm']) else None
        self.gradients.append(record)
        write_csv(self.output / 'fd_gradients.csv', self.gradients)
        np.savez_compressed(self.output / f'numpy/fd_gradient_{len(self.gradients):03d}.npz',
                            q=q, gradient=gradient, h=np.float64(H), schema_version=np.int32(1))
        self.progress()
        print(json.dumps(dict(stage='fd_gradient_complete', **record)), flush=True)
        if not record['finite'] or record['zero_components'] == q.size:
            raise FloatingPointError('FD gradient is nonfinite or all zero; fixed h is unchanged')
        self.deadline()
        point['gradient'] = gradient
        return value, gradient.copy()

    def describe(self, q):
        index = self.indices[np.asarray(q, np.float32).tobytes()]
        point = self.points[index]
        return dict(point_id=index, normalized_wd=point['value'], raw_wd=point['raw_wd'],
                    evaluation=len(self.ctx['rows']), complete_gradients=len(self.gradients),
                    wall_seconds=time.monotonic() - self.ctx['started'])

    def on_model(self, evaluator, row):
        self.accepted_updates = row['model_update']
        self.progress()

    def finish(self, models, reason, native):
        write_csv(self.output / 'models.csv', models)
        summary = common.finish(self.ctx, reason)
        summary.update(self.progress(), native=native,
                       final_state='last completed in-budget candidate',
                       accepted_point_id=models[-1]['point_id'])
        common.write_json(self.output / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
        return summary


def main():
    ctx = common.setup('fd', common.parse_args(), STARTED)
    evaluator = FDEvaluator(ctx)
    try:
        evaluator.value(np.full(common.DIMENSION, .1875, np.float32), 'initial')
    except EvaluationBudgetReached:
        common.finish(ctx, 'wall_time_budget_reached')
        evaluator.progress()
        return
    except Exception as exc:
        common.finish(ctx, 'error', repr(exc))
        raise
    solve_tao(evaluator, max_updates=100, on_model=evaluator.on_model)


if __name__ == '__main__':
    main()
