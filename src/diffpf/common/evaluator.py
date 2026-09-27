"""FP32 evaluation cache with separate trial and accepted-update records."""
from pathlib import Path
import time
import json
import numpy as np
from diffpf.common.io import write_json, write_csv

class EvaluationBudgetReached(Exception):
    pass

class NoPhysicalDisplacement(Exception):
    pass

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
            write_json(self.output/'summary.json', summary)
        print(json.dumps(summary), flush=True)
        return summary
