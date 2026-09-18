"""CPU-only analytic checks for coordinate FD, TAO and partial-gradient expiry."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import recover_walltime_common as common
from run_recover_fd_walltime import FDEvaluator, perturb
from run_mirror_tao_diagnostic import solve_tao


def make_context(path):
    (path / 'numpy').mkdir()
    return dict(args=SimpleNamespace(output_dir=path), config=dict(method='fd'),
                started=time.monotonic(), budget=7200., rows=[], best=None,
                best_evaluation=None, last=None)


def objective(ctx, q):
    value = float(np.sum((q.astype(np.float64) - .3) ** 2))
    common.record_result(ctx, q, value * common.WD0, time.monotonic() - ctx['started'], 0.)
    return value


def main():
    q = np.array([.1875, 1., .9995], np.float32)
    expected = 2. * (q.astype(np.float64) - .3)
    for i in range(3):
        point, delta = perturb(q, i)
        assert (delta > 0) == (i == 0)
        assert delta == float(point[i]) - float(q[i])
        actual = (np.sum((point.astype(float) - .3) ** 2) - np.sum((q.astype(float) - .3) ** 2)) / delta
        np.testing.assert_allclose(actual, expected[i] + delta, atol=1.e-10)
    with tempfile.TemporaryDirectory() as directory:
        ctx = make_context(Path(directory))
        evaluator = FDEvaluator(ctx)
        q0 = np.full(100, .1875, np.float32)
        with patch.object(common, 'evaluate', objective):
            evaluator.value(q0)
            _, g = evaluator.value_and_grad(q0)
            assert len(ctx['rows']) == 101  # The center is evaluated exactly once.
            np.testing.assert_allclose(g, np.full(100, -.225 + float(np.float32(.1885)) - .1875), atol=1.e-10)
            evaluator.value_and_grad(q0)
            assert len(ctx['rows']) == 101
            summary, models = solve_tao(evaluator, max_updates=5, on_model=evaluator.on_model)
        assert summary['accepted_updates'] > 0 and summary['best_normalized_loss'] < .01
        settings = json.loads((Path(directory) / 'tao_config.json').read_text())
        assert settings['tao_type'] == 'bqnls' and settings['line_search_type'] == 'armijo'
        assert settings['lmvm']['history_size'] == 5
        assert settings['native_tolerances'] == dict(gatol=1.e-8, grtol=1.e-8, gttol=0.)
        assert settings['petsc_version'] == [3, 25, 5]
    with tempfile.TemporaryDirectory() as directory:
        ctx = make_context(Path(directory))
        evaluator = FDEvaluator(ctx)
        def expire_mid_gradient(ctx, q):
            value = objective(ctx, q)
            if len(ctx['rows']) == 4:
                ctx['started'] -= 7200.
            return value
        with patch.object(common, 'evaluate', expire_mid_gradient):
            evaluator.value(q0)
            summary, models = solve_tao(evaluator, max_updates=100, on_model=evaluator.on_model)
        assert summary['stop_reason'] == 'wall_time_budget_reached'
        assert summary['fd_components'] == 3 and summary['complete_gradients'] == 0
        assert summary['accepted_updates'] == 0
        assert evaluator.points[0]['gradient'] is None
        assert summary['best_evaluation'] != 1  # Perturbations compete for best-so-far.
    print('PASS: FP32 displacement, backward sign, cached center, TAO update, partial-gradient deadline')


if __name__ == '__main__':
    main()
