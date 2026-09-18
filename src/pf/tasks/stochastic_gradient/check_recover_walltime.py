"""Small deadline checks and optional real-library BO/GA loop smoke."""
import argparse
import importlib
import time
from unittest.mock import patch

import numpy as np
import recover_walltime_common as common


def check_deadline():
    ctx = dict(rows=[], best=None, best_evaluation=None, budget=10., started=100.)
    q = np.full(100, .1875, np.float32)
    _, improved = common.record_result(ctx, q, 15., 9., 1.)
    assert improved
    row, improved = common.record_result(ctx, q, 1., 10.1, 1.)
    assert not improved and not row['within_budget'] and ctx['best'] == 15.
    with patch.object(time, 'monotonic', return_value=110.):
        try:
            common.check_budget(ctx)
        except common.TimeBudgetReached:
            pass
        else:
            raise AssertionError('deadline did not stop new evaluation')
    print('PASS completed-results deadline and incumbent preservation')


def check_algorithm(method):
    calls = []
    initial = common.initial_candidates()

    def fake_evaluate(ctx, q):
        if len(calls) == 22:
            raise common.TimeBudgetReached
        q = np.asarray(q, np.float32)
        assert q.shape == (100,) and np.all((q >= 0) & (q <= 1))
        calls.append(q.copy())
        return float(np.mean((q - .3)**2))

    module = importlib.import_module(f'run_recover_{method}_walltime')
    with patch.object(common, 'check_budget', lambda ctx: None), patch.object(common, 'evaluate', fake_evaluate):
        try:
            module.optimize({})
        except common.TimeBudgetReached:
            pass
    assert len(calls) == 22
    np.testing.assert_array_equal(np.asarray(calls[:20]), initial)
    print(f'PASS {method}: same initial 20, subsequent candidates, interruption within a generation/loop')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('bo', 'ga'))
    args = parser.parse_args()
    check_deadline()
    if args.method:
        check_algorithm(args.method)
