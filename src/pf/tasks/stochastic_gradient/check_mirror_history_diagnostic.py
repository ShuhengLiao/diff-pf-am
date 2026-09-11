"""Bounded CPU checks for the three fresh LMVM capacities."""
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
from check_full_domain_tao import chain, early_and_best, no_physical_displacement
from check_mirror_optimizer_callbacks import cache_and_gradient, make_evaluator
from run_mirror_tao_diagnostic import solve_tao


def capacities():
    first = []
    for m in (1, 2, 3):
        with tempfile.TemporaryDirectory() as folder:
            e = make_evaluator(np.full(30, .2, np.float32), chain,
                               output=Path(folder), max_f=None, max_g=None)
            def monitor(e, row):
                if row['model_update'] == 0:
                    assert e.f_count == e.g_count == 0
                if row['model_update'] == 1:
                    first.append(e.points[row['point_id']]['q'].copy())
            s, models = solve_tao(e, max_updates=10, on_model=monitor, lmvm_history_size=m)
            assert len(models) == 11 and s['stop_reason'] == 'model_update_limit_reached'
            assert f'Max. storage: {m}\n' in (Path(folder)/'lmvm_initial.txt').read_text()
            with np.load(Path(folder)/'checkpoints/current.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['q'],e.points[models[-1]['point_id']]['q'])
    for x in first[1:]:
        np.testing.assert_array_equal(x, first[0])


def native_failure():
    # Inconsistent bounded test objective deliberately rejects every nonzero trial.
    from mirror_d1_evaluator import Evaluator
    q = np.array([.5], np.float32)
    def f(x):
        value = 1. if np.array_equal(x,q) else 2.
        return value,value
    e = Evaluator(f,lambda x:(*f(x),np.ones(1,np.float32)),q,1.,1.,
                  np.ones(1,np.float32),max_f=None,max_g=None)
    s,models = solve_tao(e,max_updates=10,lmvm_history_size=1)
    assert s['stop_reason']=='native_solver_failure' and len(models)==1
    assert s['native']['reason_name']=='DIVERGED_LS_FAILURE' and e.g_count==0


if __name__ == '__main__':
    for check in (cache_and_gradient, capacities, native_failure, early_and_best, no_physical_displacement):
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                check()
        except Exception:
            print(output.getvalue())
            raise
        print('PASS', check.__name__, flush=True)
