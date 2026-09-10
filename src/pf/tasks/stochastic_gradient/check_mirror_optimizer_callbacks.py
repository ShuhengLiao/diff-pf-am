"""Cheap callback checks only; no phase-field imports or evaluations."""
import contextlib
import ctypes
import io
from pathlib import Path
import tempfile

import numpy as np

from mirror_d1_evaluator import Evaluator, EvaluationBudgetReached
from run_mirror_tao_diagnostic import OPTIONS, solve_tao
from run_mirror_mma_diagnostic import solve_mma


def quadratic(q):
    value = float(np.sum((q.astype(np.float64)-.5)**2))
    return value, value, (2*(q-.5)).astype(np.float32)


def rosenbrock(q):
    x, y = 4*q.astype(np.float64)-2
    value = (1-x)**2+100*(y-x*x)**2
    grad = 4*np.array([-2*(1-x)-400*x*(y-x*x), 200*(y-x*x)])
    return value, value, grad.astype(np.float32)


def make_evaluator(q, function=quadratic, **kwargs):
    q = np.asarray(q, np.float32)
    value, raw, grad = function(q)
    return Evaluator(lambda x:function(x)[:2], function, q, value, raw, grad, **kwargs)


def cache_and_gradient():
    e = make_evaluator([.25])
    x = np.array([.4], np.float32).astype(np.float64)
    f = e.value(x)
    assert e.value(np.nextafter(x, np.inf)) == f and e.f_count == 1
    e.gradient = lambda q:(f+1e-9, f+1e-9, np.array([-.2], np.float32))
    fg, _ = e.value_and_grad(x)
    assert fg == f and e.f_count == e.g_count == 1
    assert e.find(x)[1]['gradient_value'] != f


def armijo_callbacks_and_history():
    import petsc4py
    from petsc4py import PETSc

    # Test-only native entry point: petsc4py's standalone ls.apply initializes
    # f to zero. Passing the actual f tests the same API used by TAO.solve.
    library = ctypes.CDLL(str(Path(petsc4py.get_config()['PETSC_DIR'])/'lib/libpetsc.so'))
    apply = library.TaoLineSearchApply
    pointer = ctypes.c_void_p
    real_pointer = ctypes.POINTER(ctypes.c_double)
    apply.argtypes = [pointer, pointer, real_pointer, pointer, pointer,
                      real_pointer, ctypes.POINTER(ctypes.c_int)]
    apply.restype = ctypes.c_int

    def search(e):
        ls = PETSc.TAOLineSearch().create(comm=PETSc.COMM_SELF)
        ls.setType('armijo')
        for key, val in OPTIONS.items():
            PETSc.Options()[key] = val
        ls.setFromOptions()
        ls.setObjective(lambda _, x:e.value(x.getArray(readonly=True)))

        def gradient(_, x, g):
            _, value = e.value_and_grad(x.getArray(readonly=True))
            g.getArray()[:] = value

        ls.setGradient(gradient)
        x = PETSc.Vec().createWithArray(e.points[0]['q'].astype(np.float64), comm=PETSc.COMM_SELF)
        g, direction = x.duplicate(), x.duplicate()
        g.getArray()[:] = e.points[0]['gradient']

        def step(value, displacement):
            direction.set(displacement)
            ls.setInitialStepLength(1.)
            f, alpha, reason = ctypes.c_double(value), ctypes.c_double(1.), ctypes.c_int()
            code = apply(ls.handle, x.handle, ctypes.byref(f), g.handle,
                         direction.handle, ctypes.byref(alpha), ctypes.byref(reason))
            assert code == 0 and reason.value == int(PETSc.TAOLineSearch.ConvergedReason.SUCCESS)
            return f.value

        return step, (ls, x, g, direction)

    e = make_evaluator([.25])
    step, objects = search(e)
    initial = e.points[0]['value']
    first = step(initial, .75)
    assert e.f_count == 2 and e.g_count == 1
    assert e.points[1]['gradient'] is None  # rejected q=1 used F only
    second = step(first, -.3)
    third = step(second, .175)
    assert third < first < second < initial
    fresh = make_evaluator([.625])
    fresh_step, fresh_objects = search(fresh)
    fresh_value = fresh_step(fresh.points[0]['value'], -.3)
    assert fresh.f_count == 2 and fresh_value < first
    assert fresh.events[0]['raw_wd'] > first  # fresh history rejects the same rise
    for obj in (*objects, *fresh_objects):
        obj.destroy()


def driver_budget(solve):
    with tempfile.TemporaryDirectory() as folder:
        e = make_evaluator([.2, .8], rosenbrock, output=Path(folder)/'five_g')
        summary, models = solve(e)
        assert summary['stop_reason'] == 'evaluation_budget_reached'
        assert e.g_count == 5 and e.f_count <= 30 and len(models) == 6
        with np.load(e.output/'checkpoints/current.npz', allow_pickle=False) as cp:
            np.testing.assert_array_equal(cp['q'], e.points[models[-1]['point_id']]['q'])
            np.testing.assert_array_equal(cp['gradient'], e.points[models[-1]['point_id']]['gradient'])
        assert any(r['kind'] == 'F' and not r['cache_hit'] for r in e.events)
        assert all(r['kind'] == 'F' for r in e.events if not r['cache_hit'] and r['G'] == 0)
        if solve is solve_mma:
            assert summary['native']['last_optimum_value'] == models[-1]['normalized_wd']
        # A forward cap can stop before the selected candidate's gradient:
        # retain the initial complete model and the separately evaluated point.
        e = make_evaluator([.2, .8], rosenbrock, output=Path(folder)/'one_f', max_f=1)
        summary, models = solve(e)
        assert summary['stop_reason'] == 'evaluation_budget_reached'
        assert e.f_count == 1 and e.g_count == 0 and len(models) == 1


def thirty_forwards():
    e = make_evaluator([.05])
    for i in range(30):
        e.value([.1+.02*i])
    cached = e.value([.1])
    assert e.f_count == 30 and np.isfinite(cached)
    try:
        e.value([.99])
    except EvaluationBudgetReached:
        pass
    else:
        raise AssertionError('31st forward was allowed')
    assert e.f_count == 30 and e.g_count == 0


if __name__ == '__main__':
    checks = [('q32 cache and direct F-to-G', cache_and_gradient),
              ('TAO F-only rejection and nonmonotone history', armijo_callbacks_and_history),
              ('TAO complete-state budget exit', lambda:driver_budget(solve_tao)),
              ('MMA F-only callbacks and complete-state budget exit', lambda:driver_budget(solve_mma)),
              ('30F hard cap with cache reuse', thirty_forwards)]
    for name, check in checks:
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                check()
        except Exception:
            print(captured.getvalue())
            raise
        print('PASS:', name, flush=True)
