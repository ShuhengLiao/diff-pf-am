"""Small checks for formal TAO limits and saved complete model states."""
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
from mirror_d1_evaluator import Evaluator
from run_mirror_tao_diagnostic import solve_tao
from run_full_domain_tao import small_checkpoint
from check_mirror_optimizer_callbacks import cache_and_gradient, armijo_callbacks_and_history, make_evaluator


def chain(q):
    x = 4*q.astype(np.float64)-2
    residual = x[1:]-x[:-1]**2
    value = float(np.sum((1-x[:-1])**2+100*residual**2))
    g = np.zeros_like(x)
    g[:-1] += -2*(1-x[:-1])-400*x[:-1]*residual
    g[1:] += 200*residual
    return value, value, (4*g).astype(np.float32)


def formal_limit():
    with tempfile.TemporaryDirectory() as folder:
        e = make_evaluator(np.full(30,.2,np.float32), chain, output=Path(folder), max_f=None,max_g=None)
        e.g_count = 1  # Formal initialization is charged once, but is not update 1.
        snapshots = []
        def save(e, row):
            i=row['model_update']
            if i%10 == 0:
                small_checkpoint(Path(folder)/f'u{i:02d}.npz',e.points[row['point_id']])
                snapshots.append(i)
        summary, models = solve_tao(e,max_updates=50,on_model=save)
        assert summary['stop_reason']=='model_update_limit_reached', summary
        assert len(models)==51 and snapshots==[0,10,20,30,40,50]
        assert e.g_count>5 and e.f_count>30
        with np.load(Path(folder)/'u50.npz',allow_pickle=False) as data:
            np.testing.assert_array_equal(data['q'],e.points[models[-1]['point_id']]['q'])
            np.testing.assert_array_equal(data['gradient'],e.points[models[-1]['point_id']]['gradient'])
            assert data['q'].dtype==np.float32


def early_and_best():
    e=make_evaluator([.5],max_f=None,max_g=None)
    summary,models=solve_tao(e,max_updates=50)
    assert summary['stop_reason']=='native_convergence' and len(models)==1
    with tempfile.TemporaryDirectory() as folder:
        e=make_evaluator([.25],output=Path(folder),max_f=None,max_g=None)
        e.value_and_grad([.5]);e.value_and_grad([.6])
        models=[dict(model_update=i,**e.describe(q)) for i,q in enumerate(([.25],[.5],[.6]))]
        s=e.finish(models,'fixture',{})
        assert s['model_best_raw_wd']<s['current_raw_wd']
        with np.load(Path(folder)/'checkpoints/model_best.npz',allow_pickle=False) as cp:
            np.testing.assert_array_equal(cp['q'],np.array([.5],np.float32))


def no_physical_displacement():
    # A real PETSc step in float64 can be invisible to production FP32.
    from petsc4py import PETSc
    keys=('tao_gatol','tao_grtol','tao_gttol')
    for k in keys: PETSc.Options()[k]=0.
    try:
        q=np.array([.25],np.float32); g=np.array([1e-12],np.float32)
        e=Evaluator(lambda x:(1.,1.),lambda x:(1.,1.,g),q,1.,1.,g,max_f=None,max_g=None)
        s,models=solve_tao(e,max_updates=50)
        assert s['stop_reason']=='FP32 no physical displacement',s
        assert len(models)==1 and e.f_count==e.g_count==0
    finally:
        for k in keys: del PETSc.Options()[k]


if __name__=='__main__':
    for name,check in [('q32 cache and direct F-to-G',cache_and_gradient),
                       ('native F-only and nonmonotone',armijo_callbacks_and_history),
                       ('50 models without diagnostic budgets',formal_limit),
                       ('early termination and model best save',early_and_best),
                       ('FP32 unchanged model',no_physical_displacement)]:
        captured=io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):check()
        except Exception:
            print(captured.getvalue());raise
        print('PASS:',name,flush=True)
