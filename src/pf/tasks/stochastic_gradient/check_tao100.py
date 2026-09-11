"""Targeted checks for continuous 100-update runs and their configuration snapshot."""
import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from check_full_domain_tao import chain, early_and_best, no_physical_displacement
from check_mirror_history_diagnostic import native_failure
from check_mirror_optimizer_callbacks import make_evaluator
from plot_full_domain_tao import horizon_summary
from run_full_domain_tao import small_checkpoint, read_q0_checkpoint
from run_mirror_tao_diagnostic import solve_tao, OPTIONS


def continuous_limit(root):
    states=[]
    for limit in (50,100):
        out=root/f'limit{limit}/output'
        e=make_evaluator(np.full(100,.2,np.float32),chain,output=out,max_f=None,max_g=None)
        e.metadata.update(WD0=1.,q0_source='bounded fixture',target='bounded fixture',
            physics=dict(precision='global_fp32',backward_kind='time_only'),experiment_commit='check')
        periodic=[]
        def save(e,row):
            i=row['model_update']
            if i%10==0:
                small_checkpoint(out/f'checkpoints/u{i:02d}.npz',e.points[row['point_id']])
                periodic.append(i)
        s,models=solve_tao(e,max_updates=limit,on_model=save)
        assert len(models)==limit+1 and s['stop_reason']=='model_update_limit_reached'
        assert periodic==list(range(0,limit+1,10))
        cp=np.load(out/f'checkpoints/u{limit}.npz',allow_pickle=False)
        np.testing.assert_array_equal(cp['q'],e.points[models[-1]['point_id']]['q'])
        snap=json.loads((out/'tao_config.json').read_text())
        assert snap['native_max_iterations']==limit and snap['max_updates']==limit
        assert snap['petsc_version']==[3,25,5] and snap['petsc4py_version']=='3.25.5'
        assert snap['tao_type']=='bqnls' and snap['lmvm']['history_size']==5
        assert int(snap['options']['tao_ls_armijo_memory_size'])==5
        for k,v in OPTIONS.items():
            actual=snap['options'][k]
            assert str(actual).lower()==str(v).lower() or float(actual)==float(v)
        assert s['G']==limit and models[0]['F']==models[0]['G']==0
        states.append([e.points[r['point_id']]['q'] for r in models])
        (out.parent/'logs').mkdir()
        (out.parent/'logs/run.exit').write_text('0\n')
    for a,b in zip(states[0],states[1]):np.testing.assert_array_equal(a,b)


def inputs_and_summary(root):
    q=np.full(100,.1875,np.float32)
    path=root/'q0.npz'
    small_checkpoint(path,dict(q=q,gradient=q,value=1.,raw_wd=15.696443557739258))
    np.testing.assert_array_equal(read_q0_checkpoint(path,15.696443557739258),q)
    models=[dict(model_update=i,raw_wd=10-i*.01) for i in range(101)]
    models[70]['raw_wd']=8.
    h=horizon_summary(models)
    assert h['best_0_50']==9.5 and h['best_0_100']==8. and h['wd_u100']==9.
    assert h['late_best_improved'] and np.isclose(h['late_improvement_percent'],100*1.5/9.5)
    early=horizon_summary(models[:31])
    assert early['wd_u50'] is early['wd_u100'] is early['best_0_50'] is None
    assert early['actual_final_update']==30 and not early['late_best_improved']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path);args=p.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        root=args.output_dir or Path(temporary)
        root.mkdir(parents=True,exist_ok=True)
        for name,check in [('continuous limits and snapshot',lambda:continuous_limit(root)),
                           ('q0 and horizon metrics',lambda:inputs_and_summary(root)),
                           ('best and early stop',early_and_best),
                           ('native failure',native_failure),
                           ('unchanged FP32 model',no_physical_displacement)]:
            captured=io.StringIO()
            try:
                with contextlib.redirect_stdout(captured):check()
            except Exception:
                print(captured.getvalue());raise
            print('PASS',name,flush=True)
