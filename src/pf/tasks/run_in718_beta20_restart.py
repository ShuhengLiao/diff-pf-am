"""Fifty new BQNLS updates from a saved beta20 Final; LMVM history is reset."""
import argparse
import json
from pathlib import Path
import time
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.run_in718_lower_beta import BOUNDS, build_calls, validate_selection
from src.pf.tasks.check_in718_material_gradient import material_from_u, coordinate_gradients, health_record
from src.pf.tasks.run_in718_wd_tao import Evaluator, solve_tao, write_json, save_yz


def load_restart(root, config, beta, denominator):
    old = json.loads((root/'config.json').read_text())
    assert beta == old['beta'] == 20.
    assert denominator == old['WD0']
    assert config == old['frozen_config']
    np.testing.assert_array_equal(old['controller']['ratio_bounds'], BOUNDS)
    with np.load(root/'numpy/final.npz',allow_pickle=False) as z:
        saved = {k:z[k].copy() for k in z.files}
    assert str(saved['role']) == 'final' and int(saved['schema_version']) == 1
    assert saved['eta_yz'].shape == (100,100,30) and saved['eta_yz'].dtype == np.float32
    q = saved['u']
    assert q.shape == (2,) and q.dtype == np.float32 and np.all((q>=0)&(q<=1))
    assert saved['gradient_u'].shape == (2,) and saved['gradient_u'].dtype == np.float32
    assert all(np.isfinite(saved[k]).all() for k in ('eta_yz','u','value','gradient_u'))
    return q, saved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--code-commit',required=True)
    p.add_argument('--restart-run',type=Path,required=True)
    args=p.parse_args()
    selected=json.loads(args.selection.read_text())
    config,beta,denominator=validate_selection(selected)
    started=time.monotonic()
    out=args.output
    out.mkdir(exist_ok=False)
    (out/'numpy').mkdir()
    f,g=build_calls(config,denominator,beta)
    q0,previous=load_restart(args.restart_run,config,beta,denominator)
    p0=material_from_u(q0,BOUNDS)
    np.testing.assert_allclose(material_from_u(q0,BOUNDS),p0,rtol=2e-7,atol=0.)
    tick=time.monotonic()
    print('Compiling F and F+G',flush=True)
    cf=jax.jit(f).lower(p0).compile()
    cg=jax.jit(g).lower(p0).compile()
    compile_seconds=time.monotonic()-tick
    payloads={}
    calls=dict(F_only=0,F_plus_G=0)
    def evaluate(q,need_gradient):
        material=np.asarray(material_from_u(q,BOUNDS))
        tick=time.monotonic()
        returned=jax.device_get(jax.block_until_ready((cg if need_gradient else cf)(jnp.asarray(material))))
        (value,aux),physical=returned if need_gradient else (returned,None)
        eta=aux.pop('eta_yz',None)
        renderer_norm=aux.pop('renderer_gradient_l2',None)
        health=health_record(aux)
        calls['F_plus_G' if need_gradient else 'F_only']+=1
        value=float(value)
        assert np.isfinite(value)
        print(json.dumps(dict(stage='evaluation',kind='G' if need_gradient else 'F',u=q.tolist(),
            material=material.tolist(),raw_wd=value*denominator,seconds=time.monotonic()-tick,
            renderer_gradient_l2=float(renderer_norm) if need_gradient else None,counts=health['counts'])),flush=True)
        if need_gradient:
            _,gu=coordinate_gradients(material,physical,BOUNDS)
            assert np.isfinite(gu).all() and np.isfinite(renderer_norm)
            payloads[q.tobytes()]=(eta,health,float(renderer_norm))
            return value,value*denominator,gu
        return value,value*denominator
    # Re-evaluate the saved material point from full1, checking the restart contract.
    reference_started=time.monotonic()
    value,raw,gradient=evaluate(q0,True)
    reference_seconds=time.monotonic()-reference_started
    np.testing.assert_allclose(value,previous['value'],rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(gradient,previous['gradient_u'],rtol=1e-4,atol=1e-7)
    np.testing.assert_allclose(payloads[q0.tobytes()][0],previous['eta_yz'],rtol=1e-6,atol=1e-7)
    print('Restart value, gradient and YZ parity passed; new LMVM history',flush=True)
    e=Evaluator(lambda q:evaluate(q,False),lambda q:evaluate(q,True),q0,value,raw,gradient,
                output=out,max_f=None,max_g=None)
    e.points[0].update(gradient_value=value,gradient_raw_wd=raw)
    e.metadata.update(task='IN718 beta20 direct restart from accepted Final',WD0=denominator,beta=beta,
        frozen_config=config,physics=config['physics'],experiment_commit=args.code_commit,
        runtime=case.runtime_metadata(),production_import=case.__file__,compile_seconds=compile_seconds,
        reference_F_plus_G=0,initialization_F_plus_G=1,initialization_seconds=reference_seconds,initial_gradient_reused=False,
        restart_run=str(args.restart_run),restart_iteration=int(previous['iteration']),lmvm_history_restored=False,selection=str(args.selection),
        q0_source=str(args.restart_run/'numpy/final.npz'),controller=dict(ratio_bounds=BOUNDS,u0=q0.tolist(),
        mapping='s=log(lower)+u*log(upper/lower); material=reference*exp(s)'),
        renderer_gradient_definition='L2 norm of d(raw WD)/dEta_YZ from the same image reverse pass',
        count_convention='F/G in models are TAO calls; add one restart-initialization F+G to totals')
    write_json(out/'config.json',e.metadata)
    best=dict(raw_wd=float('inf'))
    rows=[]
    def on_model(e,row):
        point=e.points[row['point_id']]
        u=point['q']
        eta,health,norm=payloads[u.tobytes()]
        material=np.asarray(material_from_u(u,BOUNDS))
        ratios=material/np.asarray([case.M0,case.K0],np.float32)
        row.update(u_m=float(u[0]),u_kappa=float(u[1]),m_g=float(material[0]),kappa_g=float(material[1]),
            m_ratio=float(ratios[0]),kappa_ratio=float(ratios[1]),ratio=float(ratios[1]/ratios[0]),
            gradient_u_m=float(point['gradient'][0]),gradient_u_kappa=float(point['gradient'][1]),
            renderer_gradient_l2=norm,total_F_only=calls['F_only'],total_F_plus_G=calls['F_plus_G'],
            **health['counts'])
        save_yz(out/'numpy'/f"accepted_{row['model_update']:03d}.npz",eta,u,point['value'],
            point['raw_wd'],point['gradient'],'accepted',row['model_update'])
        if row['model_update']==0:
            save_yz(out/'numpy/initial.npz',eta,u,point['value'],point['raw_wd'],point['gradient'],'initial',0)
        if point['raw_wd']<best['raw_wd']:
            best.update(row)
            save_yz(out/'numpy/best.npz',eta,u,point['value'],point['raw_wd'],point['gradient'],'best',row['model_update'])
        row['best_so_far_wd']=best['raw_wd']
        rows.append(row.copy())
        write_json(out/'progress.json',dict(accepted=row,best=best))
    try:
        summary,_=solve_tao(e,max_updates=50,on_model=on_model,initial_line_search_step=.1)
    except Exception:
        if not (out/'summary.json').exists():
            raise
        summary=json.loads((out/'summary.json').read_text())
        summary['execution_exception']=True
        raise
    finally:
        if rows and (out/'summary.json').exists():
            summary=json.loads((out/'summary.json').read_text())
            point=e.points[rows[-1]['point_id']]
            eta=payloads[point['q'].tobytes()][0]
            save_yz(out/'numpy/final.npz',eta,point['q'],point['value'],point['raw_wd'],
                point['gradient'],'final',rows[-1]['model_update'])
            summary.update(best=best,total_F_only=calls['F_only'],total_F_plus_G=calls['F_plus_G'],
                total_pf_forwards=sum(calls.values()),total_pf_gradients=calls['F_plus_G'],
                total_wall_seconds=time.monotonic()-started,history_persisted=False)
            write_json(out/'summary.json',summary)


if __name__=='__main__':
    main()
