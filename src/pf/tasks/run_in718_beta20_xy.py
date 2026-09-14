"""Formal beta20 x/y solve, with the existing physical mapping and native box bounds."""
import argparse
import json
from pathlib import Path
import time
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.run_in718_lower_beta import build_calls, validate_selection
from src.pf.tasks.demo_in718_kinetic_length import material_from_xy, gradient_xy, LOWER, UPPER
from src.pf.tasks.check_in718_material_gradient import health_record
from src.pf.tasks.run_in718_wd_tao import Evaluator, solve_tao, write_json


def save_xy(path, eta, xy, value, raw_wd, gradient, role, iteration):
    eta = np.asarray(eta)
    if eta.shape != (100, 100, 30) or eta.dtype != np.float32:
        raise ValueError('Unexpected center YZ shape/dtype')
    np.savez_compressed(path, eta_yz=eta, xy=np.asarray(xy, np.float32),
        material=np.asarray(material_from_xy(xy)), value=np.float32(value),
        raw_wd=np.float32(raw_wd), gradient_xy=np.asarray(gradient, np.float32),
        role=np.asarray(role), iteration=np.int32(iteration), schema_version=np.int32(1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--code-commit',required=True)
    args=p.parse_args()
    selected=json.loads(args.selection.read_text())
    config,beta,denominator=validate_selection(selected)
    assert beta == 20.
    started=time.monotonic()
    out=args.output
    out.mkdir(exist_ok=False)
    (out/'numpy').mkdir()
    f,g=build_calls(config,denominator,beta)
    q0=np.zeros(2,np.float32)
    p0=jnp.asarray([case.M0,case.K0],jnp.float32)
    np.testing.assert_allclose(material_from_xy(q0),p0,rtol=2e-7,atol=0.)
    tick=time.monotonic()
    print('Compiling F and F+G',flush=True)
    cf=jax.jit(f).lower(p0).compile()
    cg=jax.jit(g).lower(p0).compile()
    compile_seconds=time.monotonic()-tick
    payloads={}
    calls=dict(F_only=0,F_plus_G=0)
    def evaluate(q,need_gradient):
        material=np.asarray(material_from_xy(q))
        tick=time.monotonic()
        returned=jax.device_get(jax.block_until_ready((cg if need_gradient else cf)(jnp.asarray(material))))
        (value,aux),physical=returned if need_gradient else (returned,None)
        eta=aux.pop('eta_yz',None)
        renderer_norm=aux.pop('renderer_gradient_l2',None)
        health=health_record(aux)
        calls['F_plus_G' if need_gradient else 'F_only']+=1
        value=float(value)
        assert np.isfinite(value)
        print(json.dumps(dict(stage='evaluation',kind='G' if need_gradient else 'F',xy=q.tolist(),
            material=material.tolist(),raw_wd=value*denominator,seconds=time.monotonic()-tick,
            renderer_gradient_l2=float(renderer_norm) if need_gradient else None,counts=health['counts'])),flush=True)
        if need_gradient:
            gu=gradient_xy(material,physical)
            assert np.isfinite(gu).all() and np.isfinite(renderer_norm)
            payloads[q.tobytes()]=(eta,health,float(renderer_norm))
            return value,value*denominator,gu
        return value,value*denominator
    # Changed beta requires one new reference F+G; beta50 gradients are not reused.
    reference_started=time.monotonic()
    value,raw,gradient=evaluate(q0,True)
    reference_seconds=time.monotonic()-reference_started
    np.testing.assert_allclose(value,1.,rtol=1e-6,atol=1e-7)
    with np.load(selected['reference_yz'],allow_pickle=False) as z:
        np.testing.assert_allclose(payloads[q0.tobytes()][0],z['eta_yz'],rtol=1e-6,atol=1e-7)
    e=Evaluator(lambda q:evaluate(q,False),lambda q:evaluate(q,True),q0,value,raw,gradient,
                output=out,max_f=None,max_g=None,variable_bounds=(LOWER,UPPER))
    e.points[0].update(gradient_value=value,gradient_raw_wd=raw)
    e.metadata.update(task='IN718 beta20 x/y calibration',WD0=denominator,beta=beta,
        frozen_config=config,physics=config['physics'],experiment_commit=args.code_commit,
        runtime=case.runtime_metadata(),production_import=case.__file__,compile_seconds=compile_seconds,
        reference_F_plus_G=1,reference_seconds=reference_seconds,reference_gradient_reused=False,selection=str(args.selection),
        q0_source=selected['reference_yz'],controller=dict(lower=LOWER.tolist(),upper=UPPER.tolist(),xy0=q0.tolist(),
        mapping='m=m0*exp(x); kappa=k0*exp(x+y)',normalization=False,
        physical_domain_matches_direct=False),
        renderer_gradient_definition='L2 norm of d(raw WD)/dEta_YZ from the same image reverse pass',
        count_convention='F/G in models are TAO calls; add one reference F+G to totals')
    write_json(out/'config.json',e.metadata)
    best=dict(raw_wd=float('inf'))
    rows=[]
    def on_model(e,row):
        point=e.points[row['point_id']]
        u=point['q']
        eta,health,norm=payloads[u.tobytes()]
        material=np.asarray(material_from_xy(u))
        ratios=material/np.asarray([case.M0,case.K0],np.float32)
        row.update(x=float(u[0]),y=float(u[1]),m_g=float(material[0]),kappa_g=float(material[1]),
            m_ratio=float(ratios[0]),kappa_ratio=float(ratios[1]),ratio=float(ratios[1]/ratios[0]),
            gradient_x=float(point['gradient'][0]),gradient_y=float(point['gradient'][1]),
            renderer_gradient_l2=norm,total_F_only=calls['F_only'],total_F_plus_G=calls['F_plus_G'],
            **health['counts'])
        save_xy(out/'numpy'/f"accepted_{row['model_update']:03d}.npz",eta,u,point['value'],
            point['raw_wd'],point['gradient'],'accepted',row['model_update'])
        if row['model_update']==0:
            save_xy(out/'numpy/initial.npz',eta,u,point['value'],point['raw_wd'],point['gradient'],'initial',0)
        if point['raw_wd']<best['raw_wd']:
            best.update(row)
            save_xy(out/'numpy/best.npz',eta,u,point['value'],point['raw_wd'],point['gradient'],'best',row['model_update'])
        row['best_so_far_wd']=best['raw_wd']
        rows.append(row.copy())
        write_json(out/'progress.json',dict(accepted=row,best=best))
    try:
        summary,_=solve_tao(e,max_updates=50,on_model=on_model,initial_line_search_step=.1,variable_bounds=(LOWER,UPPER))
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
            save_xy(out/'numpy/final.npz',eta,point['q'],point['value'],point['raw_wd'],
                point['gradient'],'final',rows[-1]['model_update'])
            summary.update(best=best,total_F_only=calls['F_only'],total_F_plus_G=calls['F_plus_G'],
                total_pf_forwards=sum(calls.values()),total_pf_gradients=calls['F_plus_G'],
                total_wall_seconds=time.monotonic()-started,history_persisted=False)
            write_json(out/'summary.json',summary)


if __name__=='__main__':
    main()
