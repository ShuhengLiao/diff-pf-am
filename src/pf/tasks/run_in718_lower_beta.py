"""One original-coordinate IN718 TAO solve with a fixed lower-beta renderer."""
import argparse
import json
from pathlib import Path
import time
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.benchmark_in718_calibration import make_objective
from src.pf.tasks.check_in718_material_gradient import material_from_u,coordinate_gradients,u_from_ratios,health_record
from src.pf.tasks.run_in718_wd_tao import Evaluator,solve_tao,write_json,save_yz


BOUNDS=((.25,16.),(.125,4.))


def stable_l2(a):
    scale=jnp.max(jnp.abs(a))
    return scale*jnp.sqrt(jnp.sum(jnp.square(a/jnp.where(scale>0,scale,1.))))


def material_and_renderer_gradient(material,pf_to_yz,image_loss,denominator):
    eta,pullback,aux=jax.vjp(pf_to_yz,material,has_aux=True)
    value,eta_gradient=jax.value_and_grad(image_loss)(eta)
    physical=pullback(eta_gradient)[0]
    aux=dict(aux,eta_yz=eta,renderer_gradient_l2=stable_l2(eta_gradient*denominator))
    return (value,aux),physical


def build_calls(config,denominator,beta):
    _,problem,forward,visual,_,_,mask=make_objective(config,denominator,retain_yz=True)
    process=jnp.asarray(case.THERMAL,jnp.float32)
    def pf_to_yz(material):
        parameters=problem['parameters']._replace(m_g=material[0],kappa_g=material[1])
        result=forward(process,parameters)
        eta=result['eta'].reshape(100,100,100,30)[:,:,50,:]
        aux={k:result[k] for k in ('finite','overflow_count','invalid_time_count','ordering_error_count','blocked')}
        aux.update(fired=result['state'].fired,resolved=result['state'].resolved,
            eligible=result['state'].melt_peak_margin_K>=0)
        return eta,aux
    def image_loss(eta):
        return visual.loss(case.observation(eta,mask,beta=beta)[None])[0]
    def f(material):
        eta,aux=pf_to_yz(material)
        return image_loss(eta),aux
    def g(material):
        return material_and_renderer_gradient(material,pf_to_yz,image_loss,denominator)
    return f,g


def validate_selection(selected):
    beta, denominator = selected['beta'], selected['denominator']
    assert beta in (5., 10., 20.) and denominator > 0
    if beta == 20.:
        preview = json.loads(Path(selected['denominator_source']).read_text())
        archived = next(r['reference_denominator'] for r in preview['rows'] if r['beta'] == 20)
        assert denominator == archived
        config = selected['frozen_config']
        n = config['nucleation']
        assert (n['proposal_density_m3'], n['accepted_count'], n['mean_undercooling_K'],
                n['std_undercooling_K']) == (7e13, 156, 9.5, 2.)
        assert n['sphere']['single_cell'] is False
    return selected['frozen_config'], beta, denominator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--code-commit',required=True)
    args=p.parse_args()
    selected=json.loads(args.selection.read_text())
    config,beta,denominator=validate_selection(selected)
    started=time.monotonic()
    out=args.output
    out.mkdir(exist_ok=False)
    (out/'numpy').mkdir()
    f,g=build_calls(config,denominator,beta)
    q0=u_from_ratios([1.,1.],BOUNDS)
    p0=jnp.asarray([case.M0,case.K0],jnp.float32)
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
    # Changed beta requires one new reference F+G; beta50 gradients are not reused.
    reference_started=time.monotonic()
    value,raw,gradient=evaluate(q0,True)
    reference_seconds=time.monotonic()-reference_started
    np.testing.assert_allclose(value,1.,rtol=1e-6,atol=1e-7)
    with np.load(selected['reference_yz'],allow_pickle=False) as z:
        np.testing.assert_allclose(payloads[q0.tobytes()][0],z['eta_yz'],rtol=1e-6,atol=1e-7)
    e=Evaluator(lambda q:evaluate(q,False),lambda q:evaluate(q,True),q0,value,raw,gradient,
                output=out,max_f=None,max_g=None)
    e.points[0].update(gradient_value=value,gradient_raw_wd=raw)
    e.metadata.update(task='IN718 lower-beta calibration',WD0=denominator,beta=beta,
        frozen_config=config,physics=config['physics'],experiment_commit=args.code_commit,
        runtime=case.runtime_metadata(),production_import=case.__file__,compile_seconds=compile_seconds,
        reference_F_plus_G=1,reference_seconds=reference_seconds,reference_gradient_reused=False,selection=str(args.selection),
        q0_source=selected['reference_yz'],controller=dict(ratio_bounds=BOUNDS,u0=q0.tolist(),
        mapping='s=log(lower)+u*log(upper/lower); material=reference*exp(s)'),
        renderer_gradient_definition='L2 norm of d(raw WD)/dEta_YZ from the same image reverse pass',
        count_convention='F/G in models are TAO calls; add one reference F+G to totals')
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
