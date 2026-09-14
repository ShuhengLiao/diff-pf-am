"""Eight-update IN718 x=log(m/m0), y=log((k/m)/(k0/m0)) demo."""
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
from src.pf.tasks.check_in718_material_gradient import health_record
from src.pf.tasks.run_in718_wd_tao import Evaluator, solve_tao, write_json


LOWER = np.log(np.array([.25,.005],np.float32))
UPPER = np.log(np.array([16.,2.],np.float32))


def material_from_xy(xy):
    xy = jnp.asarray(xy, jnp.float32)
    return jnp.asarray([case.M0,case.K0],jnp.float32)*jnp.exp(jnp.stack((xy[0],xy[0]+xy[1])))


def gradient_xy(material, physical_gradient):
    gm, gk = np.asarray(material,np.float32)*np.asarray(physical_gradient,np.float32)
    return np.array([gm+gk,gk],np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('gate','reference-yz','output','part-a'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--code-commit',required=True)
    args = p.parse_args()
    diagnosis = json.loads(args.part_a.read_text())
    assert diagnosis['completed'] and len(diagnosis['material']) == 2
    gate = json.loads(args.gate.read_text())
    config, dref = gate['config'], gate['denominator']
    assert config == diagnosis['frozen_config'] and dref == diagnosis['denominator']
    out = args.output
    out.mkdir(exist_ok=False)
    (out/'numpy').mkdir()
    objective, _, _, _, _, _, _ = make_objective(config,dref,retain_yz=True)
    q0 = np.zeros(2,np.float32)
    p0 = jnp.asarray(gate['reference']['material'],jnp.float32)
    np.testing.assert_array_equal(material_from_xy(q0),p0)
    def forward_only(material):
        value, aux = objective(material)
        return value, {k:v for k,v in aux.items() if k != 'eta_yz'}
    f = jax.jit(forward_only).lower(p0).compile()
    g = jax.jit(jax.value_and_grad(objective,has_aux=True)).lower(p0).compile()
    with np.load(args.reference_yz,allow_pickle=False) as z:
        initial_eta = z['eta_yz'].copy()
    payload = {q0.tobytes(): (initial_eta,health_record(gate['reference']['aux']))}
    def evaluate(xy, need_gradient):
        material = np.asarray(material_from_xy(xy))
        tick = time.monotonic()
        returned = jax.device_get(jax.block_until_ready((g if need_gradient else f)(jnp.asarray(material))))
        (value, aux), physical = returned if need_gradient else (returned,None)
        eta = aux.pop('eta_yz',None)
        health = health_record(aux)
        value, raw = float(value), float(value)*dref
        print(json.dumps(dict(stage='evaluation',xy=xy.tolist(),material=material.tolist(),
            kind='G' if need_gradient else 'F',raw_wd=raw,seconds=time.monotonic()-tick,
            counts=health['counts'])),flush=True)
        if need_gradient:
            transformed = gradient_xy(material,physical)
            assert np.isfinite(transformed).all()
            _, cached = evaluator.find(xy)
            if cached is not None:
                np.testing.assert_allclose(value,cached['value'],rtol=1e-6,atol=1e-7)
            payload[xy.tobytes()] = eta,health
            return value,raw,transformed
        return value,raw
    reference = gate['reference']
    evaluator = Evaluator(lambda q:evaluate(q,False),lambda q:evaluate(q,True),
        q0,reference['value'],reference['value']*dref,gradient_xy(p0,reference['gradient']),
        output=out,max_f=None,max_g=None,variable_bounds=(LOWER,UPPER))
    evaluator.points[0].update(gradient_value=reference['value'],gradient_raw_wd=reference['value']*dref)
    evaluator.metadata.update(task='IN718 kinetic-length coordinate demo; not formal calibration',
        experiment_commit=args.code_commit,physics=config['physics'],frozen_config=config,WD0=dref,
        runtime=case.runtime_metadata(),reference_gradient_source=gate['reference_gradient_source'],
        reference_reused=True,new_gate_F=0,new_gate_G=0,
        controller=dict(mapping='m=m0*exp(x); kappa=k0*exp(x+y)',
            lower=LOWER.tolist(),upper=UPPER.tolist(),xy0=q0.tolist(),normalization=False),
        q0_source=str(args.reference_yz),production_import=case.__file__)
    write_json(out/'config.json',evaluator.metadata)
    best = dict(raw_wd=float('inf'))
    accepted = []
    def save_state(path,point,eta,iteration):
        assert eta.shape == (100,100,30) and eta.dtype == np.float32
        np.savez_compressed(path,eta_yz=eta,xy=point['q'],gradient_xy=point['gradient'],
            material=np.asarray(material_from_xy(point['q'])),iteration=np.int32(iteration),
            raw_wd=np.float64(point['raw_wd']),schema_version=np.int32(1))
    def on_model(e,row):
        point = e.points[row['point_id']]
        xy = point['q']
        eta,health = payload[xy.tobytes()]
        material = np.asarray(material_from_xy(xy))
        ratios = material/np.array([case.M0,case.K0],np.float32)
        row.update(x=float(xy[0]),y=float(xy[1]),m_ratio=float(ratios[0]),kappa_ratio=float(ratios[1]),
            length_ratio=float(ratios[1]/ratios[0]),gradient_x=float(point['gradient'][0]),
            gradient_y=float(point['gradient'][1]),**health['counts'])
        if point['raw_wd'] < best['raw_wd']:
            best.update(row)
            save_state(out/'numpy/best.npz',point,eta,row['model_update'])
        row['best_so_far_wd'] = best['raw_wd']
        save_state(out/'numpy'/f"accepted_{row['model_update']:03d}.npz",point,eta,row['model_update'])
        accepted.append(row.copy())
        write_json(out/'progress.json',dict(accepted=row,best=best))
    summary, rows = solve_tao(evaluator,max_updates=8,on_model=on_model,
        initial_line_search_step=.1,variable_bounds=(LOWER,UPPER))
    last = evaluator.points[rows[-1]['point_id']]
    save_state(out/'numpy/final.npz',last,payload[last['q'].tobytes()][0],rows[-1]['model_update'])
    summary.update(best=best,total_pf_forwards=evaluator.f_count+evaluator.g_count,
        total_pf_gradients=evaluator.g_count,formal_calibration=False,history_persisted=False)
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.pf.tasks.plot_in718_wd_tao import style
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for ax,key,label in zip(axes.flat,('raw_wd','best_so_far_wd','m_ratio','length_ratio'),
        ('Raw WD','Best-so-far WD',r'$m_g/m_0$',r'$(\kappa_g/m_g)/(\kappa_0/m_0)$')):
        ax.plot([r['model_update'] for r in rows],[r[key] for r in rows],'o-',color='#245D8B')
        ax.set(xlabel='Accepted iteration',ylabel=label)
    style(axes)
    fig.savefig(out/'trajectory.png',dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    main()
