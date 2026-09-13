"""Compare the current solver to the retained pre-performance source snapshot."""
import argparse
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.hard_v2 import backward_solver
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.tests.test_in718_material_vjp import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-code', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--small-only', action='store_true')
    args = parser.parse_args()
    source = args.baseline_code/'src/pf/gaussian_nucleation/hard_v2/backward_solver.py'
    spec = importlib.util.spec_from_file_location('in718_baseline_solver', source)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    cfg = json.loads(args.config.read_text())
    sphere = case.SPHERE._replace(**cfg['nucleation']['sphere'])._replace(single_cell=False)
    parameters = case.parameters_from_s(jnp.zeros(2, jnp.float32))._replace(
        mean_undercooling_K=9.5, std_undercooling_K=2.)
    def factory(module, problem, steps, inner, chunks):
        return module.make_hard_v2_backward_forward(problem, n_steps=steps,
            capacity=1 if args.small_only else cfg['physics']['capacity'],
            backward_kind='time_only', q_occ_max=.1, remat_mode='three_level',
            remat_inner_steps=inner, remat_chunks_per_block=chunks,
            pf_integrator='custom_vjp', fixed_pf_parameters=parameters)
    records = []
    if args.small_only:
        shape = (16, 16, 16)
        center = np.ravel_multi_index((8, 8, 8), shape)
        bank = CompactSphereBank(jnp.array([center],jnp.int32),jnp.array([.5],jnp.float32),
            jnp.array([1],jnp.int32),jnp.array([.3],jnp.float32),1,1,7e13,1e14,1.,22.)
        for scenario in ('empty', 'fired', 'blocked'):
            def thermal(n, q):
                base = 1400. if scenario=='empty' else jnp.maximum(1400., 1650.-30.*n)
                return jnp.full((4096,1), base+q[0]+q[1]*n)
            eta = jnp.zeros((4096,30),jnp.float32).at[:,0].set(1. if scenario=='blocked' else .02)
            problem = dict(config=case.model_config(shape),sphere_config=sphere,bank=bank,
                shape_zyx=shape,initial_eta=eta,temperature_for_process=thermal)
            values = []
            for module in (old, backward_solver):
                forward = factory(module,problem,12,2,2)
                def objective(s,q):
                    p=parameters._replace(m_g=parameters.m_g*jnp.exp(s[0]),kappa_g=parameters.kappa_g*jnp.exp(s[1]))
                    result=forward(q,p)
                    weight=jnp.cos(jnp.arange(result['eta'].size).reshape(result['eta'].shape)*.03)
                    return jnp.sum(result['eta']*weight),result
                values.append(jax.jit(jax.value_and_grad(objective,argnums=(0,1),has_aux=True))(
                    jnp.zeros(2,jnp.float32),jnp.zeros(2,jnp.float32)))
            for name,index in (('material',0),('thermal',1)):
                compare(scenario+'_'+name, values[1][1][index],values[0][1][index])
            a,b=values[0][0][1],values[1][0][1]
            compare(scenario+'_eta',b['eta'],a['eta'],1e-6)
            for name in ('fired','resolved'):
                np.testing.assert_array_equal(getattr(a['state'],name),getattr(b['state'],name))
            np.testing.assert_array_equal(a['blocked'],b['blocked'])
            assert bool(b['state'].fired[0]) == (scenario=='fired')
            assert bool(b['blocked'][0]) == (scenario=='blocked')
            records.append(dict(scenario=scenario,passed=True))
    else:
        problem=case.build_problem(cfg['fixed_inputs'],sphere_config=sphere,
            mean_undercooling_K=9.5,std_undercooling_K=2.)
        process=jnp.asarray(case.THERMAL,jnp.float32)
        compiled=[]
        for module in (old,backward_solver):
            forward=factory(module,problem,7500,32,64)
            compiled.append(jax.jit(lambda m, f=forward:f(process,parameters._replace(m_g=m[0],kappa_g=m[1]))))
        for point,ratios in [('reference',(1.,1.)),('perturbed',(1.01,.99))]:
            material=jnp.array([case.M0,case.K0],jnp.float32)*jnp.array(ratios,jnp.float32)
            a,b=[jax.block_until_ready(f(material)) for f in compiled]
            difference=jnp.abs(a['eta']-b['eta'])
            error=float(difference.max())
            assert bool(jnp.all(difference<=1e-7+1e-6*jnp.abs(a['eta'])))
            changed=int(jnp.count_nonzero(jnp.argmax(a['eta'],axis=-1)!=jnp.argmax(b['eta'],axis=-1)))
            assert changed==0
            for name in ('fired','resolved'):
                np.testing.assert_array_equal(getattr(a['state'],name),getattr(b['state'],name))
            for name in ('blocked','finite','overflow_count','invalid_time_count','ordering_error_count'):
                np.testing.assert_array_equal(a[name],b[name])
            records.append(dict(point=point,max_eta_absolute_error=error,argmax_changed_cells=changed,passed=True))
            del a,b,difference
    args.output.parent.mkdir(parents=True,exist_ok=True)
    case.write_json(args.output,dict(checks=records,passed=True,full_F=0 if args.small_only else 4,full_G=0))
    print(json.dumps(records),flush=True)


if __name__=='__main__':
    main()
