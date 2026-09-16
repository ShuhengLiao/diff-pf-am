"""Diagnostic adapters to the frozen Recover production functions (no physics copy)."""
import importlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fig2_case_inputs import FIELDS
from fig2_collect_common import load_physics, write_json, fixed_directions

N_STEPS = 14167
BLOCK = 32
WD0 = 15.696443557739258


def floats(state):
    return state[0], state[1], state[2].melt_peak_margin_K


def replace_floats(state, values):
    return (values[0], values[1], state[2]._replace(melt_peak_margin_K=values[2]), *state[3:])


def host(value):
    import jax
    return jax.device_get(value)


def contract(a, b):
    """Accumulate saved FP32 arrays in FP64, outside JAX tracing."""
    return sum(float(np.sum(np.asarray(x, np.float64)*np.asarray(y, np.float64)))
               for x, y in zip(a, b))


def centered_contract(weights, value, baseline):
    return sum(float(np.sum(np.asarray(w, np.float64)*
                            (np.asarray(v, np.float64)-np.asarray(b, np.float64))))
               for w, v, b in zip(weights, value, baseline))


def health(state):
    assert all(int(np.asarray(state[i])) == 0 for i in (6, 7, 8)), 'STOP: event health failure'
    assert all(np.isfinite(np.asarray(x)).all() for x in floats(state)), 'STOP: nonfinite state'


def save_float_state(path, values):
    np.savez_compressed(path, **{name:np.asarray(v) for name,v in zip(('eta','temperature','peak'),values)})


def read_float_state(path):
    with np.load(path, allow_pickle=False) as z:
        result=tuple(z[name].copy() for name in ('eta','temperature','peak'))
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in result)
    return result


def state_arrays(directory, initial=None, count=None):
    """One memory-mapped array per carry field; no per-step archive proliferation."""
    import jax
    directory=Path(directory)
    if initial is None:
        return [np.load(directory/(name+'.npy'),mmap_mode='r') for name in FIELDS]
    directory.mkdir(exist_ok=False)
    result=[]
    for name,value in zip(FIELDS,jax.tree_util.tree_leaves(initial)):
        value=np.asarray(value)
        result.append(np.lib.format.open_memmap(directory/(name+'.npy'),mode='w+',
                      dtype=value.dtype,shape=(count,*value.shape)))
    return result


def validate_state_arrays(arrays, initial):
    import jax
    leaves=jax.tree_util.tree_leaves(initial)
    assert len(arrays)==len(leaves)==len(FIELDS)
    assert len({a.shape[0] for a in arrays})==1
    for name,array,value in zip(FIELDS,arrays,leaves):
        assert array.shape[1:]==np.shape(value) and array.dtype==np.asarray(value).dtype,name


def put_state(arrays, index, state):
    import jax
    for array,value in zip(arrays,jax.tree_util.tree_leaves(state)):
        value=np.asarray(value)
        assert array.shape[1:] == value.shape and array.dtype == value.dtype
        array[index]=value


def get_state(arrays, index):
    import jax.numpy as jnp
    from src.pf.gaussian_nucleation.hard_v2.state import HardNucleationState
    v=[jnp.asarray(np.array(a[index],copy=True)) for a in arrays]
    return (v[0],v[1],HardNucleationState(*v[2:5]),*v[5:])


def load(args):
    import jax
    import jax.numpy as jnp
    problem,parameters,solver=load_physics(args)
    run=importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    spec=importlib.util.spec_from_file_location('fig2_recover_observation',args.observation_module)
    observation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observation)
    target=run.mirror.read(args.target)
    observation.validate_target(target)
    assert str(target['task']) == 'recover'
    with np.load(args.reference_checkpoint,allow_pickle=False) as z:
        reference={k:z[k].copy() for k in z.files}
    q=reference['q']
    assert q.shape == (100,) and q.dtype == np.float32
    np.testing.assert_array_equal(q,np.full(100,.1875,np.float32))
    assert float(reference['raw_wd']) == WD0 and float(reference['value']) == 1.
    basis=jnp.asarray(run.mirror.basis_data(100)['basis_matrix'])
    power=lambda q:run.mirror.power_from_q(basis,q)
    temperature=problem['temperature_for_process']
    settings=dict(n_steps=N_STEPS,capacity=16,backward_kind='time_only',q_occ_max=.1,
                  remat_mode='three_level',remat_inner_steps=32,remat_chunks_per_block=64,
                  pf_integrator='custom_vjp',fixed_pf_parameters=parameters)

    def make_forward(temperature_function, timing_off=False):
        local_problem=dict(problem,temperature_for_process=temperature_function)
        return solver.make_hard_v2_backward_forward(local_problem,**settings,
                                                    timing_diagnostic=timing_off)

    def capture(forward, process, timing_off=False):
        captured={}
        def scan(step,initial,*unused,**kwargs):
            captured.update(step=step,initial=initial)
            return initial
        with patch.object(solver,'_three_level_rematerialized_scan',scan):
            offsets=jnp.zeros(int(problem['bank'].accepted_count),jnp.float32) if timing_off else None
            forward(process,parameters,offsets)
        return captured

    initial=host(capture(make_forward(temperature),power(jnp.asarray(q)))['initial'])
    initial_forward=make_forward(lambda index,t:t)
    def initial_from_temperature(t):
        return capture(initial_forward,t)['initial']

    # Construct custom-VJP factories outside all tracing: their material and
    # stencil constants must be concrete arrays, never captured JAX tracers.
    def sequence_temperature(index,process):
        start,values=process
        return values[jnp.clip(index-start-1,0,len(values)-1)]
    sequence_forward=make_forward(sequence_temperature)
    sequence_off=make_forward(sequence_temperature,True)

    from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
    from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
    from src.pf.gaussian_nucleation.hard_v2.event import exact_crossing,exact_crossing_fraction
    stencil=build_compact_sphere_stencil(problem['config'],problem['bank'],problem['sphere_config'])
    accepted=int(problem['bank'].accepted_count)
    sites=stencil.site_linear_indices[:accepted]
    critical=truncated_gaussian_undercooling(stencil.threshold_uniform[:accepted],
                    parameters.mean_undercooling_K,parameters.std_undercooling_K)
    melting=jnp.float32(problem['config'].material.melting_temperature)
    liquidus=jnp.float32(problem['config'].nucleation.liquidus_temperature)

    def event_record(before,after,index):
        g0=melting-before[1][sites]-critical
        g1=melting-after[1][sites]-critical
        peak=jnp.maximum(before[2].melt_peak_margin_K,after[1][sites]-liquidus)
        crossing=exact_crossing(g0,g1)
        eligible=(~before[2].resolved)&stencil.site_valid[:accepted]&(peak>=0)&crossing
        potential=((~before[2].resolved)&stencil.site_valid[:accepted]&(peak>=-1)&
                   (g0<1)&(g1>=-1)&(g1-g0>-2))
        tau=exact_crossing_fraction(g0,jnp.where(crossing,g1,g0+1))
        anchor=jnp.where(crossing,tau,jax.vmap(solver._guard_tau_anchor)(g0,g1))
        ids=jnp.arange(accepted,dtype=jnp.int32)
        _,_,order=jax.lax.sort(((~potential).astype(jnp.int32),jnp.where(potential,anchor,2.),ids),
                               num_keys=3,is_stable=True)
        queue=jnp.where(jnp.arange(16)<jnp.sum(potential),order[:16],-1)
        fired=after[2].fired&(~before[2].fired)
        firing_time=jnp.where(fired,index+tau,-jnp.ones_like(tau))
        near=jnp.sum(jnp.abs(after[1]-melting)<=50,dtype=jnp.int32)
        return eligible,queue,firing_time,jnp.sum(potential),near

    def segment(state,temperatures,start,timing_off=False,observe=False):
        # temperatures contains new T values; incoming carry owns the previous T.
        captured=capture(sequence_off if timing_off else sequence_forward,
                         (start,temperatures),timing_off)
        step=captured['step']
        def advance(current,index):
            updated=step(current,index)
            return updated,event_record(current,updated,index) if observe else None
        return jax.lax.scan(jax.checkpoint(advance),state,start+jnp.arange(len(temperatures)))

    def reverse(state,temperatures,cotangent,start):
        def f(values,t):
            outgoing,_=segment(replace_floats(state,values),t,start)
            return floats(outgoing)
        _,pullback=jax.vjp(f,floats(state),temperatures)
        return pullback(cotangent)

    def thermal(q,start,length):
        p=power(q)
        return jax.lax.map(lambda i:temperature(i,p).reshape(-1),start+jnp.arange(length))

    return dict(problem=problem,parameters=parameters,solver=solver,run=run,observation=observation,
                target=target,reference=reference,q=q,power=power,temperature=temperature,initial=initial,
                initial_from_temperature=initial_from_temperature,
                segment=segment,segment_jit=jax.jit(segment,static_argnames=('timing_off','observe')),
                reverse=jax.jit(reverse),thermal=jax.jit(thermal,static_argnames=('length',)))


def frozen_protocol(args):
    directions=fixed_directions(100,4,20260915)
    h=.003*np.logspace(-2,1,10)
    with np.load(args.reference_checkpoint,allow_pickle=False) as z:
        q=z['q']
    assert np.allclose(np.linalg.norm(directions,axis=1),1)
    assert np.all((q[None,None,:]+h[:,None,None]*directions[None,:,:])<=1)
    assert np.all((q[None,None,:]-h[:,None,None]*directions[None,:,:])>=0)
    return dict(source='production',run='20260911_161649_recover_continuous_tao100',state='u0',
        production_commit='0eae814db3faeea490a4376ce3c4ad75a6bd2715',WD0=WD0,
        checkpoint=str(args.reference_checkpoint),target=str(args.target),frozen=str(args.frozen),
        directions=directions.tolist(),h=h.tolist(),seed=20260915,precision='solver FP32; host contractions FP64',
        steps=N_STEPS,block=BLOCK,status='protocol_frozen',
        selection='ordinary: positive firing, min blocked then max firing; competition: distinct positive firing/blocked, max blocked; ties earliest; PF: no candidates at aligned endpoint, max cells within Tm +/- 50 K, ties earliest',
        interpretation='Local VJPs weighted by final production loss cotangents; not end-to-end perturbed-loss finite differences. Event AD includes continuous PF and event-time paths.')
