"""FD sweeps contracted with saved, final-production-loss cotangents."""
import json
from pathlib import Path
import time
import numpy as np
from fig2_collect_common import parser,write_csv,write_json
from fig2_loss_vjp_common import (load,host,floats,replace_floats,health,contract,centered_contract,
                                 read_float_state,state_arrays,validate_state_arrays,get_state,N_STEPS,BLOCK)


def parity(a,b):
    import jax
    health(a);health(b)
    for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):
        if np.asarray(x).dtype.kind=='f':
            np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-6)
        else:
            np.testing.assert_array_equal(x,y)


def topology(state,trace):
    health(state)
    eligible,queue,times=map(np.asarray,trace[:3])
    ids=np.flatnonzero(np.max(times,axis=0)>=0)
    order=ids[np.argsort(np.max(times,axis=0)[ids],kind='stable')]
    return dict(fired=np.asarray(state[2].fired),blocked=np.asarray(state[3]),
                eligible=eligible,queue=queue,order=order.tolist())


def changes(base,value):
    common=set(base['order'])&set(value['order'])
    result=dict(fired_changed_ids=np.flatnonzero(base['fired']!=value['fired']).tolist(),
        blocked_changed_ids=np.flatnonzero(base['blocked']!=value['blocked']).tolist(),
        eligibility_changed_ids=np.flatnonzero(np.any(base['eligible']!=value['eligible'],axis=0)).tolist(),
        eligibility_changed_count=int(np.sum(base['eligible']!=value['eligible'])),
        processing_queue_changed=bool(np.any(base['queue']!=value['queue'])),
        firing_order_changed=[i for i in base['order'] if i in common]!=[i for i in value['order'] if i in common])
    result['switching']=bool(result['fired_changed_ids'] or result['blocked_changed_ids'] or
        result['eligibility_changed_ids'] or result['processing_queue_changed'] or result['firing_order_changed'])
    if result['processing_queue_changed']:
        result['processing_queue']=value['queue'].tolist()
    result['firing_order']=value['order']
    return result


def thermal_sweep(args,env,protocol):
    import jax.numpy as jnp
    started=time.monotonic()
    directions=np.asarray(protocol['directions'])
    hs=np.asarray(protocol['h'])
    q=env['q']
    gt=np.load(args.baseline/'thermal_cotangent.npy',mmap_mode='r')
    assert gt.shape==(N_STEPS+1,len(env['initial'][1])) and gt.dtype==np.float32
    totals=np.zeros((4,10),np.float64)
    active=0
    for start in range(0,N_STEPS+1,BLOCK):
        end=min(start+BLOCK,N_STEPS+1)
        weights=np.array(gt[start:end],copy=True)
        assert np.isfinite(weights).all()
        if np.any(weights):
            active+=1
            for i,direction in enumerate(directions):
                for j,h in enumerate(hs):
                    plus=host(env['thermal'](jnp.asarray(q+h*direction,dtype=jnp.float32),jnp.int32(start),end-start))
                    minus=host(env['thermal'](jnp.asarray(q-h*direction,dtype=jnp.float32),jnp.int32(start),end-start))
                    assert np.isfinite(plus).all() and np.isfinite(minus).all()
                    totals[i,j]+=centered_contract((weights,),(plus,),(minus,))
            if active==1 or active%16==0:
                print(json.dumps(dict(event='thermal_sweep_progress',step=end,active_chunks=active,
                                     elapsed_s=time.monotonic()-started)),flush=True)
    with np.load(args.baseline/'gradient_check.npz',allow_pickle=False) as z:
        gradient=z['extracted']
    rows=[]
    for i,direction in enumerate(directions):
        ad=float(gradient@direction)
        for j,h in enumerate(hs):
            rows.append(dict(source='production',module='thermal',window='full_horizon',input_type='q',
                direction_id=i+1,h=float(h),fd=float(totals[i,j]/(2*h)),ad=ad))
    write_csv(args.output_dir/'directions.csv',rows)
    return dict(complete=True,point_count=len(rows),active_chunks=active,elapsed_s=time.monotonic()-started)


def pf_sweep(args,env,protocol):
    import jax
    import jax.numpy as jnp
    window=protocol['pf_window']
    if window is None:
        return dict(complete=True,status='missing_baseline_window',point_count=0)
    arrays=state_arrays(args.baseline/'checkpoints')
    validate_state_arrays(arrays,env['initial'])
    endpoints=protocol['endpoints']
    incoming=get_state(arrays,endpoints.index(window['start']))
    expected=host(get_state(arrays,endpoints.index(window['end'])))
    q=jnp.asarray(env['q'])
    ts=env['thermal'](q,jnp.int32(window['start']+1),BLOCK)
    previous,_=env['segment_jit'](incoming,ts[:-1],jnp.int32(window['start']))
    previous=host(previous)
    t0,t1=previous[1],host(ts[-1])
    eta=previous[0]
    from src.pf.gaussian_nucleation.compact_sphere.integrator import make_fractional_subcycled_ac_custom_vjp_integrator
    integrate=make_fractional_subcycled_ac_custom_vjp_integrator(env['problem']['config'],env['problem']['sphere_config'],env['parameters'])
    def f(eta,ta,tb):
        return integrate(eta,ta,tb,env['parameters'],jnp.float32(0),jnp.float32(1))
    forward=jax.jit(f)
    g_eta=read_float_state(args.baseline/'cotangent_pf.npz')[0]
    def vjp(eta,ta,tb,weight):
        result,pullback=jax.vjp(f,eta,ta,tb)
        return result,pullback(weight)
    baseline,gradient=host(jax.jit(vjp)(jnp.asarray(eta),jnp.asarray(t0),jnp.asarray(t1),jnp.asarray(g_eta)))
    np.testing.assert_allclose(baseline,expected[0],rtol=1e-5,atol=1e-6)
    assert all(np.isfinite(g).all() for g in gradient)
    norm=float(np.linalg.norm(eta.astype(np.float64)))
    rows=[];scales=[]
    for i in range(4):
        if i<2:
            mask=(np.arange(eta.shape[1])%2)==i
            delta_eta=eta*mask[None,:]
            denominator=float(np.linalg.norm(delta_eta.astype(np.float64)))
            assert denominator>0,'STOP: selected eta orientation group is zero'
            factor=norm/denominator
            delta_eta=(delta_eta*factor).astype(np.float32)
            delta=(delta_eta,np.zeros_like(t0),np.zeros_like(t1))
            kind='eta_even' if i==0 else 'eta_odd'
            scales.append(dict(direction_id=i+1,norm_eta=norm,multiplier=factor))
        else:
            d=jnp.asarray(protocol['directions'][i-2],dtype=jnp.float32)
            _,delta_t=jax.jvp(lambda x:env['thermal'](x,jnp.int32(window['end']-1),2),(q,),(d,))
            delta_t=host(delta_t)
            delta=(np.zeros_like(eta),delta_t[0],delta_t[1])
            kind='temperature_q'+str(i-1)
        ad=contract(gradient,delta)
        for h in protocol['h']:
            plus=host(forward(*[jnp.asarray(a+h*b) for a,b in zip((eta,t0,t1),delta)]))
            minus=host(forward(*[jnp.asarray(a-h*b) for a,b in zip((eta,t0,t1),delta)]))
            assert np.isfinite(plus).all() and np.isfinite(minus).all()
            fd=centered_contract((g_eta,),(plus,),(minus,))/(2*h)
            rows.append(dict(source='production',module='pf',window=str(window['end']-1)+'-'+str(window['end']),
                        input_type=kind,direction_id=i+1,h=h,fd=fd,ad=ad))
            write_csv(args.output_dir/'directions.csv',rows)
    return dict(complete=True,point_count=len(rows),eta_direction_scales=scales,hard_primal_parity_passed=True)


def event_sweep(args,env,protocol):
    import jax
    import jax.numpy as jnp
    window=protocol['event_windows'][args.window]
    if window is None:
        return dict(complete=True,status='missing_baseline_window',point_count=0)
    arrays=state_arrays(args.baseline/'checkpoints')
    validate_state_arrays(arrays,env['initial'])
    incoming=get_state(arrays,protocol['endpoints'].index(window['start']))
    expected=host(get_state(arrays,protocol['endpoints'].index(window['end'])))
    q=jnp.asarray(env['q'])
    temperatures=env['thermal'](q,jnp.int32(window['start']),BLOCK+1)
    np.testing.assert_array_equal(host(temperatures[0]),host(incoming[1]))
    bar=tuple(jnp.asarray(v) for v in read_float_state(args.baseline/('cotangent_'+args.window+'.npz')))
    def response(ts,timing_off=False):
        state=(incoming[0],ts[0],*incoming[2:])
        return env['segment'](state,ts[1:],jnp.int32(window['start']),timing_off,True)
    forward=jax.jit(response,static_argnames=('timing_off',))
    def backward(ts,timing_off=False):
        def f(t):
            state,trace=response(t,timing_off)
            return floats(state),(state,trace)
        values,pullback,aux=jax.vjp(f,ts,has_aux=True)
        return pullback(bar)[0],aux
    adjoint=jax.jit(backward,static_argnames=('timing_off',))
    gradient,(baseline,trace)=host(adjoint(temperatures))
    off_gradient,(off_state,off_trace)=host(adjoint(temperatures,True))
    direct,direct_trace=host(forward(temperatures))
    parity(baseline,expected);parity(direct,expected);parity(off_state,expected)
    assert np.isfinite(gradient).all() and np.isfinite(off_gradient).all()
    base=topology(baseline,trace)
    assert not changes(base,topology(off_state,off_trace))['switching']
    assert not changes(base,topology(direct,direct_trace))['switching']
    rows=[];diagnostics=[]
    for i,direction in enumerate(protocol['directions'],1):
        _,delta=jax.jvp(lambda x:env['thermal'](x,jnp.int32(window['start']),BLOCK+1),
                        (q,),(jnp.asarray(direction,dtype=jnp.float32),))
        delta=host(delta)
        ad=contract((gradient,),(delta,))
        off=contract((off_gradient,),(delta,))
        base_ts=host(temperatures)
        for h in protocol['h']:
            plus,pt=host(forward(jnp.asarray(base_ts+h*delta)))
            minus,mt=host(forward(jnp.asarray(base_ts-h*delta)))
            pc=changes(base,topology(plus,pt));mc=changes(base,topology(minus,mt))
            fd=centered_contract(host(bar),floats(plus),floats(minus))/(2*h)
            assert np.isfinite(fd) and np.isfinite(ad)
            rows.append(dict(source='production',module='nucleation',window=args.window,
                start_step=window['start'],end_step=window['end'],input_type='temperature_q',direction_id=i,
                h=h,fd=fd,ad=ad,event_switching=pc['switching'] or mc['switching'],
                timing_off_ad=off,event_time_contribution=ad-off))
            diagnostics.append(dict(direction_id=i,h=h,plus=pc,minus=mc))
            write_csv(args.output_dir/'directions.csv',rows)
        print(json.dumps(dict(event='event_direction_complete',window=args.window,direction=i)),flush=True)
    return dict(complete=True,window=window,point_count=len(rows),hard_primal_parity_passed=True,
                diagnostics=diagnostics,baseline_firing_order=base['order'],
                baseline_processing_queue=base['queue'].tolist(),
                interpretation='Full production block VJP includes PF continuous-temperature and event-time paths; timing-off is diagnostic only.')


def main():
    cli=parser(__doc__)
    cli.add_argument('--reference-checkpoint',type=Path,required=True)
    cli.add_argument('--target',type=Path,required=True)
    cli.add_argument('--baseline',type=Path,required=True)
    cli.add_argument('--panel',choices=('thermal','pf','event'),required=True)
    cli.add_argument('--window',choices=('ordinary','competition'))
    args=cli.parse_args()
    for key in ('frozen','observation_module','reference_checkpoint','target','baseline','output_dir'):
        setattr(args,key,getattr(args,key).resolve())
    protocol=json.loads((args.baseline/'protocol.json').read_text())
    assert protocol['status']=='complete' and protocol['all_boundary_cotangents_saved']
    args.output_dir.mkdir(exist_ok=False)
    started=time.monotonic()
    env=load(args)
    result={'thermal':thermal_sweep,'pf':pf_sweep,'event':event_sweep}[args.panel](args,env,protocol)
    result.update(panel=args.panel,source='production',elapsed_s=time.monotonic()-started)
    write_json(args.output_dir/'metadata.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('diagnostics','baseline_processing_queue')}),flush=True)


if __name__=='__main__':
    main()
