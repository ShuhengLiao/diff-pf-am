"""One full Recover forward/reverse traversal, exporting true loss cotangents."""
import json
from pathlib import Path
import shutil
import time

import numpy as np
from fig2_collect_common import parser,write_json
from fig2_loss_vjp_common import (N_STEPS,BLOCK,WD0,load,frozen_protocol,floats,host,health,
    state_arrays,put_state,get_state,save_float_state)


def main():
    cli=parser(__doc__)
    cli.add_argument('--reference-checkpoint',type=Path,required=True)
    cli.add_argument('--reference-state',type=Path,required=True)
    cli.add_argument('--target',type=Path,required=True)
    cli.add_argument('--resume-reverse',action='store_true',help='Resume only after a pre-execution collector compilation failure')
    args=cli.parse_args()
    for key in ('output_dir','frozen','observation_module','reference_checkpoint','reference_state','target'):
        setattr(args,key,getattr(args,key).resolve())
    out=args.output_dir
    out.mkdir(exist_ok=args.resume_reverse)
    assert shutil.disk_usage(out).free>160*10**9,'STOP: insufficient fixture disk space'
    protocol_path=out/'protocol.json'
    if args.resume_reverse:
        protocol=json.loads(protocol_path.read_text())
        assert protocol['status']=='reverse_running' and not (out/'gradient_check.npz').exists()
    else:
        protocol=frozen_protocol(args)
        write_json(protocol_path,protocol)
    started=time.monotonic()
    env=load(args)
    import jax
    import jax.numpy as jnp
    q=jnp.asarray(env['q'])
    power=host(env['power'](q))
    endpoints=list(range(0,N_STEPS+1,BLOCK))
    if endpoints[-1]!=N_STEPS:
        endpoints.append(N_STEPS)
    if not args.resume_reverse:
        np.savez(out/'control.npz',q=env['q'],power_W=power)
        arrays=state_arrays(out/'checkpoints',env['initial'],len(endpoints))
        state=jax.device_put(env['initial'])
        put_state(arrays,0,host(state))
        windows=[]
        for i,(start,end) in enumerate(zip(endpoints[:-1],endpoints[1:]),1):
            temperatures=env['thermal'](q,jnp.int32(start+1),end-start)
            updated,trace=env['segment_jit'](state,temperatures,jnp.int32(start),observe=True)
            updated,trace=host((updated,trace))
            health(updated)
            windows.append(dict(start=start,end=end,fired=int(np.sum(updated[2].fired&(~np.asarray(state[2].fired)))),
                blocked=int(np.sum(updated[3]&(~np.asarray(state[3])))),last_candidates=int(trace[3][-1]),
                near_tm_count=int(trace[4][-1])))
            put_state(arrays,i,updated)
            state=jax.device_put(updated)
            if i%32==0 or end==N_STEPS:
                print(json.dumps(dict(event='forward_progress',step=end,elapsed_s=time.monotonic()-started)),flush=True)
        for a in arrays:
            a.flush()
        del arrays
        final=host(state)
        with np.load(args.reference_state,allow_pickle=False) as ref:
            for key,value in [('q',env['q']),('power_W',power),('fired',final[2].fired),('blocked',final[3])]:
                np.testing.assert_array_equal(value,ref[key],err_msg=key)
            np.testing.assert_allclose(final[0],ref['eta'],rtol=1e-5,atol=1e-6)
            forward_error=float(np.max(np.abs(final[0]-ref['eta'])))
        active=[w for w in windows if w['end']-w['start']==BLOCK and w['fired']>0]
        ordinary=min(active,key=lambda w:(w['blocked'],-w['fired'],w['start'])) if active else None
        competition=[w for w in active if w['blocked']>0 and w!=ordinary]
        competition=min(competition,key=lambda w:(-w['blocked'],w['start'])) if competition else None
        pf=[w for w in windows if w['end']-w['start']==BLOCK and w['last_candidates']==0 and w['near_tm_count']>0]
        pf=min(pf,key=lambda w:(-w['near_tm_count'],w['start'])) if pf else None
        protocol.update(endpoints=endpoints,windows=windows,event_windows={'ordinary':ordinary,'competition':competition},
                        pf_window=pf,forward_eta_max_error=forward_error,status='forward_complete',
                        forward_seconds=time.monotonic()-started)
        write_json(protocol_path,protocol)
        # This is the original Recover full-domain observation and Torch/JAX WD VJP.
        visual=env['observation'].make_visual(env['run'],env['target'],out/'normalization.json')
        visual.freeze_scales(dict(wd0=WD0,density0=1.))
        visual.freeze_count=1
        def morphology_loss(eta):
            eta_xz=eta.reshape(50,100,260,20)[:,50]
            boundary=env['observation'].full_boundary(eta_xz)
            return visual.loss(boundary[None])[0]
        loss,g_eta=jax.jit(jax.value_and_grad(morphology_loss))(state[0])
        loss,g_eta=host((loss,g_eta))
        np.testing.assert_allclose(loss,env['reference']['value'],rtol=1e-5,atol=1e-6)
        assert np.isfinite(g_eta).all()
        save_float_state(out/'final_cotangent.npz',(g_eta,np.zeros_like(final[1]),np.zeros_like(final[2].melt_peak_margin_K)))
        protocol.update(loss=float(loss),raw_wd=float(loss)*WD0,status='reverse_running')
        write_json(protocol_path,protocol)
        del visual,state,final
        jax.clear_caches()
    else:
        from fig2_loss_vjp_common import read_float_state
        final_bar=read_float_state(out/'final_cotangent.npz')
        g_eta=final_bar[0]
        pf=protocol['pf_window']
        loss=protocol['loss']
        del final_bar
    arrays=state_arrays(out/'checkpoints')
    cells=env['initial'][0].shape[0]
    gt=np.lib.format.open_memmap(out/'thermal_cotangent.npy',mode='w+',dtype=np.float32,shape=(N_STEPS+1,cells))
    bar=(jnp.asarray(g_eta),jnp.zeros(cells,jnp.float32),jnp.zeros_like(env['initial'][2].melt_peak_margin_K))
    del g_eta
    gq=np.zeros(100,np.float64)
    selected={w['end']:name for name,w in protocol['event_windows'].items() if w is not None}
    for i in reversed(range(1,len(endpoints))):
        start,end=endpoints[i-1],endpoints[i]
        if end in selected:
            save_float_state(out/('cotangent_'+selected[end]+'.npz'),host(bar))
        if pf is not None and end==pf['end']:
            save_float_state(out/'cotangent_pf.npz',host(bar))
        incoming=get_state(arrays,i-1)
        temperatures=env['thermal'](q,jnp.int32(start+1),end-start)
        bar,local_gt=env['reverse'](incoming,temperatures,bar,jnp.int32(start))
        bar,local_gt=host((bar,local_gt))
        assert all(np.isfinite(a).all() for a in (*bar,local_gt))
        gt[start+1:end+1]=local_gt
        # Contract once through the true thermal q->P->T map, keeping all time indices.
        def thermal_pullback(q,g,start):
            _,pullback=jax.vjp(lambda x:env['thermal'](x,start,length=g.shape[0]),q)
            return pullback(g)[0]
        if i==len(endpoints)-1:
            thermal_reverse=jax.jit(thermal_pullback)
        gq+=np.asarray(host(thermal_reverse(q,jnp.asarray(local_gt),jnp.int32(start+1))),np.float64)
        bar=jax.device_put(bar)
        if i%32==0 or i==1:
            print(json.dumps(dict(event='reverse_progress',step=start,elapsed_s=time.monotonic()-started)),flush=True)
    t0=jnp.asarray(env['initial'][1])
    _,initial_pullback=jax.vjp(lambda t:floats(env['initial_from_temperature'](t)),t0)
    gt0=host(initial_pullback(bar)[0])
    assert np.isfinite(gt0).all()
    gt[0]=gt0
    gt.flush()
    gq+=np.asarray(host(thermal_reverse(q,jnp.asarray(gt0[None]),jnp.int32(0))),np.float64)
    reference=np.asarray(env['reference']['gradient'])
    comparison=dict(max_absolute_error=float(np.max(np.abs(gq-reference))),
                    relative_l2_error=float(np.linalg.norm(gq-reference)/np.linalg.norm(reference)),rtol=1e-5,atol=1e-6)
    np.savez(out/'gradient_check.npz',extracted=gq,reference=reference)
    protocol.update(gradient_comparison=comparison,elapsed_s=time.monotonic()-started)
    write_json(protocol_path,protocol)
    np.testing.assert_allclose(gq,reference,rtol=1e-5,atol=1e-6,err_msg='STOP: full production chain gradient mismatch')
    protocol.update(status='complete',all_boundary_cotangents_saved=True,
                    fixture_note='FP32 checkpoint carry fields and thermal cotangent memmap; missing windows stay missing')
    write_json(protocol_path,protocol)
    print(json.dumps(dict(event='baseline_complete',loss=float(loss),gradient_comparison=comparison,
                          pf_window=pf,event_windows=protocol['event_windows'],elapsed_s=time.monotonic()-started)),flush=True)


if __name__=='__main__':
    main()
