"""Ten-step best-u8 restart; execute directly with the frozen production checkout."""
from __future__ import annotations
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import numpy as np

PRODUCTION_COMMIT = '2521ee34da5d3fad22a6f1c33555586eb6bf8a88'
LR = .03


def load_production(code):
    sys.path.insert(0,str(code.resolve()))
    run=importlib.import_module('src.pf.tasks.stochastic_gradient.run_sandwich_100d_10step_2um')
    if not Path(run.__file__).resolve().is_relative_to(code.resolve()):
        raise RuntimeError('Wrong production checkout imported')
    return run


def source_state(run, source):
    config=json.loads((source/'config.json').read_text())
    best=run.mirror.read(source/'best.npz')
    state=run.mirror.read(source/'u08.npz')
    if int(best['update'])!=8 or best['q'].shape!=(100,) or best['q'].dtype!=np.float32:
        raise RuntimeError('Expected actual Sandwich u8 100D checkpoint')
    np.testing.assert_array_equal(best['q'],state['q'])
    np.testing.assert_allclose(best['loss'],state['total_loss'],rtol=0,atol=0)
    if config['controller']['dof']!=100 or config['controller']['mapping']!='P=800*(B@q)' or config['controller']['clip']!=[0.,1.]:
        raise RuntimeError('Source controller mismatch')
    if config['physics']!=run.reference.PHYSICS or config['optimizer']['learning_rate_q']!=.1:
        raise RuntimeError('Source physics or learning rate mismatch')
    if any(config['optimizer'][k]!=v for k,v in run.ADAM.items()):
        raise RuntimeError('Source Adam configuration mismatch')
    if json.loads(str(best['configuration_json']))!=config:
        raise RuntimeError('Checkpoint/source configuration mismatch')
    return config,state


def fresh_optimizer(q, adam):
    import jax.numpy as jnp
    import optax
    optimizer=optax.adam(LR,**adam)
    q=jnp.asarray(q)
    return q,optimizer,optimizer.init(q)


def archive(run,args,exp,state,eta,r,best):
    maximum,_=run.base._run_compiled(exp['full_maximum'],state['power_W'])
    maximum=np.asarray(maximum).reshape(-1)
    eta=np.asarray(eta)
    assert eta.shape==(np.prod(exp['shape']),len(exp['colors']))
    assert eta.dtype==maximum.dtype==np.float32
    assert np.isfinite(eta).all() and np.isfinite(maximum).all()
    parity=run.wd.geometry.temperature_parity(maximum.reshape(exp['shape'])[:,50],state['maximum_temperature_xz'])
    if not parity['passed']:
        raise RuntimeError('Full/slice temperature mismatch')
    for name in ([f'r{r:02d}.npz'] if r in (0,10) else [])+(['best.npz'] if best else []):
        values=dict(state,eta=eta,maximum_temperature=maximum,label=np.asarray(f'r{r}'),
                    state_role=np.asarray('best' if name=='best.npz' else 'restart_initial' if r==0 else 'final'))
        path=args.output_dir/'numpy/morphology'/name
        run.base._atomic_savez(path,**values)
        with np.load(path,allow_pickle=False) as z:
            for k in ('q','adam_mu','adam_nu','eta','maximum_temperature'):
                assert z[k].dtype==values[k].dtype
            np.testing.assert_array_equal(z['q'],state['q'])


def optimize(run,args,exp,visual,config,old):
    import jax
    import jax.numpy as jnp
    import optax
    q,optimizer,moments=fresh_optimizer(old['q'],run.ADAM)
    thermal=run.wd.thermal_functions(exp)
    rows=[];best_loss=float('inf');best_r=0
    summary=dict(complete=False,stage='optimizing',completed_updates=0,old_best_loss=float(old['total_loss']))
    for r in range(11):
        summary.update(active_restart=r)
        run.persist(args,summary)
        result,seconds=run.base._run_compiled(exp['forward_compiled'] if r==10 else exp['gradient_compiled'],q)
        result=jax.device_get(result)
        (value,aux),gradient=(result,None) if r==10 else result
        state,row=run.capture(args,exp,visual,r,q,value,aux,seconds,thermal,gradient,moments)
        state.update(restart_index=np.asarray(r,np.int32),source_update=np.asarray(8,np.int32),
            label=np.asarray(f'r{r}'),state_role=np.asarray('restart_initial' if r==0 else 'final' if r==10 else 'candidate'))
        # Rename the helper's state within this restart archive, then attach r metadata.
        (args.output_dir/f'numpy/u{r:02d}.npz').replace(args.output_dir/f'numpy/r{r:02d}.npz')
        run.base._atomic_savez(args.output_dir/f'numpy/r{r:02d}.npz',**state)
        if r==0:
            np.testing.assert_array_equal(state['q'],old['q'])
            assert int(state['adam_count'])==0 and not np.any(state['adam_mu']) and not np.any(state['adam_nu'])
            check=dict(source_update=8,restart_index=0,adam_reset=True,normalization=config['loss']['normalization'],
                loss_difference=float(value-old['total_loss']),boundary_max_abs=float(np.max(np.abs(state['boundary']-old['boundary']))))
            run.base._atomic_json(args.output_dir/'reports/r0_check.json',check)
            np.testing.assert_allclose(value,old['total_loss'],rtol=1e-5,atol=1e-6)
        improved=float(value)<best_loss
        if improved: best_loss,best_r=float(value),r
        for name in ['latest']+(['best'] if improved else []):
            run.production.save_checkpoint(args.output_dir/f'checkpoints/{name}.npz',q,moments,r,value,config,kind='sandwich_best_restart_adam')
        if r in (0,10) or improved: archive(run,args,exp,state,aux['eta'],r,improved)
        row.update(iteration=f'r{r}',restart_index=r,old_best_loss=float(old['total_loss']),
                   beats_original_best=bool(value<old['total_loss']),best_restart=best_r,best_loss=best_loss)
        rows.append(row)
        run.base._atomic_csv(args.output_dir/'reports/trajectory.csv',rows,tuple(rows[0]))
        summary.update(evaluated_states=len(rows),completed_updates=r,best_restart=best_r,best_loss=best_loss,last_state=row)
        run.persist(args,summary)
        print(json.dumps(dict(iteration=f'r{r}',loss=float(value),best_restart=best_r,beats_original_best=bool(value<old['total_loss']))),flush=True)
        if r==10: break
        raw,moments=optimizer.update(jnp.asarray(gradient),moments,q)
        next_q=jnp.clip(optax.apply_updates(q,raw),0,1)
        if not all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves((next_q,moments))):
            raise RuntimeError('Nonfinite Adam state')
        if run.sandwich.at_common_bound(np.asarray(run.mirror.power_from_q(exp['controls']['basis_matrix'],next_q))):
            raise RuntimeError('All powers at common bound')
        arrays,_=run.production.update_record(r,np.asarray(q),np.asarray(gradient),np.asarray(raw),np.asarray(next_q),moments[0])
        run.base._atomic_savez(args.output_dir/f'numpy/update_r{r:02d}.npz',**arrays)
        q=next_q
        summary['completed_updates']=r+1
        run.persist(args,summary)
    summary.update(complete=True,stage='complete')
    run.persist(args,summary)


def plot(run,args):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as plots
    plots.style()
    states=[run.mirror.read(args.output_dir/f'numpy/r{r:02d}.npz') for r in range(11)]
    best=int(np.argmin([s['total_loss'] for s in states]));target=run.mirror.read(args.target_archive)
    initial=run.mirror.read(args.source_dir/'u00.npz')
    dest=args.output_dir/'figures';dest.mkdir(exist_ok=True)
    plots.plate([initial,states[0],states[best]],['Original u0','Restart r0 (old u8)',f'New best r{best}'],target,dest/'ipf_comparison.png')
    plots.plate([states[10]],['Restart r10'],target,dest/'r10_target.png')
    old=float(run.mirror.read(args.source_dir/'u08.npz')['total_loss'])
    fig,ax=plt.subplots(figsize=(7,3.5))
    ax.plot(range(11),[s['total_loss'] for s in states],marker='o',label='Restart')
    ax.axhline(old,color='0.3',ls='--',label='Original best u8')
    ax.set(xlabel='Restart update',ylabel='Loss',xticks=range(11));ax.legend(frameon=False)
    plots.save_figure(fig,[ax],dest/'loss.png')
    control=run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig,ax=plt.subplots(figsize=(8,3.5))
    for r in sorted(set([0,2,5,8,10,best])):ax.plot(control['time_active_s']*1e6,states[r]['power_W'],label=f'r{r}')
    ax.set(xlabel='Scan time (µs)',ylabel='Power (W)',ylim=(0,800));ax.legend(frameon=False,ncol=6)
    plots.save_figure(fig,[ax],dest/'power.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('production-code','source-dir','input-dir','target-archive','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--physical-gpu',type=int,default=1)
    args=p.parse_args();run=load_production(args.production_code)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    for name in ('reports','numpy/morphology','checkpoints','figures'):(args.output_dir/name).mkdir(parents=True)
    try:
        import jax,torch,optax
        if jax.config.jax_enable_x64 or jax.devices()[0].platform!='gpu' or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.physical_gpu):raise RuntimeError('Expected FP32 selected GPU')
        config,old=source_state(run,args.source_dir)
        target=run.mirror.read(args.target_archive);run.sandwich.validate_target(target)
        visual=run.production.InitialNormalizedLoss(target['boundary'][None],args.output_dir/'reports/normalization.json')
        visual.freeze_scales(config['loss']['normalization'])
        assert visual.metadata==config['visual_loss']
        run.base._atomic_json(args.output_dir/'reports/normalization.json',dict(scales=visual.scales,source='original Sandwich u0, unchanged'))
        config.update(restart_source=str(args.source_dir),source_update=8,source_production_commit=PRODUCTION_COMMIT,
                      experiment_commit=args.source_commit,target_archive=str(args.target_archive),input_dir=str(args.input_dir),physical_gpu=args.physical_gpu,
                      runtime_versions=dict(jax=jax.__version__,torch=torch.__version__,optax=optax.__version__))
        config['optimizer'].update(learning_rate_q=LR,fresh=True,updates=10)
        run.base._atomic_json(args.output_dir/'reports/config.json',config)
        run.persist(args,dict(complete=False,stage='building',completed_updates=0,evaluated_states=0))
        exp=run.build_experiment(args,target,visual)
        control=run.mirror.read(args.source_dir/'controller.npz')
        for k,v in exp['controls'].items():np.testing.assert_array_equal(v,control[k])
        run.base._atomic_savez(args.output_dir/'numpy/controller.npz',**control)
        optimize(run,args,exp,visual,config,old)
        plot(run,args)
    except Exception as e:
        run.base._atomic_json(args.output_dir/'reports/runner_error.json',dict(error=f'{type(e).__name__}: {e}'))
        raise


if __name__=='__main__':main()
