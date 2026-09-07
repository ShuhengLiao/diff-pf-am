"""A real Adam continuation must match an uninterrupted run, including clipping."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import jax.numpy as jnp

from src.pf.tasks.stochastic_gradient import continue_sandwich_100d_to50_2um as cont
from src.pf.tasks.stochastic_gradient import run_sandwich_100d_10step_2um as run
from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as analysis


def test_split_run_matches_uninterrupted_adam_and_preserves_parent(tmp_path,monkeypatch):
    control=run.sandwich.controls()
    target=jnp.linspace(-.2,1.2,100,dtype=jnp.float32)
    calls=[]
    def objective(q):
        return jnp.sum((q-target)**2),dict(eta=np.zeros((1,1),np.float32))
    def gradient(q):
        calls.append(np.asarray(q).copy())
        return objective(q),2*(q-target)
    exp=dict(controls=control,forward_compiled=objective,gradient_compiled=gradient)
    monkeypatch.setattr(run.base,'_run_compiled',lambda f,q:(f(q),0.))
    monkeypatch.setattr(run.wd,'thermal_functions',lambda exp:None)
    monkeypatch.setattr(analysis,'state_plots',lambda *args:None)
    def capture(args,exp,visual,u,q,value,aux,seconds,thermal,g=None,optimizer_state=None):
        state=dict(update=np.asarray(u,np.int32),q=np.asarray(q),power_W=np.asarray(run.mirror.power_from_q(control['basis_matrix'],q)),
            boundary=np.zeros((2,2),np.float32),total_loss=np.asarray(value),gradient_evaluated=np.asarray(g is not None),
            power_scale_W=np.asarray(800.,np.float32),adam_mu=np.asarray(optimizer_state[0].mu),
            adam_nu=np.asarray(optimizer_state[0].nu),adam_count=np.asarray(optimizer_state[0].count))
        if g is not None:
            state.update(gradient_q=np.asarray(g),minus_gradient_power_direction=800*control['basis_matrix']@(-np.asarray(g)))
        run.base._atomic_savez(args.output_dir/f'numpy/u{u:02d}.npz',**state)
        p=state['power_W']
        return state,dict(update=u,total_loss=float(value),wd_raw=1.,density_raw=1.,
            P_min=float(p.min()),P_mean=float(p.mean()),P_max=float(p.max()),q_gradient_l2=0.,
            zero_power_sample_count=int((p==0).sum()),**run.sandwich.power_diagnostics(p,control))
    monkeypatch.setattr(run,'capture',capture)
    def save_morphology(args,exp,state,eta,*,milestone,best,terminal_update):
        for name,save in [(f"u{int(state['update']):02d}.npz",milestone),('best.npz',best)]:
            if save:
                run.base._atomic_savez(args.output_dir/'numpy/morphology'/name,**state,eta=eta,maximum_temperature=np.zeros(1,np.float32))
    monkeypatch.setattr(run.production,'save_morphology',save_morphology)
    config=dict(optimizer=dict(name='Adam',learning_rate_q=run.LEARNING_RATE,**run.ADAM,
        updates=10,fresh=True,retain_moments_after_clip=True))
    q0=jnp.asarray(run.sandwich.initial_q())
    u0=dict(boundary=np.zeros((2,2),np.float32),total_loss=objective(q0)[0])
    for name,total in [('parent',10),('continuous',50)]:
        out=tmp_path/name
        for sub in ('reports','numpy/morphology','checkpoints'):
            (out/sub).mkdir(parents=True)
        for filename in ('normalization.json','u0_check.json','u0_forward.json'):
            (out/'reports'/filename).write_text('{}')
        (out/'reports/config.json').write_text(json.dumps(config))
        run.base._atomic_savez(out/'numpy/controller.npz',**control)
        summary=dict(complete=False,pf_value_gradient_calls=0,terminal_forward_calls=0)
        run.run_updates(SimpleNamespace(output_dir=out,target_archive=None),exp,None,config,summary,u0,total_updates=total)
    parent=tmp_path/'parent'
    original={p:p.read_bytes() for p in parent.rglob('*') if p.is_file()}
    resume=cont.restore_latest(parent)
    resumed=tmp_path/'resumed'
    cont.prepare_output(parent,resumed,resume)
    summary=dict(complete=False,pf_value_gradient_calls=10,terminal_forward_calls=1)
    start=len(calls)
    run.run_updates(SimpleNamespace(output_dir=resumed,target_archive=None),exp,None,config,summary,None,resume=resume,total_updates=50)
    assert len(calls)-start==40 and summary['completed_updates']==50
    np.testing.assert_array_equal(calls[start],resume['state']['q'])
    for u in range(51):
        actual=run.mirror.read(resumed/f'numpy/u{u:02d}.npz')
        expected=run.mirror.read(tmp_path/f'continuous/numpy/u{u:02d}.npz')
        for key in ('q','adam_mu','adam_nu','adam_count','total_loss'):
            np.testing.assert_array_equal(actual[key],expected[key])
            assert actual[key].dtype==expected[key].dtype
    analysis.validate_run(resumed,complete=True,n_updates=50,initial_q=run.sandwich.initial_q(),
        milestones=(0,10,20,30,40,50),trajectory_name='trajectory.csv')
    assert all(p.read_bytes()==data for p,data in original.items())
    assert json.loads((resumed/'reports/resume_check.json').read_text())['passed']
    saved=run.mirror.read(parent/'checkpoints/latest.npz')
    run.base._atomic_savez(parent/'checkpoints/latest.npz',**dict(saved,adam_mu=saved['adam_mu'].astype(np.float64)))
    with pytest.raises(RuntimeError,match='restored field adam_mu'):
        cont.restore_latest(parent)
