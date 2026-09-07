"""100D mapping/bridge, locked observation, and real ten-update archive loop."""
import json
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
import optax
import pytest
import torch

from src.pf.tasks.stochastic_gradient import sandwich_100d_2um as s
from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as m
from src.pf.tasks.stochastic_gradient import run_sandwich_100d_10step_2um as run
from src.pf.tasks.stochastic_gradient.analyze_mirror_morphology_design_2um import validate_run


def test_cross_controller_boundary_is_report_only(monkeypatch):
    monkeypatch.setattr(run.wd.shared, 'boundary_from_xz', lambda *args: np.zeros((2,2),np.float32))
    reference=dict(eta_xz=np.zeros((2,2),np.float32),power_W=np.full(134,190,np.float32),
        maximum_temperature_xz=np.full((2,2),1700,np.float32),fired=np.array([1,2]),blocked=np.array([3]))
    state=dict(reference,boundary=np.full((2,2),7.45e-5,np.float32))
    report=run.physical_u0_check(state,reference)
    assert report['passed'] and report['boundary_report_only'] and not report['boundary_within_1e_6']
    assert report['boundary_max_abs']==pytest.approx(7.45e-5)
    for key,value in [('power_W',np.full(134,191,np.float32)),('fired',np.array([4])),
                      ('blocked',np.array([4])),('maximum_temperature_xz',np.full((2,2),1800,np.float32))]:
        assert not run.physical_u0_check(dict(state,**{key:value}),reference)['passed']


def test_basis_constant_mapping_and_gradient_bridge(tmp_path):
    control=s.controls()
    B=control['basis_matrix']
    assert B.shape==(134,100) and np.linalg.matrix_rank(B)==100
    np.testing.assert_allclose(B.sum(1),1,rtol=0,atol=2e-7)
    assert np.all(B>=0)
    np.testing.assert_array_equal(np.flatnonzero(B[0]),[0])
    np.testing.assert_array_equal(np.flatnonzero(B[-1]),[99])
    q=jnp.asarray(s.initial_q())
    np.testing.assert_allclose(m.power_from_q(B,q),190,rtol=0,atol=m.POWER_ATOL_W)
    J=jax.jacrev(lambda q:m.power_from_q(B,q))(q)
    np.testing.assert_allclose(J,800*B,rtol=1e-6,atol=1e-6)
    # Exercise the actual Torch->JAX loss bridge through all 100 controls,
    # using a small analytic image function in place of expensive PF and VGG.
    loss=object.__new__(run.production.InitialNormalizedLoss)
    loss.torch,loss.scales,loss.metadata=torch,None,{}
    loss.normalization_path=tmp_path/'normalization.json'
    loss.names=('wd_raw','wd_normalized','density_raw','density_normalized','density_5px','density_15px','density_31px')
    def raw(x):
        a,b=x.square().mean(),(x+1).square().mean()
        return a,b,(b,b,b)
    loss.raw_terms=raw
    mixing=np.random.default_rng(2).uniform(0,1,(32,134)).astype(np.float32)/134
    def image(q):
        return ((jnp.asarray(mixing)@m.power_from_q(B,q))/800).reshape(1,2,16)
    boundary=np.asarray(image(q))
    loss.evaluate_torch(torch.tensor(boundary))
    frozen=dict(loss.scales)
    bridge=loss.make_jax_loss()
    actual=jax.grad(lambda q:bridge(image(q))[0])(q)
    torch_q=torch.tensor(np.asarray(q),requires_grad=True)
    x=((torch.tensor(mixing)@(800*torch.tensor(B)@torch_q))/800).reshape(1,2,16)
    direct=(x.square().mean()/frozen['wd0']+(x+1).square().mean()/frozen['density0'])
    expected=torch.autograd.grad(direct,torch_q)[0].numpy()
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-6)
    assert np.isfinite(actual).all() and np.count_nonzero(actual)==100
    assert loss.scales==frozen
    np.testing.assert_allclose(control['seam_time_s']*1e6,[165.7142857,430],atol=1e-3)


def target_fixture():
    hard=np.zeros((101,499),np.float32)
    boundary=hard.copy();boundary[:,156:160]=.2
    return dict(boundary=boundary,hard_boundary=hard,target_locked=np.asarray(True),boundary_beta=np.asarray(10),
        feather_width_px=np.asarray(4),vgg_vertical_flip=np.asarray(True),fixed_observation_bbox=np.asarray(s.BBOX),
        boundary_extent_xz_um=np.asarray(m.EXTENT),segment_boundaries_px=np.asarray(s.CUTS),
        source_windows_xz_px=np.asarray([[74,232,0,100],[50,235,0,100],[227,383,0,100]]))


def test_target_roundtrip_and_reject_wrong_semantics(tmp_path):
    target=target_fixture()
    run.base._atomic_savez(tmp_path/'target.npz',**target)
    restored=m.read(tmp_path/'target.npz');s.validate_target(restored)
    for k in target:
        assert restored[k].dtype==target[k].dtype
        np.testing.assert_array_equal(restored[k],target[k])
    with pytest.raises(ValueError,match='feathered'):
        s.validate_target(dict(restored,boundary=restored['hard_boundary']))
    with pytest.raises(ValueError,match='physical'):
        s.validate_target(dict(restored,melt_mask_roi=np.ones((50,249),bool)))
    with pytest.raises(ValueError,match='shape/dtype'):
        s.validate_target(dict(restored,boundary=restored['boundary'].astype(np.float64)))
    assert s.at_common_bound(np.zeros(134)) and s.at_common_bound(np.full(134,800))
    assert not s.at_common_bound(np.r_[np.zeros(67),np.full(67,800)])


def test_real_run_loop_terminal_and_restore_adam(tmp_path,monkeypatch):
    from src.pf.tasks.stochastic_gradient import analyze_sandwich_100d_2um as analysis
    for sub in ('reports','numpy/morphology','checkpoints'):
        (tmp_path/sub).mkdir(parents=True)
    control=s.controls()
    run.base._atomic_savez(tmp_path/'numpy/controller.npz',**control)
    args=SimpleNamespace(output_dir=tmp_path,target_archive=tmp_path/'target.npz',source_commit='test')
    gradient=np.sin(np.linspace(0,4*np.pi,100)).astype(np.float32)*.01
    calls=[]
    def forward(q):
        calls.append('forward')
        return 2.,{'eta':np.zeros((1,1),np.float32)}
    def grad(q):
        calls.append('gradient')
        return (2.,{'eta':np.zeros((1,1),np.float32)}),gradient
    exp=dict(controls=control,forward_compiled=forward,gradient_compiled=grad)
    monkeypatch.setattr(run.base,'_run_compiled',lambda f,q:(f(q),0.))
    monkeypatch.setattr(run.wd,'thermal_functions',lambda exp:None)
    monkeypatch.setattr(analysis,'state_plots',lambda *args:None)
    def capture(args,exp,visual,u,q,value,aux,seconds,thermal,g=None,optimizer_state=None):
        power=np.asarray(m.power_from_q(control['basis_matrix'],q))
        state=dict(update=np.asarray(u,np.int32),q=np.asarray(q),power_W=power,
            boundary=np.zeros((101,499),np.float32),gradient_evaluated=np.asarray(g is not None),
            power_scale_W=np.asarray(800.,np.float32),adam_mu=np.asarray(optimizer_state[0].mu),
            adam_nu=np.asarray(optimizer_state[0].nu),adam_count=np.asarray(optimizer_state[0].count))
        if g is not None:
            state.update(gradient_q=np.asarray(g),minus_gradient_power_direction=800*control['basis_matrix']@(-g))
        run.base._atomic_savez(tmp_path/f'numpy/u{u:02d}.npz',**state)
        return state,dict(update=u,total_loss=value,wd_raw=1.,density_raw=1.,
            P_min=float(power.min()),P_mean=float(power.mean()),P_max=float(power.max()),
            q_gradient_l2=None if g is None else float(np.linalg.norm(g)),**s.power_diagnostics(power,control))
    monkeypatch.setattr(run,'capture',capture)
    def morphology(args,exp,state,eta,*,milestone,best,terminal_update):
        for name,save in ((f"u{int(state['update']):02d}",milestone),('best',best)):
            if save:
                run.base._atomic_savez(tmp_path/f'numpy/morphology/{name}.npz',**state,eta=eta,maximum_temperature=np.zeros(1,np.float32))
    monkeypatch.setattr(run.production,'save_morphology',morphology)
    summary=dict(complete=False,pf_value_gradient_calls=0,terminal_forward_calls=0)
    run.run_updates(args,exp,None,{},summary,dict(boundary=np.zeros((101,499),np.float32),total_loss=2.))
    assert calls==['gradient']*10+['forward']
    states,_,_=validate_run(tmp_path,complete=True,n_updates=10,initial_q=s.initial_q(),milestones=(0,10),trajectory_name='trajectory.csv')
    assert len(states)==11 and 'gradient_q' not in states[-1]
    saved=m.read(tmp_path/'checkpoints/latest.npz')
    assert str(saved['checkpoint_kind'])=='sandwich_100d_adam'
    schema=json.loads(str(saved['field_schema_json']))
    for k in ('q','adam_mu','adam_nu'):
        assert schema[k]==dict(shape=[100],dtype='float32')
    optimizer=optax.adam(run.LEARNING_RATE,**run.ADAM)
    template=optimizer.init(jnp.asarray(saved['q']))
    restored=(template[0]._replace(count=jnp.asarray(saved['adam_count']),mu=jnp.asarray(saved['adam_mu']),nu=jnp.asarray(saved['adam_nu'])),*template[1:])
    expected_state=optimizer.init(jnp.asarray(s.initial_q()));q=jnp.asarray(s.initial_q())
    for _ in range(10):
        delta,expected_state=optimizer.update(jnp.asarray(gradient),expected_state,q);q=jnp.clip(q+delta,0,1)
    a,ast=optimizer.update(-jnp.asarray(gradient),restored,jnp.asarray(saved['q']))
    b,bst=optimizer.update(-jnp.asarray(gradient),expected_state,q)
    np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree_util.tree_leaves(ast),jax.tree_util.tree_leaves(bst),strict=True):
        np.testing.assert_array_equal(a,b)
    run.base._atomic_savez(tmp_path/'numpy/u10.npz',**dict(states[-1],gradient_q=gradient))
    with pytest.raises(RuntimeError,match='terminal gradient'):
        validate_run(tmp_path,complete=True,n_updates=10,initial_q=s.initial_q(),milestones=(0,10),trajectory_name='trajectory.csv')


def test_production_capture_accepts_100_controls_and_roundtrips_projection(tmp_path,monkeypatch):
    control=s.controls()
    q=jnp.asarray(s.initial_q())
    optimizer=optax.adam(run.LEARNING_RATE,**run.ADAM)
    visual=SimpleNamespace(kind='local_wd_density',names=('wd_raw','wd_normalized','density_raw','density_normalized','density_5px','density_15px','density_31px'))
    exp=dict(controls=control,shape=s.SHAPE,colors=np.asarray([[1,0,0]],np.float32),liquidus_temperature=1723.,
        problem=dict(xz_index=50,config=SimpleNamespace(spacing=np.asarray([.002]*3)),bank=SimpleNamespace(site_linear_indices=np.zeros(2))))
    aux=dict(power_W=np.asarray(m.power_from_q(control['basis_matrix'],q)),
        eta=np.zeros((np.prod(s.SHAPE),1),np.float32),rectangular_boundary=np.zeros((101,499),np.float32),
        objective_boundary_mse=np.float32(.2),fired=np.zeros(2,bool),blocked=np.zeros(2,bool),maximum_opportunities=0,
        finite=True,overflow_count=0,invalid_time_count=0,ordering_error_count=0,**{key:np.float32(1.) for key in visual.names})
    monkeypatch.setattr(run.base,'_run_compiled',lambda thermal,p:(np.full((50,260),1800,np.float32),0.))
    state,row=run.capture(SimpleNamespace(output_dir=tmp_path),exp,visual,0,q,2.,aux,0.,None,np.ones(100,np.float32),optimizer.init(q))
    saved=m.read(tmp_path/'numpy/u00.npz')
    assert saved['q'].shape==(100,) and saved['eta_xz'].shape==(50,260,1)
    assert saved['gradient_q'].shape==(100,) and saved['minus_gradient_power_direction'].shape==(134,)
    assert str(saved['schema_name'])=='sandwich_100d_state'
    for key,value in state.items():
        assert saved[key].dtype==np.asarray(value).dtype
        np.testing.assert_array_equal(saved[key],value)
    assert row['P_std'] < 1e-4
    # Exercise the real archive writer with the real captured state, including
    # its existing state_role, and verify per-destination metadata overrides.
    exp['full_maximum']=None
    monkeypatch.setattr(run.base,'_run_compiled',lambda thermal,p:(np.full(np.prod(s.SHAPE),1800,np.float32),0.))
    args=SimpleNamespace(output_dir=tmp_path,source_commit='test')
    original_role=state['state_role'].copy()
    for u,role in [(0,'initial'),(10,'final')]:
        archived_state=dict(state,update=np.asarray(u,np.int32),adam_count=np.asarray(u,np.int32))
        run.production.save_morphology(args,exp,archived_state,aux['eta'],milestone=True,best=True,terminal_update=10)
        for name,expected_role in [(f'u{u:02d}.npz',role),('best.npz','best')]:
            archive=m.read(tmp_path/'numpy/morphology'/name)
            assert str(archive['state_role'])==expected_role
            assert str(archive['label'])==(f'Best u{u}' if name=='best.npz' else f'u{u}')
            for key in ('q','power_W','eta_xz','adam_mu','adam_nu'):
                np.testing.assert_array_equal(archive[key],archived_state[key])
                assert archive[key].dtype==archived_state[key].dtype
            np.testing.assert_array_equal(archive['eta'],aux['eta'])
            assert archive['maximum_temperature'].dtype==np.float32
    np.testing.assert_array_equal(state['state_role'],original_role)
