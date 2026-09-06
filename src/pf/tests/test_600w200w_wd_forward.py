"""Forward-only checks: controls, scoring, archives, and no AD entry calls."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pf.tasks.stochastic_gradient import diagnose_600w200w_wd_forward_2um as task
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def forbid_gradients(monkeypatch):
    import jax
    def forbidden(*args, **kwargs):
        raise AssertionError("gradient entry called by pure-forward diagnostic")
    for name in ("grad", "value_and_grad", "vjp", "jvp", "jacrev", "jacfwd", "linearize"):
        monkeypatch.setattr(jax,name,forbidden)
    monkeypatch.setattr(torch.autograd,"grad",forbidden)
    monkeypatch.setattr(torch.autograd,"backward",forbidden)


def test_controls_exact_schedule_and_bounded_fit(monkeypatch):
    forbid_gradients(monkeypatch)
    c,e = task.controls()
    np.testing.assert_array_equal(c["target_power_W"][:67],np.full(67,600,np.float32))
    np.testing.assert_array_equal(c["target_power_W"][67:],np.full(67,200,np.float32))
    np.testing.assert_array_equal(c["direct100_power_W"][67:],np.full(67,100,np.float32))
    assert c["basis_matrix"].shape == (134,12)
    np.testing.assert_allclose(c["basis_matrix"].sum(axis=1),1,rtol=0,atol=1e-12)
    np.testing.assert_allclose(c["initial_power_W"],400,rtol=0,atol=1e-4)
    np.testing.assert_allclose(c["fitted_power_W"],700*(c["basis_matrix"]@c["q_fit"]),rtol=1e-6,atol=1e-4)
    assert np.all((c["q_fit"]>=0)&(c["q_fit"]<=1))
    assert e["float64"]["rms_W"] == pytest.approx(38.969553677633066)
    assert c["tau_visual"].shape == (257,)
    assert c["fitted_power_W"].dtype == np.float32


@pytest.fixture
def visual(monkeypatch):
    from src.pf.vgg_design import _wasserstein_distortion_official as official
    class TinyFeatures(torch.nn.Module):
        def forward(self,x,num_scales=3):
            return [x,torch.nn.functional.avg_pool2d(x,2)]
    monkeypatch.setattr(official,"MultiscaleTruncatedVGG16",TinyFeatures)
    target = np.zeros((1,101,499),np.float32)
    target[:,20:70,50:450:20] = 1
    return LocalWassersteinDensity(target)


def test_full_and_back_official_scalars_normalization_without_ad(visual,monkeypatch):
    forbid_gradients(monkeypatch)
    ref = torch.tensor(visual.target_boundary)
    left = torch.roll(ref,7,2)
    with torch.no_grad():
        w,d,_=visual.raw_terms(left)
        torch.testing.assert_close(w,task.official_scalar(visual,left,ref),rtol=1e-6,atol=1e-7)
        visual.freeze_scales(dict(wd0=float(w),density0=float(d)))
        total,terms=visual.evaluate_torch(left)
        assert float(total)==pytest.approx(2)
        assert float(terms["wd_normalized"])==pytest.approx(1)
        assert float(terms["density_normalized"])==pytest.approx(1)
        back=task.back_terms(visual,left,ref)
        assert all(np.isfinite(v) and v>0 for v in back)
        full_self,_=visual.evaluate_torch(ref)
        assert float(full_self)==pytest.approx(0,abs=1e-7)
        assert task.back_terms(visual,ref,ref)==pytest.approx((0,0),abs=1e-7)
        front_changed=ref.clone()
        front_changed[:,:,:249]=1-front_changed[:,:,:249]
        assert task.back_terms(visual,front_changed,ref)==pytest.approx((0,0),abs=1e-7)
        np.testing.assert_array_equal(task.back_region(np.arange(499)),np.arange(249,499))
        before=dict(visual.scales)
        visual.evaluate_torch(torch.zeros_like(ref))
        assert visual.scales==before
        assert not total.requires_grad
    with pytest.raises(RuntimeError):
        visual.freeze_scales(before)


@pytest.mark.parametrize('bad',[0.,-1.,float('nan'),float('inf')])
def test_invalid_normalization_stops(visual,bad):
    with pytest.raises(ValueError):
        visual.freeze_scales(dict(wd0=bad,density0=1.))


def make_state():
    return dict(schema_version=np.array(1,np.int32),state_role=np.array('target'),
                eta=np.ones((np.prod(task.SHAPE),1),np.float32),
                maximum_temperature=np.full(np.prod(task.SHAPE),1700,np.float32),
                boundary=np.zeros((101,499),np.float32),P_active=np.full(134,400,np.float32),
                P_visual=np.full(257,400,np.float32),colors=np.zeros((1,3),np.float32),
                shape_zyx=np.array(task.SHAPE,np.int32),xz_index=np.array(50,np.int32),
                spacing_mm=np.array([.002]*3,np.float64),fixed_observation_bbox=np.array(task.BBOX,np.int32),
                finite=np.array(True),overflow_count=np.array(0,np.int32),
                invalid_time_count=np.array(0,np.int32),ordering_error_count=np.array(0,np.int32),
                liquidus_temperature=np.array(1723.))


def test_archive_roundtrip_and_no_overwrite(tmp_path):
    s=make_state()
    p=tmp_path/'target.npz'
    task.save_state(p,s)
    out=task.arrays(p)
    for key in s:
        np.testing.assert_array_equal(s[key],out[key])
        assert s[key].dtype==out[key].dtype
    with pytest.raises(FileExistsError):task.save_state(p,s)
    out['eta']=out['eta'].astype(np.float64)
    with pytest.raises(RuntimeError,match='eta'):task.validate_state(out)
    out=task.arrays(p)
    out['state_role']=np.array('unknown')
    with pytest.raises(RuntimeError,match='role'):task.validate_state(out)


def test_metrics_use_full_xz_iou_and_roi_soft_dice(monkeypatch):
    forbid_gradients(monkeypatch)
    s=make_state()
    s['maximum_temperature'].reshape(task.SHAPE)[:,50,100:150]=1800
    t={k:v.copy() for k,v in s.items()}
    m=task.independent_metrics(s,t)
    assert m['melt_IoU']==1
    assert m['boundary_MSE']==0
    s['maximum_temperature'].reshape(task.SHAPE)[:,50,150:200]=1800
    m=task.independent_metrics(s,t)
    assert m['melt_IoU']==pytest.approx(.5)
    assert m['Dice']>0


def test_forward_builder_retains_primal_contract_without_ad(monkeypatch):
    import jax
    from src.pf.gaussian_nucleation.hard_v2 import backward_solver
    from src.pf.ss316l_design import roi_vgg_design
    forbid_gradients(monkeypatch)
    observed={}
    def builder(problem,**kwargs):
        observed.update(kwargs)
        return lambda power,parameters: {'eta':power}
    monkeypatch.setattr(backward_solver,'make_hard_v2_backward_forward',builder)
    monkeypatch.setattr(roi_vgg_design,'make_differentiable_temperature',lambda *a,**kw:lambda i,p:p)
    monkeypatch.setattr(jax,'jit',lambda f:f)
    class Parameters:
        def _replace(self,**kw):return self
    _,f,_=task.build_forward(dict(shape_zyx=task.SHAPE,centroids=np.zeros((1,3)),parameters=Parameters()))
    assert f(np.ones(134))['eta'].shape==(134,)
    assert observed['n_steps']==14167 and observed['pf_integrator']=='custom_vjp'
    assert observed['remat_mode']=='three_level'
    tree=ast.parse(Path(task.__file__).read_text())
    names={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not names & {'grad','value_and_grad','vjp','jvp','jacrev','jacfwd','backward','adam'}


def test_collector_scores_five_archives_without_pf_or_ad(tmp_path,visual,monkeypatch):
    import json,csv
    import src.pf.vgg_design.local_wd_density_loss as loss_module
    forbid_gradients(monkeypatch)
    monkeypatch.setattr(loss_module,'LocalWassersteinDensity',lambda target:visual)
    monkeypatch.setattr(task,'build_forward',lambda *a:pytest.fail('PF requested by collector'))
    rendered=[]
    monkeypatch.setattr(task,'render',lambda output,rows:rendered.append(len(rows)))
    (tmp_path/'numpy').mkdir()
    (tmp_path/'reports').mkdir()
    for i,role in enumerate(task.ROLES):
        s=make_state()
        s.update(state_role=np.array(role),seed=np.array(task.SEEDS[i]),power_source=np.array(task.SOURCES[i]),source_commit=np.array('test'))
        s['boundary']=np.roll(visual.target_boundary[0],i*3,axis=1).copy()
        task.save_state(tmp_path/f'numpy/{role}.npz',s)
    (tmp_path/'reports/summary.json').write_text(json.dumps(dict(completed_states=list(task.ROLES),phase='forward_complete',pf_forward_calls=5)))
    (tmp_path/'reports/run_config.json').write_text('{}')
    task.collect(SimpleNamespace(output_dir=tmp_path,source_commit='test'))
    rows=list(csv.DictReader((tmp_path/'reports/scores.csv').open()))
    assert [r['state'] for r in rows]==list(task.ROLES)
    assert float(rows[1]['total'])==pytest.approx(2)
    assert set(rows[0])==set(task.FIELDS)
    status=json.loads((tmp_path/'reports/summary.json').read_text())
    assert status['complete'] and status['new_pf_calls_in_collection']==0
    assert rendered==[5]
