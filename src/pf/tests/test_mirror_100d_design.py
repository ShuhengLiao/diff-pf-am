"""Capacity A/B initialization, fixed scales, and trial/fresh Adam isolation."""
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient import mirror_morphology_2um as mirror
from src.pf.tasks.stochastic_gradient import run_mirror_100d_50step_2um as run
from src.pf.tasks.stochastic_gradient.run_bspline_dists_region_vgg_10step_2um import validate_small_state


def test_trial_does_not_modify_initial_q_and_fresh_adam_roundtrip(tmp_path):
    basis = mirror.basis_data(100)["basis_matrix"]
    q = jnp.asarray(mirror.initial_q(100))
    gradient = jnp.asarray(np.sin(np.arange(100)), jnp.float32)
    trial_q, power, trial_state = run.trial_update(q, gradient, basis)
    np.testing.assert_array_equal(q, np.full(100, .1875, np.float32))
    assert int(trial_state[0].count) == 1 and np.isfinite(power).all()
    optimizer = optax.adam(run.shared.LEARNING_RATE, **run.shared.ADAM)
    fresh = optimizer.init(q)
    assert int(fresh[0].count) == 0
    np.testing.assert_array_equal(fresh[0].mu, np.zeros(100, np.float32))
    raw, updated = optimizer.update(gradient, fresh, q)
    np.testing.assert_array_equal(jnp.clip(q + raw, 0, 1), trial_q)
    path = tmp_path / "checkpoint.npz"
    run.shared.save_checkpoint(path, trial_q, trial_state, 1, 2., {})
    saved = mirror.read(path)
    schema = json.loads(str(saved["field_schema_json"]))
    for key, original in (("q", trial_q), ("adam_mu", updated[0].mu), ("adam_nu", updated[0].nu), ("adam_count", updated[0].count)):
        np.testing.assert_array_equal(saved[key], original)
        assert saved[key].dtype == np.asarray(original).dtype
        assert schema[key]["shape"] == list(saved[key].shape)
    restored = (updated[0]._replace(mu=jnp.asarray(saved['adam_mu']), nu=jnp.asarray(saved['adam_nu']), count=jnp.asarray(saved['adam_count'])), *updated[1:])
    expected = optimizer.update(-gradient, updated, trial_q)
    actual = optimizer.update(-gradient, restored, jnp.asarray(saved['q']))
    for a,b in zip(jax.tree_util.tree_leaves(actual),jax.tree_util.tree_leaves(expected),strict=True):
        np.testing.assert_array_equal(a,b)
    # Force clipping and retain nonzero moments at clipped coordinates.
    clipped, _, moments = run.trial_update(jnp.asarray([.01,.99]*50), jnp.asarray([1.,-1.]*50), basis)
    np.testing.assert_array_equal(clipped, [0.,1.]*50)
    assert np.count_nonzero(moments[0].mu) == 100


def test_100d_state_validator_keeps_shape_and_dtype_contract():
    state = dict(q=mirror.initial_q(100), power_W=np.full(134,150.,np.float32),
        boundary=np.zeros((101,499),np.float32), maximum_temperature_xz=np.zeros((50,260),np.float32),
        fired=np.zeros(3,bool), blocked=np.zeros(3,bool),total_loss=np.asarray(2.,np.float32))
    validate_small_state(state,(3,),num_coefficients=100)
    with pytest.raises(RuntimeError,match='q'):
        validate_small_state(state,(3,))
    with pytest.raises(RuntimeError,match='q'):
        validate_small_state(dict(state,q=state['q'].astype(np.float64)),(3,),num_coefficients=100)


def test_smoke_rejects_loss_drift_and_wrong_gradient_without_renormalizing():
    names=("wd_raw", "wd_normalized", "density_raw", "density_normalized", "density_5px", "density_15px", "density_31px")
    visual=SimpleNamespace(kind='local_wd_density',names=names)
    aux=dict.fromkeys(names,1.)
    aux.update(power_W=np.full(134,150.,np.float32),eta=np.ones((2,3),np.float32),finite=True,
        overflow_count=0,invalid_time_count=0,ordering_error_count=0,fired=np.zeros(3,bool),blocked=np.zeros(3,bool),
        maximum_opportunities=1,objective_boundary_mse=0.)
    run.check_u0(2.,aux,visual,np.ones(100,np.float32))
    with pytest.raises(AssertionError):
        run.check_u0(2.1,dict(aux,wd_normalized=1.1),visual)
    with pytest.raises(RuntimeError,match='gradient'):
        run.check_u0(2.,aux,visual,np.ones(12,np.float32))
    assert aux['wd_normalized']==aux['density_normalized']==1.


def test_reference_contract_keeps_scales_and_rejects_changed_source():
    config=dict(physics=run.shared.reference.PHYSICS,
        optimizer=dict(name='Adam',beta1=.9,beta2=.999,epsilon=1e-8,learning_rate_q=.1,updates=50,fresh=True,retain_moments_after_clip=True),
        controller=dict(dof=12,bins=134,power_scale_W=800.,mapping='P=800*(B@q)',clip=[0.,1.]),
        initial=dict(seed=2,power_W=150.,q=mirror.initial_q().tolist()),source_provenance=dict(archive='selected-u18.npz'),
        loss=dict(fixed_bbox=list(mirror.BBOX),boundary_beta=10.,vertical_flip=True,formula='WD/WD0 + density/density0',normalization=dict(wd0=27.62528419494629,density0=.018074126914143562)))
    target=dict(provenance_json=np.asarray(json.dumps(config['source_provenance'])))
    assert run.reference_scales(config,target)==config['loss']['normalization']
    with pytest.raises(RuntimeError,match='Source'):
        run.reference_scales(config,dict(provenance_json=np.asarray('{"archive":"another-source.npz"}')))
