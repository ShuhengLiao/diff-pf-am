"""Safeguard contracts tested without production PF evaluations."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import numpy as np
import optax
import pytest


def load(name, filename):
    path=Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient'/filename
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s=load('safe','run_sandwich_lbfgs_safeguarded.py')
e=load('entry','run_sandwich_lbfgs_2um.py')


def test_positive_pairs_match_native_including_ring_wrap_and_checkpoint(tmp_path):
    q=jnp.linspace(.2,.8,100,dtype=jnp.float32)
    native=optax.scale_by_lbfgs(memory_size=10)
    state=native.init(q)
    for i in range(15):
        g=q*jnp.linspace(.5,2.,100,dtype=q.dtype)
        p,next_state,sy,kept=s.history_direction(q,g,state)
        expected,reference=native.update(g,state,q)
        np.testing.assert_array_equal(p,-expected)
        for a,b in zip(jax.tree.leaves(next_state),jax.tree.leaves(reference),strict=True):
            np.testing.assert_array_equal(a,b)
        assert kept == (i>0)
        state=next_state
        q=q+jnp.float32(.003)
    assert s.history_size(state)==10
    e.save_checkpoint(tmp_path/'state.npz',q,state,15,1.,{})
    restored_q,restored=e.read_checkpoint(tmp_path/'state.npz',state)
    g=q*2
    a,sa,*_=s.history_direction(q,g,state)
    b,sb,*_=s.history_direction(jnp.asarray(restored_q),g,restored)
    np.testing.assert_array_equal(a,b)
    for a,b in zip(jax.tree.leaves(sa),jax.tree.leaves(sb),strict=True):
        np.testing.assert_array_equal(a,b)


def test_negative_and_zero_pairs_are_skipped_preserving_good_memory():
    from optax._src.transform import _precondition_by_lbfgs
    q=jnp.array([.4,.5],dtype=jnp.float32)
    g=jnp.array([.2,.3],dtype=q.dtype)
    state=optax.scale_by_lbfgs(memory_size=10).init(q)
    _,state,_,_=s.history_direction(q,g,state)
    q1=q+.01;g1=g+.02
    _,state,sy,kept=s.history_direction(q1,g1,state)
    assert sy>0 and kept and s.history_size(state)==1
    for q2,g2 in [(q1+.01,g1-.02),(q1+.02,g1-.02)]:
        p,updated,sy,kept=s.history_direction(q2,g2,state)
        assert sy<=0 and not kept and s.history_size(updated)==1
        for field in ('diff_params_memory','diff_updates_memory','weights_memory','count'):
            np.testing.assert_array_equal(getattr(updated,field),getattr(state,field))
        scale=jnp.vdot(state.diff_params_memory[0],state.diff_updates_memory[0])/jnp.vdot(state.diff_updates_memory[0],state.diff_updates_memory[0])
        expected=-_precondition_by_lbfgs(g2,state.diff_params_memory,state.diff_updates_memory,state.weights_memory,scale,1)
        np.testing.assert_array_equal(p,expected)
        np.testing.assert_array_equal(updated.params,q2)
        np.testing.assert_array_equal(updated.updates,g2)
        state=updated
    _,updated,sy,kept=s.history_direction(q2+.01,g2+.02,state)
    assert sy>0 and kept and s.history_size(updated)==2


def test_empty_negative_pair_and_ascent_fallback():
    q=jnp.array([.4,.5],dtype=jnp.float32);g=jnp.array([.2,.3],dtype=q.dtype)
    native=optax.scale_by_lbfgs(memory_size=10)
    _,state,_,_=s.history_direction(q,g,native.init(q))
    p,state,sy,kept=s.history_direction(q+.01,g-.02,state)
    assert sy<0 and not kept and s.history_size(state)==0
    assert float(jnp.vdot(g-.02,p))<0
    p,state,dot,fallback=s.descent_direction(q,g,g,state)
    assert dot>0 and fallback and s.history_size(state)==0
    np.testing.assert_array_equal(p,-g)
    np.testing.assert_array_equal(state.params,q)
    assert not np.any(state.weights_memory)


@pytest.mark.parametrize('accept',[1,3,None])
def test_native_search_budget_nonfinite_rejection_no_backward_or_failed_commit(accept):
    calls=[]
    q=jnp.array([.5],dtype=jnp.float32);p=jnp.array([-.4],dtype=q.dtype);g=-p
    def evaluate(x):
        calls.append(np.asarray(x).copy())
        return np.asarray(.01 if len(calls)==accept else np.nan,np.float32)
    @jax.custom_vjp
    def value_fn(x):
        return io_callback(evaluate,jax.ShapeDtypeStruct((),jnp.float32),x,ordered=True)
    def forbidden(*a):
        raise AssertionError('candidate backward')
    value_fn.defvjp(forbidden,forbidden)
    search=s.native_search(.5)
    updates,state=search.update(p,search.init(q),q,value=jnp.float32(.1),grad=g,value_fn=value_fn)
    jax.block_until_ready((updates,state));jax.effects_barrier()
    assert len(calls)==(accept or 3)
    assert state.grad is None
    for i,x in enumerate(calls):
        np.testing.assert_allclose(x,q+(.5*.5**i)*p,rtol=1e-7)
        assert ((x>=0)&(x<=1)).all()
    accepted=np.isfinite(float(state.value)) and float(state.info.decrease_error)<=0
    committed=calls[-1] if accepted else q
    if accept is None:
        np.testing.assert_array_equal(committed,q)
    else:
        assert float(state.learning_rate)==.5*.5**(accept-1)


def test_box_step_without_clipping_and_zero_feasible_step():
    q=jnp.array([.01,.9,.3],dtype=jnp.float32);p=jnp.array([-.3,.9,0],dtype=q.dtype)
    maximum,alpha,ulps=s.feasible_step(q,p)
    assert maximum==float(np.float64(q[0])/-np.float64(p[0]))
    assert 0<alpha<=maximum
    fn=jax.jit(lambda a:optax.tree.add_scale(q,a,p))
    for factor in (1,.5,.25):
        candidate=np.asarray(fn(jnp.float32(alpha*factor)))
        assert ((candidate>=0)&(candidate<=1)).all()
    zero,alpha,_=s.feasible_step(jnp.array([0.],dtype=q.dtype),jnp.array([-1.],dtype=q.dtype))
    assert zero==alpha==0
    maximum,alpha,_=s.feasible_step(q,jnp.zeros_like(q))
    assert np.isinf(maximum) and alpha==1
