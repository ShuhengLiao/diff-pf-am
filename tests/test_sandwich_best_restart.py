import importlib.util
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import optax

spec=importlib.util.spec_from_file_location('restart',Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient/run_sandwich_best_restart_2um.py')
restart=importlib.util.module_from_spec(spec);spec.loader.exec_module(restart)


def test_best_q_fresh_adam_small_lr_ten_updates():
    q8=np.linspace(0,.72,100,dtype=np.float32)
    q,opt,state=restart.fresh_optimizer(q8,dict(b1=.9,b2=.999,eps=1e-8))
    np.testing.assert_array_equal(q,q8)
    assert int(state[0].count)==0
    assert not np.any(state[0].mu) and not np.any(state[0].nu)
    gradient=jnp.linspace(-.2,.3,100,dtype=jnp.float32)
    update,state=opt.update(gradient,state,q)
    expected=-.03*np.asarray(gradient)/(np.abs(np.asarray(gradient))+1e-8)
    np.testing.assert_allclose(update,expected,atol=3e-7,rtol=1e-5)
    for r in range(10):
        if r: update,state=opt.update(gradient,state,q)
        q=jnp.clip(optax.apply_updates(q,update),0,1)
    assert int(state[0].count)==10 and q.dtype==jnp.float32
    assert np.all(np.asarray(q)>=0) and np.all(np.asarray(q)<=1)
