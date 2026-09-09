"""History restoration and ordered finite-check contracts, without PF execution."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.experimental import checkify
import numpy as np
import optax


def load(name, filename):
    path = Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient'/filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d = load('diagnostic', 'diagnose_sandwich_lbfgs_nonfinite.py')
e = load('entry', 'run_sandwich_lbfgs_2um.py')


def test_restore_full_history_and_reproduce_native_second_direction(tmp_path):
    directions = []
    def observer(p):
        directions.append(np.asarray(p).copy())
        return np.asarray(p)
    solver = e.make_solver(observer)
    q0 = jnp.linspace(.2, .8, 100, dtype=jnp.float32)
    weights = jnp.linspace(.05, .2, 100, dtype=jnp.float32)
    fn = lambda q: jnp.sum(weights*(q-.5)**2)
    v0, g0 = jax.value_and_grad(fn)(q0)
    state0 = solver.init(q0)
    update, state1 = solver.update(g0, state0, q0, value=v0, grad=g0, value_fn=fn)
    jax.block_until_ready((update,state1));jax.effects_barrier()
    q1 = optax.apply_updates(q0, update)
    assert float(state1[-1].learning_rate) == 1.
    np.savez(tmp_path/'l01.npz', q=q1, total_loss=fn(q1))
    np.savez(tmp_path/'step_l01.npz', q=q0, gradient_q=g0, proposed_q=q1, updates=update)
    e.save_checkpoint(tmp_path/'best.npz', q1, state1, 1, fn(q1), {})
    restored_q, restored_state, loss = d.restore_l1(e, tmp_path)
    np.testing.assert_array_equal(restored_q,q1)
    v1,g1 = jax.value_and_grad(fn)(q1)
    before = len(directions)
    p, next_state = d.second_direction(g1,restored_state,restored_q)
    assert len(directions) == before  # No native search/forward was triggered.
    solver.update(g1,state1,q1,value=v1,grad=g1,value_fn=fn)
    jax.effects_barrier()
    np.testing.assert_array_equal(p,directions[-1])
    assert int(next_state[0].count) == 2
    # Restored history changes the direction relative to an empty restart.
    fresh_p,_ = d.second_direction(g1,solver.init(q1),q1)
    assert not np.allclose(p,fresh_p)


def test_finite_check_preserves_forward_and_reports_first_failure_through_remat():
    @jax.custom_vjp
    def advance(x):
        return x*2
    def forbidden(*args):
        raise AssertionError('candidate backward called')
    advance.defvjp(forbidden,forbidden)
    def forward(x):
        def step(x,i):
            d.checked(x,'thermal',step=i)
            x=advance(x)
            d.checked(x,'phase_field',step=i)
            return x,None
        return jax.lax.scan(jax.checkpoint(step),x,jnp.arange(2))[0]
    checked=jax.jit(checkify.checkify(forward))
    error,value=checked(jnp.float32(1.))
    assert error.get() is None
    np.testing.assert_array_equal(value,np.float32(4.))
    error,value=checked(jnp.float32(2e38))
    assert error.get().startswith('phase_field nonfinite')
    error,value=checked(jnp.float32(np.nan))
    assert error.get().startswith('thermal nonfinite')
