"""The production adapter reuses accepted gradients with the real solver."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

spec = importlib.util.spec_from_file_location('sandwich_lbfgsb',
    Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient/run_sandwich_lbfgsb_2um.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_compiled_wrappers_cache_gradient_and_rollback_failure():
    calls = []
    reject = False
    fn = lambda q: jnp.sum(jnp.array([1.,4.], jnp.float32)*(q-jnp.array([.2,.4], jnp.float32))**2)
    q = jnp.array([.8,.9], jnp.float32)
    forward = jax.jit(fn).lower(q).compile()
    backward = jax.jit(jax.value_and_grad(fn)).lower(q).compile()

    def value(candidate):
        calls.append('forward')
        return m.compiled_call(lambda f, x: f(x), forward, candidate) + (100. if reject else 0.)

    def value_and_grad(candidate):
        calls.append('gradient')
        return m.compiled_call(lambda f, x: f(x), backward, candidate)

    solver = m.make_solver(value, value_and_grad)
    bounds = (jnp.zeros_like(q), jnp.ones_like(q))
    state = solver.init_state(q, bounds)
    assert calls == ['gradient']
    for _ in range(2):
        calls.clear()
        q, state = solver.update(q, state, bounds)
        assert not bool(state.failed_linesearch)
        assert calls[-1] == 'gradient' and calls.count('gradient') == 1
        assert 1 <= calls.count('forward') <= 3
    assert int(state.num_updates) > 0
    reject = True
    calls.clear()
    result = solver.update(q, state, bounds)
    assert calls == ['forward']*3
    assert bool(result.state.failed_linesearch)
    np.testing.assert_array_equal(q, result.params)
    for field in ('value','grad','s_history','y_history','theta','num_updates','iter_num','stepsize'):
        np.testing.assert_array_equal(getattr(state,field), getattr(result.state,field))
