"""Actual native line-search execution budget and L-BFGS state roundtrip."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import numpy as np
import optax
import pytest

spec = importlib.util.spec_from_file_location('sandwich_lbfgs', Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient/run_sandwich_lbfgs_2um.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.mark.parametrize('direction,expected,fail', [(-.3, 1, False), (-2., 3, False), (-20., 3, True)])
def test_actual_trial_budget_no_backward(direction, expected, fail):
    calls = []
    @jax.custom_vjp
    def objective(q):
        return jnp.sum((q-.5)**2)
    def forbidden(*args):
        raise AssertionError('Trial attempted differentiation')
    objective.defvjp(forbidden, forbidden)
    def record(q, v):
        calls.append(np.asarray(q))
        return np.asarray(v)
    def value_fn(q):
        return io_callback(record, jax.ShapeDtypeStruct((), q.dtype), q, objective(q), ordered=True)
    q = jnp.array([.8], dtype=jnp.float32)
    search = optax.scale_by_backtracking_linesearch(max_backtracking_steps=2, decrease_factor=.5, store_grad=False)
    updates, state = search.update(jnp.array([direction], dtype=q.dtype), search.init(q), q,
                                  value=objective(q), grad=2*(q-.5), value_fn=value_fn)
    jax.block_until_ready((updates, state)); jax.effects_barrier()
    assert len(calls) == int(state.info.num_linesearch_steps) == expected
    assert state.grad is None
    candidate = np.asarray(optax.apply_updates(q, updates))
    status = m.step_status(state, candidate)
    assert (status == 'line_search_failed') == fail
    committed = q if status != 'accepted' else candidate
    if fail:
        np.testing.assert_array_equal(committed, q)


def test_solver_history_checkpoint_and_bounds(tmp_path):
    directions = []
    def observe(p):
        directions.append(np.asarray(p))
        return np.asarray(p)
    solver = m.make_solver(observe)
    q = jnp.array([.8, .7], dtype=jnp.float32)
    state = solver.init(q)
    assert int(state[0].count) == 0
    assert np.all(np.asarray(state[0].diff_params_memory) == 0)
    fn = lambda q: jnp.sum((q-.5)**2)
    value, grad = jax.value_and_grad(fn)(q)
    update, state = solver.update(grad, state, q, value=value, grad=grad, value_fn=fn)
    jax.block_until_ready((update, state)); jax.effects_barrier()
    assert len(directions) == 1 and np.vdot(grad, directions[0]) < 0
    assert m.step_status(state[-1], np.array([-1.e-8, .5])) == 'accepted_candidate_out_of_bounds'
    assert m.step_status(state[-1], np.array([.5, 1.000001])) == 'accepted_candidate_out_of_bounds'
    q = optax.apply_updates(q, update)
    path = tmp_path/'state.npz'
    m.save_checkpoint(path, q, state, 1, fn(q), {})
    qr, sr = m.read_checkpoint(path, solver.init(q))
    np.testing.assert_array_equal(qr, q)
    # Restored first update follows the exact same history and preserves dtype.
    v, g = jax.value_and_grad(fn)(q)
    a, sa = solver.update(g, state, q, value=v, grad=g, value_fn=fn)
    b, sb = solver.update(g, sr, jnp.asarray(qr), value=v, grad=g, value_fn=fn)
    for x, y in zip(jax.tree.leaves((a, sa)), jax.tree.leaves((b, sb)), strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


def test_source_boundary_fp32_tolerance():
    source = np.zeros((2, 3), np.float32)
    actual = source.copy()
    actual[0, 0] = np.float32(1.7881393432617188e-7)
    check = m.check_source_boundary(actual, source)
    assert check['boundary_within_tolerance'] and check['boundary_rtol'] == 0
    actual[0, 0] = 2e-6
    with pytest.raises(AssertionError):
        m.check_source_boundary(actual, source)


def test_failed_trial_is_counted_before_loss():
    events = []
    def begin(q):
        events.append('begin')
        return np.asarray(q)
    def fail(q):
        raise RuntimeError('nonfinite test loss')
    def objective(q):
        value = io_callback(fail, jax.ShapeDtypeStruct((), q.dtype), q, ordered=True)
        return value, {}
    def finish(q, value, aux):
        events.append('finish')
        return np.asarray(value)
    fn = m.trial_value_fn(objective, begin, finish)
    with pytest.raises(Exception, match='nonfinite test loss'):
        jax.block_until_ready(jax.jit(fn)(jnp.ones(2, dtype=jnp.float32)))
    assert events == ['begin']
