"""All production adapters enable the same bounded restart contract."""
import importlib
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/'src/pf/tasks/stochastic_gradient'))

@pytest.mark.parametrize('task', ['sandwich', 'sketch', 'unified'])
def test_production_solver_settings_and_single_accepted_backward(task):
    runner = importlib.import_module(f'run_{task}_full_domain_lbfgsb')
    calls = []
    def fun(q):
        calls.append('forward')
        return jnp.sum((q-.4)**2)
    def vg(q):
        calls.append('gradient')
        return jnp.sum((q-.4)**2), 2*(q-.4)
    solver = runner.make_solver(fun, vg)
    assert solver.restart_if_linesearch_fails and solver.stop_if_linesearch_fails
    assert solver.history_size == 10 and solver.theta == 1 and solver.use_gamma
    assert solver.tol == 0 and solver.maxiter == 50
    assert runner.SEARCH == dict(condition='armijo', maxiter=20, decrease_factor=.5,
        max_stepsize=1., c1=1e-4, tol=0., jit=False)
    q=jnp.full(100,.1875,jnp.float32)
    bounds=(jnp.zeros_like(q),jnp.ones_like(q))
    state=solver.init_state(q,bounds)
    calls.clear()
    result=solver.update(q,state,bounds)
    assert not result.state.failed_linesearch and result.state.iter_num == 1
    assert calls.count('gradient') == 1 and calls[-1] == 'gradient'
    assert calls.count('forward') < 20
