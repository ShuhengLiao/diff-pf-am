import json
import numpy as np
import pytest


@pytest.mark.tao
def test_native_accepted_updates_and_restart(tmp_path):
    pytest.importorskip("petsc4py.PETSc")
    import jax
    import jax.numpy as jnp
    from diffpf.common.optimization import run_tao
    from diffpf.common.io import read_npz
    def objective(q):
        value = jnp.sum((q-jnp.array([.2,.8],jnp.float32))**2)
        return value, dict(finite=jnp.isfinite(value), overflow_count=jnp.int32(0),
            invalid_time_count=jnp.int32(0), ordering_error_count=jnp.int32(0))
    f = jax.jit(objective)
    g = jax.jit(jax.value_and_grad(objective,has_aux=True))
    q0 = np.array([.5,.5],np.float32)
    fields = lambda q,aux: dict(saved_state=q.copy())
    settings = dict(name="bounded_quadratic")
    summary = run_tao(f,g,q0,1.,tmp_path/"first",settings,fields,max_updates=3)
    assert summary["stop_reason"] in ("native_convergence","model_update_limit_reached")
    saved = read_npz(tmp_path/"first/final.npz")
    assert int(saved["update"]) >= 1
    assert float(saved["value"]) < .18
    assert saved["q"].dtype == np.float32
    restarted = run_tao(f,g,q0,1.,tmp_path/"restart",settings,fields,
                       max_updates=0,restart=tmp_path/"first/final.npz")
    actual = read_npz(tmp_path/"restart/final.npz")
    for key in ("q","gradient","value","normalization","saved_state"):
        np.testing.assert_array_equal(actual[key],saved[key])
    assert restarted["stop_reason"] == "initial_evaluation_only"
    config = json.loads((tmp_path/"restart/config.json").read_text())
    assert config["optimizer_history_restored"] is False


@pytest.mark.tao
def test_failed_line_search_is_not_an_accepted_update(tmp_path):
    pytest.importorskip("petsc4py.PETSc")
    from diffpf.common.optimization import run_tao

    def forward(q):
        return 1., dict(finite=True, overflow_count=0,
                        invalid_time_count=0, ordering_error_count=0)

    # An intentionally inconsistent gradient makes every trial fail Armijo.
    def gradient(q):
        return forward(q), np.ones_like(q)

    summary = run_tao(forward, gradient, np.array([.5, .5], np.float32),
        1., tmp_path / "failed", dict(name="failed_line_search"),
        lambda q, aux: {}, max_updates=3)
    assert summary["stop_reason"] == "native_solver_failure"
    assert summary["native"]["reason_name"] == "DIVERGED_LS_FAILURE"
    assert summary["final_update"] == 0
    assert len(list((tmp_path / "failed/states").glob("accepted_*.npz"))) == 1
