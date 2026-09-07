import numpy as np
import optax
import jax.numpy as jnp
import pytest
from src.pf.tasks.stochastic_gradient.resume_old_local_wd_density_2um import (
    evaluation_schedule, load_checkpoint, save_checkpoint,
)


def test_exact_restore_roundtrip_and_continuation(tmp_path):
    optimizer = optax.adam(.1, b1=.9, b2=.999, eps=1e-8)
    q = jnp.full((12,), 190 / 700, dtype=jnp.float32)
    state = optimizer.init(q)
    # Exercise clipped controls with nonzero moments and an established count.
    for u in range(10):
        gradient = jnp.linspace(-.2, .3, 12, dtype=jnp.float32) * (u + 1)
        delta, state = optimizer.update(gradient, state, q)
        q = jnp.clip(optax.apply_updates(q, delta), 0, 1)
    path = tmp_path / 'latest.npz'
    save_checkpoint(path, optimizer, q, state, 10, 1.7733895778656006)
    restored_q, restored, raw = load_checkpoint(path, optimizer, 10)
    assert raw['loss'].dtype == np.float64
    grad = jnp.linspace(.3, -.1, 12, dtype=jnp.float32)
    direct_delta, direct_state = optimizer.update(grad, state, q)
    resume_delta, resume_state = optimizer.update(grad, restored, restored_q)
    np.testing.assert_array_equal(direct_delta, resume_delta)
    for a, b in zip(direct_state[0], resume_state[0]):
        np.testing.assert_array_equal(a, b)
    next_q = jnp.clip(optax.apply_updates(q, direct_delta), 0, 1)
    save_checkpoint(path, optimizer, next_q, direct_state, 11, None)
    with pytest.raises(RuntimeError, match='loss nonfinite'):
        load_checkpoint(path, optimizer, 11)
    save_checkpoint(path, optimizer, next_q, direct_state, 11, 1.7)
    with pytest.raises(RuntimeError, match='index mismatch'):
        load_checkpoint(path, optimizer, 10)
    with np.load(path) as data:
        bad = dict(data)
    bad['adam_mu'] = bad['adam_mu'].astype(np.float64)
    np.savez(path, **bad)
    with pytest.raises(RuntimeError, match='shape/dtype'):
        load_checkpoint(path, optimizer, 11)


def test_terminal_is_score_only():
    schedule = evaluation_schedule()
    assert [u for u, grad in schedule if grad] == list(range(10, 50))
    assert [u for u, grad in schedule if not grad] == [50]
    assert len(schedule) == 41
