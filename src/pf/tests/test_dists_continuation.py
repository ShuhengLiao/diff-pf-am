"""Optimizer continuation must reproduce uninterrupted Adam exactly."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from src.pf.tasks.stochastic_gradient import run_bspline_dists_50step_2um as continuation
from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized


def test_adam_checkpoint_continuation_matches_uninterrupted(tmp_path):
    optimizer = optax.adam(.01, b1=.9, b2=.999, eps=1e-8)
    q = jnp.full(12, 190 / 700, jnp.float32)
    state = optimizer.init(q)
    def step(q, state, i):
        gradient = jnp.sin(jnp.arange(12, dtype=jnp.float32) + i) * .2
        delta, state = optimizer.update(gradient, state, q)
        return jnp.clip(optax.apply_updates(q, delta), 0., 1.), state
    compiled = jax.jit(step)
    for i in range(10):
        q, state = compiled(q, state, i)
    path = tmp_path / 'latest.npz'
    normalized._save_checkpoint(path, q, state, 10, .2)
    restored_q, restored_state = continuation.restore_adam(path, optimizer)
    for a, b in zip(jax.tree_util.tree_leaves((q, state)), jax.tree_util.tree_leaves((restored_q, restored_state))):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype
    for i in range(10, 14):
        q, state = compiled(q, state, i)
        restored_q, restored_state = compiled(restored_q, restored_state, i)
    for a, b in zip(jax.tree_util.tree_leaves((q, state)), jax.tree_util.tree_leaves((restored_q, restored_state))):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype
    saved = continuation.runner.geometry.read_arrays(path)
    saved['adam_mu'] = saved['adam_mu'].astype(np.float64)
    np.savez(path, **saved)
    with pytest.raises(RuntimeError, match='adam_mu'):
        continuation.restore_adam(path, optimizer)
    saved['adam_mu'] = saved['adam_mu'].astype(np.float32)
    saved['adam_count'] = np.asarray(0, np.int32)
    np.savez(path, **saved)
    with pytest.raises(RuntimeError, match='count=10'):
        continuation.restore_adam(path, optimizer)


def test_seed_preserves_history_best_and_terminal_state(tmp_path):
    import json
    source = tmp_path / 'source'
    paths = {k: tmp_path / 'continued' / k for k in ('reports', 'numpy', 'checkpoints')}
    for directory in [*(source / k for k in paths), *paths.values()]:
        directory.mkdir(parents=True)
    optimizer = optax.adam(.01)
    q = jnp.full(12, .3, jnp.float32)
    state = optimizer.init(q)
    for _ in range(10):
        _, state = optimizer.update(jnp.ones_like(q), state, q)
    normalized._save_checkpoint(source / 'checkpoints/latest.npz', q, state, 10, .25)
    normalized._save_checkpoint(source / 'checkpoints/best.npz', q, state, 1, .2)
    summary = {'complete': True, 'status': 'complete', 'completed_updates': 10,
               'configuration': {'variant': 'dists', 'optimizer': {'learning_rate_q': .01}},
               'best_loss': .2, 'best_update': 1}
    (source / 'reports/summary.json').write_text(json.dumps(summary))
    (source / 'reports/states.csv').write_text('update,total_loss\n' + ''.join(f'{i},0.25\n' for i in range(11)))
    (source / 'reports/updates.csv').write_text('from_update\n' + ''.join(f'{i}\n' for i in range(10)))
    for i in range(11):
        values = {'q': np.asarray(q), 'update': np.asarray(i, np.int32), 'power_W': np.full(134, 210, np.float32)}
        np.savez(source / f'numpy/u{i:02d}.npz', **values)
    for name in ('initial_eta', 'best_eta', 'final_eta'):
        np.savez(source / f'numpy/{name}.npz', **values)
    restored = continuation.seed_continuation(source, paths, optimizer)
    assert len(restored[2]) == len(restored[3]) == len(restored[4]) == 10
    assert restored[5:7] == (.2, 1)
    assert int(restored[1][0].count) == 10
    assert (paths['numpy'] / 'initial_eta.npz').exists()
    assert (paths['checkpoints'] / 'best.npz').exists()
    assert (source / 'numpy/final_eta.npz').exists()
