"""Array-only checks for the beta1 experiment; no PF evaluation."""
import json
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient.run_local_wd_density_10step_2um import (
    baseline_reference, initial_parity, momentum_diagnostics,
)


def test_first_update_bias_correction_and_zero_beta():
    q = jnp.full(12, 190 / 700, dtype=jnp.float32)
    g = jnp.asarray([.137458, -.031906, -.396719, -.668589, -.320267, -.020672,
                     .049879, .031420, .026367, .050447, .054990, .025608], dtype=jnp.float32)
    first = []
    for b1 in (.9, .5, 0.):
        adam = optax.adam(.1, b1=b1, b2=.999, eps=1e-8)
        delta, state = adam.update(g, adam.init(q), q)
        first.append(np.asarray(jnp.clip(q + delta, 0, 1)))
        if b1 == 0:
            np.testing.assert_array_equal(state[0].mu, g)
            assert not np.any((np.asarray(g) < 0) & (np.asarray(delta) < 0))
    for value in first:
        np.testing.assert_allclose(value, first[0], rtol=0, atol=1e-6)


def test_clipped_moments_continue_and_signs_roundtrip(tmp_path):
    adam = optax.adam(.1, b1=.9, b2=.999, eps=1e-8)
    q = jnp.full(12, .01, dtype=jnp.float32)
    g = jnp.ones_like(q)
    raw, state = adam.update(g, adam.init(q), q)
    next_q = jnp.clip(q + raw, 0, 1)
    np.testing.assert_array_equal(next_q, np.zeros(12, np.float32))
    np.testing.assert_allclose(state[0].mu, .1)
    np.testing.assert_allclose(state[0].nu, .001)
    # Weakly reversed gradient cannot yet reverse the retained first moment.
    reversed_g = jnp.full(12, -.01, dtype=jnp.float32)
    raw2, state2 = adam.update(reversed_g, state, next_q)
    final_q = jnp.clip(next_q + raw2, 0, 1)
    arrays, row = momentum_diagnostics(reversed_g, raw2, next_q, final_q, state2[0])
    assert row['adam_count'] == 2
    assert row['clipped_low_count'] == row['post_at_zero_count'] == 12
    assert row['back_momentum_lag_count'] == 6
    assert row['back_actual_down_against_gradient_count'] == 0
    assert np.all(arrays['gradient_sign'] == -1)
    assert np.all(arrays['momentum_sign'] == 1)
    assert np.all(arrays['adam_update_sign'] == -1)
    assert np.all(arrays['actual_update_sign'] == 0)
    path = tmp_path / 'diagnostics.npz'
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)
            assert saved[key].dtype == value.dtype


def test_formal_constants_loaded_unchanged(tmp_path):
    (tmp_path / 'reports').mkdir()
    (tmp_path / 'numpy').mkdir()
    scales = dict(wd0=15.979580879211426, density0=.013917703181505203)
    config = dict(optimizer=dict(beta1=.9, beta2=.999, epsilon=1e-8, learning_rate_q=.1, updates=10),
                  variant='local_wd_density', visual_loss=dict(scales=scales))
    (tmp_path / 'reports/run_config.json').write_text(json.dumps(config))
    (tmp_path / 'reports/smoke.json').write_text(json.dumps(dict(passed=True, scales=scales)))
    for name in ('u00', 'u01', 'smoke_u0_gradient'):
        np.savez_compressed(tmp_path / f'numpy/{name}.npz', q=np.ones(12, np.float32))
    ref = baseline_reference(tmp_path)
    assert ref['summary']['scales'] == scales
    config['optimizer']['beta1'] = .5
    (tmp_path / 'reports/run_config.json').write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match='beta1=0.9'):
        baseline_reference(tmp_path)


def test_initial_parity_rejects_changed_gradient_or_power():
    state = dict(total_loss=np.float32(2), wd_raw=np.float32(16), wd_normalized=np.float32(1),
                 density_raw=np.float32(.014), density_normalized=np.float32(1),
                 q=np.full(12, .27, np.float32), power_W=np.full(134, 190, np.float32))
    gradient = np.ones(12, np.float32)
    ref = dict(u0=state, u1=state, gradient=dict(gradient_q=gradient))
    assert initial_parity(state, gradient, state['q'], state['power_W'], ref)['passed']
    assert not initial_parity(state, -gradient, state['q'], state['power_W'], ref)['passed']
    assert not initial_parity(state, gradient, state['q'], state['power_W'] + .1, ref)['passed']
