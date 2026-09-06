"""Differentiable closure, immutable targets, exact call budgets and saved states."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pf.tasks.stochastic_gradient import dists_abc_gradient_common as common
from src.pf.tasks.stochastic_gradient import run_dists_structure_10step_2um as runner


def fake_visual():
    channels = common.offline.CHANNELS
    def features(x):
        base = x[:, :, ::20, ::40].mean(1, keepdim=True)
        return [base.repeat(1, c, 1, 1) * (1 + i / 10) for i, c in enumerate(channels)]
    target = torch.linspace(.1, .9, 101 * 499).reshape(1, 101, 499)
    prepared = torch.flip(target[:, None], (2,)).repeat(1, 3, 1, 1)
    alpha = torch.linspace(.03, .11, sum(channels)).reshape(1, -1, 1, 1)
    beta = torch.linspace(.01, .04, sum(channels)).reshape(1, -1, 1, 1)
    model = SimpleNamespace(alpha=alpha, beta=beta, chns=channels, fixed_target=prepared,
                            fixed_features=features(prepared), forward_once=features)
    return SimpleNamespace(torch=torch, model=model, metadata={}, target_boundary=target.numpy())


def test_tensor_scores_official_direct_gradients_and_bridge_share_complete_chain():
    from DISTS_pytorch import DISTS
    import jax
    import jax.numpy as jnp
    loaded = fake_visual()
    visual = common.DifferentiableDISTS(loaded, 1, 2)
    candidate = np.flip(loaded.target_boundary, axis=2).copy() * np.float32(.81)
    x = torch.tensor(candidate, requires_grad=True)
    values, prepared, features = visual.tensors(x)
    gt = torch.autograd.grad(values['raw_T'], x, retain_graph=True)[0].detach().numpy()[0]
    gs = torch.autograd.grad(values['raw_S'], x, retain_graph=True)[0].detach().numpy()[0]
    m = loaded.model
    r = np.asarray(m.beta.sum() / (m.alpha.sum() + m.beta.sum()), np.float32)
    combined = common.synthesize(gt, gs, r)
    before = (m.alpha.clone(), m.beta.clone())
    for group, multiplier in common.GROUPS.items():
        adapter = SimpleNamespace(alpha=m.alpha, beta=multiplier * m.beta, chns=m.chns,
                                  forward_once=lambda z: features if z is prepared else m.fixed_features)
        official = DISTS.forward(adapter, prepared, m.fixed_target, require_grad=True, batch_average=True)
        direct = torch.autograd.grad(official, x, retain_graph=True)[0].detach().numpy()[0]
        assert abs(float(values[f'total_{group}'].detach()) - float(official.detach())) <= 1e-6
        assert common.error_check(combined[group], direct, atol=1e-8, rtol=1e-6, shape=(101, 499))['passed']
        selected = common.DifferentiableDISTS(loaded, multiplier, 2)
        (v, _), g = jax.jit(jax.value_and_grad(selected.loss, has_aux=True))(jnp.asarray(candidate))
        assert common.error_check(np.asarray(g)[0], direct, atol=1e-8, rtol=1e-6, shape=(101, 499))['passed']
        assert abs(float(v) - float(official.detach())) <= 1e-6
        assert np.linalg.norm(g) > 0
        assert abs(float(selected.evaluate(loaded.target_boundary)['total'])) <= 1e-6
        with pytest.raises(AttributeError):
            selected.multiplier = 4
    assert torch.equal(before[0], m.alpha) and torch.equal(before[1], m.beta)
    assert visual.multiplier == 1
    with pytest.raises(ValueError):
        common.DifferentiableDISTS(loaded, 4, 2)


def test_c_weights_joint_normalization_and_preserved_group_ratios():
    loaded = fake_visual()
    alpha, beta = loaded.model.alpha, loaded.model.beta
    a, b = common.offline.normalized_weights(torch, alpha, beta, 1)
    c, d = common.offline.normalized_weights(torch, alpha, beta, 3)
    assert float(c.sum() + d.sum()) == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose((c / a).numpy(), np.full(c.shape, float(c.sum() / a.sum())), rtol=5e-7)
    np.testing.assert_allclose((d / b).numpy(), np.full(d.shape, float(d.sum() / b.sum())), rtol=5e-7)
    assert float(d.sum()) > float(b.sum())


def test_q_closure_checks_every_component_at_reference_relative_threshold():
    ref = np.zeros(12, np.float32)
    syn = ref.copy()
    syn[7] = np.float32(1e-6)
    accepted = common.q_check(syn, ref)
    assert accepted['passed'] and accepted['max_absolute_error_component'] == 8
    syn[7] = np.nextafter(np.float32(1e-6), np.float32(np.inf))
    rejected = common.q_check(syn, ref)
    assert not rejected['passed'] and rejected['E_max'] > 1
    assert rejected['failed_components'] == [8]
    ref = np.full(12, 2, np.float32)
    syn = ref.copy()
    syn[2] += np.float32(1.9e-4)
    assert common.q_check(syn, ref)['passed']
    syn[2] += np.float32(2e-5)
    assert not common.q_check(syn, ref)['passed']
    for bad in (np.zeros(11, np.float32), np.zeros(12, np.float64), np.full(12, np.nan, np.float32)):
        assert not common.q_check(bad, ref)['passed']


def test_normalized_directions_cancellation_and_all_ten_cosines():
    t = np.arange(1, 13, dtype=np.float32)
    s = -t * np.float32(.8)
    q = common.synthesize(t, s, np.float32(.123))
    image = {k: v.reshape(3, 4) for k, v in q.items()}
    basis = np.zeros((134, 12), np.float32)
    basis[:, 0] = 1
    rows, components, saved = common.gradient_diagnostics(image, q, np.zeros(12, np.float32), np.ones(12),
                                                         basis, np.zeros(134, np.float32), np.ones(134, np.float32))
    for kind in common.KINDS:
        assert np.linalg.norm(saved[f'normalized_delta_q_{kind}']) == pytest.approx(1e-3, rel=1e-6)
        np.testing.assert_array_equal(saved[f'normalized_delta_P_W_{kind}'], 700 * (basis @ saved[f'normalized_delta_q_{kind}']))
    for space in ('image', 'q'):
        assert len([r for r in rows if r['space'] == space and r['metric'] == 'cosine']) == 10
        ratio = next(r['value'] for r in rows if r['space'] == space and r['metric'] == 'original_TS_cancellation_R')
        assert ratio == pytest.approx(1 / 9, rel=1e-6)
    assert len(components) == 60
    assert common.normalized_step(np.zeros(12, np.float32), basis) == (None, None)
    assert common.cosine(np.zeros(12), t) is None


def test_adam_step_uses_actual_gradient_projects_without_resetting_moments():
    import jax.numpy as jnp
    import optax
    q = jnp.asarray([.001, .999] + [.3] * 10, jnp.float32)
    gradient = jnp.asarray([2., -3.] + [1.] * 10, jnp.float32)
    basis = jnp.full((134, 12), 1 / 12, jnp.float32)
    opt = optax.adam(.01, b1=.9, b2=.999, eps=1e-8)
    initial = opt.init(q)
    next_q, state, saved = common.adam_step(q, gradient, initial, opt, basis)
    raw, expected_state = opt.update(gradient, initial, q)
    np.testing.assert_array_equal(saved['adam_updates_q'], raw)
    np.testing.assert_array_equal(next_q, jnp.clip(optax.apply_updates(q, raw), 0, 1))
    assert float(next_q[0]) == 0 and float(next_q[1]) == 1
    np.testing.assert_array_equal(saved['adam_mu'], expected_state[0].mu)
    np.testing.assert_array_equal(saved['adam_nu'], expected_state[0].nu)
    assert int(saved['adam_count']) == 1 and int(saved['adam_count_before']) == 0
    assert np.all(saved['adam_mu'] != 0)
    np.testing.assert_array_equal(saved['delta_P_W'], 700 * (basis @ next_q) - 700 * (basis @ q))


def test_exact_component_and_formal_call_counts_no_retry_or_u0_recompute():
    components = []
    result = common.execute_components(lambda c: components.append(c) or c)
    assert components == ['T', 'S'] and result == {'T': 'T', 'S': 'S'}
    calls, consumed = [], []
    objects = {}
    def evaluate(update, q, gradient):
        calls.append((update, gradient))
        objects[update] = object()
        return objects[update]
    def advance(update, q, result):
        assert result is objects[update]
        consumed.append(update)
        return q + 1
    assert common.execute_ten_steps(evaluate, advance, 0) == 10
    assert calls == [(i, i < 10) for i in range(11)] and consumed == list(range(10))
    calls.clear()
    def failed_gate(update, q, result):
        raise RuntimeError('u0 closure failed')
    with pytest.raises(RuntimeError, match='u0 closure'):
        common.execute_ten_steps(evaluate, failed_gate, 0)
    assert calls == [(0, True)]
    components.clear()
    def fail_first(c):
        components.append(c)
        raise RuntimeError('component failed')
    with pytest.raises(RuntimeError, match='component failed'):
        common.execute_components(fail_first)
    assert components == ['T']


def test_peer_gate_releases_passed_runner_for_pass_or_failure(tmp_path):
    assert common.peer_decision(tmp_path) == 'pending'
    common.io.write_json(tmp_path / 'reports/u0_check.json', {'status': 'passed'})
    assert common.wait_for_peer(tmp_path) == 'passed'
    common.io.write_json(tmp_path / 'reports/u0_check.json', {'status': 'failed'})
    assert common.wait_for_peer(tmp_path) == 'failed'
    other = tmp_path / 'early_exit'
    common.io.write_json(other / 'reports/failure.json', {'error': 'OOM'})
    assert common.wait_for_peer(other) == 'failed'


def tiny_state():
    shape = (2, 2, 3)
    maximum = np.arange(12, dtype=np.float32)
    return {'schema_name': np.asarray('dists_abc_training_state'), 'schema_version': np.asarray(1, np.int32),
            'state_role': np.asarray('training_candidate'), 'group': np.asarray('C'),
            'multiplier': np.asarray(3, np.int32), 'update': np.asarray(1, np.int32),
            'shape_zyx': np.asarray(shape, np.int32), 'xz_index': np.asarray(1, np.int32),
            'spacing_mm': np.full(3, .002, np.float64), 'q': np.full(12, .3, np.float32),
            'power_W': np.full(134, 210, np.float32), 'boundary': np.zeros((101, 499), np.float32),
            'maximum_temperature': maximum, 'maximum_temperature_xz': maximum.reshape(shape)[:, 1],
            'eta': np.ones((12, 20), np.float32), 'colors': np.ones((20, 3), np.float32),
            'liquidus_temperature': np.asarray(1723., np.float64), 'total_loss': np.asarray(.2, np.float32),
            'fired': np.zeros(4155, bool), 'blocked': np.zeros(4155, bool), 'finite': np.asarray(True),
            'maximum_opportunities': np.asarray(3, np.int32),
            **{k: np.asarray(0, np.int32) for k in common.offline.HEALTH[1:]}}


def test_training_schema_roundtrip_roles_dtype_and_temperature_association(tmp_path):
    state = tiny_state()
    path = tmp_path / 'full.npz'
    runner.save_state(path, state, full=True, expected_shape=(2, 2, 3))
    loaded = common.geometry.read_arrays(path)
    for key in state:
        assert loaded[key].dtype == state[key].dtype
        np.testing.assert_array_equal(loaded[key], state[key])
    with pytest.raises(FileExistsError):
        runner.save_state(path, state, full=True, expected_shape=(2, 2, 3))
    for key, bad in (('state_role', np.asarray('Best')), ('group', np.asarray('A')),
                     ('eta', state['eta'].astype(np.float64)), ('maximum_temperature_xz', state['maximum_temperature_xz'] + 1)):
        with pytest.raises(ValueError):
            runner.validate_state({**state, key: bad}, full=True, expected_shape=(2, 2, 3))


def test_conservative_comparison_requires_non_degradation_and_real_improvement():
    from src.pf.tasks.stochastic_gradient.analyze_dists_abc_10step_2um import compare_metrics
    ref = {'melt_iou': .8, 'geometry_dice_loss': .2, 'boundary_mse': .25}
    assert compare_metrics(ref, ref)['all_tied']
    assert not compare_metrics(ref, ref)['numerical_candidate_for_improvement']
    better = {**ref, 'melt_iou': .81}
    assert compare_metrics(better, ref)['numerical_candidate_for_improvement']
    conflicting = {**better, 'boundary_mse': .251}
    assert not compare_metrics(conflicting, ref)['numerical_candidate_for_improvement']
    assert compare_metrics(better, ref)['visual_review'] == 'pending'


def test_adam_checkpoint_restores_first_step_without_changing_second_step(tmp_path):
    import jax.numpy as jnp
    import optax
    from src.pf.tasks.stochastic_gradient import run_normalized_bspline_roi_design_50step_2um as normalized
    q = jnp.full(12, 190 / 700, jnp.float32)
    g = jnp.linspace(-1, 1, 12, dtype=jnp.float32)
    basis = jnp.full((134, 12), 1 / 12, jnp.float32)
    opt = optax.adam(.01, b1=.9, b2=.999, eps=1e-8)
    q1, state1, _ = common.adam_step(q, g, opt.init(q), opt, basis)
    path = tmp_path / 'checkpoint.npz'
    normalized._save_checkpoint(path, q1, state1, 1, None)
    saved = common.geometry.read_arrays(path)
    restored = (state1[0]._replace(count=jnp.asarray(saved['adam_count']),
                                 mu=jnp.asarray(saved['adam_mu']), nu=jnp.asarray(saved['adam_nu'])), state1[1])
    q2, _, expected = common.adam_step(q1, -g, state1, opt, basis)
    recovered_q2, _, actual = common.adam_step(jnp.asarray(saved['q']), -g, restored, opt, basis)
    np.testing.assert_array_equal(q2, recovered_q2)
    for key in expected:
        assert expected[key].dtype == actual[key].dtype
        np.testing.assert_array_equal(expected[key], actual[key])


def test_gpu_gate_requires_registered_cpu_callback_backend_before_pf(monkeypatch):
    import jax
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', common.GPU_UUIDS[0])
    device = SimpleNamespace(platform='gpu')
    monkeypatch.setattr(jax, 'devices', lambda backend=None: [] if backend == 'cpu' else [device])
    with pytest.raises(RuntimeError, match='CPU backend required'):
        common.require_gpu(0)
    monkeypatch.setattr(jax, 'devices', lambda backend=None: [SimpleNamespace(platform='cpu')] if backend == 'cpu' else [device])
    common.require_gpu(0)
