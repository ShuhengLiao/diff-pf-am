"""Targeted diagnostic tests; all PF work is replaced by a call-counting stub."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.pf.tasks.stochastic_gradient import dists_structure_texture as shared
from src.pf.tasks.stochastic_gradient.run_dists_fixed_sum_forward_2um import run_sequence


def sample_features():
    generator = torch.Generator().manual_seed(73)
    target = [torch.rand((1, c, 5, 7), generator=generator) for c in shared.CHANNELS]
    candidate = [torch.flip(t, (3,)) * .7 + .2 for t in target]
    alpha = torch.linspace(.01, .13, sum(shared.CHANNELS)).reshape(1, -1, 1, 1)
    beta = torch.linspace(.07, .02, sum(shared.CHANNELS)).reshape(1, -1, 1, 1)
    return candidate, target, alpha, beta


def test_statistics_and_losses_match_independent_float64_equations():
    x, y, alpha, beta = sample_features()
    ts, ss = shared.feature_statistics(torch, x, y)
    for a, b, t, s in zip(x, y, ts, ss):
        a, b = a.double().numpy(), b.double().numpy()
        ma, mb = a.mean((2, 3), keepdims=True), b.mean((2, 3), keepdims=True)
        expected_t = (2 * ma * mb + 1e-6) / (ma ** 2 + mb ** 2 + 1e-6)
        va, vb = ((a - ma) ** 2).mean((2, 3), keepdims=True), ((b - mb) ** 2).mean((2, 3), keepdims=True)
        expected_s = (2 * ((a * b).mean((2, 3), keepdims=True) - ma * mb) + 1e-6) / (va + vb + 1e-6)
        np.testing.assert_allclose(t.numpy(), expected_t, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(s.numpy(), expected_s, rtol=1e-5, atol=2e-6)
    for multiplier in (1, 2, 3):
        row, tc, sc = shared.contributions(torch, alpha, beta, ts, ss, multiplier)
        av, bv = alpha.double().numpy().ravel(), beta.double().numpy().ravel()
        z = av.sum() + multiplier * bv.sum()
        expected_t = np.sum(av * (1 - torch.cat(ts, 1).numpy().ravel())) / z
        expected_s = np.sum(multiplier * bv * (1 - torch.cat(ss, 1).numpy().ravel())) / z
        np.testing.assert_allclose(row['texture'], expected_t, atol=1e-7)
        np.testing.assert_allclose(row['structure'], expected_s, atol=1e-7)
        np.testing.assert_allclose(row['total'], expected_t + expected_s, atol=2e-7)
        np.testing.assert_allclose(sum(v.sum().item() for v in tc + sc), row['total'], atol=2e-7)


def test_joint_weight_normalization_group_proportions_and_self_score():
    _, target, alpha, beta = sample_features()
    a1, b1 = shared.normalized_weights(torch, alpha, beta, 1)
    a2, b2 = shared.normalized_weights(torch, alpha, beta, 2)
    np.testing.assert_allclose((a2 / a1).numpy(), np.full(a1.shape, float(a2.sum() / a1.sum())), rtol=2e-7)
    np.testing.assert_allclose((b2 / b1).numpy(), np.full(b1.shape, float(b2.sum() / b1.sum())), rtol=2e-7)
    assert float(b2.sum()) > float(b1.sum())
    assert abs(float(a2.sum() + b2.sum()) - 1) < 1e-6
    ts, ss = shared.feature_statistics(torch, target, target)
    for multiplier in (1, 2, 3):
        row, _, _ = shared.contributions(torch, alpha, beta, ts, ss, multiplier)
        assert abs(row['total']) < 1e-6
    with pytest.raises(shared.ScoreContractError):
        shared.normalized_weights(torch, -alpha, beta, 1)
    with pytest.raises(ValueError):
        shared.normalized_weights(torch, alpha, beta, 4)


def test_official_reduction_uses_same_features_once_and_keeps_model_unchanged():
    official = pytest.importorskip('DISTS_pytorch')
    x, target, alpha, beta = sample_features()
    count = []
    visual = SimpleNamespace(torch=torch, prepare=lambda t: t,
                             model=SimpleNamespace(alpha=alpha, beta=beta, chns=list(shared.CHANNELS),
                                                   fixed_target=object(), fixed_features=target,
                                                   forward_once=lambda _: (count.append(1), x)[1]))
    alpha_before, beta_before = alpha.clone(), beta.clone()
    row, channels = shared.score_boundary(visual, np.zeros((101, 499), np.float32), state_name='test')
    assert count == [1]
    assert len(channels) == 1475
    assert abs(row['decomposition_error_A']) <= 1e-6
    assert abs(row['decomposition_error_B']) <= 1e-6
    assert torch.equal(alpha, alpha_before) and torch.equal(beta, beta_before)


def test_eight_schedules_and_single_calls_stop_at_first_failure():
    calls = []
    def evaluate(i, f, b):
        power = shared.power_schedule(f, b)
        calls.append((i, f, b))
        assert power.dtype == np.float32 and power.shape == (134,)
        np.testing.assert_array_equal(power[:67], np.full(67, f, np.float32))
        np.testing.assert_array_equal(power[67:], np.full(67, b, np.float32))
        assert power.mean() == 350
        return i
    assert run_sequence(evaluate) == list(range(1, 9))
    assert [(f, b) for _, f, b in calls] == list(shared.POINTS)
    calls.clear()
    def failing(i, f, b):
        calls.append(i)
        if i == 3:
            raise RuntimeError('physical failure')
    with pytest.raises(RuntimeError, match='physical failure'):
        run_sequence(failing)
    assert calls == [1, 2, 3]
    with pytest.raises(ValueError):
        shared.power_schedule(351, 349)


def minimal_state():
    return {'schema_name': np.asarray(shared.SCHEMA_NAME), 'schema_version': np.asarray(1, np.int32),
            'state_role': np.asarray('fixed_power_candidate'), 'label': np.asarray('350/350 W'),
            'eta': np.arange(240, dtype=np.float32).reshape(12, 20) / 240,
            'maximum_temperature': np.nextafter(np.full(12, 1700, np.float32), np.float32(np.inf)),
            'boundary': np.zeros((101, 499), np.float32), 'power_W': shared.power_schedule(350, 350),
            'shape_zyx': np.array([2, 2, 3], np.int32), 'spacing_mm': np.full(3, .002, np.float64),
            'xz_index': np.asarray(1, np.int32), 'liquidus_temperature': np.asarray(1723., np.float64),
            'colors': np.ones((20, 3), np.float32), 'source_commit': np.asarray('test'),
            'input_sources_json': np.asarray('{}'), 'target_archive': np.asarray('frozen-target.npz'),
            'fired': np.zeros(4155, bool), 'blocked': np.zeros(4155, bool),
            'maximum_opportunities': np.asarray(0, np.int32), 'finite': np.asarray(True),
            **{k: np.asarray(0, np.int32) for k in shared.HEALTH[1:]}}


def test_point_schema_roundtrip_preserves_bits_and_rejects_invalid_role_dtype(tmp_path):
    state = minimal_state()
    path = tmp_path / 'state.npz'
    recovered = shared.save_point_state(path, state, (2, 2, 3))
    for key, value in state.items():
        assert value.dtype == recovered[key].dtype
        np.testing.assert_array_equal(value, recovered[key])
    with pytest.raises(FileExistsError):
        shared.save_point_state(path, state, (2, 2, 3))
    for key, value in [('state_role', np.asarray('best')), ('eta', state['eta'].astype(np.float64)),
                       ('maximum_opportunities', np.asarray(0, np.int64))]:
        with pytest.raises(ValueError):
            shared.validate_point_state({**state, key: value}, (2, 2, 3))


def test_tolerant_ranks_and_interval_reference_signs():
    np.testing.assert_array_equal(shared.tolerant_ranks([.2, .1, .1000005]), [3, 1.5, 1.5])
    rows = [{'point': str(i), 'front_W': 350 + 50 * i, 'total_A': a, 'total_B': b,
             'melt_iou': iou, 'geometry_dice_loss': dice, 'boundary_mse': mse,
             'melt_x_extent_um': 100, 'melt_depth_um': 50}
            for i, (a, b, iou, dice, mse) in enumerate([(0.3, 0.2, .8, .2, .1), (.2, .3, .7, .3, .2)])]
    intervals = shared.interval_comparisons(rows)
    assert intervals[0]['score_down_iou_down_A']
    assert not intervals[0]['score_down_iou_down_B']
    assert intervals[0]['opposite_geometry_dice_loss_A']
    ranks, corr = shared.rank_summary(rows)
    assert ranks[0]['rank_melt_iou'] == 1
    assert corr['A'] == pytest.approx(-1)
    assert corr['B'] == pytest.approx(1)
