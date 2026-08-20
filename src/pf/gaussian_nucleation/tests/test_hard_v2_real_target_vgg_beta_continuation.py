"""Focused contracts for the fixed 5 um VGG beta continuation."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_beta_continuation import (
    BETA_SCHEDULE,
    CSV_FIELDS,
    N_UPDATES,
    beta_for_update,
    explicit_reference_components,
    history_row,
    stage_end_states,
    update_monitor_best,
    validate_complete_history,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    INITIAL_PROCESS,
    load_checkpoint,
    save_checkpoint,
)


def _record(
    monitor=1.0,
    *,
    training=2.0,
    guard=0.0,
    gradient=(0.1, -0.2),
    beta=10.0,
):
    return {
        "q": np.asarray((0.0, 0.0)),
        "process": np.asarray(INITIAL_PROCESS),
        "beta": float(beta),
        "training_total_loss": float(training + guard),
        "training_vgg_loss": float(training),
        "beta100_monitor_vgg_loss": float(monitor),
        "melt_guard": float(guard),
        "gradient": None if gradient is None else np.asarray(gradient),
        "gradient_runtime_seconds": None if gradient is None else 1.0,
        "fired_count": 10,
        "blocked_count": 2,
        "maximum_opportunities": 8,
        "software_valid": True,
        "melt_x_extent_um": 100.0,
        "melt_depth_um": 40.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
    }


def _configuration():
    return {
        "task": "test-continuation",
        "updates": N_UPDATES,
        "schedule": BETA_SCHEDULE,
    }


def test_fixed_schedule_and_stage_end_states():
    assert BETA_SCHEDULE == (
        (0, 25, 10.0),
        (25, 50, 25.0),
        (50, 75, 50.0),
        (75, 100, 100.0),
    )
    assert [beta_for_update(value) for value in (0, 24, 25, 49)] == [
        10.0,
        10.0,
        25.0,
        25.0,
    ]
    assert [beta_for_update(value) for value in (50, 74, 75, 99)] == [
        50.0,
        50.0,
        100.0,
        100.0,
    ]
    assert stage_end_states() == (
        (10.0, 25),
        (25.0, 50),
        (50.0, 75),
        (100.0, 100),
    )
    with pytest.raises(ValueError):
        beta_for_update(100)


def test_beta100_monitor_drives_strict_best_and_guard_gate():
    best, refreshed = update_monitor_best(
        None, _record(monitor=1.0, training=4.0), 0
    )
    assert refreshed and best["update"] == 0
    unchanged, refreshed = update_monitor_best(
        best, _record(monitor=1.0, training=0.1), 1
    )
    assert not refreshed and unchanged == best
    improved, refreshed = update_monitor_best(
        best, _record(monitor=0.8, training=10.0, beta=25.0), 2
    )
    assert refreshed and improved["update"] == 2
    guarded, refreshed = update_monitor_best(
        improved, _record(monitor=0.1, guard=1.0e-3), 3
    )
    assert not refreshed and guarded == improved


def test_explicit_monitor_uses_reference_layers_without_reconfiguration(
    monkeypatch,
):
    calls = []

    def fake_layers(boundaries, *, reference_boundaries=None):
        calls.append((np.asarray(boundaries), np.asarray(reference_boundaries)))
        return {
            "style": {"conv2_1": np.float32(2.0), "conv3_1": np.float32(4.0)},
            "content": {"conv5_2": np.float32(6.0)},
            "reference": "explicit_boundaries",
        }

    monkeypatch.setattr(
        "src.pf.tasks.stochastic_gradient."
        "hard_v2_real_target_vgg_beta_continuation."
        "vgg_bridge.layer_components_np",
        fake_layers,
    )
    candidate = np.zeros((1, 3, 4), dtype=np.float32)
    target = np.ones((1, 3, 4), dtype=np.float32)
    components = explicit_reference_components(candidate, target)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], candidate)
    np.testing.assert_array_equal(calls[0][1], target)
    assert components["style"] == 3.0
    assert components["content"] == 6.0
    assert components["total"] == pytest.approx(3.3)


def test_100_updates_have_101_states_and_empty_final_gradient():
    best, _ = update_monitor_best(None, _record(), 0)
    rows = [history_row(update, _record(), best) for update in range(N_UPDATES)]
    rows.append(history_row(N_UPDATES, _record(gradient=None, beta=100.0), best))
    validate_complete_history(rows)
    assert len(rows) == 101
    assert set(CSV_FIELDS) == set(rows[-1])
    assert rows[-1]["gradient_qP"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""
    rows[-1]["gradient_norm"] = 0.0
    with pytest.raises(RuntimeError, match="must not contain"):
        validate_complete_history(rows)


def test_checkpoint_restores_one_continuous_adam_state(tmp_path):
    optimizer = optax.adam(0.00625, b1=0.9, b2=0.999, eps=1.0e-8)
    q = jnp.zeros((2,), dtype=jnp.float32)
    state = optimizer.init(q)
    first = jnp.asarray((0.4, -0.2), dtype=jnp.float32)
    updates, state = optimizer.update(first, state, q)
    q = optax.apply_updates(q, updates)
    best, _ = update_monitor_best(None, _record(), 0)
    rows = [history_row(0, _record(), best)]
    checkpoint = tmp_path / "latest.npz"
    save_checkpoint(
        checkpoint,
        q=q,
        optimizer_state=state,
        next_update=1,
        history=rows,
        best=best,
        refreshes=[{"update": 0, "beta100_monitor_vgg_loss": 1.0}],
        configuration=_configuration(),
        accumulated_seconds=2.0,
        resume_count=0,
        complete=False,
    )
    restored = load_checkpoint(
        checkpoint, _configuration(), n_updates=N_UPDATES
    )
    second = jnp.asarray((-0.1, 0.3), dtype=jnp.float32)
    direct_updates, direct_state = optimizer.update(second, state, q)
    direct_q = optax.apply_updates(q, direct_updates)
    resumed_q = jnp.asarray(restored["q"])
    resumed_updates, resumed_state = optimizer.update(
        second, restored["optimizer_state"], resumed_q
    )
    resumed_q = optax.apply_updates(resumed_q, resumed_updates)
    np.testing.assert_array_equal(resumed_q, direct_q)
    np.testing.assert_array_equal(resumed_state[0].count, direct_state[0].count)
    np.testing.assert_array_equal(resumed_state[0].mu, direct_state[0].mu)
    np.testing.assert_array_equal(resumed_state[0].nu, direct_state[0].nu)
