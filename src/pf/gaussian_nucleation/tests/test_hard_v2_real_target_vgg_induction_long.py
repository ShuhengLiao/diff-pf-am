"""Focused contracts for the two-resolution 500-update VGG run."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    _rematerialized_scan,
    _three_level_rematerialized_scan,
    make_hard_v2_backward_forward,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    CAPACITY,
    CSV_FIELDS,
    INITIAL_PROCESS,
    N_UPDATES,
    center_xz_artificial_boundary_mask,
    history_row,
    load_checkpoint,
    melt_guard_from_xz_maximum,
    process_from_q,
    save_checkpoint,
    update_best,
    validate_complete_history,
    xz_melt_metrics,
)


def _record(loss=1.0, guard=0.0, gradient=(0.1, -0.2)):
    return {
        "q": np.asarray((0.0, 0.0)),
        "process": np.asarray(INITIAL_PROCESS),
        "total_loss": float(loss + guard),
        "vgg_loss": float(loss),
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
        "resolution": "test",
        "updates": N_UPDATES,
        "initial_process": INITIAL_PROCESS,
    }


def test_frozen_long_contract_and_process_mapping():
    assert CAPACITY == 16
    assert N_UPDATES == 500
    assert "melt_x_extent_um" in CSV_FIELDS
    np.testing.assert_allclose(process_from_q(jnp.zeros(2)), INITIAL_PROCESS)
    np.testing.assert_allclose(
        process_from_q(jnp.log(jnp.asarray((0.5, 2.0)))),
        (155.0, 1400.0),
        rtol=1.0e-6,
    )
    signature = inspect.signature(make_hard_v2_backward_forward)
    assert signature.parameters["remat_mode"].default == "two_level"


def test_center_xz_guard_excludes_top_interior_and_uses_sides_and_bottom():
    mask = center_xz_artificial_boundary_mask((4, 7, 5))
    assert np.all(mask[0, :])
    assert np.all(mask[:, 0])
    assert np.all(mask[:, -1])
    assert not np.any(mask[-1, 1:-1])
    below = jnp.full((4, 5), 1723.0)
    assert float(melt_guard_from_xz_maximum(below, mask)) == 0.0
    top_only = below.at[-1, 2].set(1800.0)
    assert float(melt_guard_from_xz_maximum(top_only, mask)) == 0.0
    side = below.at[2, 0].set(1733.0)
    assert float(melt_guard_from_xz_maximum(side, mask)) > 0.0


def test_xz_melt_metrics_use_native_x_and_z_spacing():
    maximum = np.full((3, 4), 1600.0)
    maximum[1:, 1:3] = 1800.0
    metrics = xz_melt_metrics(maximum, (2.0, 2.0, 2.0))
    assert metrics["melt_x_extent_um"] == 4.0
    assert metrics["melt_depth_um"] == 4.0
    assert not metrics["touches_x_boundary"]
    assert not metrics["touches_bottom"]


def test_strict_best_and_500_update_history_contract():
    best, refreshed = update_best(None, _record(loss=1.0), 0)
    assert refreshed
    same, refreshed = update_best(best, _record(loss=1.0), 1)
    assert not refreshed and same == best
    better, refreshed = update_best(best, _record(loss=0.5), 2)
    assert refreshed and better["update"] == 2
    rows = [history_row(index, _record(), best) for index in range(N_UPDATES)]
    rows.append(history_row(N_UPDATES, _record(gradient=None), best))
    validate_complete_history(rows)
    assert len(rows) == 501
    assert rows[-1]["gradient_qP"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""
    rows[-1]["gradient_norm"] = 0.0
    with pytest.raises(RuntimeError, match="must not contain"):
        validate_complete_history(rows)


def test_remat_levels_match_with_remainder_and_gradient():
    def evaluate(initial, mode):
        def step(value, step_id):
            return 0.97 * value + jnp.sin(0.1 * step_id + value)

        if mode == "three":
            return _three_level_rematerialized_scan(
                step,
                initial,
                37,
                inner_steps=4,
                chunks_per_block=3,
            )
        return _rematerialized_scan(
            step,
            initial,
            37,
            7,
            checkpoint_step=(mode == "two"),
        )

    initial = jnp.asarray(0.2)
    reference = evaluate(initial, "three")
    reference_gradient = jax.grad(
        lambda value: evaluate(value, "three")
    )(initial)
    for mode in ("two", "one"):
        np.testing.assert_allclose(
            reference,
            evaluate(initial, mode),
            rtol=1.0e-6,
            atol=1.0e-7,
        )
        np.testing.assert_allclose(
            reference_gradient,
            jax.grad(lambda value: evaluate(value, mode))(initial),
            rtol=1.0e-6,
            atol=1.0e-7,
        )


def test_checkpoint_restores_exact_adam_state_and_contiguous_history(tmp_path):
    optimizer = optax.adam(0.00625, b1=0.9, b2=0.999, eps=1.0e-8)
    q = jnp.zeros((2,), dtype=jnp.float32)
    state = optimizer.init(q)
    first_gradient = jnp.asarray((0.4, -0.2), dtype=jnp.float32)
    updates, state = optimizer.update(first_gradient, state, q)
    q = optax.apply_updates(q, updates)
    best, _ = update_best(None, _record(), 0)
    rows = [history_row(0, _record(), best)]
    checkpoint = tmp_path / "latest.npz"
    save_checkpoint(
        checkpoint,
        q=q,
        optimizer_state=state,
        next_update=1,
        history=rows,
        best=best,
        refreshes=[{"update": 0, "vgg_loss": 1.0}],
        configuration=_configuration(),
        accumulated_seconds=3.0,
        resume_count=0,
        complete=False,
    )
    restored = load_checkpoint(checkpoint, _configuration())
    assert restored["next_update"] == 1
    assert [row["update"] for row in restored["history"]] == [0]
    second_gradient = jnp.asarray((-0.1, 0.3), dtype=jnp.float32)
    direct_updates, direct_state = optimizer.update(second_gradient, state, q)
    direct_q = optax.apply_updates(q, direct_updates)
    resumed_q = jnp.asarray(restored["q"])
    resumed_updates, resumed_state = optimizer.update(
        second_gradient, restored["optimizer_state"], resumed_q
    )
    resumed_q = optax.apply_updates(resumed_q, resumed_updates)
    np.testing.assert_array_equal(resumed_q, direct_q)
    np.testing.assert_array_equal(resumed_state[0].count, direct_state[0].count)
    np.testing.assert_array_equal(resumed_state[0].mu, direct_state[0].mu)
    np.testing.assert_array_equal(resumed_state[0].nu, direct_state[0].nu)
