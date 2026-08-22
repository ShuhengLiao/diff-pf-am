"""Contracts for Stage V2-4U fixed-mask VGG-only induction."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_only_mask01_50step_5um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    VGG_ONLY_MORPHOLOGY_WEIGHTS,
    _save_boundary_monitor_figure,
    _save_schedule_loss_figure,
    adam_checkpoint_configuration,
    compose_morphology_loss,
    compose_scheduled_gradient,
    load_adam_checkpoint,
    mask_weight_at_update,
    normalized_image_components,
    normalized_mask_mse,
    save_adam_checkpoint,
    scheduled_history_row,
    update_best,
    validate_complete_history,
    validate_mask_configuration,
)


def test_fixed_mask_weight_is_constant_and_exclusive():
    for update in (0, 20, 49, 50):
        assert mask_weight_at_update(update, fixed_mask_weight=0.1) == 0.1
    assert validate_mask_configuration(
        mask_schedule=None,
        fixed_mask_weight=0.1,
        n_updates=50,
        resume_from=None,
        prefix_history_path=None,
        stitched_history_filename=None,
    ) == "fixed"
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_mask_configuration(
            mask_schedule=(50, 80, 0.5),
            fixed_mask_weight=0.1,
            n_updates=100,
            resume_from=None,
            prefix_history_path=None,
            stitched_history_filename=None,
        )
    assert np.isclose(
        float(jnp.asarray(0.1, dtype=jnp.float32)),
        runner.FIXED_MASK_WEIGHT,
        rtol=0.0,
        atol=np.finfo(np.float32).eps,
    )


def test_endpoint_normalization_and_boundary_gradient():
    initial = normalized_image_components(
        3.0, 5.0, 7.0, (3.0, 5.0, 7.0), VGG_ONLY_MORPHOLOGY_WEIGHTS
    )
    target = normalized_image_components(
        0.0, 0.0, 0.0, (3.0, 5.0, 7.0), VGG_ONLY_MORPHOLOGY_WEIGHTS
    )
    assert initial == {
        "normalized_style": 1.0,
        "normalized_content": 1.0,
        "normalized_boundary": 1.0,
        "image_loss": 2.0,
    }
    assert target == {
        "normalized_style": 0.0,
        "normalized_content": 0.0,
        "normalized_boundary": 0.0,
        "image_loss": 0.0,
    }
    initial_mask = jnp.asarray([[1.0, 0.0], [0.5, 0.25]])
    target_mask = jnp.zeros_like(initial_mask)
    scale = jnp.mean((initial_mask - target_mask) ** 2)
    np.testing.assert_allclose(
        normalized_mask_mse(initial_mask, target_mask, scale), 1.0
    )
    np.testing.assert_allclose(
        normalized_mask_mse(target_mask, target_mask, scale), 0.0
    )
    direct_boundary_gradient = jax.grad(
        lambda boundary: compose_morphology_loss(
            jnp.asarray(2.0), boundary, jnp.asarray(7.0), 0.0
        )
    )(jnp.asarray(4.0))
    assert float(direct_boundary_gradient) == 0.0


def test_fixed_objective_and_gradient_closure():
    image = jnp.asarray([2.0, -3.0])
    mask = jnp.asarray([4.0, 5.0])
    guard = jnp.asarray([-1.0, 2.0])
    expected = image + 0.1 * mask + guard
    np.testing.assert_allclose(
        compose_scheduled_gradient(image, mask, guard, 0.1), expected
    )
    np.testing.assert_allclose(1.25 + 0.1 * 0.5 + 0.0, 1.30)


def _best_record(*, image_loss, mask_hat, L_opt, guard=0.0):
    return {
        "q": np.zeros(2),
        "process": np.asarray((190.0, 700.0)),
        "software_valid": True,
        "image_loss": image_loss,
        "normalized_style": image_loss / 2.0,
        "normalized_content": image_loss / 2.0,
        "normalized_boundary": 1.0,
        "total_loss": L_opt,
        "L_opt": L_opt,
        "mask_hat": mask_hat,
        "lambda_mask": 0.1,
        "melt_guard": guard,
        "fired_count": 1,
        "blocked_count": 0,
        "maximum_opportunities": 1,
        "melt_x_extent_um": 5.0,
        "melt_depth_um": 5.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
    }


def test_scientific_best_uses_guard_zero_vgg_only():
    best, _ = update_best(None, _best_record(image_loss=1.5, mask_hat=0.8, L_opt=1.58), 3, key="image_loss")
    best, changed = update_best(best, _best_record(image_loss=1.6, mask_hat=0.1, L_opt=1.0), 4, key="image_loss")
    assert not changed and best["update"] == 3
    best, changed = update_best(best, _best_record(image_loss=1.0, mask_hat=0.2, L_opt=1.02, guard=1.0), 5, key="image_loss")
    assert not changed and best["update"] == 3


def _history_record(update, gradient):
    return {
        **_best_record(image_loss=2.0 - 0.01 * update, mask_hat=1.0 - 0.01 * update, L_opt=2.1 - 0.011 * update),
        "q": np.asarray((0.001 * update, -0.001 * update)),
        "process": np.asarray((190.0 + update, 700.0 - update)),
        "gradient": gradient,
        "gradient_runtime_seconds": None if gradient is None else 1.0,
        "lambda_mask": 0.1,
        "weighted_mask_loss": 0.1 * (1.0 - 0.01 * update),
        "image_gradient": gradient,
        "mask_gradient": gradient,
        "guard_gradient": gradient,
    }


def test_51_states_50_gradients_and_u50_pure_hard():
    best_image = {"image_loss": 2.0, "update": 0}
    best_boundary = {"normalized_boundary": 1.0, "update": 0}
    rows = []
    previous_q = np.zeros(2)
    for update in range(51):
        gradient = None if update == 50 else np.asarray((1.0, -1.0))
        record = _history_record(update, gradient)
        rows.append(
            scheduled_history_row(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=record["q"] - previous_q,
                segment_start=0,
                morphology_weights=VGG_ONLY_MORPHOLOGY_WEIGHTS,
            )
        )
        previous_q = record["q"]
    validate_complete_history(rows, n_updates=50, segment_start=0)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50
    for field in (
        "gradient_qP",
        "gradient_qv",
        "gradient_norm",
        "image_gradient_norm",
        "vgg_gradient_norm",
        "mask_gradient_norm",
        "weighted_mask_gradient_norm",
        "guard_gradient_norm",
    ):
        assert rows[-1][field] == ""


def test_checkpoint_identity_roundtrip_and_split_resume(tmp_path):
    configuration = adam_checkpoint_configuration(
        n_steps=10,
        learning_rate=0.1,
        boundary_beta=10.0,
        normalizers=(1.0, 2.0, 3.0),
        morphology_weights=VGG_ONLY_MORPHOLOGY_WEIGHTS,
        mask_policy={"kind": "fixed", "weight": 0.1, "tau_K": 2.0, "M0": 0.5},
    )
    q0 = jnp.zeros(2, dtype=jnp.float32)
    optimizer = optax.adam(0.1)
    gradients = [jnp.asarray((1.0, -1.0)), jnp.asarray((0.5, 0.25))]

    def advance(q, state, values):
        for gradient in values:
            updates, state = optimizer.update(gradient, state, q)
            q = optax.apply_updates(q, updates)
        return q, state

    uninterrupted_q, _ = advance(q0, optimizer.init(q0), gradients)
    split_q, split_state = advance(q0, optimizer.init(q0), gradients[:1])
    row = {"update": 0, "gradient_qP": 1.0}
    path = tmp_path / "fixed.npz"
    save_adam_checkpoint(
        path,
        q=split_q,
        previous_q=q0,
        optimizer_state=split_state,
        next_update=1,
        segment_start=0,
        history=[row],
        best_image={"update": 0},
        best_boundary={"update": 0},
        refreshes={"image": [], "boundary": []},
        configuration=configuration,
        accumulated_seconds=1.0,
        resume_count=0,
        resume_reference=None,
    )
    restored = load_adam_checkpoint(path, configuration)
    resumed_q, _ = advance(
        jnp.asarray(restored["q"]), restored["optimizer_state"], gradients[1:]
    )
    np.testing.assert_array_equal(resumed_q, uninterrupted_q)
    mismatched = json.loads(json.dumps(configuration))
    mismatched["mask_policy"] = {"kind": "schedule"}
    with pytest.raises(RuntimeError, match="configuration"):
        load_adam_checkpoint(path, mismatched)


def test_wrapper_and_three_png_paths(monkeypatch, tmp_path):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append(settings)
        return {"complete": True}

    module = "src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um"
    monkeypatch.setattr(f"{module}.run", fake)
    assert runner.run("out", "input.tesr") == {"complete": True}
    settings = calls[0]
    assert settings["n_updates"] == 50
    assert settings["fixed_mask_weight"] == 0.1
    assert settings["morphology_weights"] == (1.0, 1.0, 0.0)
    assert settings["boundary_monitor_figure"] is True
    assert settings["morphology_anchor_update"] == 20

    rows = [
        {
            "update": update,
            "image_loss": 2.0 - 0.01 * update,
            "scientific_best_image": 2.0 - 0.01 * update,
            "mask_hat": 1.0 - 0.01 * update,
            "lambda_mask": 0.1,
            "normalized_boundary": 1.0 - 0.005 * update,
        }
        for update in range(51)
    ]
    loss = tmp_path / "loss.png"
    boundary = tmp_path / "boundary.png"
    _save_schedule_loss_figure(
        loss, rows, morphology_label="VGG", show_mask_weight=False
    )
    _save_boundary_monitor_figure(boundary, rows)
    assert loss.stat().st_size > 0
    assert boundary.stat().st_size > 0
