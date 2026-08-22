"""Contracts for Stage V2-4T VGG-only late-mask induction."""

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_only_melt_mask_100step_5um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    DEFAULT_MORPHOLOGY_WEIGHTS,
    VGG_ONLY_MORPHOLOGY_WEIGHTS,
    _save_schedule_gradient_figure,
    _save_schedule_loss_figure,
    adam_checkpoint_configuration,
    compose_morphology_loss,
    linear_hold_mask_weight,
    normalized_image_components,
    scheduled_history_row,
    validate_complete_history,
    validate_schedule_configuration,
)


def test_vgg_only_components_exclude_boundary_from_loss():
    components = normalized_image_components(
        4.0,
        9.0,
        25.0,
        (2.0, 3.0, 5.0),
        VGG_ONLY_MORPHOLOGY_WEIGHTS,
    )
    assert components["normalized_style"] == 2.0
    assert components["normalized_content"] == 3.0
    assert components["normalized_boundary"] == 5.0
    assert components["image_loss"] == 5.0


def test_vgg_only_boundary_gradient_is_exactly_zero():
    def objective(boundary):
        return compose_morphology_loss(
            jnp.asarray(2.0), boundary, jnp.asarray(4.0), 0.0
        )

    assert float(jax.grad(objective)(jnp.asarray(7.0))) == 0.0
    with_boundary = jax.grad(
        lambda boundary: compose_morphology_loss(
            jnp.asarray(2.0), boundary, jnp.asarray(4.0), 1.0
        )
    )(jnp.asarray(7.0))
    np.testing.assert_allclose(with_boundary, 0.25)


def test_default_checkpoint_metadata_is_unchanged():
    default = adam_checkpoint_configuration(
        n_steps=10,
        learning_rate=0.1,
        boundary_beta=10.0,
        normalizers=(1.0, 2.0, 3.0),
    )
    assert default["image_loss"] == (
        "0.5*style/S0 + 0.5*content/C0 + boundary/B0"
    )
    assert "morphology_weights" not in default
    vgg_only = adam_checkpoint_configuration(
        n_steps=10,
        learning_rate=0.1,
        boundary_beta=10.0,
        normalizers=(1.0, 2.0, 3.0),
        morphology_weights=VGG_ONLY_MORPHOLOGY_WEIGHTS,
    )
    assert vgg_only["image_loss"] == "style/S0 + content/C0"
    assert vgg_only["morphology_weights"] == [1.0, 1.0, 0.0]
    assert DEFAULT_MORPHOLOGY_WEIGHTS == (0.5, 0.5, 1.0)


def test_schedule_accepts_fresh_and_matching_resume_contracts():
    assert not validate_schedule_configuration(
        (50, 80, 0.5),
        n_updates=100,
        resume_from=None,
        prefix_history_path=None,
        stitched_history_filename=None,
    )
    assert not validate_schedule_configuration(
        (50, 80, 0.5),
        n_updates=100,
        resume_from="vgg-only.npz",
        prefix_history_path=None,
        stitched_history_filename=None,
    )
    assert validate_schedule_configuration(
        (50, 80, 0.5),
        n_updates=100,
        resume_from="u50.npz",
        prefix_history_path="prefix.csv",
        stitched_history_filename="stitched.csv",
    )


def _record(update, gradient):
    image_gradient = gradient
    return {
        "q": np.asarray((0.001 * update, -0.001 * update)),
        "process": np.asarray((190.0 + update, 700.0 - update)),
        "total_loss": 2.0,
        "image_loss": 2.0,
        "normalized_style": 1.0,
        "normalized_content": 1.0,
        "normalized_boundary": 1.0,
        "melt_guard": 0.0,
        "gradient": gradient,
        "gradient_runtime_seconds": None if gradient is None else 1.0,
        "fired_count": 1,
        "blocked_count": 0,
        "maximum_opportunities": 1,
        "melt_x_extent_um": 10.0,
        "melt_depth_um": 5.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
        "lambda_mask": linear_hold_mask_weight(update),
        "mask_hat": 1.0,
        "weighted_mask_loss": linear_hold_mask_weight(update),
        "L_opt": 2.0 + linear_hold_mask_weight(update),
        "image_gradient": image_gradient,
        "mask_gradient": image_gradient,
    }


def test_fresh_history_has_101_states_and_vgg_gradient_alias():
    best_image = {"image_loss": 2.0, "update": 0}
    best_boundary = {"normalized_boundary": 1.0, "update": 0}
    rows = []
    previous_q = np.zeros(2)
    for update in range(101):
        gradient = None if update == 100 else np.asarray((1.0, -1.0))
        record = _record(update, gradient)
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
    validate_complete_history(rows, n_updates=100, segment_start=0)
    assert len(rows) == 101
    assert sum(row["gradient_norm"] != "" for row in rows) == 100
    assert rows[0]["vgg_loss"] == 2.0
    np.testing.assert_allclose(rows[0]["vgg_gradient_norm"], np.sqrt(2.0))
    assert rows[-1]["vgg_gradient_norm"] == ""


def test_vgg_only_wrapper_fixes_fresh_scientific_contract(monkeypatch):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(f"{module}.run", fake)
    result = runner.run("out", "input.tesr")
    assert result == {"complete": True}
    settings = calls[0][3]
    assert settings["n_updates"] == 100
    assert settings["mask_schedule"] == (50, 80, 0.5)
    assert settings["morphology_weights"] == (1.0, 1.0, 0.0)
    assert settings["morphology_label"] == "VGG"
    assert settings["resume_from"] is None
    assert "prefix_history_path" not in settings
    assert "stitched_history_filename" not in settings


def test_vgg_quantitative_png_paths_render(tmp_path):
    rows = []
    best = 2.0
    for update in range(101):
        loss = 2.0 - 0.005 * update
        best = min(best, loss)
        has_gradient = update < 100
        rows.append(
            {
                "update": update,
                "image_loss": loss,
                "scientific_best_image": best,
                "mask_hat": 1.0 - 0.007 * update,
                "lambda_mask": linear_hold_mask_weight(update),
                "gradient_norm": 1.0e-3 if has_gradient else "",
                "image_gradient_norm": 1.0e-4 if has_gradient else "",
                "weighted_mask_gradient_norm": (
                    linear_hold_mask_weight(update) * 1.0e-2
                    if has_gradient
                    else ""
                ),
            }
        )
    loss_path = tmp_path / "vgg-loss.png"
    gradient_path = tmp_path / "vgg-gradient.png"
    _save_schedule_loss_figure(loss_path, rows, morphology_label="VGG")
    _save_schedule_gradient_figure(
        gradient_path, rows, morphology_label="VGG"
    )
    assert loss_path.stat().st_size > 0
    assert gradient_path.stat().st_size > 0
