"""Focused contracts for Stage V2-4V content-heavy VGG steering."""

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_content_heavy_vgg_melt_mask_50step_5um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    linear_hold_mask_weight,
    normalized_image_components,
    scheduled_history_row,
    validate_complete_history,
)


def test_content_heavy_objective_and_boundary_exclusion():
    normalizers = (3.0, 12.0, 0.15)
    initial = normalized_image_components(
        3.0,
        12.0,
        0.15,
        normalizers,
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    )
    changed_boundary = normalized_image_components(
        3.0,
        12.0,
        15.0,
        normalizers,
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    )
    target = normalized_image_components(
        0.0,
        0.0,
        0.0,
        normalizers,
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    )

    assert CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS == (0.5, 1.5, 0.0)
    np.testing.assert_allclose(initial["image_loss"], 2.0)
    np.testing.assert_allclose(target["image_loss"], 0.0)
    np.testing.assert_allclose(changed_boundary["image_loss"], 2.0)


def test_content_heavy_schedule_key_updates():
    schedule = (25, 40, 0.5)
    assert linear_hold_mask_weight(0, *schedule) == 0.0
    assert linear_hold_mask_weight(25, *schedule) == 0.0
    np.testing.assert_allclose(
        linear_hold_mask_weight(26, *schedule), 0.5 / 15.0
    )
    np.testing.assert_allclose(
        linear_hold_mask_weight(39, *schedule), 0.5 * 14.0 / 15.0
    )
    assert linear_hold_mask_weight(40, *schedule) == 0.5
    assert linear_hold_mask_weight(50, *schedule) == 0.5


def _record(update, gradient):
    normalized_style = 1.0 - 0.005 * update
    normalized_content = 1.0 - 0.01 * update
    image_loss = 0.5 * normalized_style + 1.5 * normalized_content
    lambda_mask = linear_hold_mask_weight(update, 25, 40, 0.5)
    mask_hat = 1.0 - 0.01 * update
    return {
        "q": np.asarray((0.001 * update, -0.001 * update)),
        "process": np.asarray((190.0 + update, 700.0 - update)),
        "software_valid": True,
        "image_loss": image_loss,
        "normalized_style": normalized_style,
        "normalized_content": normalized_content,
        "normalized_boundary": 1.0,
        "total_loss": image_loss + lambda_mask * mask_hat,
        "L_opt": image_loss + lambda_mask * mask_hat,
        "mask_hat": mask_hat,
        "lambda_mask": lambda_mask,
        "weighted_mask_loss": lambda_mask * mask_hat,
        "melt_guard": 0.0,
        "fired_count": 1,
        "blocked_count": 0,
        "maximum_opportunities": 1,
        "melt_x_extent_um": 5.0,
        "melt_depth_um": 5.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
        "gradient": gradient,
        "gradient_runtime_seconds": None if gradient is None else 1.0,
        "image_gradient": gradient,
        "mask_gradient": gradient,
        "guard_gradient": gradient,
    }


def test_51_states_50_gradients_and_u50_pure_hard():
    best_image = {"image_loss": 2.0, "update": 0}
    best_boundary = {"normalized_boundary": 1.0, "update": 0}
    previous_q = np.zeros(2)
    rows = []
    for update in range(51):
        gradient = None if update == 50 else np.asarray((1.0, -1.0))
        record = _record(update, gradient)
        rows.append(
            scheduled_history_row(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=record["q"] - previous_q,
                segment_start=0,
                morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
            )
        )
        previous_q = record["q"]

    validate_complete_history(rows, n_updates=50, segment_start=0)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50
    np.testing.assert_allclose(rows[0]["vgg_loss"], 2.0)
    assert rows[0]["vgg_gradient_norm"] != ""
    for field in (
        "gradient_norm",
        "image_gradient_norm",
        "vgg_gradient_norm",
        "mask_gradient_norm",
        "weighted_mask_gradient_norm",
        "guard_gradient_norm",
    ):
        assert rows[-1][field] == ""


def test_wrapper_fixes_fresh_scientific_contract(monkeypatch):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(f"{module}.run", fake)

    assert runner.run("out", "input.tesr") == {"complete": True}
    _, _, _, settings = calls[0]
    assert settings["n_updates"] == 50
    assert settings["resume_from"] is None
    assert settings["mask_schedule"] == (25, 40, 0.5)
    assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
    assert settings["morphology_label"] == "VGG"
    assert settings["boundary_monitor_figure"] is True
    assert settings["morphology_anchor_update"] == 25
    assert settings["snapshot_updates"] == ()
