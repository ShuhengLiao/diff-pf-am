"""Small contracts for the fixed Stage V2-4S late-mask schedule."""

from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_late_melt_mask_100step_5um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _save_schedule_gradient_figure,
    _save_schedule_loss_figure,
    compose_scheduled_gradient,
    linear_hold_mask_weight,
    normalized_mask_mse,
    scheduled_history_row,
    stitch_schedule_history,
    update_best,
    update_scalar_best,
    validate_complete_history,
)


def test_fixed_schedule_values():
    assert linear_hold_mask_weight(50) == 0.0
    np.testing.assert_allclose(linear_hold_mask_weight(51), 0.5 / 30.0)
    np.testing.assert_allclose(linear_hold_mask_weight(79), 0.5 * 29.0 / 30.0)
    assert linear_hold_mask_weight(80) == 0.5
    assert linear_hold_mask_weight(100) == 0.5


def test_mask_endpoints_and_gradient_closure():
    initial = np.ones((3, 4), dtype=np.float32)
    target = np.zeros((3, 4), dtype=np.float32)
    scale = float(np.mean((initial - target) ** 2))
    np.testing.assert_allclose(normalized_mask_mse(initial, target, scale), 1.0)
    np.testing.assert_allclose(normalized_mask_mse(target, target, scale), 0.0)
    image = np.asarray((2.0, -1.0), dtype=np.float32)
    mask = np.asarray((-4.0, 6.0), dtype=np.float32)
    guard = np.asarray((0.25, 0.5), dtype=np.float32)
    np.testing.assert_allclose(
        compose_scheduled_gradient(image, mask, guard, 0.25),
        image + 0.25 * mask + guard,
    )


def _diagnostic_record(image, total, mask, update, guard=0.0):
    return {
        "q": np.asarray((0.01 * update, -0.01 * update)),
        "process": np.asarray((200.0 + update, 500.0 - update)),
        "software_valid": True,
        "melt_guard": guard,
        "L_opt": total,
        "image_loss": image,
        "mask_hat": mask,
        "lambda_mask": linear_hold_mask_weight(update),
        "normalized_style": 0.5,
        "normalized_content": 0.5,
        "normalized_boundary": 0.5,
        "total_loss": image + guard,
        "fired_count": 1,
        "blocked_count": 0,
        "maximum_opportunities": 1,
        "melt_x_extent_um": 10.0,
        "melt_depth_um": 5.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
    }


def test_diagnostic_best_does_not_replace_scientific_best():
    scientific = _diagnostic_record(1.0, 1.2, 0.4, 60)
    lower_total = _diagnostic_record(1.1, 0.9, 0.1, 70)
    best_image, _ = update_best(None, scientific, 60, key="image_loss")
    best_image, refreshed = update_best(
        best_image, lower_total, 70, key="image_loss"
    )
    best_opt, _ = update_scalar_best(None, scientific, 60, key="L_opt")
    best_opt, _ = update_scalar_best(best_opt, lower_total, 70, key="L_opt")
    best_mask, _ = update_scalar_best(None, scientific, 60, key="mask_hat")
    best_mask, _ = update_scalar_best(best_mask, lower_total, 70, key="mask_hat")
    assert best_opt["update"] == 70
    assert best_mask["update"] == 70
    assert not refreshed
    assert best_image["update"] == 60


def _prefix_row(update):
    return {
        "update": str(update),
        "global_update": str(update),
        "segment_update": str(update),
        "qP": str(0.001 * update),
        "qv": str(-0.001 * update),
        "qP_plus_qv": "0.0",
        "power_W": str(190.0 + update),
        "velocity_mm_per_s": str(700.0 - update),
        "total_loss": str(2.0 - 0.01 * update),
        "image_loss": str(2.0 - 0.01 * update),
        "normalized_style": "1.0",
        "normalized_content": "1.0",
        "normalized_boundary": "1.0",
        "melt_guard": "0.0",
        "gradient_qP": "" if update == 50 else "1.0",
        "gradient_qv": "" if update == 50 else "-1.0",
        "gradient_norm": "" if update == 50 else str(np.sqrt(2.0)),
        "fired_count": "1",
        "blocked_count": "0",
        "maximum_opportunities": "1",
        "melt_x_extent_um": "10.0",
        "melt_depth_um": "5.0",
        "touches_x_boundary": "False",
        "touches_bottom": "False",
        "best_image_loss_so_far": str(2.0 - 0.01 * update),
        "best_image_update_so_far": str(update),
    }


def test_stitched_history_has_exact_update_semantics():
    prefix = [_prefix_row(update) for update in range(51)]
    segment = [{"update": update} for update in range(50, 101)]
    stitched = stitch_schedule_history(prefix, np.linspace(1.0, 0.5, 50), segment)
    assert len(stitched) == 101
    assert [int(row["update"]) for row in stitched] == list(range(101))
    assert stitched[49]["mask_gradient_norm"] == ""
    assert stitched[49]["weighted_mask_gradient_norm"] == 0.0
    assert stitched[50] is not prefix[50]


def test_segment_has_50_gradients_and_pure_hard_u100():
    best_image = {
        "image_loss": 1.0,
        "update": 50,
    }
    best_boundary = {
        "normalized_boundary": 0.5,
        "update": 50,
    }
    rows = []
    previous_q = np.asarray((0.0, 0.0))
    for update in range(50, 101):
        q = np.asarray((0.001 * update, -0.001 * update))
        gradient = None if update == 100 else np.asarray((1.0, -1.0))
        record = {
            **_diagnostic_record(1.0, 1.2, 0.4, update),
            "q": q,
            "gradient": gradient,
            "gradient_runtime_seconds": None if gradient is None else 1.0,
            "image_gradient": gradient,
            "mask_gradient": gradient,
            "weighted_mask_loss": linear_hold_mask_weight(update) * 0.4,
        }
        rows.append(
            scheduled_history_row(
                update,
                record,
                best_image,
                best_boundary,
                delta_q=q - previous_q,
                segment_start=50,
            )
        )
        previous_q = q
    validate_complete_history(rows, n_updates=100, segment_start=50)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50
    assert rows[-1]["image_gradient_norm"] == ""
    assert rows[-1]["mask_gradient_norm"] == ""


def test_schedule_wrapper_fixes_scientific_contract(monkeypatch):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(f"{module}.run", fake)
    result = runner.run("out", "input.tesr", "u50.npz", "prefix.csv")
    assert result == {"complete": True}
    settings = calls[0][3]
    assert settings["n_updates"] == 100
    assert settings["mask_schedule"] == (50, 80, 0.5)
    assert settings["resume_from"] == "u50.npz"
    assert settings["prefix_history_path"] == "prefix.csv"
    assert settings["snapshot_updates"] == ()


def test_two_quantitative_png_paths_render(tmp_path):
    rows = []
    best = 2.0
    for update in range(101):
        image = 2.0 - 0.005 * update
        best = min(best, image)
        has_gradient = update < 100
        rows.append(
            {
                "update": update,
                "image_loss": image,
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
    loss = Path(tmp_path) / "loss.png"
    gradient = Path(tmp_path) / "gradient.png"
    _save_schedule_loss_figure(loss, rows)
    _save_schedule_gradient_figure(gradient, rows)
    assert loss.stat().st_size > 0
    assert gradient.stat().st_size > 0
