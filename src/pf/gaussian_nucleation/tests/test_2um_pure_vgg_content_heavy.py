"""Focused contracts for Stage V2-5A 2 um pure-VGG induction."""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_pure_vgg_content_heavy_50step_2um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    _save_pure_vgg_loss_figure,
    _save_pure_vgg_monitor_figure,
    compose_monitor_only_loss,
    normalized_image_components,
    validate_complete_history,
)


def test_content_heavy_objective_and_monitor_exclusion():
    normalizers = (3.0, 12.0, 0.15)
    initial = normalized_image_components(
        3.0,
        12.0,
        0.15,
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
    changed_boundary = normalized_image_components(
        3.0,
        12.0,
        15.0,
        normalizers,
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    )
    np.testing.assert_allclose(initial["image_loss"], 2.0)
    np.testing.assert_allclose(target["image_loss"], 0.0)
    np.testing.assert_allclose(changed_boundary["image_loss"], 2.0)

    mask_derivative = jax.grad(
        lambda mask: compose_monitor_only_loss(
            jnp.asarray(2.0), jnp.asarray(0.0), mask
        )[0]
    )(jnp.asarray(1.0))
    np.testing.assert_allclose(mask_derivative, 0.0)


def test_wrapper_freezes_native_2um_fresh_contract(monkeypatch):
    problem = {"shape_zyx": runner.SHAPE_ZYX}
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(runner, "_build_problem", lambda: problem)
    monkeypatch.setattr(f"{module}.run", fake)

    assert runner.run("out") == {"complete": True}
    _, tesr_path, n_steps, settings = calls[0]
    assert tesr_path is None
    assert n_steps == 14167
    assert settings["prepared_problem"] is problem
    assert settings["prepared_target_problem"] is None
    assert settings["n_updates"] == 50
    assert settings["learning_rate"] == 0.1
    assert settings["boundary_beta"] == 10.0
    assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
    assert settings["monitor_mask_only"] is True
    assert settings["pure_vgg_outputs"] is True
    assert settings["resume_from"] is None
    assert settings["resolution"] == "2um"
    assert settings["expected_shape"] == (50, 100, 260)
    assert settings["expected_spacing_um"] == 2.0
    assert settings["remat_mode"] == "three_level"
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["snapshot_updates"] == ()


def test_wrapper_cli_is_fresh_only(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--output-dir", "out"])
    arguments = runner._parse_args()
    assert str(arguments.output_dir) == "out"
    assert arguments.sanity_only is False
    assert not hasattr(arguments, "resume_from")
    assert not hasattr(arguments, "tesr")


def _history_rows():
    rows = []
    for update in range(51):
        gradient = "" if update == 50 else float(1.0 / (update + 1))
        loss = 2.0 - 0.02 * update
        rows.append(
            {
                "update": update,
                "qP": 0.001 * update,
                "qv": -0.001 * update,
                "delta_qP": 0.0 if update == 0 else 0.001,
                "delta_qv": 0.0 if update == 0 else -0.001,
                "qP_plus_qv": 0.0,
                "gradient_qP": "" if update == 50 else gradient,
                "gradient_qv": "" if update == 50 else -gradient,
                "gradient_norm": "" if update == 50 else np.sqrt(2.0) * gradient,
                "gradient_runtime_seconds": "" if update == 50 else 1.0,
                "normalized_style": 1.0 - 0.01 * update,
                "normalized_content": 1.0 - 0.01 * update,
                "image_loss": loss,
                "best_image_loss_so_far": loss,
                "normalized_boundary": 1.0 - 0.008 * update,
                "mask_hat": 1.0 - 0.015 * update,
            }
        )
    return rows


def test_51_states_50_gradients_u50_pure_hard_and_three_figures(tmp_path):
    rows = _history_rows()
    validate_complete_history(rows, n_updates=50, segment_start=0)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50

    loss_path = tmp_path / "loss.png"
    monitor_path = tmp_path / "monitors.png"
    _save_pure_vgg_loss_figure(loss_path, rows)
    _save_pure_vgg_monitor_figure(monitor_path, rows)
    assert loss_path.is_file() and loss_path.stat().st_size > 0
    assert monitor_path.is_file() and monitor_path.stat().st_size > 0
