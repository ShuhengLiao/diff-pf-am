"""Focused contracts for the fixed-rectangle 2 um pure-VGG optimization."""

import sys
import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    render_cross_init_morphology_forward_states as retained_renderer,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_50step_5um as common,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_pure_vgg_content_heavy_50step_2um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
    _save_cross_init_forward_states,
    _save_fixed_rectangle_trajectory_figure,
    compose_monitor_only_loss,
    endpoint_image_gate,
    fixed_rectangle_observation,
    normalized_image_components,
    update_best,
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
    configured = []
    monkeypatch.setattr(
        runner, "_configure_global_fp32", lambda: configured.append(True)
    )
    monkeypatch.setattr(runner, "_build_problem", lambda: problem)
    monkeypatch.setattr(f"{module}.run", fake)

    assert runner.run("out") == {"complete": True}
    assert configured == [True]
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
    assert settings["remat_mode"] == "two_level"
    assert settings["remat_chunk_steps"] == 320
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["snapshot_updates"] == ()
    assert settings["vgg_vertical_flip"] is True
    assert settings["fixed_observation_bbox"] == (0, 50, 4, 253)
    assert settings["melt_guard_in_objective"] is False
    assert settings["artifact_prefix"] == (
        "fixed_rectangle_roi_pure_vgg_beta10_2um"
    )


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
                "power_W": 190.0 + update,
                "velocity_mm_per_s": 700.0 - update,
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


def test_fixed_rectangle_support_and_physical_range():
    support, bbox, physical = fixed_rectangle_observation(
        (50, 100, 260), (0, 50, 4, 253), 2.0
    )
    assert bbox == (0, 50, 4, 253)
    assert support.shape == (50, 260)
    assert np.count_nonzero(support) == 12450
    assert np.all(support[:, 4:253])
    assert not np.any(support[:, :4])
    assert not np.any(support[:, 253:])
    assert physical == {"x_um": (8.0, 506.0), "z_um": (0.0, 100.0)}
    _, _, tuple_physical = fixed_rectangle_observation(
        (50, 100, 260), (0, 50, 4, 253), (2.0, 2.0, 2.0)
    )
    assert tuple_physical == physical


def test_common_runner_keeps_5um_defaults():
    parameters = inspect.signature(common.run).parameters
    assert parameters["fixed_observation_bbox"].default is None
    assert parameters["melt_guard_in_objective"].default is True
    assert parameters["vgg_vertical_flip"].default is False


def test_guard_is_excluded_from_gate_and_best_selection():
    image_gradient, guard_gradient, mask_gradient = jax.grad(
        lambda image, guard, mask: compose_monitor_only_loss(
            image,
            guard,
            mask,
            melt_guard_in_objective=False,
        )[0],
        argnums=(0, 1, 2),
    )(jnp.asarray(2.0), jnp.asarray(7.0), jnp.asarray(1.0))
    np.testing.assert_array_equal(
        np.asarray((image_gradient, guard_gradient, mask_gradient)),
        np.asarray((1.0, 0.0, 0.0)),
    )
    checks = endpoint_image_gate(
        2.0,
        0.0,
        (1.0, 1.0, 1.0),
        7.0,
        melt_guard_in_objective=False,
    )
    assert all(checks.values())
    assert "initial_guard_zero" not in checks
    record = {
        "software_valid": True,
        "image_loss": 0.5,
        "normalized_boundary": 0.7,
        "melt_guard": 7.0,
        "q": np.zeros(2),
        "process": np.asarray((190.0, 700.0)),
        "normalized_style": 0.4,
        "normalized_content": 0.2,
        "total_loss": 0.5,
        "fired_count": 1,
        "blocked_count": 2,
        "maximum_opportunities": 3,
        "melt_x_extent_um": 4.0,
        "melt_depth_um": 6.0,
        "touches_x_boundary": False,
        "touches_bottom": False,
    }
    best, refreshed = update_best(
        None,
        record,
        3,
        key="image_loss",
        require_guard_zero=False,
    )
    assert refreshed and best["update"] == 3


def test_51_states_50_gradients_and_two_requested_figures(tmp_path):
    rows = _history_rows()
    validate_complete_history(rows, n_updates=50, segment_start=0)
    assert len(rows) == 51
    assert sum(row["gradient_norm"] != "" for row in rows) == 50

    trajectory_path = tmp_path / "trajectory.png"
    _save_fixed_rectangle_trajectory_figure(trajectory_path, rows)

    shape = (2, 1, 3)
    eta = np.zeros((np.prod(shape), 2), dtype=np.float32)
    eta[:, 0] = 1.0
    result = {
        "eta": eta,
        "maximum_temperature": np.full(
            np.prod(shape), 1800.0, dtype=np.float32
        ),
    }
    panels = tuple(
        (label, process, result)
        for label, process in (
            ("Initial u0", (190.0, 700.0)),
            ("Scientific Best u3", (210.0, 650.0)),
            ("Final u50", (230.0, 600.0)),
            ("Target", (310.0, 300.0)),
        )
    )
    problem = {
        "shape_zyx": shape,
        "xz_index": 0,
        "config": SimpleNamespace(
            spacing=(0.002, 0.002, 0.002),
            nucleation=SimpleNamespace(liquidus_temperature=1700.0),
        ),
    }
    archive_path = tmp_path / "forward_states.npz"
    morphology_path = tmp_path / "morphology.png"
    _save_cross_init_forward_states(
        archive_path,
        problem,
        panels,
        np.asarray(((0.2, 0.4, 0.8), (0.8, 0.4, 0.2))),
        state_roles=("initial", "best", "final", "target"),
    )
    retained_renderer.render(
        archive_path,
        morphology_path,
        panels=("initial", "best", "final", "target"),
    )
    assert trajectory_path.stat().st_size > 0
    assert morphology_path.stat().st_size > 0
