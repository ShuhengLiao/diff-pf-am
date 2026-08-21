import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_beta10_50step_5um as beta10_runner,
    run_hard_v2_vgg_spatial_induction_lr01_20step_5um as lr01_runner,
    run_hard_v2_vgg_spatial_induction_lr01_100step_5um as lr01_100_runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    BOUNDARY_BETA,
    CAPACITY,
    GRADIENT_RELEVANCE_TOLERANCE,
    INITIAL_PROCESS,
    LEARNING_RATE,
    N_UPDATES,
    TARGET_PROCESS,
    endpoint_image_gate,
    gradient_behavior,
    history_row,
    missing_snapshot_updates,
    normalize_snapshot_updates,
    normalized_image_components,
    process_from_q,
    update_best,
    validate_complete_history,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    _save_morphology_fields_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_snapshot_export_5um import (
    selected_updates,
)
from src.pf.vgg_design import vgg_bridge


def _record(*, image=2.0, boundary=1.0, guard=0.0, gradient=(0.2, -0.1)):
    return {
        "q": np.zeros(2),
        "process": np.asarray(INITIAL_PROCESS),
        "total_loss": image + guard,
        "image_loss": image,
        "normalized_style": 1.0,
        "normalized_content": 1.0,
        "normalized_boundary": boundary,
        "melt_guard": guard,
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


def test_frozen_configuration_and_process_mapping():
    assert INITIAL_PROCESS == (190.0, 700.0)
    assert TARGET_PROCESS == (310.0, 300.0)
    assert CAPACITY == 16
    assert N_UPDATES == 50
    assert BOUNDARY_BETA == 100.0
    np.testing.assert_allclose(process_from_q(jnp.zeros(2)), INITIAL_PROCESS)
    np.testing.assert_allclose(
        process_from_q(jnp.log(jnp.asarray((2.0, 0.5)))),
        (380.0, 350.0),
        rtol=1.0e-6,
    )


def test_normalized_image_loss_has_initial_two_and_target_zero():
    scales = (4.0, 8.0, 2.0)
    initial = normalized_image_components(4.0, 8.0, 2.0, scales)
    target = normalized_image_components(0.0, 0.0, 0.0, scales)
    assert initial == {
        "normalized_style": 1.0,
        "normalized_content": 1.0,
        "normalized_boundary": 1.0,
        "image_loss": 2.0,
    }
    assert target["image_loss"] == 0.0


def test_endpoint_gate_does_not_accept_target_guard_as_an_input():
    checks = endpoint_image_gate(2.0, 0.0, (1.0, 2.0, 3.0), 0.0)
    assert all(checks.values())
    assert "target_guard_zero" not in checks


def test_scientific_and_boundary_best_are_guard_zero_and_independent():
    first = _record(image=2.0, boundary=1.0)
    best_image, refreshed = update_best(None, first, 0, key="image_loss")
    assert refreshed
    best_boundary, refreshed = update_best(
        None, first, 0, key="normalized_boundary"
    )
    assert refreshed
    boundary_only = _record(image=2.1, boundary=0.7)
    unchanged, refreshed = update_best(
        best_image, boundary_only, 1, key="image_loss"
    )
    assert not refreshed and unchanged == best_image
    best_boundary, refreshed = update_best(
        best_boundary, boundary_only, 1, key="normalized_boundary"
    )
    assert refreshed and best_boundary["update"] == 1
    cheating = _record(image=0.1, boundary=0.1, guard=1.0)
    unchanged, refreshed = update_best(
        best_image, cheating, 2, key="image_loss"
    )
    assert not refreshed and unchanged == best_image


def test_50_updates_make_51_states_with_empty_final_gradient():
    record = _record()
    best_image, _ = update_best(None, record, 0, key="image_loss")
    best_boundary, _ = update_best(
        None, record, 0, key="normalized_boundary"
    )
    rows = [
        history_row(index, record, best_image, best_boundary)
        for index in range(N_UPDATES)
    ]
    rows.append(
        history_row(
            N_UPDATES,
            _record(gradient=None),
            best_image,
            best_boundary,
        )
    )
    validate_complete_history(rows)
    assert len(rows) == 51
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""
    assert rows[-1]["qP_plus_qv"] == 0.0
    assert rows[-1]["delta_qP"] == 0.0
    assert rows[-1]["delta_qv"] == 0.0


def test_lr01_runner_fixes_twenty_updates_and_preserves_old_defaults(monkeypatch):
    assert N_UPDATES == 50
    assert LEARNING_RATE == 0.00625
    assert lr01_runner.N_UPDATES == 20
    assert lr01_runner.LEARNING_RATE == 0.1

    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    monkeypatch.setattr(lr01_runner, "run_spatial_induction", fake)
    result = lr01_runner.run("out", "input.tesr", n_steps=2)
    assert result == {"complete": True}
    assert calls == [
        (
            "out",
            "input.tesr",
            2,
            {
                "n_updates": 20,
                "learning_rate": 0.1,
                "artifact_prefix": "vgg_spatial_induction_lr01_5um",
                "task_name": lr01_runner.TASK_NAME,
            },
        )
    ]


def test_lr01_twenty_updates_make_twenty_one_states():
    record = _record()
    best_image, _ = update_best(None, record, 0, key="image_loss")
    best_boundary, _ = update_best(
        None, record, 0, key="normalized_boundary"
    )
    rows = [
        history_row(index, record, best_image, best_boundary)
        for index in range(lr01_runner.N_UPDATES)
    ]
    rows.append(
        history_row(
            lr01_runner.N_UPDATES,
            _record(gradient=None),
            best_image,
            best_boundary,
        )
    )
    validate_complete_history(rows, n_updates=lr01_runner.N_UPDATES)
    assert len(rows) == 21
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""


def test_lr01_100_runner_fixes_configuration_and_snapshots(monkeypatch):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module_name = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(f"{module_name}.run", fake)
    result = lr01_100_runner.run("out", "input.tesr", n_steps=2)
    assert result == {"complete": True}
    assert calls == [
        (
            "out",
            "input.tesr",
            2,
            {
                "n_updates": 100,
                "learning_rate": 0.1,
                "artifact_prefix": "vgg_spatial_induction_lr01_5um",
                "task_name": lr01_100_runner.TASK_NAME,
                "snapshot_updates": (0, 20, 50, 100),
            },
        )
    ]


def test_lr01_100_updates_make_101_states():
    record = _record()
    best_image, _ = update_best(None, record, 0, key="image_loss")
    best_boundary, _ = update_best(
        None, record, 0, key="normalized_boundary"
    )
    rows = [
        history_row(index, record, best_image, best_boundary)
        for index in range(lr01_100_runner.N_UPDATES)
    ]
    rows.append(
        history_row(
            lr01_100_runner.N_UPDATES,
            _record(gradient=None),
            best_image,
            best_boundary,
        )
    )
    validate_complete_history(rows, n_updates=lr01_100_runner.N_UPDATES)
    assert len(rows) == 101
    assert rows[-1]["gradient_norm"] == ""
    assert rows[-1]["gradient_runtime_seconds"] == ""


def test_beta10_runner_fixes_only_requested_experiment_settings(monkeypatch):
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module_name = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(f"{module_name}.run", fake)
    result = beta10_runner.run("out", "input.tesr", n_steps=2)
    assert result == {"complete": True}
    assert calls == [
        (
            "out",
            "input.tesr",
            2,
            {
                "n_updates": 50,
                "learning_rate": 0.1,
                "artifact_prefix": "vgg_spatial_induction_beta10_lr01_5um",
                "task_name": beta10_runner.TASK_NAME,
                "snapshot_updates": (0, 10, 20, 30, 40, 50),
                "boundary_beta": 10.0,
                "expected_normalizers": beta10_runner.EXPECTED_NORMALIZERS,
                "expected_q0_gradient": beta10_runner.EXPECTED_Q0_GRADIENT,
            },
        )
    ]
    np.testing.assert_allclose(
        beta10_runner.EXPECTED_NORMALIZERS,
        (3.373704671859741, 12.210241317749023, 0.1514369457511844),
    )
    np.testing.assert_allclose(
        beta10_runner.EXPECTED_Q0_GRADIENT,
        (-1.1464251279830933, 3.6544408798217773),
    )


def test_snapshot_updates_are_sorted_deduplicated_and_bounded():
    assert normalize_snapshot_updates(
        (100, 20, 50, 20, 0), n_updates=100
    ) == (0, 20, 50, 100)
    with np.testing.assert_raises(ValueError):
        normalize_snapshot_updates((101,), n_updates=100)
    assert missing_snapshot_updates(
        (0, 20, 50, 100), {0: "initial", 20: "best", 100: "final"}
    ) == (50,)


def test_gradient_behavior_reports_exact_zero_intervals_and_reappearances():
    rows = [
        {
            "update": 0,
            "gradient_norm": 2.0,
            "gradient_qP": 1.0,
            "gradient_qv": -1.0,
            "power_W": 190.0,
            "velocity_mm_per_s": 700.0,
        },
        {
            "update": 1,
            "gradient_norm": 0.0,
            "gradient_qP": 0.0,
            "gradient_qv": 0.0,
            "power_W": 210.0,
            "velocity_mm_per_s": 630.0,
        },
        {
            "update": 2,
            "gradient_norm": 0.0,
            "gradient_qP": 0.0,
            "gradient_qv": 0.0,
            "power_W": 225.0,
            "velocity_mm_per_s": 590.0,
        },
        {
            "update": 3,
            "gradient_norm": 1.0e-12,
            "gradient_qP": 0.6e-12,
            "gradient_qv": -0.8e-12,
            "power_W": 236.0,
            "velocity_mm_per_s": 562.0,
        },
        {
            "update": 4,
            "gradient_norm": "",
            "gradient_qP": "",
            "gradient_qv": "",
            "power_W": 240.0,
            "velocity_mm_per_s": 550.0,
        },
    ]
    behavior = gradient_behavior(rows)
    assert behavior["first_exact_zero_update"] == 1
    assert behavior["exact_zero_intervals"] == [[1, 2]]
    assert behavior["nonzero_reappearances_after_first_zero"] == [
        {
            "update": 3,
            "gradient_norm": 1.0e-12,
            "gradient_qP": 0.6e-12,
            "gradient_qv": -0.8e-12,
            "power_W": 236.0,
            "velocity_mm_per_s": 562.0,
        }
    ]
    assert behavior["relevance_tolerance"] == GRADIENT_RELEVANCE_TOLERANCE
    assert behavior["relevant_gradient_updates"] == [0]
    assert behavior["irrelevant_gradient_intervals"] == [[1, 3]]
    assert behavior["last_ten_gradient_range"]["relevant_count"] == 1


def test_snapshot_selection_adds_scientific_best_once():
    rows = [
        {"update": str(update), "image_loss": str(2.0 - 0.01 * update), "melt_guard": "0"}
        for update in range(101)
    ]
    rows[53]["image_loss"] = "0.5"
    assert selected_updates(rows) == (0, 20, 50, 53, 100)


def test_morphology_figure_supports_five_panels(tmp_path):
    fields = {
        "orientation_rgb": np.ones((2, 4, 3), dtype=np.float32),
        "boundary_rgba": np.zeros((2, 4, 4), dtype=np.float32),
        "melted_xz": np.ones((2, 4), dtype=bool),
    }
    panels = tuple(
        (f"State {index}", (190.0 + index, 700.0 - index), fields)
        for index in range(5)
    )
    path = tmp_path / "five-panels.png"
    _save_morphology_fields_figure(path, panels)
    assert path.is_file() and path.stat().st_size > 0
    assert not plt.get_fignums()


def test_weighted_vgg_custom_vjp_uses_fixed_boundary_gradient(monkeypatch):
    expected_gradient = jnp.full((1, 2, 3), 0.25, dtype=jnp.float32)

    def fake(boundaries, weights):
        del weights
        return (
            jnp.asarray(3.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(2.0, dtype=jnp.float32),
            expected_gradient,
        )

    monkeypatch.setattr(vgg_bridge, "_jax_weighted_loss_aux_grad", fake)
    boundary = jnp.zeros((1, 2, 3), dtype=jnp.float32)
    weights = jnp.asarray((0.5, 0.25), dtype=jnp.float32)
    (loss, monitors), pullback = jax.vjp(
        vgg_bridge.weighted_vgg_loss_with_aux, boundary, weights
    )
    gradient_boundary, gradient_weights = pullback(
        (jnp.asarray(2.0), (jnp.asarray(0.0), jnp.asarray(0.0)))
    )
    assert float(loss) == 3.0
    assert tuple(float(value) for value in monitors) == (1.0, 2.0)
    np.testing.assert_allclose(gradient_boundary, 2.0 * expected_gradient)
    np.testing.assert_array_equal(gradient_weights, np.zeros(2, dtype=np.float32))


def test_weighted_host_adapter_keeps_legacy_default_separate(monkeypatch):
    calls = []

    def fake(boundaries, need_grad, **weights):
        calls.append((boundaries, need_grad, weights))
        return {"total": 0.0, "style": 0.0, "content": 0.0, "gradient": None}

    monkeypatch.setattr(vgg_bridge, "_torch_components_and_grad", fake)
    image = np.zeros((1, 2, 3), dtype=np.float32)
    vgg_bridge.loss_and_grad_np(image)
    vgg_bridge.weighted_loss_and_grad_np(image, (2.0, 3.0))
    assert calls[0][2] == {}
    assert calls[1][2] == {"style_weight": 2.0, "content_weight": 3.0}
