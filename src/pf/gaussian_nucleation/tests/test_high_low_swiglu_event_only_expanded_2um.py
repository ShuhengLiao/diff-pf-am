import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um as production
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as expanded,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    _atomic_csv,
    _csv_fields_for_controller,
    _record,
)


def test_expanded_adapter_preserves_production_kaiming_raw_output():
    production_parameters = production.initialize_mlp_parameters()
    expanded_parameters = expanded.initialize_mlp_parameters()
    for left, right in zip(
        jax.tree_util.tree_leaves(production_parameters),
        jax.tree_util.tree_leaves(expanded_parameters),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right))

    tau = expanded.normalized_time_grid(134, midpoint=True)
    production_raw = np.asarray(
        production.apply_mlp(production_parameters["P"], tau)
    )
    expanded_raw = np.asarray(expanded.apply_mlp(expanded_parameters["P"], tau))
    np.testing.assert_allclose(expanded_raw, production_raw)
    expected = 500.0 * (np.tanh(production_raw) + 1.0)
    actual = np.asarray(expanded.active_power_schedule(expanded_parameters, tau))
    np.testing.assert_allclose(actual, expected, rtol=2.0e-6, atol=2.0e-5)
    assert float(np.min(actual)) >= 0.0
    assert float(np.max(actual)) <= 1000.0

    gradient = jax.grad(
        lambda parameters: jnp.sum(expanded.active_power_schedule(parameters, tau))
    )(expanded_parameters)
    assert all(
        np.all(np.isfinite(np.asarray(leaf)))
        for leaf in jax.tree_util.tree_leaves(gradient)
    )


def _write_target(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    power = np.concatenate(
        (
            np.full(67, 500.0, dtype=np.float32),
            np.full(67, 100.0, dtype=np.float32),
        )
    )
    np.savez_compressed(
        path,
        target_seed=np.asarray(1, dtype=np.int32),
        target_P_active=power,
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        high_power_W=np.asarray(500.0, dtype=np.float32),
        low_power_W=np.asarray(100.0, dtype=np.float32),
        S0=np.asarray(1.3877042531967163, dtype=np.float64),
        C0=np.asarray(15.45239543914795, dtype=np.float64),
    )


def test_preflight_and_runner_freeze_expanded_event_only_contract(
    monkeypatch, tmp_path
):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_high_low_kaiming_swiglu_event_only_0_1000_lr01_10step_2um as runner,
    )

    target = tmp_path / "target.npz"
    _write_target(target)
    payload = runner.preflight(tmp_path / "seed2.tesr", target, expanded)
    assert payload["candidate_seed"] == 2
    assert payload["controller_bounds_W"] == [0.0, 1000.0]
    assert 552.0 < payload["u0"]["P_mean"] < 555.0

    captured = {}
    monkeypatch.setattr(common, "configure_global_fp32", lambda: None)
    monkeypatch.setattr(runner, "preflight", lambda *args: None)
    monkeypatch.setattr(
        runner,
        "parse_args",
        lambda _: SimpleNamespace(
            initial_tesr=tmp_path / "seed2.tesr",
            target_archive=target,
            output_dir=tmp_path / "output",
        ),
    )
    monkeypatch.setattr(
        common,
        "run",
        lambda *args, **kwargs: captured.update(args=args, kwargs=kwargs),
    )
    runner.main()
    assert common.N_UPDATES == 10
    assert captured["kwargs"]["target_archive"] == target
    assert captured["kwargs"]["controller_module"] is expanded
    assert captured["kwargs"]["learning_rate"] == 0.1
    assert captured["kwargs"]["backward_kind"] == "time_only"
    assert captured["kwargs"]["remat_mode"] == "three_level"
    assert captured["kwargs"]["remat_inner_steps"] == 32
    assert captured["kwargs"]["remat_chunks_per_block"] == 64


def test_record_uses_exact_front_and_back_active_halves(monkeypatch):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )

    monkeypatch.setattr(
        common,
        "_melt_metrics",
        lambda *args: {
            "melt_x_extent_um": 1.0,
            "melt_depth_um": 1.0,
            "melt_cell_count_xz": 1,
            "touches_x_boundary": False,
            "touches_bottom": False,
        },
    )
    power = np.concatenate((np.full(67, 500.0), np.full(67, 100.0)))
    row = _record(
        0,
        1.0,
        {
            "style_loss": 1.0,
            "content_loss": 1.0,
            "boundary_mse": 1.0,
            "fired": np.asarray((True, False)),
            "blocked": np.asarray((False, True)),
            "maximum_opportunities": 1,
            "finite": True,
            "overflow_count": 0,
            "invalid_time_count": 0,
            "ordering_error_count": 0,
        },
        None,
        None,
        (np.ones((2, 2)), 0.0, 0.0),
        {"P_active": power},
        np.asarray((1.0, 1.0, 1.0)),
        (2.0, 2.0, 2.0),
        1723.0,
        expanded,
    )
    assert row["P_front_mean"] == 500.0
    assert row["P_back_mean"] == 100.0
    assert row["P_front_minus_back"] == 400.0
    assert row["state_wall_seconds"] == ""


def test_edge_centered_morphology_crop_uses_doubled_grid_indices():
    from src.pf.tasks.stochastic_gradient import (
        plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um as plotter,
    )

    rgb = np.arange(4 * 5 * 3, dtype=np.float32).reshape((4, 5, 3))
    boundary = np.zeros((9, 11, 4), dtype=np.float32)
    boundary[2, 2, 3] = 1.0
    boundary[8, 10, 3] = 0.5
    melted = np.arange(4 * 5).reshape((4, 5)) % 2 == 0
    bbox = (1, 4, 1, 5)
    cropped = plotter._crop_morphology_fields(
        {
            "orientation_rgb": rgb,
            "boundary_rgba": boundary,
            "melted_xz": melted,
        },
        bbox,
    )
    np.testing.assert_array_equal(cropped["orientation_rgb"], rgb[1:4, 1:5])
    np.testing.assert_array_equal(
        cropped["boundary_rgba"], boundary[2:9, 2:11]
    )
    np.testing.assert_array_equal(cropped["melted_xz"], melted[1:4, 1:5])
    assert cropped["orientation_rgb"].shape == (3, 4, 3)
    assert cropped["boundary_rgba"].shape == (7, 9, 4)
    assert cropped["boundary_rgba"][0, 0, 3] == 1.0
    assert cropped["boundary_rgba"][-1, -1, 3] == 0.5


def test_expanded_offline_plotter_smoke(monkeypatch, tmp_path):
    from src.pf.tasks.stochastic_gradient import (
        plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um as plotter,
    )

    output = tmp_path / "run"
    reports = output / "reports"
    numpy_dir = output / "numpy"
    reports.mkdir(parents=True)
    numpy_dir.mkdir(parents=True)
    fields = _csv_fields_for_controller(expanded)
    rows = []
    for update in range(11):
        row = {name: "" for name in fields}
        row.update(
            {
                "update": update,
                "L_VGG": 2.0 - 0.05 * min(update, 4),
                "P_front_mean": 550.0 - 5.0 * update,
                "P_back_mean": 550.0 - 15.0 * update,
                "P_front_minus_back": 10.0 * update,
                "controller_gradient_norm": 1.0 + update if update < 10 else "",
                "gradient_runtime_seconds": 2.0 if update < 10 else "",
                "state_wall_seconds": 2.5,
                "software_valid": True,
            }
        )
        rows.append(row)
    _atomic_csv(reports / "trajectory.csv", rows, fieldnames=fields)
    (reports / "summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "software_valid": True,
                "history_row_count": 11,
                "best_update": 4,
                "configuration": {
                    "fixed_bbox_z0_z1_x0_x1": [0, 50, 4, 253],
                    "power_bounds_W": [0.0, 1000.0],
                },
            }
        ),
        encoding="utf-8",
    )

    tau_active = expanded.normalized_time_grid(134, midpoint=True)
    tau_visual = expanded.normalized_time_grid(257, midpoint=False)
    parameters = expanded.initialize_mlp_parameters()
    curves = expanded.control_curves(parameters, tau_active, tau_visual)
    active = np.asarray(curves["P_active"])
    query = np.asarray(curves["P_query"])
    expanded.save_control_history(
        numpy_dir / "control_curves.npz",
        tau_visual,
        tau_active,
        [query] * 11,
        [active] * 11,
        [float(curves["P_min"])] * 11,
        [float(curves["P_mean"])] * 11,
        [float(curves["P_max"])] * 11,
        target_P_visual=np.asarray(expanded.high_low_target_power(tau_visual)),
        target_P_active=np.asarray(expanded.high_low_target_power(tau_active)),
        initial_P_visual=query,
        initial_P_active=active,
    )
    expanded.save_parameter_history(
        numpy_dir / "controller_params_history.npz",
        [expanded.parameters_to_host(parameters)] * 11,
    )

    shape = (50, 1, 260)
    orientation = np.indices(shape).sum(axis=0).reshape(-1) % 2
    eta = np.eye(2, dtype=np.float32)[orientation]
    np.savez_compressed(
        numpy_dir / "morphology_forward_states.npz",
        schema_version=np.asarray(1, dtype=np.int32),
        labels=np.asarray(("Initial u0", "Best u4", "Final u10", "Target")),
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=np.stack((eta, eta[:, ::-1], eta, eta[:, ::-1])),
        maximum_temperature=np.full((4, eta.shape[0]), 1800.0, dtype=np.float32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        colors=np.asarray(((0.2, 0.3, 0.8), (0.8, 0.3, 0.2)), dtype=np.float32),
    )
    rendered = plotter.render_all(output)
    assert set(rendered) == {"loss", "power", "front_back", "gradient", "morphology"}
    for path in rendered.values():
        assert Path(path).is_file()
        assert Path(path).stat().st_size > 0
        assert not Path(path).with_suffix(".svg").exists()
        assert not Path(path).with_suffix(".pdf").exists()

    from src.pf.tasks.stochastic_gradient import (
        plot_high_low_tanh_visualization_2um as tanh_plotter,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )

    target_archive = tmp_path / "high_low_target.npz"
    target_eta = eta[:, ::-1]
    target_maximum_temperature = np.full(
        eta.shape[0], 1800.0, dtype=np.float32
    )
    np.savez_compressed(
        target_archive,
        target_eta=target_eta,
        target_maximum_temperature=target_maximum_temperature,
        target_P_visual=np.asarray(expanded.high_low_target_power(tau_visual)),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
        target_seed=np.asarray(1, dtype=np.int32),
    )

    def fast_save(figure, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            destination, dpi=60, bbox_inches="tight", facecolor="white"
        )
        tanh_plotter.plt.close(figure)

    def forbidden_simulation(*args, **kwargs):
        raise AssertionError("offline plotting must not call simulation")

    monkeypatch.setattr(tanh_plotter, "_save_png", fast_save)
    monkeypatch.setattr(common, "run", forbidden_simulation)
    monkeypatch.setattr(common, "_run_compiled", forbidden_simulation)
    requested = tanh_plotter.render_all(
        output, target_archive, tmp_path / "requested_figures"
    )
    assert set(requested) == {
        "full_morphology",
        "roi_morphology",
        "raw",
        "power",
        "power_heatmap",
    }
    assert {path.name for path in requested.values()} == {
        "init_target_full_with_roi_box.png",
        "init_target_roi_morphology.png",
        "mlp_raw_over_updates.png",
        "power_over_updates.png",
        "power_over_updates_heatmap.png",
    }
    assert all(
        path.is_file() and path.stat().st_size > 0
        for path in requested.values()
    )
