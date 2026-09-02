import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as controller,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    _atomic_csv,
    _csv_fields_for_controller,
)


def _write_target(path, shape=(50, 1, 260), eta=None):
    from src.pf.tasks.stochastic_gradient.prepare_high_low_symmetric_target_2um import (
        build_target_power,
    )

    tau_active, tau_visual, P_active, P_visual = build_target_power()
    cells = int(np.prod(shape))
    if eta is None:
        orientation = np.indices(shape).sum(axis=0).reshape(-1) % 2
        eta = np.eye(2, dtype=np.float32)[orientation]
    maximum = np.full(cells, 1800.0, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        target_eta=eta,
        target_maximum_temperature=maximum,
        target_boundary=np.zeros((101, 499), dtype=np.float32),
        tau_active=tau_active,
        tau_visual=tau_visual,
        target_P_active=P_active,
        target_P_visual=P_visual,
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        S0=np.asarray(2.0, dtype=np.float64),
        C0=np.asarray(4.0, dtype=np.float64),
        high_power_W=np.asarray(750.0, dtype=np.float32),
        low_power_W=np.asarray(250.0, dtype=np.float32),
        target_seed=np.asarray(1, dtype=np.int32),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
    )
    return eta, maximum, tau_active, tau_visual, P_active, P_visual


def _write_reference(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        reference_boundary=np.zeros((101, 499), dtype=np.float32),
        reference_maximum_xz=np.full((50, 260), 1800.0, dtype=np.float32),
        shape_zyx=np.asarray((50, 100, 260), dtype=np.int32),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
        reference_seed=np.asarray(2, dtype=np.int32),
        reference_power_W=np.asarray(190.0, dtype=np.float32),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        S0=np.asarray(2.0, dtype=np.float64),
        C0=np.asarray(4.0, dtype=np.float64),
        B0=np.asarray(0.5, dtype=np.float64),
        forward_seconds=np.asarray(3.0, dtype=np.float64),
    )


def test_symmetric_target_uses_production_half_time_profile():
    from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um
    from src.pf.tasks.stochastic_gradient.prepare_high_low_symmetric_target_2um import (
        build_target_power,
    )

    tau_active, tau_visual, P_active, P_visual = build_target_power()
    np.testing.assert_array_equal(P_active[:67], np.full(67, 750.0))
    np.testing.assert_array_equal(P_active[67:], np.full(67, 250.0))
    assert P_visual[tau_visual < 0.5].min() == 750.0
    assert P_visual[tau_visual >= 0.5].max() == 250.0
    default = np.asarray(swiglu_time_control_2um.high_low_target_power(tau_active))
    np.testing.assert_array_equal(default[:67], np.full(67, 500.0))
    np.testing.assert_array_equal(default[67:], np.full(67, 100.0))


def test_true_control_loss_uses_frozen_content_heavy_weights():
    from src.pf.tasks.stochastic_gradient.evaluate_high_low_true_control_2um import (
        compose_true_control_loss,
    )

    weighted_style, weighted_content, total = compose_true_control_loss(
        6.0, 20.0, 3.0, 10.0
    )
    assert weighted_style == 1.0
    assert weighted_content == 3.0
    assert total == 4.0


def test_lr005_runner_and_reference_archive_contract(monkeypatch, tmp_path):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_high_low_kaiming_swiglu_event_only_0_1000_lr005_10step_2um as runner,
    )

    target = tmp_path / "target.npz"
    reference = tmp_path / "reference.npz"
    _write_target(target)
    _write_reference(reference)
    payload = runner.preflight(
        tmp_path / "seed2.tesr", target, reference, controller
    )
    assert payload["target_power_W"] == [750.0, 250.0]
    assert payload["Adam_learning_rate"] == 0.05
    assert payload["backward_kind"] == "time_only"
    assert payload["candidate_seed"] == 2
    assert 552.0 < payload["u0"]["P_mean"] < 555.0

    loaded = common._load_scalar_reference(reference)
    assert loaded["reference_seed"] == 2
    assert loaded["boundary"].shape == (101, 499)
    assert loaded["maximum_xz"].shape == (50, 260)

    captured = {}
    monkeypatch.setattr(common, "configure_global_fp32", lambda: None)
    monkeypatch.setattr(runner, "preflight", lambda *args: None)
    monkeypatch.setattr(
        runner,
        "parse_args",
        lambda _: SimpleNamespace(
            initial_tesr=tmp_path / "seed2.tesr",
            target_archive=target,
            reference_archive=reference,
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
    assert captured["kwargs"]["reference_archive"] == reference
    assert captured["kwargs"]["learning_rate"] == 0.05
    assert captured["kwargs"]["backward_kind"] == "time_only"
    assert captured["kwargs"]["remat_mode"] == "three_level"
    assert captured["kwargs"]["remat_inner_steps"] == 32
    assert captured["kwargs"]["remat_chunks_per_block"] == 64
    assert captured["kwargs"]["controller_module"] is controller


def test_symmetric_plotter_generates_only_offline_pngs(monkeypatch, tmp_path):
    from src.pf.tasks.stochastic_gradient import (
        plot_high_low_symmetric_tanh_2um as plotter,
    )
    from src.pf.tasks.stochastic_gradient import (
        plot_high_low_tanh_visualization_2um as base,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )

    run_output = tmp_path / "optimization"
    reports = run_output / "reports"
    numpy_dir = run_output / "numpy"
    reports.mkdir(parents=True)
    numpy_dir.mkdir(parents=True)
    fields = _csv_fields_for_controller(controller)
    rows = []
    for update in range(11):
        row = {name: "" for name in fields}
        row.update(
            {
                "update": update,
                "L_VGG": 2.0 - 0.04 * min(update, 3),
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
                "best_update": 3,
                "configuration": {
                    "fixed_bbox_z0_z1_x0_x1": [0, 50, 4, 253],
                    "power_bounds_W": [0.0, 1000.0],
                    "Adam": {"learning_rate": 0.05},
                },
            }
        ),
        encoding="utf-8",
    )

    shape = (50, 1, 260)
    orientation = np.indices(shape).sum(axis=0).reshape(-1) % 2
    eta = np.eye(2, dtype=np.float32)[orientation]
    target_eta = eta[:, ::-1]
    maximum = np.full(eta.shape[0], 1800.0, dtype=np.float32)
    target_archive = tmp_path / "target.npz"
    _, _, tau_active, tau_visual, P_active, P_visual = _write_target(
        target_archive, shape=shape, eta=target_eta
    )
    parameters = controller.initialize_mlp_parameters()
    curves = controller.control_curves(parameters, tau_active, tau_visual)
    active = np.asarray(curves["P_active"])
    query = np.asarray(curves["P_query"])
    controller.save_control_history(
        numpy_dir / "control_curves.npz",
        tau_visual,
        tau_active,
        [query] * 11,
        [active] * 11,
        [float(curves["P_min"])] * 11,
        [float(curves["P_mean"])] * 11,
        [float(curves["P_max"])] * 11,
        target_P_visual=P_visual,
        target_P_active=P_active,
        initial_P_visual=query,
        initial_P_active=active,
    )
    controller.save_parameter_history(
        numpy_dir / "controller_params_history.npz",
        [controller.parameters_to_host(parameters)] * 11,
    )
    np.savez_compressed(
        numpy_dir / "morphology_forward_states.npz",
        schema_version=np.asarray(1, dtype=np.int32),
        labels=np.asarray(("Initial u0", "Best u3", "Final u10", "Target")),
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=np.stack((eta, target_eta, eta, target_eta)),
        maximum_temperature=np.stack((maximum,) * 4),
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        colors=np.asarray(((0.2, 0.3, 0.8), (0.8, 0.3, 0.2)), dtype=np.float32),
    )

    true_output = tmp_path / "true_control"
    (true_output / "reports").mkdir(parents=True)
    (true_output / "numpy").mkdir(parents=True)
    (true_output / "reports" / "true_control_summary.json").write_text(
        json.dumps({"complete": True, "L_true_control": 1.5}),
        encoding="utf-8",
    )
    np.savez_compressed(
        true_output / "numpy" / "true_control_forward_state.npz",
        eta=eta,
        maximum_temperature=maximum,
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        fixed_observation_bbox=np.asarray((0, 50, 4, 253), dtype=np.int32),
        candidate_seed=np.asarray(2, dtype=np.int32),
        target_seed=np.asarray(1, dtype=np.int32),
    )

    def fast_save(figure, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=60, bbox_inches="tight", facecolor="white")
        plt = plotter.plt
        plt.close(figure)

    def forbidden_simulation(*args, **kwargs):
        raise AssertionError("offline plotter must not call simulation")

    monkeypatch.setattr(plotter, "_save_png", fast_save)
    monkeypatch.setattr(base, "_save_png", fast_save)
    monkeypatch.setattr(common, "run", forbidden_simulation)
    monkeypatch.setattr(common, "_run_compiled", forbidden_simulation)
    outputs = plotter.render_all(
        run_output, target_archive, true_output, tmp_path / "figures"
    )
    assert len(outputs) == 9
    assert {path.name for path in outputs.values()} == {
        "target_morphology_roi_high_to_low_750_250.png",
        "init_target_full_with_roi_box.png",
        "init_target_roi_morphology.png",
        "loss_trajectory.png",
        "power_over_updates.png",
        "power_over_updates_heatmap.png",
        "mlp_raw_over_updates.png",
        "morphology_best_u10_target_roi.png",
        "true_control_candidate_vs_target_roi.png",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs.values())
    assert not list((tmp_path / "figures").glob("*.svg"))
    assert not list((tmp_path / "figures").glob("*.pdf"))
