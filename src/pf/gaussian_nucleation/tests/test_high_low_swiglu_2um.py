import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.pf.tasks.stochastic_gradient import swiglu_time_control_2um as swiglu
from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    _atomic_csv,
    _csv_fields_for_controller,
)


def _tree_allclose(left, right):
    for left_leaf, right_leaf in zip(
        jax.tree_util.tree_leaves(left),
        jax.tree_util.tree_leaves(right),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(left_leaf), np.asarray(right_leaf))


def test_kaiming_swiglu_initialization_and_u0_power():
    parameters = swiglu.initialize_mlp_parameters()
    repeated = swiglu.initialize_mlp_parameters()
    _tree_allclose(parameters, repeated)
    assert set(parameters) == {"P"}
    assert set(parameters["P"]) == set(swiglu.PARAMETER_NAMES)

    rng = np.random.RandomState(swiglu.CONTROLLER_INITIALIZATION_SEED)
    expected = {
        "W_gate1": rng.normal(0.0, np.sqrt(2.0 / 3.0), (3, 16)).astype(
            np.float32
        ),
        "W_value1": rng.normal(0.0, np.sqrt(2.0 / 3.0), (3, 16)).astype(
            np.float32
        ),
        "W_gate2": rng.normal(0.0, np.sqrt(2.0 / 16.0), (16, 16)).astype(
            np.float32
        ),
        "W_value2": rng.normal(0.0, np.sqrt(2.0 / 16.0), (16, 16)).astype(
            np.float32
        ),
        "W_out": rng.normal(0.0, 0.02, (16, 1)).astype(np.float32),
    }
    for name, values in expected.items():
        np.testing.assert_array_equal(np.asarray(parameters["P"][name]), values)
    for name in ("b_gate1", "b_value1", "b_gate2", "b_value2"):
        np.testing.assert_array_equal(
            np.asarray(parameters["P"][name]),
            np.zeros(swiglu.PARAMETER_SHAPES[name], dtype=np.float32),
        )
    np.testing.assert_allclose(
        np.asarray(parameters["P"]["b_out"]),
        np.asarray((np.arctanh(1.0 / 9.0),), dtype=np.float32),
    )
    assert not np.array_equal(
        np.asarray(parameters["P"]["W_gate1"]),
        np.asarray(parameters["P"]["W_value1"]),
    )
    assert not np.array_equal(
        np.asarray(parameters["P"]["W_gate2"]),
        np.asarray(parameters["P"]["W_value2"]),
    )

    tau_active = swiglu.normalized_time_grid(134, midpoint=True)
    tau_visual = swiglu.normalized_time_grid(257, midpoint=False)
    curves = swiglu.control_curves(parameters, tau_active, tau_visual)
    power = np.asarray(curves["P_active"])
    assert np.all(np.isfinite(power))
    assert float(np.min(power)) > 50.0
    assert float(np.max(power)) < 500.0
    assert 275.0 < float(np.mean(power)) < 325.0


def test_all_swiglu_gradient_leaves_are_finite():
    parameters = swiglu.initialize_mlp_parameters()
    tau = jnp.asarray(swiglu.normalized_time_grid(134, midpoint=True))
    weights = jnp.linspace(0.5, 1.5, tau.size, dtype=jnp.float32)
    gradient = jax.grad(
        lambda values: jnp.sum(
            swiglu.active_power_schedule(values, tau) * weights
        )
    )(parameters)
    assert set(gradient) == {"P"}
    assert set(gradient["P"]) == set(swiglu.PARAMETER_NAMES)
    for leaf in jax.tree_util.tree_leaves(gradient["P"]):
        assert np.all(np.isfinite(np.asarray(leaf)))
    assert np.isfinite(float(swiglu.network_gradient_norm(gradient)))


def test_high_low_target_and_swiglu_persistence(tmp_path):
    tau_active = swiglu.normalized_time_grid(134, midpoint=True)
    tau_visual = swiglu.normalized_time_grid(257, midpoint=False)
    target_active = np.asarray(swiglu.high_low_target_power(tau_active))
    target_visual = np.asarray(swiglu.high_low_target_power(tau_visual))
    np.testing.assert_array_equal(
        target_active, np.where(tau_active < 0.5, 500.0, 100.0)
    )
    np.testing.assert_array_equal(
        target_visual, np.where(tau_visual < 0.5, 500.0, 100.0)
    )

    parameters = swiglu.initialize_mlp_parameters()
    history = [swiglu.parameters_to_host(parameters) for _ in range(51)]
    params_path = tmp_path / "controller_params_history.npz"
    swiglu.save_parameter_history(params_path, history)
    curves = swiglu.control_curves(parameters, tau_active, tau_visual)
    query = np.asarray(curves["P_query"])
    active = np.asarray(curves["P_active"])
    controls_path = tmp_path / "control_curves.npz"
    swiglu.save_control_history(
        controls_path,
        tau_visual,
        tau_active,
        [query] * 51,
        [active] * 51,
        [float(curves["P_min"])] * 51,
        [float(curves["P_mean"])] * 51,
        [float(curves["P_max"])] * 51,
        target_P_visual=target_visual,
        target_P_active=target_active,
        initial_P_visual=query,
        initial_P_active=active,
    )
    with np.load(params_path, allow_pickle=False) as archive:
        assert archive["updates"].shape == (51,)
        for name, shape in swiglu.PARAMETER_SHAPES.items():
            assert archive[f"CONTROLLER_P_{name}"].shape == (51, *shape)
    with np.load(controls_path, allow_pickle=False) as archive:
        assert archive["P_history"].shape == (51, 257)
        assert archive["P_active_history"].shape == (51, 134)

    optimizer = optax.adam(0.05, b1=0.9, b2=0.999, eps=1.0e-8)
    optimizer_state = optimizer.init(parameters)
    checkpoint = tmp_path / "latest.npz"
    swiglu.save_optimizer_checkpoint(
        checkpoint, parameters, optimizer_state, 0, loss=1.25
    )
    restored = swiglu.load_optimizer_checkpoint(checkpoint)
    _tree_allclose(restored["parameters"], parameters)
    assert restored["update"] == 0
    assert restored["loss"] == 1.25


def test_swiglu_gate_and_formal_runner_use_production_builder(monkeypatch, tmp_path):
    from src.pf.tasks.stochastic_gradient import (
        probe_high_low_kaiming_swiglu_joint_st_u0_h800_2um as gate,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_high_low_kaiming_swiglu_joint_st_2um as formal,
    )

    assert gate._build_experiment is common._build_experiment
    assert formal.run is common.run
    captured = {}
    monkeypatch.setattr(formal, "configure_global_fp32", lambda: None)
    monkeypatch.setattr(
        formal,
        "parse_cosine_target_args",
        lambda _: SimpleNamespace(
            initial_tesr=tmp_path / "raster.tesr",
            target_archive=tmp_path / "high_low_target.npz",
            output_dir=tmp_path / "output",
            startup_only=False,
        ),
    )

    def capture(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(formal, "run", capture)
    formal.main()
    assert captured["kwargs"]["controller_module"] is swiglu
    assert captured["kwargs"]["learning_rate"] == 0.01
    assert captured["kwargs"]["backward_kind"] == "triangular_joint"
    assert captured["kwargs"]["remat_mode"] == "two_level"
    assert captured["kwargs"]["remat_chunk_steps"] == 320
    assert captured["kwargs"]["remat_inner_steps"] == 32
    assert captured["kwargs"]["remat_chunks_per_block"] == 64
    assert common.TRIANGULAR_DELTA == 0.015


def test_event_only_10step_runner_changes_only_gradient_source_and_lr(
    monkeypatch, tmp_path
):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_high_low_kaiming_swiglu_event_only_10step_2um as event_only,
    )

    captured = {}
    monkeypatch.setattr(common, "configure_global_fp32", lambda: None)
    monkeypatch.setattr(
        event_only,
        "parse_args",
        lambda _: SimpleNamespace(
            initial_tesr=tmp_path / "raster.tesr",
            target_archive=tmp_path / "high_low_target.npz",
            output_dir=tmp_path / "output",
            learning_rate=0.1,
            startup_only=False,
        ),
    )

    def capture(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(common, "run", capture)
    event_only.main()
    assert common.N_UPDATES == 10
    assert captured["kwargs"]["controller_module"] is swiglu
    assert captured["kwargs"]["learning_rate"] == 0.1
    assert captured["kwargs"]["backward_kind"] == "time_only"
    assert captured["kwargs"]["remat_mode"] == "two_level"
    assert captured["kwargs"]["remat_chunk_steps"] == 320
    assert captured["kwargs"]["remat_inner_steps"] == 32
    assert captured["kwargs"]["remat_chunks_per_block"] == 64


def test_complete_history_contract_tracks_configured_update_count(monkeypatch):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )

    monkeypatch.setattr(common, "N_UPDATES", 10)
    common._validate_complete_history_lengths(
        [None] * 11, [None] * 11, (11, 11, 11, 11, 11)
    )
    with pytest.raises(RuntimeError, match="u0 through u10"):
        common._validate_complete_history_lengths(
            [None] * 10, [None] * 11, (11, 11, 11, 11, 11)
        )


def test_high_low_offline_plotter_uses_saved_artifacts(tmp_path):
    from src.pf.tasks.stochastic_gradient.plot_high_low_kaiming_swiglu_joint_st_2um import (
        render_all,
    )

    output = tmp_path / "run"
    reports = output / "reports"
    numpy_dir = output / "numpy"
    reports.mkdir(parents=True)
    numpy_dir.mkdir(parents=True)
    fields = _csv_fields_for_controller(swiglu)
    rows = []
    for update in range(51):
        row = {name: "" for name in fields}
        row.update(
            {
                "update": update,
                "L_VGG": 2.0 - 0.01 * min(update, 20),
                "controller_gradient_norm": 1.0 + 0.1 * update
                if update < 50
                else "",
                "software_valid": True,
            }
        )
        rows.append(row)
    _atomic_csv(reports / "trajectory.csv", rows, fieldnames=fields)
    (reports / "summary.json").write_text(
        json.dumps({"complete": True, "software_valid": True, "best_update": 20}),
        encoding="utf-8",
    )

    parameters = swiglu.initialize_mlp_parameters()
    tau_active = swiglu.normalized_time_grid(134, midpoint=True)
    tau_visual = swiglu.normalized_time_grid(257, midpoint=False)
    curves = swiglu.control_curves(parameters, tau_active, tau_visual)
    query = np.asarray(curves["P_query"])
    active = np.asarray(curves["P_active"])
    swiglu.save_control_history(
        numpy_dir / "control_curves.npz",
        tau_visual,
        tau_active,
        [query] * 51,
        [active] * 51,
        [float(curves["P_min"])] * 51,
        [float(curves["P_mean"])] * 51,
        [float(curves["P_max"])] * 51,
        target_P_visual=np.asarray(swiglu.high_low_target_power(tau_visual)),
        target_P_active=np.asarray(swiglu.high_low_target_power(tau_active)),
        initial_P_visual=query,
        initial_P_active=active,
    )
    eta = np.asarray(
        ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0)),
        dtype=np.float32,
    )
    np.savez_compressed(
        numpy_dir / "morphology_forward_states.npz",
        schema_version=np.asarray(1, dtype=np.int32),
        labels=np.asarray(("Initial u0", "Best u20", "Final u50", "Target")),
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=np.stack((eta, eta[:, ::-1], eta, eta[:, ::-1])),
        maximum_temperature=np.full((4, 6), 1800.0, dtype=np.float32),
        shape_zyx=np.asarray((2, 1, 3), dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        colors=np.asarray(((0.2, 0.3, 0.8), (0.8, 0.3, 0.2)), dtype=np.float32),
    )
    rendered = render_all(output, best_update=20)
    assert set(rendered) == {"loss", "power", "morphology", "gradient"}
    for path in rendered.values():
        for suffix in (".svg", ".pdf", ".png"):
            artifact = Path(path).with_suffix(suffix)
            assert artifact.is_file()
            assert artifact.stat().st_size > 0
