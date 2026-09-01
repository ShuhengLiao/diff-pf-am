import csv
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM
from src.pf.ss316l_design.parameters import LASER_START_X_MM
from src.pf.ss316l_design.roi_vgg_design import (
    emission_schedule_from_process,
    make_differentiable_temperature,
)
from src.pf.tasks.stochastic_gradient.mlp_time_control_2um import (
    PARAMETER_SHAPES,
    FIXED_VELOCITY_MM_PER_S,
    POWER_MAX_W,
    POWER_MIN_W,
    active_power_schedule,
    bounded_control,
    control_curves,
    cosine_target_power,
    initialize_mlp_parameters,
    load_optimizer_checkpoint,
    mlp_network_seeds,
    normalized_time_grid,
    parameters_to_host,
    save_control_history,
    save_optimizer_checkpoint,
    save_parameter_history,
    time_features,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_mlp_time_control_50step_2um import (
    CSV_FIELDS,
    _atomic_csv,
    _load_cosine_target,
    _melt_metrics,
    compare_startup_artifacts,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    make_center_xz_thermal_monitor,
)


def _tree_allclose(left, right):
    for left_leaf, right_leaf in zip(
        jax.tree_util.tree_leaves(left),
        jax.tree_util.tree_leaves(right),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(left_leaf), np.asarray(right_leaf))


def test_power_mlp_initialization_is_reproducible_glorot_uniform():
    left = initialize_mlp_parameters(1)
    right = initialize_mlp_parameters(1)
    _tree_allclose(left, right)
    assert mlp_network_seeds(1) == {"P": 1791095845}
    for name, shape in PARAMETER_SHAPES.items():
        assert left["P"][name].shape == shape
        assert left["P"][name].dtype == jnp.float32
    for name, fan_in, fan_out in (
        ("W1", 3, 16),
        ("W2", 16, 16),
        ("W3", 16, 1),
    ):
        values = np.asarray(left["P"][name])
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        assert np.all(np.isfinite(values))
        assert np.max(np.abs(values)) <= limit
        assert np.linalg.norm(values) > 0.0
    for name in ("b1", "b2", "b3"):
        np.testing.assert_array_equal(
            np.asarray(left["P"][name]),
            np.zeros(PARAMETER_SHAPES[name], dtype=np.float32),
        )
    different = initialize_mlp_parameters(2)
    assert not np.array_equal(
        np.asarray(left["P"]["W1"]), np.asarray(different["P"]["W1"])
    )
    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    curves = control_curves(left, tau_active, tau_visual)
    for name, lower, upper in (
        ("P_active", POWER_MIN_W, POWER_MAX_W),
        ("P_query", POWER_MIN_W, POWER_MAX_W),
    ):
        values = np.asarray(curves[name])
        assert np.all(np.isfinite(values))
        assert float(np.min(values)) >= lower
        assert float(np.max(values)) <= upper
        assert float(np.ptp(values)) > 0.0
    assert set(curves) == {"P_active", "P_query", "P_min", "P_mean", "P_max"}


def test_time_features_bounded_power_and_gradient_are_finite():
    features = np.asarray(time_features(jnp.asarray((0.0, 0.5, 1.0))))
    np.testing.assert_allclose(
        features,
        np.asarray(((1.0, -0.5, 0.25), (1.0, 0.0, 0.0), (1.0, 0.5, 0.25))),
    )
    extremes = bounded_control(jnp.asarray((-1.0e6, 0.0, 1.0e6)), 50.0, 500.0)
    np.testing.assert_array_equal(
        np.asarray(extremes), np.asarray((50.0, 275.0, 500.0))
    )
    parameters = initialize_mlp_parameters()
    parameters["P"]["W3"] = jnp.linspace(-0.2, 0.2, 16, dtype=jnp.float32)[:, None]
    parameters["P"]["b3"] = parameters["P"]["b3"] + jnp.asarray(
        0.2, dtype=jnp.float32
    )
    tau = normalized_time_grid(134, midpoint=True)
    power = active_power_schedule(parameters, tau)
    assert np.all(np.isfinite(np.asarray(power)))
    assert float(np.min(np.asarray(power))) >= POWER_MIN_W
    assert float(np.max(np.asarray(power))) <= POWER_MAX_W
    gradient = jax.grad(
        lambda W3: jnp.sum(
            active_power_schedule(
                {"P": {**parameters["P"], "W3": W3}}, tau
            )
            * jnp.asarray(tau)
        )
    )(parameters["P"]["W3"])
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert np.linalg.norm(np.asarray(gradient)) > 0.0
    gradient_tree = jax.grad(
        lambda mlp: jnp.sum(active_power_schedule(mlp, tau))
    )(parameters)
    leaves = jax.tree_util.tree_leaves(gradient_tree["P"])
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)
    assert any(np.linalg.norm(np.asarray(leaf)) > 0.0 for leaf in leaves)


def test_power_schedule_reuses_constant_velocity_emission_geometry():
    scalar = jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    constant_power = jnp.full((134,), 190.0, dtype=jnp.float32)
    scalar_values = emission_schedule_from_process(scalar, 134)
    power_values = emission_schedule_from_process(
        constant_power,
        134,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    for scalar_value, constant_value in zip(
        scalar_values, power_values, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(constant_value),
            np.asarray(scalar_value),
            rtol=1.0e-6,
            atol=1.0e-8,
        )

    _, _, source_x, dt = power_values
    endpoint = source_x[-1] + 0.5 * FIXED_VELOCITY_MM_PER_S * dt
    np.testing.assert_allclose(
        np.asarray(endpoint), LASER_START_X_MM + TRACK_LENGTH_MM, atol=1.0e-6
    )


def test_temperature_accepts_a_differentiable_fixed_velocity_power_schedule():
    centroids = jnp.asarray(
        ((0.05, 0.1, 0.1), (0.25, 0.1, 0.08)), dtype=jnp.float32
    )
    temperature = make_differentiable_temperature(
        centroids,
        integral_steps=4,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    scalar = jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    power = jnp.full((4,), 190.0, dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(temperature(7, power)),
        np.asarray(temperature(7, scalar)),
        rtol=1.0e-5,
        atol=1.0e-4,
    )
    gradient = jax.grad(lambda values: jnp.sum(temperature(7, values)))(power)
    assert gradient.shape == (4,)
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_center_xz_thermal_monitor_propagates_fixed_velocity():
    shape = (2, 1, 2)
    centroids = np.asarray(
        (
            (0.05, 0.1, 0.05),
            (0.25, 0.1, 0.05),
            (0.05, 0.1, 0.15),
            (0.25, 0.1, 0.15),
        ),
        dtype=np.float32,
    )
    problem = {
        "shape_zyx": shape,
        "centroids": centroids,
        "xz_index": 0,
        "thermal_integral_steps": 4,
    }
    scalar_monitor = make_center_xz_thermal_monitor(problem, 2)
    power_monitor = make_center_xz_thermal_monitor(
        problem,
        2,
        fixed_velocity_mm_per_s=FIXED_VELOCITY_MM_PER_S,
    )
    scalar_maximum, scalar_guard = scalar_monitor(
        jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    )
    power_maximum, power_guard = power_monitor(
        jnp.full((4,), 190.0, dtype=jnp.float32)
    )
    np.testing.assert_allclose(
        np.asarray(power_maximum),
        np.asarray(scalar_maximum),
        rtol=1.0e-5,
        atol=1.0e-4,
    )
    np.testing.assert_allclose(
        np.asarray(power_guard),
        np.asarray(scalar_guard),
        rtol=1.0e-5,
        atol=1.0e-6,
    )


def test_cosine_target_formula_and_fixed_velocity():
    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    active = np.asarray(cosine_target_power(tau_active))
    visual = np.asarray(cosine_target_power(tau_visual))
    expected = 300.0 + 100.0 * np.cos(2.0 * np.pi * tau_visual)
    np.testing.assert_allclose(visual, expected, rtol=0.0, atol=5.0e-5)
    assert np.min(active) > 200.0
    assert np.max(active) < 400.0
    np.testing.assert_allclose(np.mean(active), 300.0, rtol=0.0, atol=5.0e-5)
    assert float(visual[0]) == 400.0
    assert float(visual[128]) == 200.0
    assert FIXED_VELOCITY_MM_PER_S == 700.0


def test_cosine_target_archive_loads_without_pickle(tmp_path):
    path = tmp_path / "cosine_target.npz"
    tau_active = normalized_time_grid(4, midpoint=True)
    tau_visual = normalized_time_grid(5, midpoint=False)
    np.savez_compressed(
        path,
        target_eta=np.zeros((8, 3), dtype=np.float32),
        target_maximum_temperature=np.ones((8,), dtype=np.float32),
        target_boundary=np.zeros((2, 2), dtype=np.float32),
        tau_active=tau_active,
        tau_visual=tau_visual,
        target_P_active=np.asarray(cosine_target_power(tau_active)),
        target_P_visual=np.asarray(cosine_target_power(tau_visual)),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
        S0=np.asarray(2.5, dtype=np.float64),
        C0=np.asarray(3.5, dtype=np.float64),
    )
    target = _load_cosine_target(path)
    assert target["eta"].shape == (8, 3)
    assert target["maximum_temperature"].shape == (8,)
    np.testing.assert_array_equal(target["tau_active"], tau_active)
    np.testing.assert_array_equal(target["tau_visual"], tau_visual)
    assert target["fixed_velocity_mm_per_s"] == 700.0
    assert target["S0"] == 2.5
    assert target["C0"] == 3.5


def test_complete_trajectory_round_trip_contains_u0_through_u50(tmp_path):
    parameters = initialize_mlp_parameters()
    history = [parameters_to_host(parameters) for _ in range(51)]
    params_path = tmp_path / "mlp_params_history.npz"
    save_parameter_history(params_path, history)
    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    curves = control_curves(parameters, tau_active, tau_visual)
    P = [np.asarray(curves["P_query"]) for _ in range(51)]
    P_active = [np.asarray(curves["P_active"]) for _ in range(51)]
    P_min = [float(curves["P_min"]) for _ in range(51)]
    P_mean = [float(curves["P_mean"]) for _ in range(51)]
    P_max = [float(curves["P_max"]) for _ in range(51)]
    target_visual = np.asarray(cosine_target_power(tau_visual))
    target_active = np.asarray(cosine_target_power(tau_active))
    controls_path = tmp_path / "control_curves.npz"
    save_control_history(
        controls_path,
        tau_visual,
        tau_active,
        P,
        P_active,
        P_min,
        P_mean,
        P_max,
        target_P_visual=target_visual,
        target_P_active=target_active,
        initial_P_visual=P[0],
        initial_P_active=P_active[0],
    )
    trajectory_path = tmp_path / "trajectory.csv"
    rows = []
    for update in range(51):
        row = {name: "" for name in CSV_FIELDS}
        row.update(
            {
                "update": update,
                "L_VGG": 2.0 - 0.01 * update,
                "software_valid": True,
            }
        )
        rows.append(row)
    _atomic_csv(trajectory_path, rows)
    with np.load(params_path, allow_pickle=False) as archive:
        assert archive["MLP_P_W1"].shape == (51, 3, 16)
        assert not any(name.startswith("MLP_v_") for name in archive.files)
    with np.load(controls_path, allow_pickle=False) as archive:
        assert archive["P_history"].shape == (51, 257)
        assert archive["P_active_history"].shape == (51, 134)
        assert archive["P_min_history"].shape == (51,)
        assert archive["P_mean_history"].shape == (51,)
        assert archive["P_max_history"].shape == (51,)
        assert float(archive["fixed_velocity_mm_per_s"]) == 700.0
        np.testing.assert_array_equal(
            archive["target_P_visual"], target_visual
        )
        np.testing.assert_array_equal(
            archive["target_P_active"], target_active
        )
        np.testing.assert_array_equal(archive["initial_P_visual"], P[0])
        np.testing.assert_array_equal(
            archive["initial_P_active"], P_active[0]
        )
        assert not any(name.startswith("v_") for name in archive.files)
    with trajectory_path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert [int(row["update"]) for row in saved] == list(range(51))


def test_joint_st_runner_reuses_h800_production_entrypoint(monkeypatch, tmp_path):
    from src.pf.tasks.stochastic_gradient import (
        probe_cosine_target_power_mlp_joint_st_u0_h800_2um as gate,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_cosine_target_power_mlp_joint_st_2um as formal,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_mlp_time_control_50step_2um as common,
    )

    assert gate._build_experiment is common._build_experiment
    assert formal.run is common.run
    captured = {}
    monkeypatch.setattr(
        formal,
        "parse_cosine_target_args",
        lambda _: SimpleNamespace(
            initial_tesr=tmp_path / "raster.tesr",
            target_archive=tmp_path / "cosine_target.npz",
            output_dir=tmp_path / "output",
            startup_only=False,
        ),
    )

    def capture(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(formal, "run", capture)
    formal.main()
    assert captured["kwargs"] == {
        "target_archive": tmp_path / "cosine_target.npz",
        "learning_rate": 0.05,
        "backward_kind": "triangular_joint",
        "remat_mode": gate.REMAT_MODE,
        "remat_chunk_steps": gate.REMAT_CHUNK_STEPS,
        "remat_inner_steps": gate.REMAT_INNER_STEPS,
        "remat_chunks_per_block": gate.REMAT_CHUNKS_PER_BLOCK,
        "startup_only": False,
    }
    assert common.TRIANGULAR_DELTA == 0.015


def test_offline_plotter_renders_only_from_complete_saved_artifacts(tmp_path):
    from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
        _completed_best_update,
        render_all,
    )

    output = tmp_path / "run"
    reports = output / "reports"
    numpy_dir = output / "numpy"
    reports.mkdir(parents=True)
    numpy_dir.mkdir(parents=True)
    rows = []
    for update in range(51):
        row = {name: "" for name in CSV_FIELDS}
        row.update(
            {
                "update": update,
                "L_VGG": 2.0 - 0.02 * min(update, 17) + 0.005 * max(update - 17, 0),
                "software_valid": True,
            }
        )
        rows.append(row)
    _atomic_csv(reports / "trajectory.csv", rows)
    (reports / "summary.json").write_text(
        json.dumps({"complete": True, "software_valid": True, "best_update": 17}),
        encoding="utf-8",
    )

    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    parameters = initialize_mlp_parameters()
    curves = control_curves(parameters, tau_active, tau_visual)
    P = [np.asarray(curves["P_query"]) for _ in range(51)]
    P_active = [np.asarray(curves["P_active"]) for _ in range(51)]
    save_control_history(
        numpy_dir / "control_curves.npz",
        tau_visual,
        tau_active,
        P,
        P_active,
        [float(curves["P_min"])] * 51,
        [float(curves["P_mean"])] * 51,
        [float(curves["P_max"])] * 51,
        target_P_visual=np.asarray(cosine_target_power(tau_visual)),
        target_P_active=np.asarray(cosine_target_power(tau_active)),
        initial_P_visual=P[0],
        initial_P_active=P_active[0],
    )
    eta = np.asarray(
        (
            (1.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 1.0),
        ),
        dtype=np.float32,
    )
    np.savez_compressed(
        numpy_dir / "morphology_forward_states.npz",
        schema_version=np.asarray(1, dtype=np.int32),
        labels=np.asarray(("Initial u0", "Best u17", "Final u50", "Target")),
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=np.stack((eta, eta[:, ::-1], eta, eta[:, ::-1])),
        maximum_temperature=np.full((4, 6), 1800.0, dtype=np.float32),
        shape_zyx=np.asarray((2, 1, 3), dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        colors=np.asarray(((0.2, 0.3, 0.8), (0.8, 0.3, 0.2)), dtype=np.float32),
    )

    best_update = _completed_best_update(output)
    assert best_update == 17
    rendered = render_all(output, best_update=best_update)
    for path in rendered.values():
        for suffix in (".svg", ".pdf", ".png"):
            artifact = Path(path).with_suffix(suffix)
            assert artifact.is_file()
            assert artifact.stat().st_size > 0


def test_latest_checkpoint_resumes_the_next_adam_update(tmp_path):
    optimizer = optax.adam(0.1, b1=0.9, b2=0.999, eps=1.0e-8)
    parameters = initialize_mlp_parameters()
    state = optimizer.init(parameters)
    gradient = jax.tree_util.tree_map(jnp.ones_like, parameters)
    updates, state = optimizer.update(gradient, state, parameters)
    parameters = optax.apply_updates(parameters, updates)
    parameters_to_host(parameters)
    checkpoint = tmp_path / "latest.npz"
    save_optimizer_checkpoint(checkpoint, parameters, state, 1, loss=1.0)
    restored = load_optimizer_checkpoint(checkpoint)
    assert restored["update"] == 1
    _tree_allclose(restored["parameters"], parameters)
    updates_a, state_a = optimizer.update(gradient, state, parameters)
    updates_b, state_b = optimizer.update(
        gradient, restored["optimizer_state"], restored["parameters"]
    )
    next_a = optax.apply_updates(parameters, updates_a)
    next_b = optax.apply_updates(restored["parameters"], updates_b)
    _tree_allclose(next_a, next_b)
    _tree_allclose(state_a, state_b)


def test_two_adam_updates_persist_parameter_and_control_histories(tmp_path):
    optimizer = optax.adam(0.1, b1=0.9, b2=0.999, eps=1.0e-8)
    parameters = initialize_mlp_parameters()
    optimizer_state = optimizer.init(parameters)
    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    parameter_history = [parameters_to_host(parameters)]
    curves = control_curves(parameters, tau_active, tau_visual)
    P_history = [np.asarray(curves["P_query"])]
    P_active_history = [np.asarray(curves["P_active"])]
    P_min_history = [float(curves["P_min"])]
    P_mean_history = [float(curves["P_mean"])]
    P_max_history = [float(curves["P_max"])]

    for scale in (1.0, 2.0):
        gradient = jax.tree_util.tree_map(
            lambda value: jnp.full_like(value, scale), parameters
        )
        updates, optimizer_state = optimizer.update(
            gradient, optimizer_state, parameters
        )
        parameters = optax.apply_updates(parameters, updates)
        parameter_history.append(parameters_to_host(parameters))
        curves = control_curves(parameters, tau_active, tau_visual)
        P_history.append(np.asarray(curves["P_query"]))
        P_active_history.append(np.asarray(curves["P_active"]))
        P_min_history.append(float(curves["P_min"]))
        P_mean_history.append(float(curves["P_mean"]))
        P_max_history.append(float(curves["P_max"]))

    params_path = tmp_path / "mlp_params_history.npz"
    controls_path = tmp_path / "control_curves.npz"
    checkpoint_path = tmp_path / "latest.npz"
    save_parameter_history(params_path, parameter_history)
    save_control_history(
        controls_path,
        tau_visual,
        tau_active,
        P_history,
        P_active_history,
        P_min_history,
        P_mean_history,
        P_max_history,
    )
    save_optimizer_checkpoint(
        checkpoint_path, parameters, optimizer_state, 2, loss=1.0
    )

    with np.load(params_path, allow_pickle=False) as archive:
        assert archive["MLP_P_W1"].shape == (3, 3, 16)
        assert not any(name.startswith("MLP_v_") for name in archive.files)
    with np.load(controls_path, allow_pickle=False) as archive:
        assert archive["P_history"].shape == (3, 257)
        assert archive["P_active_history"].shape == (3, 134)
        assert archive["P_min_history"].shape == (3,)
        assert archive["P_max_history"].shape == (3,)
    restored = load_optimizer_checkpoint(checkpoint_path)
    assert restored["update"] == 2
    parameters_to_host(restored["parameters"])


def test_trajectory_csv_accepts_every_melt_metric(tmp_path):
    row = {name: "" for name in CSV_FIELDS}
    row.update(
        _melt_metrics(
            np.asarray(((1800.0, 1700.0), (1900.0, 2000.0))),
            (2.0, 2.0, 2.0),
            1723.0,
        )
    )
    path = tmp_path / "trajectory.csv"
    _atomic_csv(path, [row])
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        saved = next(reader)
        assert reader.fieldnames == list(CSV_FIELDS)
    assert saved["melt_cell_count_xz"] == "3"


def test_startup_comparison_requires_exact_discrete_parity(tmp_path):
    fields = {
        "MLP_P_W1": np.zeros((3, 16), dtype=np.float32),
        "MLP_P_b1": np.zeros((16,), dtype=np.float32),
        "MLP_P_W2": np.zeros((16, 16), dtype=np.float32),
        "MLP_P_b2": np.zeros((16,), dtype=np.float32),
        "MLP_P_W3": np.zeros((16, 1), dtype=np.float32),
        "MLP_P_b3": np.zeros((1,), dtype=np.float32),
        "tau_active": np.arange(3, dtype=np.float32),
        "tau_visual": np.arange(4, dtype=np.float32),
        "P_active": np.full(3, 190.0, dtype=np.float32),
        "P_query": np.full(4, 190.0, dtype=np.float32),
        "morphology_ids": np.asarray((1, 2, 3), dtype=np.int16),
        "melted": np.asarray((True, False, True)),
        "fired": np.asarray((True, False)),
        "blocked": np.asarray((False, True)),
        "fixed_velocity_mm_per_s": np.asarray(700.0, dtype=np.float32),
        "scan_time_s": np.asarray(TRACK_LENGTH_MM / 700.0, dtype=np.float32),
        "emission_dt": np.asarray(
            TRACK_LENGTH_MM / 700.0 / 3.0, dtype=np.float32
        ),
        "source_x": np.asarray((0.1, 0.2, 0.3), dtype=np.float32),
        "laser_endpoint": np.asarray(
            LASER_START_X_MM + TRACK_LENGTH_MM, dtype=np.float32
        ),
        "S0": np.asarray(1.0),
        "C0": np.asarray(2.0),
        "B0": np.asarray(3.0),
        "u0_loss": np.asarray(2.0),
    }
    left = Path(tmp_path) / "left.npz"
    right = Path(tmp_path) / "right.npz"
    np.savez_compressed(left, **fields)
    np.savez_compressed(right, **fields)
    assert compare_startup_artifacts(left, right)["passed"]
    fields["u0_loss"] = np.asarray(2.0 + 1.5e-5)
    fields["S0"] = np.asarray(1.0 + 3.0e-6)
    np.savez_compressed(right, **fields)
    assert compare_startup_artifacts(left, right)["passed"]
    fields["P_active"][0] += np.float32(2.0e-3)
    np.savez_compressed(right, **fields)
    assert not compare_startup_artifacts(left, right)["passed"]
    fields["P_active"][0] -= np.float32(2.0e-3)
    fields["blocked"] = np.asarray((False, False))
    np.savez_compressed(right, **fields)
    assert not compare_startup_artifacts(left, right)["passed"]
