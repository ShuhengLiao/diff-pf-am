import csv
from pathlib import Path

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
    POWER_MAX_W,
    POWER_MIN_W,
    VELOCITY_MAX_MM_PER_S,
    VELOCITY_MIN_MM_PER_S,
    active_process_schedule,
    bounded_control,
    control_curves,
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
    _melt_metrics,
    compare_startup_artifacts,
)


def _tree_allclose(left, right):
    for left_leaf, right_leaf in zip(
        jax.tree_util.tree_leaves(left),
        jax.tree_util.tree_leaves(right),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(left_leaf), np.asarray(right_leaf))


def test_mlp_initialization_is_reproducible_independent_glorot_uniform():
    left = initialize_mlp_parameters(1)
    right = initialize_mlp_parameters(1)
    _tree_allclose(left, right)
    assert mlp_network_seeds(1) == {"P": 1791095845, "v": 2135392491}
    for network in ("P", "v"):
        for name, shape in PARAMETER_SHAPES.items():
            assert left[network][name].shape == shape
            assert left[network][name].dtype == jnp.float32
        for name, fan_in, fan_out in (
            ("W1", 3, 16),
            ("W2", 16, 16),
            ("W3", 16, 1),
        ):
            values = np.asarray(left[network][name])
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            assert np.all(np.isfinite(values))
            assert np.max(np.abs(values)) <= limit
            assert np.linalg.norm(values) > 0.0
        for name in ("b1", "b2", "b3"):
            np.testing.assert_array_equal(
                np.asarray(left[network][name]),
                np.zeros(PARAMETER_SHAPES[name], dtype=np.float32),
            )
    assert not np.array_equal(
        np.asarray(left["P"]["W1"]), np.asarray(left["v"]["W1"])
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
        ("v_active", VELOCITY_MIN_MM_PER_S, VELOCITY_MAX_MM_PER_S),
        ("v_query", VELOCITY_MIN_MM_PER_S, VELOCITY_MAX_MM_PER_S),
    ):
        values = np.asarray(curves[name])
        assert np.all(np.isfinite(values))
        assert float(np.min(values)) >= lower
        assert float(np.max(values)) <= upper
        assert float(np.ptp(values)) > 0.0
    assert np.isfinite(float(curves["T_scan"]))
    assert float(curves["T_scan"]) > 0.0


def test_time_features_bounded_controls_and_free_velocity_are_differentiable():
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
    parameters["v"]["W3"] = jnp.linspace(-0.2, 0.2, 16, dtype=jnp.float32)[:, None]
    parameters["v"]["b3"] = parameters["v"]["b3"] + jnp.asarray(
        0.2, dtype=jnp.float32
    )
    tau = normalized_time_grid(134, midpoint=True)
    schedule = active_process_schedule(parameters, tau)
    assert np.all(np.isfinite(np.asarray(schedule)))
    assert float(np.min(np.asarray(schedule[:, 0]))) >= POWER_MIN_W
    assert float(np.max(np.asarray(schedule[:, 0]))) <= POWER_MAX_W
    assert float(np.min(np.asarray(schedule[:, 1]))) >= VELOCITY_MIN_MM_PER_S
    assert float(np.max(np.asarray(schedule[:, 1]))) <= VELOCITY_MAX_MM_PER_S
    gradient = jax.grad(
        lambda W3: jnp.sum(
            active_process_schedule(
                {**parameters, "v": {**parameters["v"], "W3": W3}}, tau
            )[:, 1]
            * jnp.asarray(tau)
        )
    )(parameters["v"]["W3"])
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert np.linalg.norm(np.asarray(gradient)) > 0.0
    gradient_tree = jax.grad(
        lambda mlp: jnp.sum(active_process_schedule(mlp, tau))
    )(parameters)
    for network in ("P", "v"):
        leaves = jax.tree_util.tree_leaves(gradient_tree[network])
        assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves)
        assert any(np.linalg.norm(np.asarray(leaf)) > 0.0 for leaf in leaves)


def test_variable_velocity_emission_positions_use_cumulative_integral():
    scalar = jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    constant = jnp.tile(scalar[None, :], (134, 1))
    scalar_values = emission_schedule_from_process(scalar, 134)
    constant_values = emission_schedule_from_process(constant, 134)
    for scalar_value, constant_value in zip(
        scalar_values, constant_values, strict=True
    ):
        np.testing.assert_allclose(
            np.asarray(constant_value),
            np.asarray(scalar_value),
            rtol=1.0e-6,
            atol=1.0e-8,
        )

    velocity = jnp.linspace(350.0, 1050.0, 134, dtype=jnp.float32)
    schedule = jnp.stack((jnp.full_like(velocity, 190.0), velocity), axis=-1)
    _, _, source_x, dt = emission_schedule_from_process(schedule, 134)
    expected_midpoints = (
        jnp.cumsum(velocity) - jnp.asarray(0.5, dtype=jnp.float32) * velocity
    ) * dt
    np.testing.assert_allclose(
        np.asarray(source_x), LASER_START_X_MM + np.asarray(expected_midpoints)
    )
    endpoint = source_x[-1] + 0.5 * velocity[-1] * dt
    np.testing.assert_allclose(
        np.asarray(endpoint), LASER_START_X_MM + TRACK_LENGTH_MM, atol=1.0e-6
    )


def test_temperature_accepts_a_differentiable_time_schedule():
    centroids = jnp.asarray(
        ((0.05, 0.1, 0.1), (0.25, 0.1, 0.08)), dtype=jnp.float32
    )
    temperature = make_differentiable_temperature(centroids, integral_steps=4)
    scalar = jnp.asarray((190.0, 700.0), dtype=jnp.float32)
    schedule = jnp.tile(scalar[None, :], (4, 1))
    np.testing.assert_allclose(
        np.asarray(temperature(7, schedule)),
        np.asarray(temperature(7, scalar)),
        rtol=1.0e-5,
        atol=1.0e-4,
    )
    gradient = jax.grad(lambda values: jnp.sum(temperature(7, values)))(schedule)
    assert gradient.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_small_trajectory_round_trip(tmp_path):
    parameters = initialize_mlp_parameters()
    history = [parameters_to_host(parameters) for _ in range(2)]
    params_path = tmp_path / "mlp_params_history.npz"
    save_parameter_history(params_path, history)
    tau_active = normalized_time_grid(134, midpoint=True)
    tau_visual = normalized_time_grid(257, midpoint=False)
    curves = control_curves(parameters, tau_active, tau_visual)
    P = [np.asarray(curves["P_query"]) for _ in range(2)]
    v = [np.asarray(curves["v_query"]) for _ in range(2)]
    P_active = [np.asarray(curves["P_active"]) for _ in range(2)]
    v_active = [np.asarray(curves["v_active"]) for _ in range(2)]
    T_scan = [float(curves["T_scan"]) for _ in range(2)]
    P_mean = [float(curves["P_mean"]) for _ in range(2)]
    v_mean = [float(curves["v_mean"]) for _ in range(2)]
    controls_path = tmp_path / "control_curves.npz"
    save_control_history(
        controls_path,
        tau_visual,
        tau_active,
        P,
        v,
        P_active,
        v_active,
        T_scan,
        P_mean,
        v_mean,
    )
    with np.load(params_path, allow_pickle=False) as archive:
        assert archive["MLP_P_W1"].shape == (2, 3, 16)
        assert archive["MLP_v_b3"].shape == (2, 1)
    with np.load(controls_path, allow_pickle=False) as archive:
        assert archive["P_history"].shape == (2, 257)
        assert archive["v_active_history"].shape == (2, 134)
        assert archive["T_scan_history"].shape == (2,)
        assert archive["P_mean_history"].shape == (2,)
        assert archive["v_mean_history"].shape == (2,)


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
    v_history = [np.asarray(curves["v_query"])]
    P_active_history = [np.asarray(curves["P_active"])]
    v_active_history = [np.asarray(curves["v_active"])]
    T_scan_history = [float(curves["T_scan"])]
    P_mean_history = [float(curves["P_mean"])]
    v_mean_history = [float(curves["v_mean"])]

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
        v_history.append(np.asarray(curves["v_query"]))
        P_active_history.append(np.asarray(curves["P_active"]))
        v_active_history.append(np.asarray(curves["v_active"]))
        T_scan_history.append(float(curves["T_scan"]))
        P_mean_history.append(float(curves["P_mean"]))
        v_mean_history.append(float(curves["v_mean"]))

    params_path = tmp_path / "mlp_params_history.npz"
    controls_path = tmp_path / "control_curves.npz"
    checkpoint_path = tmp_path / "latest.npz"
    save_parameter_history(params_path, parameter_history)
    save_control_history(
        controls_path,
        tau_visual,
        tau_active,
        P_history,
        v_history,
        P_active_history,
        v_active_history,
        T_scan_history,
        P_mean_history,
        v_mean_history,
    )
    save_optimizer_checkpoint(
        checkpoint_path, parameters, optimizer_state, 2, loss=1.0
    )

    with np.load(params_path, allow_pickle=False) as archive:
        assert archive["MLP_P_W1"].shape == (3, 3, 16)
        assert archive["MLP_v_b3"].shape == (3, 1)
    with np.load(controls_path, allow_pickle=False) as archive:
        assert archive["P_history"].shape == (3, 257)
        assert archive["v_active_history"].shape == (3, 134)
        assert archive["T_scan_history"].shape == (3,)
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
        "tau_active": np.arange(3, dtype=np.float32),
        "tau_visual": np.arange(4, dtype=np.float32),
        "P_active": np.full(3, 190.0, dtype=np.float32),
        "v_active": np.full(3, 700.0, dtype=np.float32),
        "P_query": np.full(4, 190.0, dtype=np.float32),
        "v_query": np.full(4, 700.0, dtype=np.float32),
        "morphology_ids": np.asarray((1, 2, 3), dtype=np.int16),
        "melted": np.asarray((True, False, True)),
        "fired": np.asarray((True, False)),
        "blocked": np.asarray((False, True)),
        "T_scan": np.asarray(TRACK_LENGTH_MM / 700.0, dtype=np.float32),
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
    fields["P_active"][0] += np.float32(8.0e-4)
    fields["u0_loss"] = np.asarray(2.0 + 1.5e-5)
    np.savez_compressed(right, **fields)
    assert compare_startup_artifacts(left, right)["passed"]
    fields["S0"] = np.asarray(1.0 + 3.0e-6)
    np.savez_compressed(right, **fields)
    assert compare_startup_artifacts(left, right)["passed"]
    fields["blocked"] = np.asarray((False, False))
    np.savez_compressed(right, **fields)
    assert not compare_startup_artifacts(left, right)["passed"]
