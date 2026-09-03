import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient import (
    analyze_swiglu_function_space_2um as diagnostic,
)
from src.pf.tasks.stochastic_gradient import (
    plot_swiglu_function_space_2um as plotter,
)
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as controller,
)


def _assert_tree_equal(left, right):
    for left_leaf, right_leaf in zip(
        jax.tree_util.tree_leaves(left),
        jax.tree_util.tree_leaves(right),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


@pytest.fixture(scope="module")
def production_state():
    tau = jnp.asarray(
        controller.normalized_time_grid(controller.ACTIVE_GRID_SIZE, midpoint=True),
        dtype=jnp.float32,
    )
    parameters = controller.initialize_mlp_parameters()
    flat, unravel, power_from_flat, jacobian = diagnostic.controller_jacobian(
        parameters, tau
    )
    return tau, parameters, flat, unravel, power_from_flat, jacobian


def test_production_seed_and_intermediate_forward_match_controller(production_state):
    tau, parameters, _, _, _, _ = production_state
    explicit = controller.initialize_mlp_parameters(seed=20260901)
    _assert_tree_equal(parameters, explicit)
    intermediate = diagnostic.diagnostic_forward(parameters["P"], tau)
    production_raw = controller.apply_mlp(parameters["P"], tau)
    np.testing.assert_allclose(
        np.asarray(intermediate["raw"]),
        np.asarray(production_raw),
        rtol=2.0e-6,
        atol=2.0e-7,
    )
    assert intermediate["features"].shape == (134, 3)
    assert intermediate["hidden1"].shape == (134, 16)
    assert intermediate["hidden2"].shape == (134, 16)


def test_seed_sweep_has_exact_contract(production_state):
    tau = production_state[0]
    rows, seeds, raw, power = diagnostic.kaiming_seed_sweep(tau)
    assert len(rows) == 100
    assert seeds.tolist() == [20260901, *range(99)]
    assert sum(row["is_production"] for row in rows) == 1
    assert rows[0]["is_production"] == 1
    assert raw.shape == (100, 134)
    assert power.shape == (100, 134)
    assert np.all(np.isfinite(raw))
    assert np.all(np.isfinite(power))


def test_random_output_head_probe_does_not_mutate_production(production_state):
    tau, parameters, _, _, _, _ = production_state
    before = jax.tree_util.tree_map(lambda value: np.asarray(value).copy(), parameters)
    intermediate = diagnostic.diagnostic_forward(parameters["P"], tau)
    result = diagnostic.output_head_probe(intermediate["hidden2"], parameters["P"])
    _assert_tree_equal(before, parameters)
    np.testing.assert_array_equal(
        result["production_weight"],
        np.asarray(parameters["P"]["W_out"]).reshape(-1),
    )
    assert result["random_weights"].shape == (100, 16)
    assert result["random_power"].shape == (100, 134)
    assert np.all(np.isfinite(result["random_power"]))


def test_jacobian_shape_finite_and_jvp_closure(production_state):
    _, _, flat, _, power_from_flat, jacobian = production_state
    matrix = np.asarray(jacobian)
    assert matrix.shape == (134, 689)
    assert np.all(np.isfinite(matrix))
    direction = jnp.linspace(-1.0, 1.0, flat.size, dtype=jnp.float32)
    direction = direction / jnp.linalg.norm(direction)
    _, tangent = jax.jvp(power_from_flat, (flat,), (direction,))
    np.testing.assert_allclose(
        np.asarray(tangent),
        matrix @ np.asarray(direction),
        rtol=2.0e-5,
        atol=2.0e-4,
    )


def test_svd_energy_rank_and_couplings_are_derived_from_one_jacobian(
    production_state,
):
    tau, _, _, _, _, jacobian = production_state
    analysis = diagnostic.analyze_jacobian(jacobian, tau)
    matrix = np.asarray(jacobian, dtype=np.float64)
    singular_values = analysis["singular_values"]
    energy = singular_values**2
    expected_rank = np.sum(energy) ** 2 / np.sum(energy**2)
    assert analysis["effective_rank"] == pytest.approx(expected_rank)
    for count in (1, 2, 5, 10):
        assert analysis["energy_fractions"][f"top_{count}"] == pytest.approx(
            np.sum(energy[:count]) / np.sum(energy)
        )
    for name, direction in analysis["directions"].items():
        assert analysis["couplings"][name] == pytest.approx(
            np.linalg.norm(matrix.T @ direction)
        )
    for mode in range(6):
        values = analysis["left"][:, mode]
        assert values[int(np.argmax(np.abs(values)))] >= 0.0


def _write_synthetic_artifacts(root):
    tau = np.linspace(0.0, 1.0, 134, dtype=np.float32)
    sweep_power = np.stack(
        [500.0 + 100.0 * np.sin((index % 7 + 1) * tau) for index in range(100)]
    ).astype(np.float32)
    hidden1 = np.stack(
        [np.sin((channel + 1) * tau) for channel in range(16)], axis=1
    ).astype(np.float32)
    hidden2 = np.stack(
        [np.cos((channel + 1) * tau) for channel in range(16)], axis=1
    ).astype(np.float32)
    contributions = hidden2 * np.linspace(-0.03, 0.03, 16, dtype=np.float32)
    contribution_sum = np.sum(contributions, axis=1)
    production_raw = contribution_sum + np.float32(0.1)
    random_power = np.stack(
        [500.0 + (index + 1) * np.sin(tau) for index in range(100)]
    ).astype(np.float32)
    singular_values = np.geomspace(100.0, 1.0e-5, 134)
    modes = np.stack(
        [np.cos((mode + 1) * np.pi * tau) for mode in range(6)], axis=1
    )
    arrays_path = root / "arrays.npz"
    summary_path = root / "summary.json"
    np.savez_compressed(
        arrays_path,
        tau_active=tau,
        sweep_power=sweep_power,
        sweep_is_production=np.asarray([1, *([0] * 99)], dtype=np.int8),
        hidden1=hidden1,
        hidden2=hidden2,
        output_head_contributions=contributions,
        output_head_contribution_sum=contribution_sum,
        production_raw=production_raw,
        production_head_bias=np.asarray(0.1, dtype=np.float32),
        random_head_power=random_power,
        production_power=500.0 * (1.0 + np.tanh(production_raw)),
        singular_values=singular_values,
        leading_left_modes=modes,
    )
    summary_path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    return arrays_path, summary_path


def test_synthetic_artifacts_render_all_six_pngs_without_simulation(tmp_path):
    arrays_path, summary_path = _write_synthetic_artifacts(tmp_path)
    paths = plotter.render_all(arrays_path, summary_path, tmp_path / "figures")
    assert set(paths) == {
        "kaiming_seed_sweep_power",
        "kaiming_seed_statistics",
        "hidden_temporal_activity",
        "output_head_contributions",
        "jacobian_singular_spectrum",
        "jacobian_leading_power_modes",
    }
    for path in paths.values():
        assert Path(path).is_file()
        assert Path(path).suffix == ".png"
        assert Path(path).stat().st_size > 0
