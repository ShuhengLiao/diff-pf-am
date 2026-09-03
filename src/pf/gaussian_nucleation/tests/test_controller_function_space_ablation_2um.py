import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as diagnostic,
)
from src.pf.tasks.stochastic_gradient import (
    plot_controller_function_space_ablation_2um as plotter,
)
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as production,
)


@pytest.fixture(scope="module")
def tau():
    return jnp.asarray(
        production.normalized_time_grid(
            production.ACTIVE_GRID_SIZE, midpoint=True
        ),
        dtype=jnp.float32,
    )


@pytest.fixture(scope="module")
def jacobians(tau):
    no_bias = diagnostic.initialize_swiglu_no_output_bias()
    mozaffar = diagnostic.initialize_mozaffar_repo_parameters()
    no_bias_jacobian = diagnostic._jacobian_case(
        no_bias,
        tau,
        diagnostic.apply_swiglu_no_output_bias_power,
        diagnostic.NO_BIAS_PARAMETER_COUNT,
    )
    mozaffar_jacobian = diagnostic._jacobian_case(
        mozaffar,
        tau,
        diagnostic.apply_mozaffar_repo_power,
        diagnostic.MOZAFFAR_PARAMETER_COUNT,
    )
    return no_bias_jacobian, mozaffar_jacobian


def test_no_bias_removes_only_production_output_bias(tau):
    original = production.initialize_mlp_parameters()["P"]
    no_bias = diagnostic.initialize_swiglu_no_output_bias()
    assert set(no_bias) == set(original) - {"b_out"}
    for name in no_bias:
        np.testing.assert_array_equal(
            np.asarray(no_bias[name]), np.asarray(original[name])
        )
    assert diagnostic._parameter_count(no_bias) == 688
    expected_raw = production.apply_mlp(original, tau) - original["b_out"][0]
    actual_raw = diagnostic.apply_swiglu_no_output_bias_raw(no_bias, tau)
    np.testing.assert_allclose(actual_raw, expected_raw, rtol=0.0, atol=2.0e-7)
    assert np.all(np.isfinite(np.asarray(actual_raw)))


def test_mozaffar_seed_one_matches_repository_numerical_regression():
    parameters = diagnostic.initialize_mozaffar_repo_parameters(seed=1)
    assert diagnostic._parameter_count(parameters) == 2801
    np.testing.assert_array_equal(
        np.asarray(parameters["W1"])[0],
        np.asarray(
            [13.262723922729492, -4.994970321655273, -4.312504291534424],
            dtype=np.float32,
        ),
    )
    assert float(parameters["b1"][0]) == pytest.approx(-0.10323252528905869)
    np.testing.assert_array_equal(
        np.asarray(parameters["W2"])[0, :3],
        np.asarray(
            [-0.11044702678918839, -0.6173620820045471, 0.5627610683441162],
            dtype=np.float32,
        ),
    )
    assert float(parameters["b2"][0]) == pytest.approx(-0.33902856707572937)
    np.testing.assert_array_equal(
        np.asarray(parameters["W3"])[0, :3],
        np.asarray(
            [-0.6497435569763184, -0.33724692463874817, -0.1568675935268402],
            dtype=np.float32,
        ),
    )
    assert float(parameters["b3"][0]) == pytest.approx(0.38049742579460144)

    result = diagnostic.apply_mozaffar_repo(
        parameters, jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)
    )
    np.testing.assert_allclose(
        result["preactivation"],
        [
            -1.1248126029968262,
            0.4554450213909149,
            1.50712251663208,
            2.438053846359253,
            -0.8127020597457886,
        ],
        rtol=2.0e-6,
        atol=2.0e-6,
    )
    np.testing.assert_allclose(
        result["normalized_power_factor"],
        [
            0.09538179636001587,
            0.713182270526886,
            0.9532135128974915,
            0.9924310445785522,
            0.1644608974456787,
        ],
        rtol=2.0e-6,
        atol=2.0e-6,
    )
    np.testing.assert_allclose(
        result["comparison_power_W"],
        [
            95.38179779052734,
            713.1822509765625,
            953.2135009765625,
            992.4310302734375,
            164.4608917236328,
        ],
        rtol=2.0e-6,
        atol=2.0e-3,
    )


def test_mozaffar_rng_is_row_interleaved():
    parameters = diagnostic.initialize_mozaffar_repo_parameters(seed=1)
    rng = np.random.RandomState(1)
    expected_weight_row = (
        rng.randn(3) * np.sqrt(2.0 / 3.0) * 10.0
    ).astype(np.float32)
    expected_bias = np.float32(rng.uniform(-0.5, 0.5))
    np.testing.assert_array_equal(parameters["W1"][0], expected_weight_row)
    np.testing.assert_array_equal(parameters["b1"][0], expected_bias)


def test_jacobians_have_expected_shapes_and_are_finite(jacobians):
    no_bias, mozaffar = jacobians
    assert no_bias["matrix"].shape == (134, 688)
    assert mozaffar["matrix"].shape == (134, 2801)
    assert np.all(np.isfinite(no_bias["matrix"]))
    assert np.all(np.isfinite(mozaffar["matrix"]))


def test_seed_sweeps_have_one_hundred_unique_reference_rows(tau):
    no_bias_rows, no_bias_raw, no_bias_power = diagnostic._sweep(
        "swiglu_no_output_bias",
        diagnostic.NO_BIAS_SEEDS,
        production.CONTROLLER_INITIALIZATION_SEED,
        diagnostic.initialize_swiglu_no_output_bias,
        lambda parameters: (
            diagnostic.apply_swiglu_no_output_bias_raw(parameters, tau),
            diagnostic.apply_swiglu_no_output_bias_power(parameters, tau),
        ),
    )
    mozaffar_rows, mozaffar_raw, mozaffar_power = diagnostic._sweep(
        "mozaffar_repo",
        diagnostic.MOZAFFAR_SEEDS,
        diagnostic.MOZAFFAR_DEMO_SEED,
        diagnostic.initialize_mozaffar_repo_parameters,
        lambda parameters: (
            diagnostic.apply_mozaffar_repo(parameters, tau)["preactivation"],
            diagnostic.apply_mozaffar_repo_power(parameters, tau),
        ),
    )
    assert len(no_bias_rows) == len(mozaffar_rows) == 100
    assert sum(row["is_reference"] for row in no_bias_rows) == 1
    assert sum(row["is_reference"] for row in mozaffar_rows) == 1
    assert no_bias_raw.shape == no_bias_power.shape == (100, 134)
    assert mozaffar_raw.shape == mozaffar_power.shape == (100, 134)
    assert np.all(np.isfinite(no_bias_power))
    assert np.all(np.isfinite(mozaffar_power))


def _synthetic_case(curve_std, curve_peak, rank, top_one, constant, high_low):
    return {
        "curve": {
            "power_std_W": curve_std,
            "power_peak_to_peak_W": curve_peak,
        },
        "participation_ratio_effective_rank": rank,
        "squared_energy_fractions": {"top_1": top_one},
        "couplings": {
            "constant": constant,
            "high_low": high_low,
            "high_low_over_constant": high_low / constant,
        },
    }


def test_synthetic_artifacts_render_exactly_four_pngs(tmp_path):
    tau = np.linspace(0.0, 1.0, 134, dtype=np.float32)
    arrays = {"tau_active": tau}
    for case_index, case in enumerate(plotter.CASE_ORDER, start=1):
        power_key, reference_key = plotter.SWEEP_KEYS[case]
        spectrum_key = plotter.SPECTRUM_KEYS[case]
        mode_key = plotter.MODE_KEYS[case]
        arrays[power_key] = np.stack(
            [
                500.0
                + 100.0
                * np.sin((seed % 7 + case_index) * np.pi * tau)
                for seed in range(100)
            ]
        ).astype(np.float32)
        arrays[reference_key] = np.asarray([1, *([0] * 99)], dtype=np.int8)
        arrays[spectrum_key] = np.geomspace(
            1000.0 * case_index, 1.0e-6, 134
        )
        arrays[mode_key] = np.stack(
            [np.cos((mode + 1) * np.pi * tau) for mode in range(6)], axis=1
        )
    arrays_path = tmp_path / "arrays.npz"
    summary_path = tmp_path / "summary.json"
    np.savez_compressed(arrays_path, **arrays)
    summary_path.write_text(
        json.dumps(
            {
                "cases": {
                    case: _synthetic_case(
                        case_index,
                        4.0 * case_index,
                        1.0 + case_index,
                        0.99 - 0.1 * case_index,
                        1000.0 * case_index,
                        100.0 * case_index,
                    )
                    for case_index, case in enumerate(
                        plotter.CASE_ORDER, start=1
                    )
                }
            }
        ),
        encoding="utf-8",
    )
    paths = plotter.render_all(arrays_path, summary_path, tmp_path / "figures")
    assert set(paths) == {
        "controller_seed_sweep_compare",
        "controller_jacobian_spectrum_compare",
        "controller_leading_modes_compare",
        "controller_function_space_summary",
    }
    for path in paths.values():
        assert Path(path).is_file()
        assert Path(path).suffix == ".png"
        assert Path(path).stat().st_size > 0
