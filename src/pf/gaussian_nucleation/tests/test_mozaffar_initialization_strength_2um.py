import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    analyze_controller_function_space_ablation_2um as controller_ablation,
)
from src.pf.tasks.stochastic_gradient import (
    analyze_mozaffar_initialization_strength_2um as diagnostic,
)
from src.pf.tasks.stochastic_gradient import (
    plot_mozaffar_initialization_strength_2um as plotter,
)
from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as production,
)


def _tau():
    return jnp.asarray(
        production.normalized_time_grid(134, midpoint=True), dtype=jnp.float32
    )


def test_alpha_one_exactly_preserves_verified_mozaffar_parameters_and_output():
    base = controller_ablation.initialize_mozaffar_repo_parameters(seed=1)
    scaled = diagnostic.scale_mozaffar_parameters(base, 1.0)
    assert set(scaled) == {"W1", "b1", "W2", "b2", "W3", "b3"}
    for name in base:
        np.testing.assert_array_equal(scaled[name], base[name])
        assert scaled[name].dtype == jnp.float32
    expected = controller_ablation.apply_mozaffar_repo(base, _tau())
    actual = controller_ablation.apply_mozaffar_repo(scaled, _tau())
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


def test_every_parameter_leaf_uses_the_same_alpha():
    base = controller_ablation.initialize_mozaffar_repo_parameters(seed=7)
    alpha = np.float32(0.55)
    scaled = diagnostic.scale_mozaffar_parameters(base, alpha)
    for name in base:
        np.testing.assert_array_equal(
            np.asarray(scaled[name]), np.asarray(base[name]) * alpha
        )
        assert scaled[name].shape == base[name].shape
        assert scaled[name].dtype == base[name].dtype == jnp.float32
    assert controller_ablation._parameter_count(scaled) == 2801


def test_new_alpha_sweeps_each_have_one_hundred_rows_and_finite_power():
    tau = _tau()
    for alpha in diagnostic.NEW_ALPHAS:
        rows, raw, power = diagnostic.sweep_alpha(alpha, tau)
        assert len(rows) == 100
        assert sum(row["is_reference"] for row in rows) == 1
        assert raw.shape == power.shape == (100, 134)
        assert np.all(np.isfinite(raw))
        assert np.all(np.isfinite(power))
        assert set(row["low_bound"] for row in rows) <= {0, 1}
        assert set(row["high_bound"] for row in rows) <= {0, 1}


def test_all_new_alpha_jacobians_are_finite():
    tau = _tau()
    for alpha in diagnostic.NEW_ALPHAS:
        parameters = diagnostic.initialize_scaled_mozaffar_parameters(1, alpha)
        analysis = controller_ablation._jacobian_case(
            parameters,
            tau,
            controller_ablation.apply_mozaffar_repo_power,
            controller_ablation.MOZAFFAR_PARAMETER_COUNT,
        )
        assert analysis["matrix"].shape == (134, 2801)
        assert np.all(np.isfinite(analysis["matrix"]))
        assert np.all(np.isfinite(analysis["singular_values"]))


def test_alpha_one_rows_are_imported_without_initialization(monkeypatch):
    baseline = {
        "mozaffar_sweep_seeds": np.arange(100, dtype=np.int32),
        "mozaffar_sweep_raw": np.zeros((100, 134), dtype=np.float32),
        "mozaffar_sweep_power": np.full((100, 134), 500.0, dtype=np.float32),
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("alpha=1 must not call an initializer")

    monkeypatch.setattr(diagnostic, "initialize_scaled_mozaffar_parameters", forbidden)
    rows, raw, power = diagnostic._import_alpha_one_rows(baseline)
    assert len(rows) == 100
    assert raw.shape == power.shape == (100, 134)
    assert sum(row["is_reference"] for row in rows) == 1


def _synthetic_summary():
    alpha_cases = {}
    for index, alpha in enumerate(diagnostic.ALL_ALPHAS, start=1):
        alpha_cases[diagnostic.alpha_key(alpha)] = {
            "seed_sweep": {
                "low_bound_seed_count": index,
                "high_bound_seed_count": 2 * index,
                "distributions": {
                    "power_std_W": {"median": 10.0 * index},
                    "power_peak_to_peak_W": {"median": 30.0 * index},
                },
            },
            "reference": {
                "participation_ratio_effective_rank": 1.0 + 0.1 * index,
                "squared_energy_fractions": {"top_1": 0.99 - 0.05 * index},
                "couplings": {"high_low_over_constant": 0.05 * index},
            },
        }
    return {
        "alphas": list(diagnostic.ALL_ALPHAS),
        "alpha_cases": alpha_cases,
        "production_baseline": {
            "reference": {
                "participation_ratio_effective_rank": 1.01,
                "squared_energy_fractions": {"top_1": 0.99},
                "couplings": {"high_low_over_constant": 0.06},
            }
        },
    }


def test_synthetic_artifacts_render_exactly_three_pngs(tmp_path):
    alphas = np.asarray(diagnostic.ALL_ALPHAS, dtype=np.float32)
    tau = np.linspace(0.0, 1.0, 134, dtype=np.float32)
    sweep_power = np.stack(
        [
            np.stack(
                [
                    500.0
                    + 350.0
                    * alpha
                    * np.sin((seed % 7 + 1) * np.pi * tau)
                    for seed in range(100)
                ]
            )
            for alpha in alphas
        ]
    ).astype(np.float32)
    sweep_raw = np.arctanh(
        np.clip(sweep_power / 500.0 - 1.0, -0.999, 0.999)
    ).astype(np.float32)
    target = np.concatenate(
        (
            np.full(67, 600.0, dtype=np.float32),
            np.full(67, 100.0, dtype=np.float32),
        )
    )
    arrays_path = tmp_path / "arrays.npz"
    summary_path = tmp_path / "summary.json"
    np.savez_compressed(
        arrays_path,
        alphas=alphas,
        seeds=np.arange(100, dtype=np.int32),
        tau_active=tau,
        target_power=target,
        sweep_raw=sweep_raw,
        sweep_power=sweep_power,
        reference_raw=sweep_raw[:, 1],
        reference_power=sweep_power[:, 1],
        singular_values=np.stack(
            [np.geomspace(1000.0, 1.0e-6, 134) for _ in alphas]
        ),
        leading_left_modes=np.stack(
            [
                np.stack(
                    [np.cos((mode + 1) * np.pi * tau) for mode in range(6)],
                    axis=1,
                )
                for _ in alphas
            ]
        ),
    )
    summary_path.write_text(json.dumps(_synthetic_summary()), encoding="utf-8")
    paths = plotter.render_all(arrays_path, summary_path, tmp_path / "figures")
    assert set(paths) == {
        "mozaffar_alpha_seed_sweeps",
        "mozaffar_alpha_statistics",
        "mozaffar_alpha_function_space",
    }
    for path in paths.values():
        assert Path(path).is_file()
        assert Path(path).suffix == ".png"
        assert Path(path).stat().st_size > 0
