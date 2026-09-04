from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.pf.tasks.stochastic_gradient import (
    plot_normalized_bspline_roi_design_50step_2um as plotting,
)
from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as base,
)
from src.pf.tasks.stochastic_gradient import (
    run_normalized_bspline_roi_design_50step_2um as design,
)
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    _build_basis,
)


def _auxiliary(style=2.0, content=3.0):
    return {
        "style_raw": style,
        "content_raw": content,
        "fired": np.asarray((True, False)),
        "blocked": np.asarray((False, True)),
        "maximum_opportunities": 4,
        "finite": True,
        "overflow_count": 0,
        "invalid_time_count": 0,
        "ordering_error_count": 0,
    }


def _loss(auxiliary):
    return (
        base.reachability.STYLE_WEIGHT
        * auxiliary["style_raw"]
        / base.reachability.EXPECTED_S0
        + base.reachability.CONTENT_WEIGHT
        * auxiliary["content_raw"]
        / base.reachability.EXPECTED_C0
    )


def test_q0_uses_exact_existing_basis_and_reconstructs_190_W():
    tau, knots, basis, greville = _build_basis()
    q0 = np.full(12, design.INITIAL_Q)
    power = design.power_from_q(q0, basis)
    assert tau.shape == (134,)
    assert knots.shape == (16,)
    assert basis.shape == (134, 12)
    assert greville.shape == (12,)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(design.POWER_SCALE_W * q0, 190.0, atol=1e-12)
    np.testing.assert_allclose(power, 190.0, rtol=1e-12, atol=1e-10)


def test_q_gradient_is_700_times_equivalent_c_gradient():
    import jax
    import jax.numpy as jnp

    _, _, basis, _ = _build_basis()
    basis_device = jnp.asarray(basis, dtype=jnp.float32)
    q = jnp.linspace(0.2, 0.4, 12, dtype=jnp.float32)
    c = design.POWER_SCALE_W * q

    def loss_c(values):
        power = basis_device @ values
        return jnp.mean(power**2)

    def loss_q(values):
        power = design.POWER_SCALE_W * (basis_device @ values)
        return jnp.mean(power**2)

    gradient_c = np.asarray(jax.grad(loss_c)(c))
    gradient_q = np.asarray(jax.grad(loss_q)(q))
    np.testing.assert_allclose(
        gradient_q,
        design.POWER_SCALE_W * gradient_c,
        rtol=3.0e-6,
        atol=2.0e-3,
    )


def test_adam_first_step_is_about_point_zero_one_q_and_seven_W():
    import jax.numpy as jnp
    import optax

    q = jnp.full((12,), design.INITIAL_Q, dtype=jnp.float32)
    optimizer = optax.adam(
        design.LEARNING_RATE,
        b1=design.BETA1,
        b2=design.BETA2,
        eps=design.ADAM_EPSILON,
    )
    state = optimizer.init(q)
    updates, state_after = optimizer.update(jnp.ones_like(q), state, q)
    raw = optax.apply_updates(q, updates)
    projection = design.projection_diagnostics(np.asarray(q), np.asarray(raw))
    np.testing.assert_allclose(projection["delta_actual"], -0.01, atol=2e-6)
    np.testing.assert_allclose(
        design.POWER_SCALE_W * projection["delta_actual"], -7.0, atol=2e-3
    )
    assert int(state_after[0].count) == 1


def test_projection_and_update_schema_preserve_physical_deltas_and_bounds():
    current = np.full(12, 0.5)
    raw = current + np.linspace(-0.7, 0.7, 12)
    projection = design.projection_diagnostics(current, raw)
    row = design._update_record(7, np.linspace(-2.0, 2.0, 12), projection)
    assert projection["post"][0] == 0.0
    assert projection["post"][-1] == 1.0
    assert row["clipped_low_q_01"]
    assert row["clipped_high_q_12"]
    np.testing.assert_allclose(
        row["delta_c_equivalent_W_01"],
        700.0 * row["delta_actual_q_01"],
    )
    assert len([name for name in row if name.startswith("gradient_q_")]) == 12
    assert len([name for name in row if name.startswith("q_raw_post_")]) == 12


def test_state_schema_contains_q_controls_and_all_power_bins():
    _, _, basis, _ = _build_basis()
    q = np.linspace(0.2, 0.4, 12)
    auxiliary = _auxiliary()
    row = design._state_record(
        0,
        "rectangular",
        q,
        design.power_from_q(q, basis),
        _loss(auxiliary),
        auxiliary,
        1.0,
    )
    assert row["software_valid"]
    assert len([name for name in row if name.startswith("q_")]) == 12
    assert len([name for name in row if name.startswith("c_equivalent_")]) == 12
    assert len([name for name in row if name.startswith("P_bin_")]) == 134


def test_negative_contrast_is_not_a_fail_closed_reason():
    state = {
        "total_loss": 2.0,
        "finite": True,
        "overflow_count": 0,
        "invalid_time_count": 0,
        "ordering_error_count": 0,
        "software_valid": True,
        "P_min": 100.0,
        "P_mean": 190.0,
        "P_max": 300.0,
        "P_front_minus_back": -50.0,
    }
    assert design._invalid_state_reasons(state, np.full(12, 0.3)) == []
    gradient = np.ones(12)
    gradient[4] = np.nan
    assert design._invalid_state_reasons(state, np.full(12, 0.3), gradient) == [
        "nonfinite_q_gradient_indices=5"
    ]


def _synthetic_morphology_archive(path):
    _, knots, basis, greville = _build_basis()
    shape = (2, 1, 3)
    eta = np.zeros((6, 2), dtype=np.float32)
    eta[:, 0] = 1.0
    eta[1::2, 0] = 0.0
    eta[1::2, 1] = 1.0
    maximum = np.asarray((1800, 1800, 1600, 1600, 1800, 1600), dtype=np.float32)
    states = [
        {"eta": eta.copy(), "maximum_temperature": maximum.copy()}
        for _ in range(3)
    ]
    target = {
        "eta": eta.copy(),
        "maximum_temperature": maximum.copy(),
        "colors": np.asarray(((0.8, 0.2, 0.2), (0.2, 0.4, 0.8)), dtype=np.float32),
        "P_active": np.concatenate((np.full(67, 600.0), np.full(67, 100.0))),
        "sha256": "target-sha",
    }
    experiment = {
        "basis_host": basis,
        "basis_tau_host": np.linspace(0.0, 1.0, 134),
        "knots_host": knots,
        "greville_host": greville,
        "shape": shape,
        "problem": {
            "shape_zyx": shape,
            "xz_index": 0,
            "config": SimpleNamespace(
                spacing=(0.002, 0.002, 0.002),
                nucleation=SimpleNamespace(liquidus_temperature=1723.0),
            ),
        },
        "target": target,
        "baseline": {"sha256": "baseline-sha"},
        "normalizers": {"sha256": "normalizer-sha"},
        "candidate_sha256": "candidate-sha",
        "best_update": 25,
    }
    panels = (
        ("Initial u0", "initial", states[0]),
        ("Best u25", "best", states[1]),
        ("Final u50", "final", states[2]),
        ("Target", "target", target),
    )
    q_states = (
        np.full(12, design.INITIAL_Q),
        np.linspace(0.2, 0.4, 12),
        np.linspace(0.15, 0.45, 12),
    )
    design.save_morphology_archive(path, experiment, panels, q_states)


def test_morphology_archive_round_trip_preserves_four_roles_and_dtypes(tmp_path):
    path = tmp_path / "states.npz"
    _synthetic_morphology_archive(path)
    values = design.load_morphology_archive(path)
    assert values["eta"].shape == (4, 6, 2)
    assert values["eta"].dtype == np.float32
    assert values["maximum_temperature"].dtype == np.float32
    assert tuple(values["state_roles"]) == ("initial", "best", "final", "target")
    assert values["candidate_q"].shape == (3, 12)
    np.testing.assert_allclose(
        values["candidate_control_values_W"], 700.0 * values["candidate_q"]
    )


def test_summary_records_boundary_events_and_physical_step_scale():
    states = []
    for update in range(51):
        states.append(
            {
                "total_loss": 2.0 - 0.01 * update,
                "P_front_minus_back": -2.0 + 0.1 * update,
            }
        )
    updates = []
    for update in range(50):
        current = np.full(12, 0.5)
        raw = current + 0.001
        if update == 49:
            raw[-1] = 1.1
        updates.append(
            design._update_record(
                update,
                np.linspace(-1.0, 1.0, 12),
                design.projection_diagnostics(current, raw),
            )
        )
    summary = design._summary_diagnostics(states, updates)
    assert summary["earliest_positive_contrast_update"] == 21
    assert summary["contrast_sign_change_updates"] == [21]
    assert summary["any_boundary_hit"]
    assert summary["boundary_hits"][-1]["coefficient"] == 12


def test_offline_plotting_creates_eight_figures_without_forward(tmp_path):
    output = tmp_path / "run"
    (output / "reports").mkdir(parents=True)
    (output / "numpy").mkdir()
    _, _, basis, _ = _build_basis()
    states = []
    for update in range(51):
        q = np.linspace(
            design.INITIAL_Q + 0.0002 * update,
            design.INITIAL_Q - 0.0002 * update,
            12,
        )
        auxiliary = _auxiliary(
            style=2.0 - 0.005 * update,
            content=3.0 - 0.004 * update,
        )
        row = design._state_record(
            update,
            "target-melt-masked",
            q,
            design.power_from_q(q, basis),
            _loss(auxiliary),
            auxiliary,
            1.0,
        )
        row["best_update_so_far"] = update
        row["best_loss_so_far"] = row["total_loss"]
        states.append(row)
    updates = []
    for update in range(50):
        current = np.linspace(
            design.INITIAL_Q + 0.0002 * update,
            design.INITIAL_Q - 0.0002 * update,
            12,
        )
        post = np.linspace(
            design.INITIAL_Q + 0.0002 * (update + 1),
            design.INITIAL_Q - 0.0002 * (update + 1),
            12,
        )
        updates.append(
            design._update_record(
                update,
                np.linspace(-1.0, 1.0, 12) * (update + 1),
                design.projection_diagnostics(current, post),
            )
        )
    base._atomic_csv(output / "reports/states.csv", states, design.state_fieldnames())
    base._atomic_csv(
        output / "reports/updates.csv", updates, design.update_fieldnames()
    )
    (output / "reports/summary.json").write_text(
        json.dumps({"complete": True, "software_valid": True, "best_update": 50}),
        encoding="utf-8",
    )
    _synthetic_morphology_archive(output / "numpy/morphology_forward_states.npz")
    paths = plotting.render_all(output)
    assert len(paths) == 8
    for path in paths.values():
        assert path.is_file()
        assert path.with_suffix(".svg").is_file()
        assert path.with_suffix(".pdf").is_file()
    assert not list((output / "figures").glob("*.tif*"))

    tree = ast.parse(Path(plotting.__file__).read_text(encoding="utf-8"))
    names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not names.intersection(
        {"make_hard_v2_forward", "make_hard_v2_backward_forward", "value_and_grad"}
    )


def test_c_space_internal_builder_keeps_unit_default_power_scale():
    source = Path(base.__file__).read_text(encoding="utf-8")
    assert "power_scale=1.0" in source
    assert 'float(experiment.get("power_scale", 1.0))' in source
    assert "power_scale * (basis_device @ coefficients)" in source


def test_startup_only_does_not_compile_gradient():
    source = Path(design.__file__).read_text(encoding="utf-8")
    assert "compile_gradient=not arguments.startup_only" in source
    assert "if arguments.startup_only:" in source
