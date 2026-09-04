from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.pf.tasks.stochastic_gradient import (
    plot_bspline_roi_design_10step_2um as plotting,
)
from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as design,
)
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    _build_basis,
)


def test_basis_is_exact_reuse_and_constant_coefficients_stay_constant():
    tau, knots, basis, greville = _build_basis()
    assert tau.shape == (134,)
    assert knots.shape == (16,)
    assert basis.shape == (134, 12)
    assert greville.shape == (12,)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(basis @ np.full(12, 190.0), 190.0, atol=1e-10)


def test_target_schedule_is_exact_hard_67_by_67_split():
    target = np.concatenate(
        (np.full(67, 600.0, dtype=np.float32), np.full(67, 100.0, dtype=np.float32))
    )
    checks = design.reachability._target_schedule_checks(target)
    assert all(checks.values())
    assert target[66] == 600.0
    assert target[67] == 100.0


def test_roi_modes_differ_only_by_fixed_edge_mask():
    boundary = np.linspace(0.0, 1.0, 101 * 499, dtype=np.float32).reshape(101, 499)
    support = np.zeros_like(boundary, dtype=bool)
    support[10:80, 30:400] = True
    rectangular = design.apply_roi_mode(boundary, support, "rectangular")
    masked = design.apply_roi_mode(boundary, support, "target-melt-masked")
    np.testing.assert_array_equal(rectangular, boundary)
    np.testing.assert_array_equal(masked[support], boundary[support])
    assert np.all(masked[~support] == 0.0)


def test_target_melt_support_uses_target_temperature_only():
    shape = (50, 100, 260)
    maximum = np.zeros(shape, dtype=np.float32)
    bbox_values = np.zeros((50, 249), dtype=np.float32)
    bbox_values.reshape(-1)[: design.EXPECTED_TARGET_MELT_CELLS] = 1800.0
    maximum[:, 50, 4:253] = bbox_values
    target = {
        "shape_zyx": shape,
        "xz_index": 50,
        "fixed_observation_bbox": (0, 50, 4, 253),
        "maximum_temperature": maximum.reshape(-1),
        "liquidus_temperature": 1723.0,
    }
    cells, edge = design.target_melt_support(target)
    assert cells.shape == (50, 249)
    assert int(cells.sum()) == 7139
    assert edge.shape == (101, 499)


def test_projection_records_raw_and_actual_delta_and_bound_hits():
    current = np.full(12, 350.0)
    raw = current + np.linspace(-400.0, 400.0, 12)
    values = design.projection_diagnostics(current, raw)
    assert values["post"][0] == 0.0
    assert values["post"][-1] == 700.0
    assert values["clipped_low"][0]
    assert values["clipped_high"][-1]
    np.testing.assert_allclose(values["delta_actual"], values["post"] - current)
    np.testing.assert_allclose(
        values["projection_correction"], values["post"] - raw
    )


def _auxiliary(style=2.0, content=3.0):
    return {
        "style_raw": style,
        "content_raw": content,
        "fired": np.asarray((True, False)),
        "blocked": np.asarray((False, True, True)),
        "maximum_opportunities": 4,
        "finite": True,
        "overflow_count": 0,
        "invalid_time_count": 0,
        "ordering_error_count": 0,
    }


def test_state_and_transition_tables_preserve_all_requested_values():
    coefficients = np.linspace(180.0, 200.0, 12)
    _, _, basis, _ = _build_basis()
    power = basis @ coefficients
    auxiliary = _auxiliary()
    total = (
        design.reachability.STYLE_WEIGHT * auxiliary["style_raw"]
        / design.reachability.EXPECTED_S0
        + design.reachability.CONTENT_WEIGHT * auxiliary["content_raw"]
        / design.reachability.EXPECTED_C0
    )
    state = design._state_record(
        0, "rectangular", coefficients, power, total, auxiliary, 1.25
    )
    assert state["software_valid"]
    assert len([name for name in state if name.startswith("P_bin_")]) == 134
    assert len([name for name in state if name.startswith("c_")]) == 12
    projection = design.projection_diagnostics(coefficients, coefficients - 0.05)
    update = design._update_record(0, np.arange(-6, 6, dtype=np.float64), projection)
    assert update["from_update"] == 0
    assert update["to_update"] == 1
    assert len([name for name in update if name.startswith("gradient_c_")]) == 12
    assert len([name for name in update if name.startswith("delta_actual_c_")]) == 12


def _synthetic_morphology_archive(path):
    _, _, basis, _ = _build_basis()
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
    }
    experiment = {
        "basis_host": basis,
        "basis_tau_host": np.linspace(0.0, 1.0, 134),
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
        "best_update": 4,
    }
    panels = (
        ("Initial u0", "initial", states[0]),
        ("Best u4", "best", states[1]),
        ("Final u10", "final", states[2]),
        ("Target", "target", target),
    )
    coefficients = (
        np.full(12, 190.0),
        np.linspace(190.0, 191.0, 12),
        np.linspace(190.0, 192.0, 12),
    )
    design.save_morphology_archive(path, experiment, panels, coefficients)


def test_morphology_archive_round_trip_preserves_shapes_and_dtypes(tmp_path):
    path = tmp_path / "states.npz"
    _synthetic_morphology_archive(path)
    values = design.load_morphology_archive(path)
    assert values["eta"].shape == (4, 6, 2)
    assert values["eta"].dtype == np.float32
    assert values["maximum_temperature"].dtype == np.float32
    assert tuple(values["state_roles"]) == ("initial", "best", "final", "target")
    assert values["candidate_coefficients_W"].shape == (3, 12)


def test_offline_plotting_creates_five_requested_formats_without_forward(tmp_path):
    output = tmp_path / "run"
    (output / "reports").mkdir(parents=True)
    (output / "numpy").mkdir()
    _, _, basis, _ = _build_basis()
    state_rows = []
    for update in range(11):
        coefficients = np.linspace(190.0, 190.0 + 0.1 * update, 12)
        power = basis @ coefficients
        auxiliary = _auxiliary(style=2.0 - 0.01 * update, content=3.0 - 0.01 * update)
        total = (
            design.reachability.STYLE_WEIGHT * auxiliary["style_raw"]
            / design.reachability.EXPECTED_S0
            + design.reachability.CONTENT_WEIGHT * auxiliary["content_raw"]
            / design.reachability.EXPECTED_C0
        )
        row = design._state_record(
            update, "rectangular", coefficients, power, total, auxiliary, 1.0
        )
        row["best_update_so_far"] = update
        row["best_loss_so_far"] = total
        state_rows.append(row)
    update_rows = []
    for update in range(10):
        current = np.linspace(190.0, 190.0 + 0.1 * update, 12)
        post = np.linspace(190.0, 190.0 + 0.1 * (update + 1), 12)
        projection = design.projection_diagnostics(current, post)
        gradient = np.linspace(-1.0, 1.0, 12) * (update + 1)
        update_rows.append(design._update_record(update, gradient, projection))
    design._atomic_csv(
        output / "reports" / "states.csv", state_rows, design.state_fieldnames()
    )
    design._atomic_csv(
        output / "reports" / "updates.csv", update_rows, design.update_fieldnames()
    )
    (output / "reports" / "summary.json").write_text(
        json.dumps(
            {
                "complete": True,
                "software_valid": True,
                "best_update": 10,
            }
        ),
        encoding="utf-8",
    )
    _synthetic_morphology_archive(output / "numpy" / "morphology_forward_states.npz")
    paths = plotting.render_all(output)
    assert len(paths) == 5
    for path in paths.values():
        assert path.is_file()
        assert path.with_suffix(".svg").is_file()
        assert path.with_suffix(".pdf").is_file()
    assert not list((output / "figures").glob("*.tif*"))

    tree = ast.parse(Path(plotting.__file__).read_text(encoding="utf-8"))
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "make_hard_v2_forward" not in called_names
    assert "make_hard_v2_backward_forward" not in called_names
    assert "value_and_grad" not in called_names


def test_startup_path_does_not_request_gradient_compilation():
    source = Path(design.__file__).read_text(encoding="utf-8")
    assert "compile_gradient=not arguments.startup_only" in source
    assert 'if arguments.startup_only:' in source
