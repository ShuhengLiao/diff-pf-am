from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.pf.tasks.stochastic_gradient import (
    plot_bspline_roi_design_50step_2um as plotting,
)
from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_10step_2um as base,
)
from src.pf.tasks.stochastic_gradient import (
    run_bspline_roi_design_50step_2um as design,
)
from src.pf.tasks.stochastic_gradient.diagnose_bspline_time_control_2um import (
    _build_basis,
)


def _auxiliary(style, content):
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


def _write_morphology_archive(path):
    shape = (2, 1, 3)
    eta = np.zeros((4, 6, 2), dtype=np.float32)
    eta[..., 0] = 1.0
    eta[:, 1::2, 0] = 0.0
    eta[:, 1::2, 1] = 1.0
    maximum = np.tile(
        np.asarray((1800, 1800, 1600, 1600, 1800, 1600), dtype=np.float32),
        (4, 1),
    )
    target_power = np.concatenate((np.full(67, 600.0), np.full(67, 100.0)))
    powers = np.vstack((np.full((3, 134), 190.0), target_power)).astype(
        np.float32
    )
    np.savez_compressed(
        path,
        schema_version=np.asarray(1, dtype=np.int32),
        labels=np.asarray(("Initial u0", "Best u50", "Final u50", "Target")),
        state_roles=np.asarray(("initial", "best", "final", "target")),
        eta=eta,
        maximum_temperature=maximum,
        shape_zyx=np.asarray(shape, dtype=np.int32),
        spacing_mm=np.asarray((0.002, 0.002, 0.002), dtype=np.float64),
        xz_index=np.asarray(0, dtype=np.int32),
        liquidus_temperature=np.asarray(1723.0, dtype=np.float64),
        colors=np.asarray(((0.8, 0.2, 0.2), (0.2, 0.4, 0.8)), dtype=np.float32),
        state_seeds=np.asarray((2, 2, 2, 1), dtype=np.int32),
        candidate_updates=np.asarray((0, 50, 50), dtype=np.int32),
        candidate_coefficients_W=np.full((3, 12), 190.0, dtype=np.float32),
        power_schedules_W=powers,
        basis_tau=np.linspace(0.0, 1.0, 134),
        fixed_velocity_mm_per_s=np.asarray(700.0, dtype=np.float32),
    )


def test_fixed_50_step_contract_is_applied_and_restored(monkeypatch):
    observed = {}

    def fake_run(arguments):
        observed["arguments"] = arguments
        observed["updates"] = base.N_UPDATES
        observed["learning_rate"] = base.LEARNING_RATE
        return "complete"

    previous = (base.N_UPDATES, base.LEARNING_RATE)
    monkeypatch.setattr(base, "run", fake_run)
    assert design.run("arguments") == "complete"
    assert observed == {
        "arguments": "arguments",
        "updates": 50,
        "learning_rate": 0.1,
    }
    assert (base.N_UPDATES, base.LEARNING_RATE) == previous


def test_fail_closed_report_identifies_nonfinite_gradient(tmp_path):
    state = {
        "total_loss": 2.0,
        "finite": True,
        "overflow_count": 0,
        "invalid_time_count": 0,
        "ordering_error_count": 0,
        "software_valid": True,
        "P_min": 100.0,
        "P_mean": 200.0,
        "P_max": 300.0,
        "P_front_mean": 250.0,
        "P_back_mean": 150.0,
        "P_front_minus_back": 100.0,
    }
    gradient = np.ones(12)
    gradient[6] = np.nan
    reasons = base._invalid_state_reasons(state, gradient)
    assert reasons == ["nonfinite_gradient_coefficients=7"]
    path = tmp_path / "failure.json"
    base._record_fail_closed(path, 17, state, reasons)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["attempted_update"] == 17
    assert report["reasons"] == ["nonfinite_gradient_coefficients=7"]


def test_offline_50_step_plotting_uses_all_states_without_forward(tmp_path):
    output = tmp_path / "run"
    (output / "reports").mkdir(parents=True)
    (output / "numpy").mkdir()
    _, _, basis, _ = _build_basis()
    states = []
    for update in range(51):
        coefficients = np.linspace(190.0, 190.0 + 0.02 * update, 12)
        auxiliary = _auxiliary(2.0 - 0.01 * update, 3.0 - 0.01 * update)
        total = (
            base.reachability.STYLE_WEIGHT
            * auxiliary["style_raw"]
            / base.reachability.EXPECTED_S0
            + base.reachability.CONTENT_WEIGHT
            * auxiliary["content_raw"]
            / base.reachability.EXPECTED_C0
        )
        row = base._state_record(
            update,
            "target-melt-masked",
            coefficients,
            basis @ coefficients,
            total,
            auxiliary,
            1.0,
        )
        row["best_update_so_far"] = update
        row["best_loss_so_far"] = total
        states.append(row)
    transitions = []
    for update in range(50):
        current = np.linspace(190.0, 190.0 + 0.02 * update, 12)
        post = np.linspace(190.0, 190.0 + 0.02 * (update + 1), 12)
        projection = base.projection_diagnostics(current, post)
        gradient = np.linspace(-1.0, 1.0, 12) * (update + 1)
        transitions.append(base._update_record(update, gradient, projection))
    for path, rows, fieldnames in (
        (output / "reports/states.csv", states, base.state_fieldnames()),
        (output / "reports/updates.csv", transitions, base.update_fieldnames()),
    ):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    (output / "reports/summary.json").write_text(
        json.dumps({"complete": True, "software_valid": True, "best_update": 50}),
        encoding="utf-8",
    )
    _write_morphology_archive(output / "numpy/morphology_forward_states.npz")
    paths = plotting.render_all(output)
    assert len(paths) == 5
    for path in paths.values():
        assert path.is_file()
        assert path.with_suffix(".svg").is_file()
        assert path.with_suffix(".pdf").is_file()
    assert base.N_UPDATES == 10

    tree = ast.parse(Path(plotting.__file__).read_text(encoding="utf-8"))
    names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not names.intersection(
        {"make_hard_v2_forward", "make_hard_v2_backward_forward", "value_and_grad"}
    )
