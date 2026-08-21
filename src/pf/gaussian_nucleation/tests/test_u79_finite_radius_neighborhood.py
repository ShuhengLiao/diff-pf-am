"""Small contracts for the fixed u79 finite-radius neighborhood probe."""

import csv

import numpy as np

from src.pf.tasks.stochastic_gradient.probe_u79_finite_radius_neighborhood_5um import (
    CSV_FIELDS,
    DIRECTION_LABELS,
    RADII,
    _write_csv,
    conditionally_compute_selected_diagnostics,
    fixed_candidates,
    load_center_state,
    select_best_candidate,
    strictly_improves,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    process_from_q,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    EXPECTED_NORMALIZERS,
)


def test_fixed_candidates_have_exact_order_and_three_radii():
    center = np.asarray((0.4482031465, -0.4292704463))
    candidates = fixed_candidates(center)
    assert len(candidates) == 24
    assert [candidate["radius"] for candidate in candidates] == [
        radius for radius in RADII for _ in DIRECTION_LABELS
    ]
    assert [candidate["direction"] for candidate in candidates] == list(
        DIRECTION_LABELS
    ) * len(RADII)
    for candidate in candidates:
        np.testing.assert_allclose(
            np.linalg.norm(candidate["delta_q"]), candidate["radius"], rtol=1.0e-14
        )
        actual = np.asarray(candidate["q"], dtype=np.float64) - center
        np.testing.assert_allclose(actual, candidate["delta_q"], atol=3.0e-8)


def _candidate(identifier, loss, *, radius=0.05, direction_index=0, eligible=True):
    return {
        "row_kind": "candidate",
        "candidate_id": identifier,
        "eligible": eligible,
        "L_image": loss,
        "radius": radius,
        "direction_index": direction_index,
    }


def test_selection_excludes_invalid_and_uses_deterministic_tie_break():
    rows = [
        {"row_kind": "center", "L_image": 1.0},
        _candidate("invalid", 0.1, eligible=False),
        _candidate("outer", 0.8, radius=0.10, direction_index=0),
        _candidate("later", 0.8, radius=0.02, direction_index=3),
        _candidate("winner", 0.8, radius=0.02, direction_index=1),
    ]
    assert select_best_candidate(rows)["candidate_id"] == "winner"


def test_strict_improvement_and_conditional_gradient_call():
    center = {"L_image": 1.0}
    equal = {"L_image": 1.0}
    lower = {"L_image": np.nextafter(1.0, 0.0)}
    calls = []

    def compute():
        calls.append(True)
        return {"gradient_norm": 2.0}

    assert not strictly_improves(center, equal)
    assert not conditionally_compute_selected_diagnostics(center, equal, compute)
    assert calls == []
    assert strictly_improves(center, lower)
    assert conditionally_compute_selected_diagnostics(center, lower, compute)
    assert calls == [True]
    assert lower["gradient_norm"] == 2.0


def _write_center_inputs(raw_path, audit_path):
    raw_fields = (
        "global_update",
        "boundary_beta",
        "S0",
        "C0",
        "B0",
        "qP",
        "qv",
        "power_W",
        "velocity_mm_per_s",
        "melt_guard",
        "normalized_style",
        "normalized_content",
        "normalized_boundary",
        "image_loss",
        "fired_count",
        "blocked_count",
        "maximum_opportunities",
        "gradient_qP",
        "gradient_qv",
    )
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=raw_fields)
        writer.writeheader()
        for update in range(50, 101):
            q = np.asarray((update / 200.0, -update / 300.0), dtype=np.float32)
            process = np.asarray(process_from_q(q), dtype=np.float64)
            writer.writerow(
                {
                    "global_update": update,
                    "boundary_beta": 10.0,
                    "S0": EXPECTED_NORMALIZERS[0],
                    "C0": EXPECTED_NORMALIZERS[1],
                    "B0": EXPECTED_NORMALIZERS[2],
                    "qP": q[0],
                    "qv": q[1],
                    "power_W": process[0],
                    "velocity_mm_per_s": process[1],
                    "melt_guard": 0.0,
                    "normalized_style": 0.45,
                    "normalized_content": 0.55,
                    "normalized_boundary": 0.60,
                    "image_loss": 1.10,
                    "fired_count": 1500,
                    "blocked_count": 130,
                    "maximum_opportunities": 8,
                    "gradient_qP": -7.0e-10,
                    "gradient_qv": 1.2e-9,
                }
            )
    audit_fields = (
        "update",
        "production_reproduction_passed",
        "direct_event_closure_passed",
        "total_qP",
        "total_qv",
        "total_q_norm",
        "direct_qP",
        "direct_qv",
        "direct_q_norm",
        "event_qP",
        "event_qv",
        "event_q_norm",
        "direct_event_total_qP",
        "direct_event_total_qv",
        "direct_event_total_q_norm",
        "direct_event_closure_residual_norm",
        "direct_event_closure_limit",
    )
    with audit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=audit_fields)
        writer.writeheader()
        writer.writerow(
            {
                "update": 79,
                "production_reproduction_passed": True,
                "direct_event_closure_passed": True,
                "total_qP": -7.0e-10,
                "total_qv": 1.2e-9,
                "total_q_norm": np.hypot(7.0e-10, 1.2e-9),
                "direct_qP": -8.0e-9,
                "direct_qv": 1.6e-8,
                "direct_q_norm": np.hypot(8.0e-9, 1.6e-8),
                "event_qP": 7.3e-9,
                "event_qv": -1.48e-8,
                "event_q_norm": np.hypot(7.3e-9, 1.48e-8),
                "direct_event_total_qP": -7.0e-10,
                "direct_event_total_qv": 1.2e-9,
                "direct_event_total_q_norm": np.hypot(7.0e-10, 1.2e-9),
                "direct_event_closure_residual_norm": 1.0e-14,
                "direct_event_closure_limit": 3.0e-11,
            }
        )


def test_center_loader_validates_segment_q_process_and_v2_4m(tmp_path):
    raw_path = tmp_path / "raw.csv"
    audit_path = tmp_path / "audit.csv"
    _write_center_inputs(raw_path, audit_path)
    center = load_center_state(raw_path, audit_path)
    assert center["q"].dtype == np.float32
    np.testing.assert_allclose(center["process"], process_from_q(center["q"]))
    np.testing.assert_allclose(center["normalizers"], EXPECTED_NORMALIZERS)
    assert center["audit"]["direct_event_closure_passed"] == "True"


def test_csv_has_25_rows_and_preserves_gradient_field_semantics(tmp_path):
    rows = []
    for index in range(25):
        row = {field: "" for field in CSV_FIELDS}
        row.update(
            {
                "row_kind": "center" if index == 0 else "candidate",
                "candidate_id": "u79" if index == 0 else f"candidate-{index}",
                "gradient_source": "trajectory+V2-4M" if index == 0 else "",
                "gradient_norm": 1.0e-9 if index == 0 else "",
            }
        )
        rows.append(row)
    path = tmp_path / "neighborhood.csv"
    _write_csv(path, rows)
    loaded = list(csv.DictReader(path.open()))
    assert len(loaded) == 25
    assert loaded[0]["gradient_source"] == "trajectory+V2-4M"
    assert all(row["gradient_norm"] == "" for row in loaded[1:])
