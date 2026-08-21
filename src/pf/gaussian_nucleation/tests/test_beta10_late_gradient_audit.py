"""Small contracts for the beta10 late-gradient audit."""

import csv

import numpy as np

from src.pf.tasks.stochastic_gradient.audit_beta10_late_gradient_5um import (
    DIAGNOSTIC_UPDATES,
    cancellation_ratio,
    component_closure,
    cosine,
    load_trajectory,
    should_run_event_decomposition,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    process_from_q,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    EXPECTED_NORMALIZERS,
)


FIELDS = (
    "update",
    "global_update",
    "boundary_beta",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "image_loss",
    "normalized_style",
    "normalized_content",
    "normalized_boundary",
    "S0",
    "C0",
    "B0",
    "fired_count",
    "blocked_count",
    "gradient_qP",
    "gradient_qv",
    "melt_guard",
    "delta_qP",
    "delta_qv",
)


def _row(update):
    q = np.asarray((update / 1000.0, -update / 2000.0), dtype=np.float32)
    process = np.asarray(process_from_q(q), dtype=np.float64)
    return {
        "update": update,
        "global_update": update,
        "boundary_beta": 10.0,
        "qP": float(q[0]),
        "qv": float(q[1]),
        "power_W": float(process[0]),
        "velocity_mm_per_s": float(process[1]),
        "image_loss": 2.0 - 0.005 * update,
        "normalized_style": 1.0 - 0.002 * update,
        "normalized_content": 1.0 - 0.001 * update,
        "normalized_boundary": 1.0 - 0.0035 * update,
        "S0": EXPECTED_NORMALIZERS[0],
        "C0": EXPECTED_NORMALIZERS[1],
        "B0": EXPECTED_NORMALIZERS[2],
        "fired_count": 100 + update,
        "blocked_count": 10 + update,
        "gradient_qP": 1.0e-6,
        "gradient_qv": -2.0e-6,
        "melt_guard": 0.0,
        "delta_qP": 123.0,
        "delta_qv": -456.0,
    }


def _write(path, updates):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(_row(update) for update in updates)


def test_fixed_states_and_outgoing_delta_use_following_q(tmp_path):
    old_path = tmp_path / "old.csv"
    new_path = tmp_path / "new.csv"
    _write(old_path, range(51))
    _write(new_path, range(50, 101))

    trajectory, states = load_trajectory(old_path, new_path)

    assert len(trajectory) == 101
    assert tuple(state["update"] for state in states) == DIAGNOSTIC_UPDATES
    expected = np.asarray((_row(58)["qP"], _row(58)["qv"])) - np.asarray(
        (_row(57)["qP"], _row(57)["qv"])
    )
    np.testing.assert_array_equal(states[0]["outgoing_delta_q"], expected)
    assert not np.array_equal(states[0]["outgoing_delta_q"], (123.0, -456.0))


def test_component_closure_uses_formal_weights_and_scaled_limit():
    style = np.asarray((2.0, -4.0))
    content = np.asarray((6.0, 8.0))
    boundary = np.asarray((-1.0, 3.0))
    total = 0.5 * style + 0.5 * content + boundary
    closure = component_closure(style, content, boundary, total)
    assert closure["passed"]
    assert closure["residual_norm"] == 0.0
    np.testing.assert_array_equal(closure["reconstructed"], total)


def test_cosine_and_cancellation_handle_small_vectors():
    assert cosine((1.0, 0.0), (-1.0, 0.0)) == -1.0
    assert cosine((1.0e-13, 0.0), (1.0, 0.0)) is None
    np.testing.assert_allclose(
        cancellation_ratio((2.0, 0.0), (-2.0, 0.0), (0.0, 0.0)), 0.0
    )


def _decision_rows(*, cancellation=0.8, terminal=1.0, late_q=0.01):
    rows = []
    for update in DIAGNOSTIC_UPDATES:
        reference = update in (57, 70)
        row = {"update": update, "cancellation_ratio": cancellation}
        for name in ("style", "content", "boundary"):
            row[f"{name}_eta_grad_norm"] = terminal
            row[f"{name}_q_norm"] = 1.0 if reference else late_q
        row["total_q_norm"] = 1.0 if reference else late_q
        rows.append(row)
    return rows


def test_event_decomposition_only_runs_for_alive_terminal_and_weak_components():
    assert should_run_event_decomposition(_decision_rows())
    assert should_run_event_decomposition(_decision_rows(late_q=0.15))
    assert not should_run_event_decomposition(_decision_rows(late_q=0.25))
    assert not should_run_event_decomposition(_decision_rows(cancellation=0.05))
    assert not should_run_event_decomposition(_decision_rows(terminal=0.0))
