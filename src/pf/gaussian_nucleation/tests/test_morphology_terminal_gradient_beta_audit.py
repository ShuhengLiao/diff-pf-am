"""Small contracts for the 5 um terminal-gradient beta audit."""

import numpy as np

from src.pf.tasks.stochastic_gradient.audit_morphology_terminal_gradient_beta_5um import (
    BETAS,
    Q_GRADIENT_UPDATES,
    beta_numeric_candidate,
    component_gradient_closure,
    largest_numeric_beta,
    normalizers_from_initial,
)


def _beta_rows(beta, *, eta_norm=2.0, q_norm=3.0):
    rows = []
    losses = {0: 2.0, 1: 1.8, 2: 1.7, 20: 1.0, 53: 0.8}
    for update in (0, 1, 2, 20, 53):
        q_computed = update in Q_GRADIENT_UPDATES
        rows.append(
            {
                "beta": float(beta),
                "update": update,
                "initial_L_image": 2.0,
                "target_L_image": 0.0,
                "L_image": losses[update],
                "total_eta_grad_norm": eta_norm,
                "q_gradient_computed": q_computed,
                "gradient_q_norm": q_norm if q_computed else "",
            }
        )
    return rows


def test_beta_and_q_update_sets_are_frozen():
    assert BETAS == (100.0, 50.0, 25.0, 10.0)
    assert Q_GRADIENT_UPDATES == frozenset((0, 2, 20, 53))


def test_beta_specific_normalizers_use_all_three_initial_components():
    values = normalizers_from_initial(
        {"style": np.float32(2.0), "content": np.float32(3.0)},
        4.0,
    )
    np.testing.assert_array_equal(values, np.asarray((2.0, 3.0, 4.0)))


def test_component_gradient_closure_uses_production_weights():
    style = np.asarray((2.0, -4.0))
    content = np.asarray((6.0, 8.0))
    boundary = np.asarray((-1.0, 3.0))
    total = 0.5 * style + 0.5 * content + boundary
    closure = component_gradient_closure(style, content, boundary, total)
    assert closure["passed"]
    assert closure["residual_norm"] == 0.0


def test_largest_numeric_beta_selects_highest_complete_candidate():
    rows = _beta_rows(50.0, eta_norm=0.0) + _beta_rows(25.0) + _beta_rows(10.0)
    assert not beta_numeric_candidate(rows, 50.0)
    assert beta_numeric_candidate(rows, 25.0)
    assert largest_numeric_beta(rows) == 25.0


def test_candidate_requires_late_terminal_and_q_gradients():
    rows = _beta_rows(50.0)
    rows[3]["gradient_q_norm"] = 0.0
    assert not beta_numeric_candidate(rows, 50.0)
