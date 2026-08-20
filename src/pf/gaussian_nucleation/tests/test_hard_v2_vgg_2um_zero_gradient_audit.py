"""Focused contracts for the native 2 um VGG zero-gradient audit."""

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_2um_zero_gradient_audit import (
    BOOTSTRAP_RADIUS_Q,
    DIRECTION_SPECS,
    audit_verdict,
    bootstrap_points,
    select_best_descending_candidate,
    terminal_vgg_loss,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_2um_zero_gradient_audit as audit_module,
)


def _row(index, loss, valid=True):
    return {
        "direction": DIRECTION_SPECS[index][0],
        "direction_index": index,
        "vgg_loss": float(loss),
        "software_valid": bool(valid),
    }


def test_bootstrap_grid_has_eight_fixed_equal_radius_directions():
    points = bootstrap_points()
    assert len(points) == 8
    assert [point["direction"] for point in points] == [
        name for name, _ in DIRECTION_SPECS
    ]
    for point in points:
        np.testing.assert_allclose(
            np.linalg.norm(point["direction_vector"]), 1.0, atol=1.0e-15
        )
        np.testing.assert_allclose(
            np.linalg.norm(point["q"]), BOOTSTRAP_RADIUS_Q, atol=1.0e-15
        )
        np.testing.assert_allclose(
            point["process"],
            np.asarray((310.0, 700.0)) * np.exp(point["q"]),
            rtol=1.0e-6,
        )


def test_candidate_selection_is_strict_and_uses_fixed_order_for_ties():
    assert select_best_descending_candidate([_row(0, 1.0)], 1.0) is None
    assert select_best_descending_candidate([_row(0, 0.5, False)], 1.0) is None
    selected = select_best_descending_candidate(
        [_row(3, 0.5), _row(1, 0.5), _row(2, 0.7)], 1.0
    )
    assert selected["direction_index"] == 1


def test_terminal_eta_to_renderer_loss_path_has_a_cotangent(monkeypatch):
    monkeypatch.setattr(
        audit_module,
        "_vgg_loss_with_aux",
        lambda boundaries: (jnp.sum(boundaries**2), (0.0, 0.0)),
    )
    eta = jnp.asarray(
        [
            [1.0, 0.1],
            [0.8, 0.3],
            [0.2, 0.9],
            [0.4, 0.7],
        ],
        dtype=jnp.float32,
    )
    shape = (2, 1, 2)
    fixed_roi = np.ones((2, 2), dtype=bool)
    loss, gradient = jax.value_and_grad(terminal_vgg_loss)(
        eta, shape, fixed_roi, (0, 2, 0, 2)
    )
    assert np.isfinite(float(loss))
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert np.any(np.asarray(gradient) != 0.0)


def test_audit_verdicts_cover_the_four_fixed_outcomes():
    assert audit_verdict(False, [], 1.0) == "terminal-vgg-gradient-zero"
    assert (
        audit_verdict(True, [_row(0, 1.0)], 1.0)
        == "no-descending-bootstrap-candidate"
    )
    descending = [_row(0, 0.9)]
    assert (
        audit_verdict(True, descending, 1.0, np.zeros(2))
        == "bootstrap-gradient-zero"
    )
    assert (
        audit_verdict(True, descending, 1.0, np.asarray((1.0e-30, 0.0)))
        == "bootstrap-restores-event-time-gradient"
    )
