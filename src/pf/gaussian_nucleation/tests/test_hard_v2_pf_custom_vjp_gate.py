"""Scalar contracts for the hard-V2 PF custom-VJP gate."""

import numpy as np

from src.pf.tasks.stochastic_gradient.run_hard_v2_pf_custom_vjp_gate_5um import (
    EXPECTED_GRADIENT,
    MAXIMUM_RELATIVE_GRADIENT_ERROR,
    MINIMUM_COSINE,
    _gradient_comparison,
)


def test_gradient_gate_accepts_reference_and_small_allowed_difference():
    exact = _gradient_comparison(EXPECTED_GRADIENT, EXPECTED_GRADIENT)
    assert exact["passed"]
    assert exact["cosine"] >= MINIMUM_COSINE
    assert exact["relative_l2_error"] == 0.0

    close = _gradient_comparison(EXPECTED_GRADIENT, EXPECTED_GRADIENT * 1.0005)
    assert close["passed"]
    assert close["relative_l2_error"] <= MAXIMUM_RELATIVE_GRADIENT_ERROR


def test_gradient_gate_rejects_relative_error_or_wrong_direction():
    assert not _gradient_comparison(
        EXPECTED_GRADIENT, EXPECTED_GRADIENT * 1.002
    )["passed"]
    wrong = _gradient_comparison(EXPECTED_GRADIENT, -EXPECTED_GRADIENT)
    assert not wrong["passed"]
    np.testing.assert_allclose(wrong["cosine"], -1.0)
