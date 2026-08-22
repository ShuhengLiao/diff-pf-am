"""Minimal contracts for the fixed melt-mask gradient audit."""

import numpy as np

from src.pf.tasks.stochastic_gradient.audit_fixed_melt_mask_gradient_5um import (
    LAMBDA_MASK,
    PROBE_RADII,
    compose_gradients,
    direction_diagnostics,
    fixed_probe_candidates,
    melt_mask_mse,
    normalized_mask_loss,
    should_run_probes,
)


def test_mask_normalization_has_exact_initial_and_target_endpoints():
    initial = np.asarray(((0.0, 0.2), (0.8, 1.0)), dtype=np.float32)
    target = np.asarray(((0.0, 0.5), (1.0, 1.0)), dtype=np.float32)
    scale = melt_mask_mse(initial, target)
    np.testing.assert_allclose(normalized_mask_loss(initial, target, scale), 1.0)
    np.testing.assert_allclose(normalized_mask_loss(target, target, scale), 0.0)


def test_gradient_closure_and_u79_southeast_direction():
    style = np.asarray((-2.0, 4.0))
    content = np.asarray((-4.0, 2.0))
    boundary = np.asarray((1.0, -1.0))
    mask = np.asarray((-8.0, 8.0))
    gradients = compose_gradients(style, content, boundary, mask)
    expected_image = 0.5 * style + 0.5 * content + boundary
    np.testing.assert_array_equal(gradients["image"], expected_image)
    np.testing.assert_array_equal(
        gradients["new_total"], expected_image + LAMBDA_MASK * mask
    )
    directions = direction_diagnostics(gradients)
    assert directions["mask_descent_is_SE"]
    assert directions["new_descent_is_SE"]
    assert directions["cos_mask_descent_SE"] > 0.0
    assert directions["cos_new_descent_SE"] > 0.0


def test_three_fixed_probes_follow_normalized_new_descent():
    center = np.asarray((0.44820315, -0.42927045), dtype=np.float32)
    gradient = np.asarray((-3.0, 4.0), dtype=np.float64)
    assert should_run_probes(gradient)
    candidates = fixed_probe_candidates(center, gradient)
    assert [candidate["radius"] for candidate in candidates] == list(PROBE_RADII)
    direction = -gradient / np.linalg.norm(gradient)
    for candidate in candidates:
        np.testing.assert_allclose(candidate["direction"], direction)
        actual = np.asarray(candidate["q"], dtype=np.float64) - center
        np.testing.assert_allclose(
            actual,
            candidate["radius"] * direction,
            atol=3.0e-8,
        )


def test_probe_rejects_wrong_direction_or_zero_gradient():
    assert not should_run_probes((0.0, 0.0))
    assert not should_run_probes((1.0, -1.0))
