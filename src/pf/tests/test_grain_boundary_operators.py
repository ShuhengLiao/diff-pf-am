import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.visualize_grain_boundary_operators import (
    GRADIENT_EPSILON,
    compute_boundary_operators,
)


class GrainBoundaryOperatorTests(unittest.TestCase):
    def test_sobel_direction_and_sign_on_linear_ramps(self):
        coordinates = jnp.arange(9, dtype=jnp.float32)
        x_ramp = jnp.broadcast_to(coordinates[None, :], (9, 9))
        y_ramp = jnp.broadcast_to(coordinates[:, None], (9, 9))

        x_result = compute_boundary_operators(x_ramp, sigma=0.0)
        y_result = compute_boundary_operators(y_ramp, sigma=0.0)
        np.testing.assert_allclose(x_result["gradient_x"][2:-2, 2:-2], 1.0)
        np.testing.assert_allclose(x_result["gradient_y"][2:-2, 2:-2], 0.0)
        np.testing.assert_allclose(y_result["gradient_x"][2:-2, 2:-2], 0.0)
        np.testing.assert_allclose(y_result["gradient_y"][2:-2, 2:-2], 1.0)

    def test_laplacian_sign_on_single_bright_pixel(self):
        image = jnp.zeros((9, 9), dtype=jnp.float32).at[4, 4].set(1.0)
        laplacian = np.asarray(
            compute_boundary_operators(image, sigma=0.0)["laplacian"]
        )
        self.assertEqual(laplacian[4, 4], -4.0)
        np.testing.assert_array_equal(
            laplacian[[3, 4, 4, 5], [4, 3, 5, 4]],
            1.0,
        )

    def test_constant_image_operators_are_zero_and_finite(self):
        result = compute_boundary_operators(jnp.ones((9, 9), dtype=jnp.float32))
        for key in ("gradient_x", "gradient_y", "laplacian", "curvature"):
            values = np.asarray(result[key])
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_allclose(values, 0.0, atol=1e-6)
        np.testing.assert_allclose(
            result["gradient_magnitude"],
            np.sqrt(GRADIENT_EPSILON),
            atol=1e-7,
        )

    def test_differentiable_operator_aggregate_has_finite_gradient(self):
        image = jnp.linspace(0.0, 1.0, 81, dtype=jnp.float32).reshape(9, 9)

        def aggregate(values):
            result = compute_boundary_operators(values)
            return (
                jnp.sum(result["smoothed"] ** 2)
                + jnp.sum(result["gradient_magnitude"])
                + jnp.sum(result["laplacian"] ** 2)
                + jnp.sum(result["curvature"] ** 2)
            )

        gradient = np.asarray(jax.grad(aggregate)(image))
        self.assertEqual(gradient.shape, image.shape)
        self.assertTrue(np.isfinite(gradient).all())


if __name__ == "__main__":
    unittest.main()
