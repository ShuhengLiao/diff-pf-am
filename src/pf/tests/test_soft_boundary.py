import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration.boundary import (
    hard_boundary_from_eta,
    image_st,
    soft_boundary_from_eta,
)


class SoftBoundaryTest(unittest.TestCase):
    def test_image_st_is_hard_forward_and_soft_backward(self):
        eta = jnp.asarray(
            [
                [0.9, 0.1, 0.0],
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
                [0.1, 0.1, 0.8],
                [0.6, 0.3, 0.1],
                [0.2, 0.6, 0.2],
            ],
            dtype=jnp.float32,
        )
        shape = (2, 2, 2, 3)
        cotangent = jnp.asarray([[0.3, -0.2], [0.7, 0.4]], dtype=jnp.float32)

        def soft_map(values):
            return soft_boundary_from_eta(
                values, beta=5.0, x_slice=0, shape=shape
            )

        def hard_map(values):
            return hard_boundary_from_eta(values, x_slice=0, shape=shape)

        soft = soft_map(eta)
        hard = hard_map(eta)
        st = image_st(hard, soft)
        np.testing.assert_array_equal(np.asarray(st), np.asarray(hard))

        st_gradient = jax.grad(
            lambda values: jnp.vdot(
                image_st(hard_map(values), soft_map(values)), cotangent
            )
        )(eta)
        soft_gradient = jax.grad(
            lambda values: jnp.vdot(soft_map(values), cotangent)
        )(eta)
        np.testing.assert_allclose(
            np.asarray(st_gradient), np.asarray(soft_gradient), rtol=1e-6, atol=1e-6
        )

    def test_soft_boundary_shape_range_and_gradient(self):
        eta = jax.nn.one_hot(jnp.arange(8) % 3, 3, dtype=jnp.float32)

        def loss(values):
            boundary = soft_boundary_from_eta(
                values,
                beta=50.0,
                x_slice=0,
                shape=(2, 2, 2, 3),
            )
            return jnp.sum(boundary)

        soft = soft_boundary_from_eta(
            eta,
            beta=50.0,
            x_slice=0,
            shape=(2, 2, 2, 3),
        )
        hard = hard_boundary_from_eta(eta, x_slice=0, shape=(2, 2, 2, 3))
        self.assertEqual(soft.shape, (2, 2))
        self.assertEqual(hard.shape, (2, 2))
        self.assertGreaterEqual(float(soft.min()), 0.0)
        self.assertLessEqual(float(soft.max()), 1.0)
        gradient = np.asarray(jax.grad(loss)(eta))
        self.assertTrue(np.all(np.isfinite(gradient)))


if __name__ == "__main__":
    unittest.main()
