import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration.boundary import hard_boundary_from_eta, soft_boundary_from_eta


class SoftBoundaryTest(unittest.TestCase):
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
