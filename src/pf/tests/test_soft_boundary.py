import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration.boundary import (
    hard_boundary_from_eta,
    image_st,
    solid_only_boundary_maps_from_eta,
    soft_boundary_from_eta,
)


class SoftBoundaryTest(unittest.TestCase):
    def test_detached_solid_mask_preserves_forward_but_changes_gradient(self):
        eta = jnp.asarray(
            [
                [0.034, 0.004, 0.001],
                [0.030, 0.009, 0.002],
                [0.004, 0.034, 0.001],
                [0.009, 0.030, 0.002],
                [0.001, 0.004, 0.034],
                [0.002, 0.009, 0.030],
                [0.032, 0.006, 0.001],
                [0.006, 0.032, 0.001],
            ],
            dtype=jnp.float32,
        )
        shape = (2, 2, 2, 3)
        cotangent = jnp.asarray([[0.3, -0.2], [0.7, 0.4]], dtype=jnp.float32)

        def maps(values, detach):
            return solid_only_boundary_maps_from_eta(
                values,
                beta=20.0,
                solid_mask_tau=2.5e-4,
                detach_solid_mask_gradient=detach,
                liquid_q_max=1e-3,
                x_slice=0,
                shape=shape,
            )

        attached_soft, attached_hard = maps(eta, False)
        detached_soft, detached_hard = maps(eta, True)
        np.testing.assert_array_equal(
            np.asarray(detached_soft), np.asarray(attached_soft)
        )
        np.testing.assert_array_equal(
            np.asarray(detached_hard), np.asarray(attached_hard)
        )

        attached_gradient = jax.grad(
            lambda values: jnp.vdot(maps(values, False)[0], cotangent)
        )(eta)
        detached_gradient = jax.grad(
            lambda values: jnp.vdot(maps(values, True)[0], cotangent)
        )(eta)
        self.assertFalse(
            np.allclose(
                np.asarray(detached_gradient),
                np.asarray(attached_gradient),
                rtol=1e-5,
                atol=1e-6,
            )
        )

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
