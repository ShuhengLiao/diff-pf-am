import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration.boundary import (
    EDGE_CENTERED_RENDERER,
    TWO_SIDED_RENDERER,
    boundary_from_edges,
    hard_boundary_from_ids,
    hard_boundary_from_eta,
    image_st,
    render_boundary_edges,
    solid_only_boundary_maps_from_eta,
    soft_boundary_from_probs,
    soft_boundary_from_eta,
)


class SoftBoundaryTest(unittest.TestCase):
    def test_two_sided_renderer_is_exact_legacy_default(self):
        edge_y = jnp.asarray(
            [[0.1, 0.4, 0.7], [0.2, 0.5, 0.8]], dtype=jnp.float32
        )
        edge_z = jnp.asarray([[0.3, 0.6, 0.9, 0.2]], dtype=jnp.float32)
        expected = boundary_from_edges(edge_y, edge_z)
        np.testing.assert_array_equal(
            np.asarray(render_boundary_edges(edge_y, edge_z)),
            np.asarray(expected),
        )
        np.testing.assert_array_equal(
            np.asarray(
                render_boundary_edges(
                    edge_y,
                    edge_z,
                    renderer=TWO_SIDED_RENDERER,
                )
            ),
            np.asarray(expected),
        )

    def test_edge_centered_renderer_places_faces_without_normal_spreading(self):
        edge_y = jnp.zeros((3, 3), dtype=jnp.float32).at[1, 1].set(0.8)
        edge_z = jnp.zeros((2, 4), dtype=jnp.float32)
        rendered = np.asarray(
            render_boundary_edges(
                edge_y,
                edge_z,
                renderer=EDGE_CENTERED_RENDERER,
            )
        )
        self.assertEqual(rendered.shape, (7, 9))
        np.testing.assert_allclose(rendered[2:5, 4], [0.4, 0.8, 0.4])
        self.assertEqual(np.count_nonzero(rendered[:, :4]), 0)
        self.assertEqual(np.count_nonzero(rendered[:, 5:]), 0)

        horizontal = np.asarray(
            render_boundary_edges(
                jnp.zeros_like(edge_y),
                edge_z.at[0, 2].set(0.6),
                renderer=EDGE_CENTERED_RENDERER,
            )
        )
        np.testing.assert_allclose(horizontal[2, 4:7], [0.3, 0.6, 0.3])
        self.assertEqual(np.count_nonzero(horizontal[:2]), 0)
        self.assertEqual(np.count_nonzero(horizontal[3:]), 0)

    def test_edge_centered_renderer_range_union_and_gradient(self):
        probabilities = jax.nn.softmax(
            jnp.sin(
                jnp.arange(36, dtype=jnp.float32).reshape(3, 4, 3) * 0.37
            ),
            axis=-1,
        )

        def loss(values):
            rendered = soft_boundary_from_probs(
                values,
                boundary_renderer=EDGE_CENTERED_RENDERER,
            )
            weights = jnp.linspace(0.2, 1.0, rendered.size).reshape(
                rendered.shape
            )
            return jnp.vdot(rendered, weights)

        rendered = soft_boundary_from_probs(
            probabilities,
            boundary_renderer=EDGE_CENTERED_RENDERER,
        )
        self.assertEqual(rendered.shape, (7, 9))
        self.assertGreaterEqual(float(rendered.min()), 0.0)
        self.assertLessEqual(float(rendered.max()), 1.0)
        gradient = np.asarray(jax.grad(loss)(probabilities))
        self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(np.any(gradient != 0.0))

    def test_edge_centered_soft_hard_and_solid_paths_share_shape(self):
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
        soft, hard = solid_only_boundary_maps_from_eta(
            eta,
            beta=20.0,
            x_slice=0,
            shape=shape,
            boundary_renderer=EDGE_CENTERED_RENDERER,
        )
        self.assertEqual(soft.shape, (5, 5))
        self.assertEqual(hard.shape, (5, 5))
        ids = jnp.asarray([[0, 1], [2, 0]], dtype=jnp.int32)
        self.assertEqual(
            hard_boundary_from_ids(
                ids,
                boundary_renderer=EDGE_CENTERED_RENDERER,
            ).shape,
            (5, 5),
        )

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
