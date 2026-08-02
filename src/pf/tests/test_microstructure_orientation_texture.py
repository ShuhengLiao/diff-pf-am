import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.microstructure.descriptors_orientation import (
    cubic_misorientation_matrix,
    curvature_statistics,
    misorientation_statistics,
    structure_tensor_moments,
    triple_junction_proxies,
    vh_face_anisotropy,
)
from src.pf.microstructure.descriptors_texture import describe_texture
from src.pf.microstructure.edge_fields import (
    edge_fields_from_eta_section,
    edge_fields_from_orientation_ids,
    edge_fields_from_probabilities,
)
from src.pf.microstructure.render import render_cell_field, render_edge_fields
from src.pf.orientations import generate_uniform_euler_angles


class OrientationAndTextureTest(unittest.TestCase):
    def test_vh_ratio_and_structure_tensor_distinguish_axes(self):
        vertical_ids = np.zeros((12, 13), int)
        vertical_ids[:, 6:] = 1
        fields = edge_fields_from_orientation_ids(vertical_ids)
        anisotropy = vh_face_anisotropy(fields)
        self.assertGreater(float(anisotropy.normalized_difference), 0.99)

        vertical = render_edge_fields(fields).union
        support = render_cell_field(fields.cell_weight)
        moment_v = structure_tensor_moments(
            vertical,
            support,
            (0.5, 0.5),
            smoothing_sigma=1.0,
            tensor_sigma=1.0,
        )
        horizontal = jnp.rot90(vertical)
        moment_h = structure_tensor_moments(
            horizontal,
            jnp.rot90(support),
            (0.5, 0.5),
            smoothing_sigma=1.0,
            tensor_sigma=1.0,
        )
        self.assertGreater(float(moment_v.moment_magnitude), 0.5)
        self.assertAlmostEqual(
            float(moment_v.moment_real), -float(moment_h.moment_real), places=3
        )

        zero = structure_tensor_moments(
            jnp.zeros((9, 9)),
            jnp.ones((9, 9)),
            (1.0, 1.0),
            smoothing_sigma=1.0,
            tensor_sigma=1.0,
        )
        self.assertEqual(float(zero.moment_magnitude), 0.0)

    def test_triple_junction_probability_and_degree_proxies(self):
        two = jnp.asarray([0.5, 0.5, 0.0])
        three = jnp.asarray([1.0 / 3.0] * 3)
        probabilities = jnp.broadcast_to(two, (5, 5, 3)).at[2, 2].set(three)
        fields = edge_fields_from_probabilities(probabilities)
        junctions = triple_junction_proxies(
            fields,
            probability_scale=100.0,
            degree_threshold=2.5,
            degree_tau=0.2,
        )
        self.assertGreater(float(junctions.probability_e3[2, 2]), 0.0)
        self.assertAlmostEqual(float(junctions.probability_e3[0, 0]), 0.0, places=6)

        ids = np.indices((5, 5)).sum(axis=0) % 2
        network = triple_junction_proxies(
            edge_fields_from_orientation_ids(ids),
            probability_scale=10.0,
            degree_threshold=2.5,
            degree_tau=0.2,
        )
        self.assertGreater(float(network.edge_degree_proxy.mean()), 0.9)

    def test_cubic_misorientation_and_soft_histogram(self):
        euler = generate_uniform_euler_angles(4, seed=3)
        matrix = cubic_misorientation_matrix(euler)
        np.testing.assert_allclose(matrix, matrix.T)
        np.testing.assert_array_equal(np.diag(matrix), 0.0)

        eta = (0.5 + jnp.sin(jnp.arange(7 * 8 * 4) * 0.19)).reshape(7, 8, 4)
        fields = edge_fields_from_eta_section(eta, beta=5.0, abs_epsilon=1e-3)
        stats = misorientation_statistics(
            fields,
            matrix,
            bin_centers_degrees=jnp.arange(0, 65, 5, dtype=jnp.float32),
            bandwidth_degrees=2.0,
            low_angle_cutoff_degrees=15.0,
            low_angle_tau_degrees=1.0,
        )
        self.assertTrue(np.isfinite(np.asarray(stats.histogram)).all())
        self.assertAlmostEqual(float(stats.histogram.sum()), 1.0, places=5)
        self.assertGreaterEqual(float(stats.low_angle_fraction), 0.0)
        self.assertLessEqual(float(stats.low_angle_fraction), 1.0)

        permutation = np.asarray([2, 0, 3, 1])
        permuted = fields._replace(
            probabilities=fields.probabilities[..., permutation]
        )
        permuted_stats = misorientation_statistics(
            permuted,
            matrix[permutation][:, permutation],
            bin_centers_degrees=jnp.arange(0, 65, 5, dtype=jnp.float32),
            bandwidth_degrees=2.0,
            low_angle_cutoff_degrees=15.0,
            low_angle_tau_degrees=1.0,
        )
        np.testing.assert_allclose(stats.histogram, permuted_stats.histogram, rtol=2e-5, atol=2e-6)

    def test_texture_is_channel_permutation_invariant_with_basis(self):
        eta = (0.2 + jnp.cos(jnp.arange(8 * 9 * 4) * 0.23)).reshape(8, 9, 4)
        fields = edge_fields_from_eta_section(eta, beta=4.0)
        basis = jnp.sin(jnp.arange(4 * 5, dtype=jnp.float32)).reshape(4, 5)
        first = describe_texture(fields, basis, correlation_radius=2)
        permutation = np.asarray([3, 1, 0, 2])
        second = describe_texture(
            fields._replace(probabilities=fields.probabilities[..., permutation]),
            basis[permutation],
            correlation_radius=2,
        )
        np.testing.assert_allclose(first.texture_field, second.texture_field, atol=1e-6)
        np.testing.assert_allclose(first.global_texture, second.global_texture, atol=1e-6)
        self.assertAlmostEqual(float(first.orientation_fractions.sum()), 1.0, places=5)

    def test_curvature_and_orientation_family_gradients(self):
        eta = (0.4 + jnp.sin(jnp.arange(7 * 8 * 3) * 0.17)).reshape(7, 8, 3)
        direction = jnp.cos(jnp.arange(eta.size) * 0.07).reshape(eta.shape)
        matrix = cubic_misorientation_matrix(generate_uniform_euler_angles(3))
        basis = jnp.cos(jnp.arange(12, dtype=jnp.float32)).reshape(3, 4)

        def objective(values):
            fields = edge_fields_from_eta_section(values, beta=4.0, abs_epsilon=1e-3)
            rendered = render_edge_fields(fields)
            support = render_cell_field(fields.cell_weight)
            moment = structure_tensor_moments(
                rendered.union,
                support,
                (0.5, 0.5),
                smoothing_sigma=1.0,
                tensor_sigma=1.0,
            )
            curvature = curvature_statistics(
                fields,
                (1.0, 1.0),
                bin_centers=jnp.arange(5, dtype=jnp.float32),
                bandwidth=1.0,
                smoothing_sigma=1.0,
            )
            misorientation = misorientation_statistics(
                fields,
                matrix,
                bin_centers_degrees=jnp.arange(0, 65, 5, dtype=jnp.float32),
                bandwidth_degrees=2.0,
                low_angle_cutoff_degrees=15.0,
                low_angle_tau_degrees=1.0,
            )
            texture = describe_texture(fields, basis, correlation_radius=2)
            junction = triple_junction_proxies(
                fields,
                probability_scale=10.0,
                degree_threshold=2.5,
                degree_tau=0.2,
            )
            return (
                moment.moment_magnitude
                + 0.01 * curvature.mean_absolute_curvature
                + 0.01 * misorientation.mean_degrees
                + 0.01 * jnp.sum(texture.global_texture)
                + 0.01 * jnp.mean(junction.probability_proxy)
            )

        gradient = jax.grad(objective)(eta)
        autodiff = jnp.vdot(gradient, direction)
        step = 2e-3
        finite = (
            objective(eta + step * direction)
            - objective(eta - step * direction)
        ) / (2 * step)
        np.testing.assert_allclose(autodiff, finite, rtol=1.2e-1, atol=8e-3)
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())
        self.assertGreater(np.count_nonzero(np.asarray(gradient)), 0)

        uniform = edge_fields_from_orientation_ids(np.zeros((7, 8), int))
        uniform_curvature = curvature_statistics(
            uniform,
            (1.0, 1.0),
            bin_centers=jnp.arange(5, dtype=jnp.float32),
            bandwidth=1.0,
        )
        np.testing.assert_array_equal(uniform_curvature.interface_weight, 0.0)
        self.assertEqual(float(uniform_curvature.mean_absolute_curvature), 0.0)


if __name__ == "__main__":
    unittest.main()
