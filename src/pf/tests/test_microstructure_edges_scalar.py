import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration.boundary import edge_centered_boundary_from_edges
from src.pf.microstructure.descriptors_scalar import (
    coverage_statistics,
    intercept_statistics,
    local_agi_maps,
    local_morphology_proxies,
    pooled_agi_profiles,
)
from src.pf.microstructure.edge_fields import (
    edge_fields_from_eta_section,
    edge_fields_from_orientation_ids,
    edge_fields_from_probabilities,
)
from src.pf.microstructure.render import (
    render_cell_field,
    render_edge_fields,
    rendered_spacing,
)


class EdgeFieldsAndScalarTest(unittest.TestCase):
    def test_uniform_and_axis_aligned_boundaries(self):
        uniform = edge_fields_from_orientation_ids(np.zeros((6, 7), int))
        np.testing.assert_array_equal(uniform.edge_axis0, 0.0)
        np.testing.assert_array_equal(uniform.edge_axis1, 0.0)

        vertical_ids = np.zeros((6, 7), int)
        vertical_ids[:, 3:] = 1
        vertical = edge_fields_from_orientation_ids(vertical_ids)
        np.testing.assert_array_equal(vertical.edge_axis0, 0.0)
        self.assertEqual(float(vertical.edge_axis1.sum()), 6.0)

        horizontal_ids = vertical_ids.T
        horizontal = edge_fields_from_orientation_ids(horizontal_ids)
        self.assertEqual(float(horizontal.edge_axis0.sum()), 6.0)
        np.testing.assert_array_equal(horizontal.edge_axis1, 0.0)

    def test_renderer_matches_existing_edge_centered_union(self):
        edge1 = jnp.sin(jnp.arange(30, dtype=jnp.float32)).reshape(5, 6) ** 2
        edge0 = jnp.cos(jnp.arange(28, dtype=jnp.float32)).reshape(4, 7) ** 2
        actual = render_edge_fields(
            edge_fields_from_probabilities(
                jax.nn.one_hot(jnp.zeros((5, 7), jnp.int32), 1),
            )._replace(edge_axis1=edge1, edge_axis0=edge0)
        )
        expected = edge_centered_boundary_from_edges(edge1, edge0)
        np.testing.assert_allclose(actual.union, expected, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            actual.union,
            actual.vertical + actual.horizontal - actual.vertical * actual.horizontal,
        )
        self.assertEqual(actual.union.shape, (11, 15))

    def test_roi_and_liquid_perimeters_do_not_create_edges(self):
        roi = np.zeros((7, 7), np.float32)
        roi[2:5, 2:5] = 1.0
        first = jax.nn.one_hot(jnp.zeros((7, 7), jnp.int32), 2)
        second_ids = np.ones((7, 7), int)
        second_ids[2:5, 2:5] = 0
        second = jax.nn.one_hot(second_ids, 2)
        a = edge_fields_from_probabilities(first, roi)
        b = edge_fields_from_probabilities(second, roi)
        np.testing.assert_array_equal(a.edge_axis0, b.edge_axis0)
        np.testing.assert_array_equal(a.edge_axis1, b.edge_axis1)
        np.testing.assert_array_equal(b.edge_axis0, 0.0)
        np.testing.assert_array_equal(b.edge_axis1, 0.0)

        ids = np.zeros((4, 6), int)
        ids[:, 3:] = 1
        probabilities = jax.nn.one_hot(ids, 2)
        solid = np.ones((4, 6), np.float32)
        solid[:, 3:] = 0.0
        liquid = edge_fields_from_probabilities(probabilities, solid=solid)
        np.testing.assert_array_equal(liquid.edge_axis0, 0.0)
        np.testing.assert_array_equal(liquid.edge_axis1, 0.0)

    def test_spacing_and_rotation_invariants(self):
        ids = (np.indices((12, 12))[0] // 4) * 10 + np.indices((12, 12))[1] // 3
        fields = edge_fields_from_orientation_ids(ids)
        first = intercept_statistics(fields, (2.0, 2.0))
        second = intercept_statistics(fields, (4.0, 4.0))
        self.assertAlmostEqual(float(second.agi_axis0 / first.agi_axis0), 2.0)
        self.assertAlmostEqual(float(second.agi_axis1 / first.agi_axis1), 2.0)
        self.assertAlmostEqual(float(first.density / second.density), 2.0)

        rotated = edge_fields_from_orientation_ids(np.rot90(ids))
        stats_rotated = intercept_statistics(rotated, (2.0, 2.0))
        self.assertAlmostEqual(float(first.count_axis0), float(stats_rotated.count_axis1))
        self.assertAlmostEqual(float(first.count_axis1), float(stats_rotated.count_axis0))

        probabilities = jax.nn.softmax(
            jnp.sin(jnp.arange(12 * 12 * 4, dtype=jnp.float32)).reshape(12, 12, 4),
            axis=-1,
        )
        original = edge_fields_from_probabilities(probabilities)
        permuted = edge_fields_from_probabilities(probabilities[..., [2, 0, 3, 1]])
        np.testing.assert_allclose(original.edge_axis0, permuted.edge_axis0, atol=1e-7)
        np.testing.assert_allclose(original.edge_axis1, permuted.edge_axis1, atol=1e-7)

    def test_profiles_local_maps_and_columnarity(self):
        rows, columns = np.indices((21, 21))
        square_ids = (rows // 3) * 20 + columns // 3
        square = edge_fields_from_orientation_ids(square_ids)
        stats = intercept_statistics(square, (1.0, 1.0))
        self.assertAlmostEqual(float(stats.agi_axis0), float(stats.agi_axis1))
        profiles = pooled_agi_profiles(square, (1.0, 1.0))
        self.assertEqual(profiles.agi_axis0.shape, (21,))
        self.assertEqual(profiles.agi_axis1.shape, (21,))

        columnar_ids = (rows // 10) * 20 + columns // 2
        columnar = edge_fields_from_orientation_ids(columnar_ids)
        local = local_agi_maps(columnar, (1.0, 1.0), window=5)
        proxies = local_morphology_proxies(
            local,
            build_axis=0,
            a0=np.log(2.0),
            rcrit=1.5,
            tau=0.1,
        )
        valid = np.asarray(proxies.valid)
        self.assertGreater(float(np.mean(np.asarray(proxies.columnarity_proxy)[valid])), 0.0)
        self.assertTrue(np.isfinite(np.asarray(proxies.equiaxed_probability_proxy)).all())

    def test_coverage_entropy_and_rendered_support(self):
        eta = jnp.zeros((6, 7, 3), jnp.float32).at[..., 0].set(1.0)
        fields = edge_fields_from_eta_section(eta, beta=10.0)
        coverage = coverage_statistics(fields)
        self.assertGreater(float(coverage.solid_fraction), 0.99)
        self.assertLess(float(coverage.low_q_fraction), 0.01)
        self.assertLess(float(coverage.unresolved_interior_entropy), 1.0e-3)
        rendered = render_cell_field(fields.cell_weight)
        self.assertEqual(rendered.shape, (13, 15))
        self.assertEqual(rendered_spacing((2.0, 4.0)), (1.0, 2.0))

    def test_scalar_and_local_directional_derivative(self):
        eta = (0.4 + jnp.sin(jnp.arange(8 * 9 * 3) * 0.17)).reshape(8, 9, 3)
        direction = jnp.cos(jnp.arange(eta.size) * 0.11).reshape(eta.shape)

        def objective(values):
            fields = edge_fields_from_eta_section(
                values, beta=5.0, abs_epsilon=1.0e-3
            )
            stats = intercept_statistics(fields, (1.2, 0.8))
            local = local_agi_maps(fields, (1.2, 0.8), window=5)
            return stats.density + 1.0e-3 * jnp.sum(local.agi_axis0 * local.valid)

        gradient = jax.grad(objective)(eta)
        autodiff = jnp.vdot(gradient, direction)
        step = 2.0e-3
        finite_difference = (
            objective(eta + step * direction)
            - objective(eta - step * direction)
        ) / (2.0 * step)
        np.testing.assert_allclose(autodiff, finite_difference, rtol=5.0e-2, atol=2.0e-3)
        self.assertGreater(np.count_nonzero(np.asarray(gradient)), 0)


if __name__ == "__main__":
    unittest.main()
