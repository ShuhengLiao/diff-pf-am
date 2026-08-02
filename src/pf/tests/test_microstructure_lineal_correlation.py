import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.microstructure.descriptors_correlation import (
    describe_field,
    masked_fft_correlations,
    masked_mean_variation,
    masked_three_point_variogram,
)
from src.pf.microstructure.descriptors_lineal import (
    axis_cld,
    axis_lineal_path,
    directional_cld,
    directional_lineal_path,
    directional_size_tensor,
    make_line_geometry,
)
from src.pf.microstructure.edge_fields import (
    edge_fields_from_eta_section,
    edge_fields_from_orientation_ids,
)
from src.pf.microstructure.render import render_cell_field, render_edge_fields


class LinealAndCorrelationTest(unittest.TestCase):
    def setUp(self):
        self.roi = np.ones((21, 21), bool)
        self.geometry = make_line_geometry(self.roi, (1.0, 1.0))

    def test_parallel_boundaries_have_known_cld_peak_and_overflow(self):
        boundary = jnp.zeros((21, 21), jnp.float32)
        boundary = boundary.at[:, [5, 10, 15]].set(1.0)
        support = jnp.ones_like(boundary)
        cld = directional_cld(
            boundary,
            support,
            self.geometry,
            bin_centers=jnp.arange(1, 9, dtype=jnp.float32),
        )
        self.assertEqual(int(jnp.argmax(cld.grouped_count_pdf[0])) + 1, 5)
        np.testing.assert_allclose(cld.grouped_count_pdf.sum(axis=1), 1.0, atol=2e-6)
        self.assertFalse(np.allclose(cld.grouped_count_pdf, cld.grouped_length_pdf))

        empty_boundary = jnp.zeros_like(boundary)
        overflow = directional_cld(
            empty_boundary,
            support,
            self.geometry,
            bin_centers=jnp.arange(1, 9, dtype=jnp.float32),
        )
        self.assertGreater(float(overflow.grouped_count_pdf[0, -1]), 0.9)

    def test_lineal_path_uses_soft_solid_eligibility(self):
        boundary = jnp.zeros((21, 21), jnp.float32)
        distances = jnp.arange(1, 8, dtype=jnp.float32)
        solid = directional_lineal_path(
            boundary,
            jnp.ones_like(boundary),
            self.geometry,
            distances=distances,
        )
        liquid = directional_lineal_path(
            boundary,
            jnp.zeros_like(boundary),
            self.geometry,
            distances=distances,
        )
        self.assertGreater(float(solid.grouped_values.mean()), 0.9)
        self.assertLess(float(liquid.grouped_values.mean()), 1.0e-3)

    def test_raw_axis_descriptors_and_size_tensor_are_finite(self):
        rows, columns = np.indices((15, 16))
        ids = (rows // 5) * 10 + columns // 4
        fields = edge_fields_from_orientation_ids(ids)
        bins = jnp.arange(1, 16, dtype=jnp.float32)
        cld = axis_cld(fields, (2.0, 3.0), bin_centers=bins)
        lineal = axis_lineal_path(fields, (2.0, 3.0), distances=bins)
        for value in (*cld.axis0, *cld.axis1, lineal.axis0, lineal.axis1):
            self.assertTrue(np.isfinite(np.asarray(value)).all())

        rendered = render_edge_fields(fields)
        support = render_cell_field(fields.cell_weight)
        geometry = make_line_geometry(np.ones(rendered.union.shape, bool), (1.0, 1.5))
        directional = directional_lineal_path(
            rendered.union, support, geometry, distances=bins
        )
        size = directional_size_tensor(
            directional.grouped_values,
            bins,
            geometry.group_centers_degrees,
        )
        self.assertTrue(np.isfinite(np.asarray(size.tensor)).all())
        self.assertGreaterEqual(float(size.aspect_ratio_proxy), 1.0)

        unit = axis_cld(fields, (1.0, 1.0), bin_centers=bins).axis1[0]
        doubled = axis_cld(fields, (2.0, 2.0), bin_centers=bins).axis1[0]
        self.assertEqual(int(jnp.argmax(doubled)), 2 * (int(jnp.argmax(unit)) + 1) - 1)

    def test_nonperiodic_correlation_variogram_and_variation(self):
        field = jnp.ones((7, 8, 2), jnp.float32)
        mask = jnp.ones((7, 8), jnp.float32)
        correlation = masked_fft_correlations(field, mask, radius=3)
        np.testing.assert_allclose(correlation.values, 1.0, atol=2.0e-5)
        np.testing.assert_allclose(masked_mean_variation(field, mask), 0.0)
        np.testing.assert_allclose(
            masked_three_point_variogram(field, mask, limit=2), 0.0
        )

        impulse = jnp.zeros((7, 8), jnp.float32).at[0, 0].set(1.0)
        full = masked_fft_correlations(impulse, mask, radius=None)
        center = (6, 7)
        self.assertAlmostEqual(float(full.values[0, center[0], center[1]]), 1.0 / 56.0, places=6)
        self.assertEqual(float(full.values[0, -1, -1]), 0.0)

    def test_irregular_empty_masks_remain_finite(self):
        field = jnp.sin(jnp.arange(9 * 10 * 3, dtype=jnp.float32)).reshape(9, 10, 3)
        mask = jnp.zeros((9, 10), jnp.float32).at[2:8, 1:7].set(1.0)
        described = describe_field(field, mask, correlation_radius=2, variogram_limit=2)
        for leaf in jax.tree_util.tree_leaves(described):
            self.assertTrue(np.isfinite(np.asarray(leaf)).all())
        empty = describe_field(field, jnp.zeros_like(mask), correlation_radius=2, variogram_limit=2)
        for leaf in jax.tree_util.tree_leaves(empty):
            self.assertTrue(np.isfinite(np.asarray(leaf)).all())

        empty_geometry = make_line_geometry(np.zeros((9, 10), bool), (1.0, 1.0))
        empty_cld = directional_cld(
            jnp.zeros((9, 10)),
            jnp.zeros((9, 10)),
            empty_geometry,
            bin_centers=jnp.arange(1, 8, dtype=jnp.float32),
        )
        np.testing.assert_array_equal(empty_cld.grouped_count_pdf, 0.0)

    def test_lineal_and_correlation_directional_derivative(self):
        eta = (0.3 + jnp.sin(jnp.arange(6 * 7 * 3) * 0.21)).reshape(6, 7, 3)
        direction = jnp.cos(jnp.arange(eta.size) * 0.13).reshape(eta.shape)
        geometry = make_line_geometry(np.ones((13, 15), bool), (0.5, 0.5))

        def objective(values):
            fields = edge_fields_from_eta_section(values, beta=4.0, abs_epsilon=1e-3)
            rendered = render_edge_fields(fields)
            support = render_cell_field(fields.cell_weight)
            cld = directional_cld(
                rendered.union,
                support,
                geometry,
                bin_centers=jnp.arange(1, 7, dtype=jnp.float32),
            )
            spatial = masked_fft_correlations(rendered.union, support, radius=2)
            return jnp.sum(cld.grouped_count_cdf * 0.01) + jnp.sum(spatial.values)

        gradient = jax.grad(objective)(eta)
        autodiff = jnp.vdot(gradient, direction)
        step = 2e-3
        finite = (
            objective(eta + step * direction)
            - objective(eta - step * direction)
        ) / (2 * step)
        np.testing.assert_allclose(autodiff, finite, rtol=8e-2, atol=5e-3)
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())


if __name__ == "__main__":
    unittest.main()
