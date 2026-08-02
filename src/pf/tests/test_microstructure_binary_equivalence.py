import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.microstructure.descriptors_correlation import (
    masked_fft_correlations,
    masked_mean_variation,
    masked_three_point_variogram,
    variogram_offsets,
)
from src.pf.microstructure.descriptors_lineal import (
    axis_cld,
    directional_cld,
    directional_lineal_path,
    make_line_geometry,
)
from src.pf.microstructure.descriptors_orientation import (
    curvature_statistics,
    structure_tensor_moments,
    triple_junction_proxies,
)
from src.pf.microstructure.descriptors_scalar import (
    intercept_statistics,
    local_agi_maps,
    pooled_agi_profiles,
)
from src.pf.microstructure.edge_fields import edge_fields_from_orientation_ids
from src.pf.tasks.analyze_vgg_boundary_statistics import boundary_orientation_pdf
from src.pf.tasks.microstructure_binary_reference import (
    hard_axis_cld,
    hard_directional_cld,
    hard_directional_lineal_path,
    hard_edge_degree,
    hard_intercept_statistics,
    hard_local_agi_maps,
    hard_masked_correlations,
    hard_mean_variation,
    hard_pooled_agi_profiles,
    hard_three_point_variogram,
)


def _axial_moment(bin_centers_degrees, probability):
    angles = np.deg2rad(np.asarray(bin_centers_degrees))
    return np.sum(np.asarray(probability) * np.exp(2.0j * angles))


def _axial_angle_degrees(moment):
    return float(0.5 * np.rad2deg(np.angle(moment)) % 180.0)


def _axial_angle_error(left, right):
    difference = abs(float(left) - float(right)) % 180.0
    return min(difference, 180.0 - difference)


class BinaryEquivalenceTest(unittest.TestCase):
    def test_face_intercepts_and_pooled_agi_match_independent_hard_reference(self):
        rows, columns = np.indices((17, 19))
        orientation_ids = (rows // 4) * 10 + columns // 5
        roi = np.ones_like(orientation_ids, dtype=bool)
        roi[:2, :4] = False
        roi[11:14, 8:11] = False
        spacing = (1.7, 2.3)

        fields = edge_fields_from_orientation_ids(orientation_ids, roi)
        differentiable = intercept_statistics(fields, spacing)
        hard = hard_intercept_statistics(orientation_ids, roi, spacing)
        for name in (
            "count_axis0",
            "count_axis1",
            "length_axis0",
            "length_axis1",
            "density",
            "agi_axis0",
            "agi_axis1",
        ):
            np.testing.assert_allclose(
                np.asarray(getattr(differentiable, name)), hard[name], rtol=1e-6
            )
        self.assertEqual(bool(differentiable.valid_axis0), hard["valid_axis0"])
        self.assertEqual(bool(differentiable.valid_axis1), hard["valid_axis1"])

        differentiable_profile = pooled_agi_profiles(
            fields, spacing, window=5
        )
        hard_profile = hard_pooled_agi_profiles(
            orientation_ids, roi, spacing, window=5
        )
        for axis in (0, 1):
            valid = hard_profile[f"valid_axis{axis}"]
            for quantity in ("length", "count", "agi"):
                name = f"{quantity}_axis{axis}"
                np.testing.assert_allclose(
                    np.asarray(getattr(differentiable_profile, name))[valid],
                    hard_profile[name][valid],
                    rtol=1e-6,
                )
            np.testing.assert_array_equal(
                np.asarray(getattr(differentiable_profile, f"valid_axis{axis}")),
                valid,
            )

        differentiable_local = local_agi_maps(fields, spacing, window=5)
        hard_local = hard_local_agi_maps(
            orientation_ids, roi, spacing, window=5
        )
        np.testing.assert_array_equal(differentiable_local.valid, hard_local["valid"])
        for axis in (0, 1):
            valid = hard_local["valid"]
            for quantity in ("length", "count", "agi"):
                name = f"{quantity}_axis{axis}"
                np.testing.assert_allclose(
                    np.asarray(getattr(differentiable_local, name))[valid],
                    hard_local[name][valid],
                    rtol=1e-6,
                )

    def test_axis_binary_lineal_path_matches_boolean_window_enumeration(self):
        size = 41
        boundary = np.zeros((size, size), np.float32)
        boundary[:, (10, 20, 30)] = 1.0
        support = np.ones_like(boundary)
        geometry = make_line_geometry(
            support.astype(bool),
            (1.0, 1.0),
            angle_centers_degrees=(0, 90),
            angle_offsets_degrees=(0,),
        )
        distances = np.arange(1, 20, dtype=np.float32)
        differentiable = directional_lineal_path(
            jnp.asarray(boundary),
            jnp.asarray(support),
            geometry,
            distances=jnp.asarray(distances),
        )
        hard_angle, hard_grouped = hard_directional_lineal_path(
            boundary, support, geometry, distances
        )
        np.testing.assert_allclose(
            differentiable.angle_values, hard_angle, atol=3e-5
        )
        np.testing.assert_allclose(
            differentiable.grouped_values, hard_grouped, atol=3e-5
        )

    def test_perpendicular_binary_cld_is_within_half_a_pixel_wasserstein(self):
        size = 41
        boundary = np.zeros((size, size), np.float32)
        boundary[:, (10, 20, 30)] = 1.0
        support = np.ones_like(boundary)
        geometry = make_line_geometry(
            support.astype(bool),
            (1.0, 1.0),
            angle_centers_degrees=(0,),
            angle_offsets_degrees=(0,),
        )
        centers = np.arange(1, 41, dtype=np.float32)
        differentiable = directional_cld(
            jnp.asarray(boundary),
            jnp.asarray(support),
            geometry,
            bin_centers=jnp.asarray(centers),
        )
        hard = hard_directional_cld(
            boundary, support, geometry, centers, bandwidth=1.0
        )
        wasserstein = np.sum(
            np.abs(
                np.asarray(differentiable.grouped_count_cdf)
                - hard["grouped_count_cdf"]
            ),
            axis=-1,
        )
        self.assertLessEqual(float(wasserstein.max()), 0.5)

    def test_raw_face_axis_cld_matches_hard_face_chords(self):
        rows, columns = np.indices((31, 35))
        orientation_ids = (rows // 7) * 10 + columns // 8
        spacing = (1.5, 2.0)
        centers = np.arange(1, 61, dtype=np.float32)
        fields = edge_fields_from_orientation_ids(orientation_ids)
        differentiable = axis_cld(
            fields,
            spacing,
            bin_centers=jnp.asarray(centers),
            bandwidth=1.0,
        )
        hard = hard_axis_cld(
            orientation_ids,
            np.ones_like(orientation_ids, dtype=bool),
            spacing,
            centers,
            bandwidth=1.0,
        )
        for axis in (0, 1):
            for differentiable_value, hard_value in zip(
                getattr(differentiable, f"axis{axis}"), hard[f"axis{axis}"]
            ):
                np.testing.assert_allclose(
                    differentiable_value, hard_value, atol=3e-5
                )

    def test_legacy_binary_density_agrees_with_raw_face_density(self):
        from src.pf.microstructure.render import (
            render_cell_field,
            render_edge_fields,
        )
        from src.pf.tasks.analyze_vgg_boundary_statistics import (
            global_boundary_intercept_density,
        )

        size = 51
        orientation_ids = np.zeros((size, size), np.int32)
        orientation_ids[:, size // 2 :] = 1
        fields = edge_fields_from_orientation_ids(orientation_ids)
        raw_density = float(intercept_statistics(fields, (1.0, 1.0)).density)
        rendered_boundary = np.asarray(render_edge_fields(fields).union) > 0.5
        rendered_support = np.asarray(render_cell_field(fields.cell_weight)) > 0.5
        legacy_density = global_boundary_intercept_density(
            rendered_boundary,
            rendered_support,
            pixel_size_um=0.5,
        )
        self.assertLess(abs(legacy_density / raw_density - 1.0), 1.0e-3)

    def test_binary_spatial_descriptors_match_direct_nonperiodic_references(self):
        rows, columns = np.indices((9, 10))
        field = np.stack(
            (
                ((rows + 2 * columns) % 5 == 0),
                ((2 * rows - columns) % 7 == 0),
            ),
            axis=-1,
        ).astype(np.float32)
        mask = np.ones((9, 10), np.float32)
        mask[:2, :3] = 0.0
        mask[6:, 7:] = 0.0

        differentiable_correlation = masked_fft_correlations(
            jnp.asarray(field), jnp.asarray(mask), radius=3
        )
        hard_values, hard_pairs, hard_overlap = hard_masked_correlations(
            field, mask, radius=3
        )
        np.testing.assert_array_equal(
            differentiable_correlation.channel_pairs, hard_pairs
        )
        np.testing.assert_allclose(
            differentiable_correlation.overlap, hard_overlap, atol=1e-5
        )
        np.testing.assert_allclose(
            differentiable_correlation.values, hard_values, atol=2e-6
        )

        offsets = variogram_offsets(3)
        np.testing.assert_allclose(
            masked_three_point_variogram(
                jnp.asarray(field), jnp.asarray(mask), offsets=offsets
            ),
            hard_three_point_variogram(field, mask, offsets),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            masked_mean_variation(jnp.asarray(field), jnp.asarray(mask)),
            hard_mean_variation(field, mask),
            atol=2e-6,
        )

    def test_structure_tensor_reports_hard_tangent_orientation(self):
        boundary = np.zeros((51, 51), np.float32)
        boundary[:, 25] = 1.0
        mask = np.ones_like(boundary, dtype=bool)
        differentiable = structure_tensor_moments(
            jnp.asarray(boundary),
            jnp.asarray(mask, dtype=jnp.float32),
            (1.0, 1.0),
            smoothing_sigma=1.0,
            tensor_sigma=2.0,
        )
        centers, probability = boundary_orientation_pdf(boundary, mask)
        hard_moment = _axial_moment(centers, probability)
        differentiable_moment = complex(
            float(differentiable.moment_real),
            float(differentiable.moment_imag),
        )
        error = _axial_angle_error(
            _axial_angle_degrees(differentiable_moment),
            _axial_angle_degrees(hard_moment),
        )
        self.assertLessEqual(error, 5.0)
        self.assertGreater(float(differentiable.moment_magnitude), 0.9)

    def test_edge_degree_matches_binary_face_network(self):
        rows, columns = np.indices((12, 13))
        orientation_ids = (rows // 4) * 10 + columns // 5
        fields = edge_fields_from_orientation_ids(orientation_ids)
        proxies = triple_junction_proxies(
            fields,
            probability_scale=10.0,
            degree_threshold=2.5,
            degree_tau=0.2,
        )
        np.testing.assert_array_equal(
            proxies.edge_degree,
            hard_edge_degree(orientation_ids),
        )

    def test_smoothed_binary_circle_curvature_matches_inverse_radius(self):
        radius = 14
        size = 2 * radius + 21
        rows, columns = np.indices((size, size))
        orientation_ids = (
            (rows - size // 2) ** 2 + (columns - size // 2) ** 2
            <= radius**2
        ).astype(np.int32)
        fields = edge_fields_from_orientation_ids(orientation_ids)
        statistics = curvature_statistics(
            fields,
            (1.0, 1.0),
            bin_centers=jnp.linspace(0.0, 0.5, 51),
            bandwidth=0.01,
            gradient_epsilon=1.0e-3,
            smoothing_sigma=1.5,
        )
        np.testing.assert_allclose(
            statistics.mean_absolute_curvature,
            1.0 / radius,
            rtol=0.2,
        )


if __name__ == "__main__":
    unittest.main()
