from math import prod
import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.tasks.run_compact_sphere_gr_diagnostic import (
    FULLY_COLUMNAR_EQUIAXED_FRACTION,
    FULLY_EQUIAXED_EQUIAXED_FRACTION,
    hunt_gaumann_boundary,
    hunt_gaumann_metrics,
    local_gr_values,
    site_neighbor_indices,
)


class CompactSphereGRDiagnosticTests(unittest.TestCase):
    def test_site_neighbors_follow_zyx_storage_and_xyz_output(self):
        shape = (5, 6, 7)
        site = np.ravel_multi_index((2, 3, 4), shape)
        neighbors = site_neighbor_indices(np.asarray((site,)), shape)
        expected = (
            ((2, 3, 3), (2, 3, 5)),
            ((2, 2, 4), (2, 4, 4)),
            ((1, 3, 4), (3, 3, 4)),
        )
        for pair, coordinate_pair in zip(neighbors, expected):
            actual = tuple(int(values[0]) for values in pair)
            wanted = tuple(
                int(np.ravel_multi_index(coordinate, shape))
                for coordinate in coordinate_pair
            )
            self.assertEqual(actual, wanted)

    def test_site_neighbors_reject_boundary_sites(self):
        with self.assertRaises(ValueError):
            site_neighbor_indices(np.asarray((0,)), (5, 5, 5))

    def test_local_gr_recovers_linear_temperature_field(self):
        shape = (5, 6, 7)
        spacing_xyz = (2.0e-6, 3.0e-6, 4.0e-6)
        z, y, x = np.indices(shape)
        current = (
            1500.0
            + 2.0e5 * x * spacing_xyz[0]
            - 3.0e5 * y * spacing_xyz[1]
            + 4.0e5 * z * spacing_xyz[2]
        ).reshape(prod(shape))
        previous = current + 0.2
        site = np.ravel_multi_index((2, 3, 4), shape)
        neighbors = tuple(
            (jnp.asarray(lower), jnp.asarray(upper))
            for lower, upper in site_neighbor_indices(
                np.asarray((site,)), shape
            )
        )
        gradient_xyz, gradient, cooling, rate = local_gr_values(
            jnp.asarray(previous),
            jnp.asarray(current),
            jnp.asarray((site,)),
            neighbors,
            spacing_xyz,
            2.0e-7,
        )
        expected_xyz = np.asarray(((2.0e5, -3.0e5, 4.0e5),))
        expected_gradient = np.linalg.norm(expected_xyz, axis=1)
        np.testing.assert_allclose(gradient_xyz, expected_xyz, rtol=1.0e-12)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=1.0e-12)
        np.testing.assert_allclose(cooling, 1.0e6, rtol=1.0e-12)
        np.testing.assert_allclose(
            rate, 1.0e6 / expected_gradient, rtol=1.0e-12
        )

    def test_hunt_gaumann_boundaries_recover_reference_fractions(self):
        density = 2.625e13
        rate = np.asarray((0.01, 0.1, 1.0))
        for fraction in (
            FULLY_COLUMNAR_EQUIAXED_FRACTION,
            FULLY_EQUIAXED_EQUIAXED_FRACTION,
        ):
            gradient = hunt_gaumann_boundary(rate, fraction, density)
            _, implied, _, _ = hunt_gaumann_metrics(
                gradient, rate, density
            )
            np.testing.assert_allclose(
                implied,
                np.full_like(implied, fraction),
                rtol=2.0e-14,
                atol=0.0,
            )

    def test_hunt_gaumann_regime_ordering(self):
        density = 2.625e13
        rate = np.ones((3,), dtype=np.float64)
        columnar = hunt_gaumann_boundary(
            rate, FULLY_COLUMNAR_EQUIAXED_FRACTION, density
        )
        equiaxed = hunt_gaumann_boundary(
            rate, FULLY_EQUIAXED_EQUIAXED_FRACTION, density
        )
        gradients = np.asarray(
            (columnar[0] * 1.1, np.sqrt(columnar[1] * equiaxed[1]), equiaxed[2] * 0.9)
        )
        _, _, normalized, regime = hunt_gaumann_metrics(
            gradients, rate, density
        )
        self.assertEqual(
            tuple(regime),
            ("fully_columnar", "mixed", "fully_equiaxed"),
        )
        self.assertGreater(normalized[0], 1.0)
        self.assertLess(normalized[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
