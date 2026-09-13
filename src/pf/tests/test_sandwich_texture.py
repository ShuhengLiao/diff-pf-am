"""Numerical geometry checks for the offline Sandwich texture diagnostic."""
import unittest

import numpy as np
from orix.quaternion import symmetry
from orix.vector import Vector3d

from diagnostics.analyze_sandwich_texture import (
    FAMILIES, ipf_locations, native_owner, pole_locations, populations, target_reference,
)
from src.pf.orientations import build_orientation_bank, orientations_from_euler


def frozen_target():
    return dict(segment_boundaries_px=np.array([0, 166, 351, 521]),
                source_windows_xz_px=np.array([[66, 232, 0, 100], [50, 235, 0, 100], [227, 397, 0, 100]]),
                translations_xz_px=np.array([[-66, 0], [116, 0], [124, 0]]),
                scale_factors_xz=np.ones((3, 2)), feather_width_px=np.int32(4))


class SandwichTextureTest(unittest.TestCase):
    def test_saved_crop_mapping_at_native_centers(self):
        # Each label uniquely identifies donor, row, column; no RGB needed.
        donor, z, x = np.indices((3, 50, 260))
        labels = donor * 100000 + z * 1000 + x
        result = target_reference(labels, frozen_target())
        # Physical target centers 1, 165, 167, 349, 351, 519 um.
        # Inverse observation translation + 8 um offset gives donor centers
        # 75, 239, 59, 241, 235, 403 um respectively.
        cols = [0, 82, 83, 174, 175, 259]
        expected_donors = np.array([0, 0, 1, 1, 2, 2])
        expected_cols = np.array([37, 119, 29, 120, 117, 201])
        for row in (0, 17, 49):
            expected = expected_donors * 100000 + row * 1000 + expected_cols
            np.testing.assert_array_equal(result['target_orientation_label_xz'][row, cols], expected)

    def test_feather_support_excludes_native_owner_cells(self):
        result = target_reference(np.zeros((3, 50, 260), np.int16), frozen_target())
        np.testing.assert_array_equal(result['feather_observation_columns'], [164, 165, 166, 167, 349, 350, 351, 352])
        np.testing.assert_array_equal(result['excluded_native_x_columns'], [81, 82, 83, 174, 175])
        self.assertEqual(int(result['valid_texture_mask'].sum()), 12750)
        self.assertTrue(result['valid_texture_mask'][:, [80, 84, 173, 176]].all())

    def test_categorical_endpoints_and_out_of_domain(self):
        np.testing.assert_array_equal(native_owner([0, 1, 2, 3, 519, 520], 260), [0, 0, 0, 1, 259, 259])
        with self.assertRaises(ValueError):
            native_owner([521], 260)

    def test_population_uses_one_shared_mask_and_keeps_zero_classes(self):
        valid = target_reference(np.zeros((3, 50, 260), np.int16), frozen_target())['valid_texture_mask']
        labels = np.zeros((4, 50, 260), np.int16)
        labels[:, 25:] = 19
        labels[:, ~valid] = 7
        counts, fractions = populations(labels, valid)
        np.testing.assert_array_equal(counts[:, [0, 19]], np.full((4, 2), 6375))
        np.testing.assert_array_equal(counts[:, 1:19], 0)
        np.testing.assert_array_equal(fractions[:, [0, 19]], np.full((4, 2), .5))

    def test_library_and_equatorial_pole_multiplicities(self):
        bank = build_orientation_bank(20)
        for angles in (bank.euler_angles, np.zeros((1, 3))):
            orientations = orientations_from_euler(angles)
            for family, expected in zip(FAMILIES, (3, 6, 4), strict=True):
                vectors, ids, multiplicity = pole_locations(orientations, family)
                self.assertEqual(multiplicity, expected)
                np.testing.assert_array_equal(np.bincount(ids), np.full(len(angles), expected))
                dots = vectors.data @ vectors.data.T
                self.assertFalse(np.any(np.isclose(dots, -1, atol=1e-12, rtol=0)))

    def test_known_rotation_and_pf_ipf_transform_directions(self):
        def rz(angle):
            c, s = np.cos(angle), np.sin(angle)
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

        a, b, c = np.radians([30, 45, 10])
        rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        crystal_to_sample = rz(a) @ rx @ rz(c)
        orientation = orientations_from_euler([[a, b, c]])
        np.testing.assert_allclose(orientation.to_matrix()[0], crystal_to_sample.T, atol=1e-14)
        vectors, _, _ = pole_locations(orientation, (0, 0, 1))
        expected_pole = crystal_to_sample @ np.array([0, 0, 1])
        self.assertLess(np.min(np.linalg.norm(vectors.data - expected_pole, axis=1)), 1e-14)
        for direction in ([0, 0, 1], [1, 0, 0]):
            expected = Vector3d(crystal_to_sample.T @ direction).in_fundamental_sector(symmetry.Oh)
            np.testing.assert_allclose(ipf_locations(orientation, direction).data, expected.data, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
