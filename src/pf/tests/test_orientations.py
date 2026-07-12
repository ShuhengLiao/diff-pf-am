import unittest

import numpy as np
from orix import plot
from orix.quaternion import symmetry
from orix.vector import Vector3d

from src.pf.anisotropy import anisotropy_shape_factors
from src.pf.orientations import build_orientation_bank, orientations_from_euler


class OrientationBankTest(unittest.TestCase):
    def test_bank_is_reproducible(self):
        first = build_orientation_bank(8, seed=4)
        second = build_orientation_bank(8, seed=4)
        for first_value, second_value in zip(first, second):
            np.testing.assert_array_equal(first_value, second_value)
            self.assertFalse(first_value.flags.writeable)

    def test_bank_fields_share_orientation_index(self):
        bank = build_orientation_bank(8)
        self.assertEqual(bank.euler_angles.shape, (8, 3))
        self.assertEqual(bank.orientation_matrices.shape, (8, 3, 3))
        self.assertEqual(bank.crystal_001_directions.shape, (8, 3, 3))
        self.assertEqual(bank.ipf_x_colors.shape, (8, 3))
        self.assertEqual(bank.ipf_y_colors.shape, (8, 3))
        self.assertEqual(bank.ipf_z_colors.shape, (8, 3))
        self.assertEqual(anisotropy_shape_factors(bank.euler_angles).shape, (8,))

        orientation_index = 3
        orientation = orientations_from_euler(
            bank.euler_angles[orientation_index : orientation_index + 1]
        )
        color_key = plot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 0, 1)))
        expected_color = color_key.orientation2color(orientation)[0]
        np.testing.assert_allclose(
            bank.ipf_z_colors[orientation_index], expected_color, rtol=0.0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
