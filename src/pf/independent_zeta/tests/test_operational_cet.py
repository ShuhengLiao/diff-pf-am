import unittest

import numpy as np

from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)


class OperationalCetConnectivityTests(unittest.TestCase):
    def test_equiaxed_band_disconnects_upper_columnar_island(self):
        shape = (8, 5, 5)
        final_solid = np.ones(shape, dtype=bool)
        ever_liquid = np.ones(shape, dtype=bool)
        ever_liquid[0] = False
        equiaxed = np.zeros(shape, dtype=bool)
        equiaxed[3] = True

        columnar = substrate_connected_columnar_mask(
            final_solid, ever_liquid, equiaxed
        )

        self.assertTrue(np.all(columnar[1:3]))
        self.assertFalse(np.any(columnar[3:]))

    def test_gap_in_equiaxed_band_preserves_columnar_connection(self):
        shape = (8, 5, 5)
        final_solid = np.ones(shape, dtype=bool)
        ever_liquid = np.ones(shape, dtype=bool)
        ever_liquid[0] = False
        equiaxed = np.zeros(shape, dtype=bool)
        equiaxed[3] = True
        equiaxed[3, 2, 2] = False

        columnar = substrate_connected_columnar_mask(
            final_solid, ever_liquid, equiaxed
        )

        self.assertTrue(columnar[7, 2, 2])
        self.assertFalse(np.any(columnar & equiaxed))

    def test_masks_must_have_matching_three_dimensional_shapes(self):
        with self.assertRaises(ValueError):
            substrate_connected_columnar_mask(
                np.ones((3, 3), dtype=bool),
                np.ones((3, 3), dtype=bool),
                np.zeros((3, 3), dtype=bool),
            )


if __name__ == "__main__":
    unittest.main()
