import unittest

import numpy as np

from src.pf.tasks.run_bidirectional_zeta_3d_smoke import (
    AC_SUBSTEPS,
    ETA_MOBILITY_MULTIPLIER,
    GRID_SHAPE,
    _model,
    _parameters,
    _zeta_parameters,
    core_cross_section_mask,
    mother_orientation_ids,
    right_connected_fronts,
    stability_audit,
)


class BidirectionalZeta3dSmokeTests(unittest.TestCase):
    def test_four_mother_orientations_are_one_per_quadrant(self):
        ids = mother_orientation_ids()
        self.assertEqual(ids.shape, GRID_SHAPE)
        np.testing.assert_array_equal(np.unique(ids), np.arange(4))
        for orientation in range(4):
            self.assertEqual(np.count_nonzero(ids[..., 0] == orientation), 144)

    def test_core_mask_excludes_cross_section_grain_boundaries(self):
        core = core_cross_section_mask()
        self.assertEqual(core.shape, GRID_SHAPE[:2])
        self.assertEqual(np.count_nonzero(core), 144)

    def test_connected_fronts_stop_at_first_gap(self):
        fronts = right_connected_fronts(
            [[[False, True, False, True, True], [False, False, True, True, True]]]
        )
        np.testing.assert_array_equal(fronts, [[3, 2]])

    def test_eight_substeps_put_candidate_below_three_dimensional_bounds(self):
        self.assertEqual(AC_SUBSTEPS, 8)
        audit = stability_audit(_model(), _parameters(), _zeta_parameters())
        self.assertLess(audit["L_p_fraction_of_upper_bound"], 1.0)
        self.assertLess(
            ETA_MOBILITY_MULTIPLIER,
            audit["eta_multiplier_absolute_upper_at_2000K"],
        )


if __name__ == "__main__":
    unittest.main()
