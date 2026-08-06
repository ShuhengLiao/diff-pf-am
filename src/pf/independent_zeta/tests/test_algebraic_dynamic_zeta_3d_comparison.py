import unittest

import numpy as np

from src.pf.tasks.run_algebraic_dynamic_zeta_3d_comparison import (
    HEAT_RAMP_STEPS,
    PEAK_MELT_STEP,
    connected_remelt_temperature,
    initial_fields,
    isolated_remelt_temperature,
    mask_iou,
)
from src.pf.tasks.run_bidirectional_zeta_3d_smoke import (
    CENTER_TEMPERATURE_K,
    COLD_TEMPERATURE_K,
    GRID_SHAPE,
    HOT_TEMPERATURE_K,
    NUM_ORIENTATIONS,
)


class AlgebraicDynamicZeta3dComparisonTests(unittest.TestCase):
    def test_connected_remelt_starts_fully_solid_with_mismatched_old_ids(self):
        eta, zeta, temperature = initial_fields("connected_remelt")
        self.assertEqual(eta.shape[1], NUM_ORIENTATIONS)
        np.testing.assert_allclose(np.sum(np.asarray(eta) ** 2, axis=1), 1.0)
        np.testing.assert_allclose(zeta, 1.0)
        np.testing.assert_allclose(temperature, COLD_TEMPERATURE_K)

    def test_connected_temperature_heats_left_and_preserves_right_mother(self):
        field = np.asarray(connected_remelt_temperature(PEAK_MELT_STEP)).reshape(
            GRID_SHAPE
        )
        self.assertEqual(float(field[0, 0, 0]), HOT_TEMPERATURE_K)
        self.assertEqual(float(field[0, 0, -1]), COLD_TEMPERATURE_K)

    def test_isolated_temperature_runs_complete_heat_cycle(self):
        cold = np.asarray(isolated_remelt_temperature(0))
        hot = np.asarray(isolated_remelt_temperature(PEAK_MELT_STEP))
        self.assertTrue(np.all(cold == COLD_TEMPERATURE_K))
        self.assertTrue(np.all(hot == HOT_TEMPERATURE_K))
        middle = np.asarray(isolated_remelt_temperature(HEAT_RAMP_STEPS // 2))
        self.assertTrue(np.all(middle > COLD_TEMPERATURE_K))
        self.assertTrue(np.all(middle < HOT_TEMPERATURE_K))

    def test_mask_iou_handles_empty_and_partial_masks(self):
        self.assertEqual(mask_iou([False, False], [False, False]), 1.0)
        self.assertEqual(mask_iou([True, False], [True, True]), 0.5)


if __name__ == "__main__":
    unittest.main()
