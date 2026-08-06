import unittest

import numpy as np

from src.pf.independent_zeta.columnar_front import (
    owner_columnar_morphology_metrics,
)
from src.pf.tasks.run_isotropic_columnar_baseline_probe import (
    columnar_grain_metrics,
)
from src.pf.tasks.run_prescribed_columnar_baseline_probe import (
    prescribed_columnar_orientation_indices,
)


class ColumnarBaselineMetricsTests(unittest.TestCase):
    def test_prescribed_columns_are_vertical_and_adjacent_colors_differ(self):
        indices, column_id, _, _, metadata = (
            prescribed_columnar_orientation_indices()
        )
        orientation = indices.reshape((100, 100, 100))
        self.assertEqual(np.unique(column_id).size, 100)
        self.assertTrue(np.array_equal(orientation[0], orientation[-1]))
        self.assertGreater(metadata["initial_median_height_to_diameter_ratio"], 5.0)
        for axis in (0, 1):
            lower = [slice(None), slice(None)]
            upper = [slice(None), slice(None)]
            lower[axis] = slice(None, -1)
            upper[axis] = slice(1, None)
            lower = tuple(lower)
            upper = tuple(upper)
            boundary = column_id[lower] != column_id[upper]
            self.assertFalse(
                np.any(boundary & (orientation[0][lower] == orientation[0][upper]))
            )

    def test_three_long_source_connected_grains_pass(self):
        shape = (40, 20, 20)
        dominant = np.zeros(shape, dtype=np.uint8)
        solid = np.zeros(shape, dtype=bool)
        ever_liquid = np.zeros(shape, dtype=bool)
        solid[:10] = True
        ever_liquid[10:] = True
        for orientation, y0, x0 in ((1, 2, 2), (2, 8, 8), (3, 14, 14)):
            dominant[:10, y0 : y0 + 3, x0 : x0 + 3] = orientation
            dominant[10:, y0 : y0 + 3, x0 : x0 + 3] = orientation
            solid[10:, y0 : y0 + 3, x0 : x0 + 3] = True

        summary, rows, mask = columnar_grain_metrics(
            dominant, solid, ever_liquid
        )

        self.assertTrue(summary["morphological_columnar_pass"])
        self.assertEqual(summary["long_columnar_grain_count"], 3)
        self.assertAlmostEqual(summary["long_columnar_volume_fraction"], 1.0)
        self.assertEqual(int(mask.sum()), 3 * 30 * 3 * 3)
        self.assertEqual(sum(row["long_columnar"] for row in rows), 3)

    def test_wide_source_connected_front_is_not_called_columnar(self):
        shape = (30, 20, 20)
        dominant = np.zeros(shape, dtype=np.uint8)
        solid = np.zeros(shape, dtype=bool)
        ever_liquid = np.zeros(shape, dtype=bool)
        solid[:10] = True
        ever_liquid[10:] = True
        solid[10:15] = True

        summary, _, _ = columnar_grain_metrics(
            dominant, solid, ever_liquid
        )

        self.assertFalse(summary["morphological_columnar_pass"])
        self.assertEqual(summary["long_columnar_grain_count"], 0)

    def test_unique_owner_columns_are_measured_without_orientation_merging(self):
        shape = (40, 20, 20)
        owner = np.zeros(shape, dtype=np.int32)
        solid = np.zeros(shape, dtype=bool)
        ever_liquid = np.zeros(shape, dtype=bool)
        solid[:10] = True
        ever_liquid[10:] = True
        for owner_id, y0, x0 in ((1, 2, 2), (31, 8, 8), (61, 14, 14)):
            owner[10:, y0 : y0 + 3, x0 : x0 + 3] = owner_id
            solid[10:, y0 : y0 + 3, x0 : x0 + 3] = True

        summary, rows, connected = owner_columnar_morphology_metrics(
            owner, solid, ever_liquid, (2.0, 2.0, 2.0)
        )

        self.assertTrue(summary["morphological_columnar_pass"])
        self.assertEqual(summary["long_columnar_grain_count"], 3)
        self.assertEqual({row["owner_id"] for row in rows}, {1, 31, 61})
        self.assertEqual(int(np.count_nonzero(connected)), 3 * 30 * 3 * 3)


if __name__ == "__main__":
    unittest.main()
