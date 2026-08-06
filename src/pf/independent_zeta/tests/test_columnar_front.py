import unittest

import numpy as np

from src.pf.independent_zeta.columnar_front import (
    columnar_morphology_metrics,
)


class ColumnarFrontTests(unittest.TestCase):
    def setUp(self):
        self.shape = (30, 15, 15)
        self.ever_liquid = np.zeros(self.shape, dtype=bool)
        self.ever_liquid[5:] = True
        self.source = np.zeros(self.shape, dtype=bool)
        self.source[:5] = True
        self.dominant = np.zeros(self.shape, dtype=np.int16)

    def test_long_fusion_boundary_rooted_column_passes(self):
        solid = self.source.copy()
        solid[5:27, 6:9, 6:9] = True
        metrics, components = columnar_morphology_metrics(
            solid, self.ever_liquid, self.dominant, (2.0, 2.0, 2.0)
        )
        self.assertTrue(metrics["pass"])
        self.assertEqual(len(components), 1)
        self.assertGreater(
            metrics["volume_weighted_median_aspect_ratio"], 2.5
        )
        self.assertGreater(metrics["volume_weighted_median_alignment"], 0.8)

    def test_rooted_blob_is_not_columnar(self):
        solid = self.source.copy()
        zz, yy, xx = np.indices(self.shape)
        solid |= (zz - 8) ** 2 + (yy - 7) ** 2 + (xx - 7) ** 2 <= 3**2
        metrics, _ = columnar_morphology_metrics(
            solid, self.ever_liquid, self.dominant, (2.0, 2.0, 2.0)
        )
        self.assertFalse(metrics["pass"])
        self.assertFalse(metrics["gates"]["aspect_ratio"])

    def test_disconnected_solid_island_is_not_columnar(self):
        solid = self.source.copy()
        solid[18:23, 6:9, 6:9] = True
        metrics, components = columnar_morphology_metrics(
            solid, self.ever_liquid, self.dominant, (2.0, 2.0, 2.0)
        )
        self.assertFalse(metrics["pass"])
        self.assertEqual(components, [])
        self.assertEqual(metrics["source_connected_cell_count"], 0)


if __name__ == "__main__":
    unittest.main()
