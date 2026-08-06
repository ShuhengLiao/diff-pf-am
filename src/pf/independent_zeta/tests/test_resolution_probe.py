import unittest

import numpy as np

from src.pf.tasks.run_yang_interface_compact_resolution_probe import (
    refine_by_two,
)


class ResolutionProbeTests(unittest.TestCase):
    def test_refine_by_two_preserves_endpoints_and_linear_field(self):
        z, y, x = np.meshgrid(
            np.arange(3.0), np.arange(5.0), np.arange(4.0), indexing="ij"
        )
        values = 2.0 * z - 3.0 * y + 0.5 * x
        refined = refine_by_two(values)
        self.assertEqual(refined.shape, (5, 9, 7))
        self.assertAlmostEqual(float(refined[0, 0, 0]), float(values[0, 0, 0]))
        self.assertAlmostEqual(float(refined[-1, -1, -1]), float(values[-1, -1, -1]))
        self.assertAlmostEqual(float(refined[1, 3, 5]), -2.25)

    def test_refine_by_two_preserves_channels(self):
        values = np.zeros((3, 3, 3, 2), dtype=np.float64)
        values[..., 0] = 1.0
        values[..., 1] = 2.0
        refined = refine_by_two(values)
        self.assertEqual(refined.shape, (5, 5, 5, 2))
        np.testing.assert_allclose(refined[..., 0], 1.0)
        np.testing.assert_allclose(refined[..., 1], 2.0)


if __name__ == "__main__":
    unittest.main()
