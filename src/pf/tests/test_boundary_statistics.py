import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.pf.tasks import analyze_vgg_boundary_statistics as statistics


class BoundaryStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((20, 20), dtype=bool)
        self.thin = np.zeros_like(self.mask)
        self.thin[:, [5, 10, 15]] = True
        self.thick = np.zeros_like(self.mask)
        self.thick[:, 4:7] = True
        self.thick[:, 9:12] = True
        self.thick[:, 14:17] = True

    def test_parallel_boundaries_have_known_chord_and_agi(self):
        pdf, cdf = statistics.directional_cld(self.thin, self.mask)
        self.assertEqual(pdf.shape, (6, 80))
        self.assertEqual(cdf.shape, (6, 80))
        np.testing.assert_allclose(pdf.sum(axis=1), 1.0)
        self.assertEqual(statistics._quantile_from_pdf(pdf[0], 0.5), 5.0)
        np.testing.assert_allclose(
            statistics.band_agi(self.thin, self.mask),
            [20.0 / 3.0, 20.0],
        )
        self.assertAlmostEqual(
            statistics.global_boundary_intercept_density(self.thin, self.mask),
            63.0 / 800.0,
        )

    def test_boundary_band_thickness_does_not_change_statistics(self):
        thin_cdf = statistics.directional_cld(self.thin, self.mask)[1]
        thick_cdf = statistics.directional_cld(self.thick, self.mask)[1]
        np.testing.assert_allclose(thin_cdf[0], thick_cdf[0])
        np.testing.assert_allclose(
            statistics.band_agi(self.thin, self.mask),
            statistics.band_agi(self.thick, self.mask),
        )
        self.assertAlmostEqual(
            statistics.global_boundary_intercept_density(self.thin, self.mask),
            statistics.global_boundary_intercept_density(self.thick, self.mask),
        )
        _, thin_orientation = statistics.boundary_orientation_pdf(
            self.thin, self.mask
        )
        _, thick_orientation = statistics.boundary_orientation_pdf(
            self.thick, self.mask
        )
        np.testing.assert_allclose(thin_orientation, thick_orientation)

    def test_boundary_orientation_detects_horizontal_and_vertical_lines(self):
        horizontal = np.zeros_like(self.mask)
        horizontal[[5, 10, 15], :] = True
        centers, horizontal_pdf = statistics.boundary_orientation_pdf(
            horizontal, self.mask
        )
        _, vertical_pdf = statistics.boundary_orientation_pdf(self.thin, self.mask)
        self.assertEqual(horizontal_pdf.shape, (36,))
        self.assertAlmostEqual(horizontal_pdf.sum(), 1.0)
        self.assertAlmostEqual(vertical_pdf.sum(), 1.0)
        self.assertLess(centers[np.argmax(horizontal_pdf)], 5.0)
        self.assertTrue(90.0 <= centers[np.argmax(vertical_pdf)] < 95.0)

    def test_zero_and_180_degrees_are_periodic(self):
        pdf_zero = statistics.chord_pdf(
            statistics.chord_lengths_for_angle(self.thin, self.mask, 0)
        )
        pdf_180 = statistics.chord_pdf(
            statistics.chord_lengths_for_angle(self.thin, self.mask, 180)
        )
        np.testing.assert_allclose(pdf_zero, pdf_180)

    def test_irregular_and_empty_masks_remain_finite(self):
        irregular = np.zeros((20, 20), dtype=bool)
        irregular[2:18, 3:16] = True
        irregular[8:12, 10:16] = False
        pdf, cdf = statistics.directional_cld(self.thin, irregular)
        self.assertTrue(np.isfinite(pdf).all())
        self.assertTrue(np.isfinite(cdf).all())
        self.assertTrue(np.isfinite(statistics.band_agi(self.thin, irregular)).all())
        self.assertTrue(
            np.isfinite(
                statistics.global_boundary_intercept_density(self.thin, irregular)
            )
        )

        empty = np.zeros_like(irregular)
        empty_pdf, empty_cdf = statistics.directional_cld(self.thin, empty)
        np.testing.assert_array_equal(empty_pdf, 0.0)
        np.testing.assert_array_equal(empty_cdf, 0.0)
        np.testing.assert_array_equal(statistics.band_agi(self.thin, empty), 0.0)
        self.assertEqual(
            statistics.global_boundary_intercept_density(self.thin, empty),
            0.0,
        )

    def test_chords_above_limit_use_overflow_bin(self):
        pdf = statistics.chord_pdf([1.0, 80.0, 100.0, 200.0])
        self.assertEqual(pdf.shape, (80,))
        self.assertAlmostEqual(pdf[0], 0.25)
        self.assertAlmostEqual(pdf[-1], 0.75)

    def test_old_state_iteration_is_inferred_from_history(self):
        with TemporaryDirectory() as directory:
            result_dir = Path(directory)
            numpy_dir = result_dir / "numpy"
            numpy_dir.mkdir()
            state_path = numpy_dir / "final_state_summary.npz"
            np.savez(state_path, orientation_ids=np.zeros((2, 2), dtype=int))
            np.savez(
                numpy_dir / "parameter_history.npz",
                iteration=np.asarray([0, 5, 9]),
                total_loss=np.asarray([3.0, 1.0, 2.0]),
            )
            with np.load(state_path) as state:
                self.assertEqual(
                    statistics._iteration_from_state(
                        state, state_path, result_dir, "final"
                    ),
                    9,
                )
                self.assertEqual(
                    statistics._iteration_from_state(
                        state, state_path, result_dir, "best"
                    ),
                    5,
                )

    def test_mean_softmax_agi_uses_width_b_and_depth_a(self):
        values = statistics._mean_softmax_agi_from_diagnostics(
            {"agi_a": 9.17, "agi_b": 8.94}
        )
        np.testing.assert_allclose(values, [8.94, 9.17])


if __name__ == "__main__":
    unittest.main()
