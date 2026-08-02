import math
import unittest

import numpy as np

from src.pf.gaussian_nucleation.bank import (
    build_gaussian_bank,
    cell_volume_m3,
    critical_undercooling,
    site_probability,
    summarize_gaussian_bank,
)
from src.pf.gaussian_nucleation.config import (
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.gaussian_nucleation.crn_density import (
    build_nested_gaussian_bank,
)


class GaussianBankTest(unittest.TestCase):
    def test_nested_density_bank_preserves_reference_draws(self):
        config = GaussianModelConfig(
            grid_shape=(20, 20, 20),
            spacing=(0.002, 0.002, 0.002),
            dt=2e-7,
            num_orientations=5,
            nucleation=GaussianNucleationConfig(
                site_density_m3=2.65e14
            ),
        )
        reference = build_gaussian_bank(config, seed=7)
        nested_reference = build_nested_gaussian_bank(config, seed=7)
        for field in reference._fields:
            np.testing.assert_array_equal(
                np.asarray(getattr(reference, field)),
                np.asarray(getattr(nested_reference, field)),
            )

        lower_config = config._replace(
            nucleation=config.nucleation._replace(
                site_density_m3=1e13
            )
        )
        lower = build_nested_gaussian_bank(lower_config, seed=7)
        lower_mask = np.asarray(lower.site_mask)
        reference_mask = np.asarray(reference.site_mask)
        self.assertFalse(np.any(lower_mask & ~reference_mask))
        np.testing.assert_array_equal(
            np.asarray(lower.threshold_noise)[lower_mask],
            np.asarray(reference.threshold_noise)[lower_mask],
        )
        np.testing.assert_array_equal(
            np.asarray(lower.orientation_draw)[lower_mask],
            np.asarray(reference.orientation_draw)[lower_mask],
        )

    def test_si_volume_and_site_probability(self):
        config = GaussianModelConfig(
            grid_shape=(100, 100, 100),
            spacing=(0.002, 0.002, 0.002),
            dt=2e-7,
            num_orientations=30,
        )
        self.assertAlmostEqual(cell_volume_m3(config), 8e-18)
        expected = -np.expm1(-2.65e14 * 8e-18)
        self.assertAlmostEqual(site_probability(config), expected)
        summary = summarize_gaussian_bank(
            build_gaussian_bank(
                config._replace(grid_shape=(10, 10, 10)), seed=3
            ),
            config._replace(grid_shape=(10, 10, 10)),
        )
        self.assertAlmostEqual(summary["expected_site_count"], 2.12)

    def test_seed_reproduces_all_bank_fields(self):
        config = GaussianModelConfig(
            grid_shape=(20, 20, 20),
            spacing=(0.002, 0.002, 0.002),
            dt=2e-7,
            num_orientations=5,
            nucleation=GaussianNucleationConfig(site_density_m3=2e16),
        )
        first = build_gaussian_bank(config, seed=11)
        second = build_gaussian_bank(config, seed=11)
        third = build_gaussian_bank(config, seed=12)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        self.assertFalse(
            np.array_equal(
                np.asarray(first.site_mask), np.asarray(third.site_mask)
            )
        )
        sites = np.asarray(first.site_mask)
        thresholds = np.asarray(critical_undercooling(first, config))[sites]
        self.assertTrue(np.all(thresholds >= 0.0))
        orientations = np.asarray(first.orientation_draw)[sites]
        self.assertTrue(np.all(orientations >= 0))
        self.assertTrue(np.all(orientations < config.num_orientations))
        priorities = np.asarray(first.priority_draw)[sites]
        self.assertTrue(np.all(priorities >= 0.0))
        self.assertTrue(np.all(priorities < 1.0))

    def test_truncated_gaussian_empirical_cdf(self):
        config = GaussianModelConfig(
            grid_shape=(40, 40, 40),
            spacing=(0.002, 0.002, 0.002),
            dt=2e-7,
            num_orientations=3,
            nucleation=GaussianNucleationConfig(site_density_m3=1e30),
        )
        bank = build_gaussian_bank(config, seed=7)
        thresholds = np.asarray(critical_undercooling(bank, config))
        empirical = float(np.mean(thresholds <= 12.0))
        phi_minus_two = 0.5 * (1.0 + math.erf(-2.0 / math.sqrt(2.0)))
        expected = (0.5 - phi_minus_two) / (1.0 - phi_minus_two)
        self.assertAlmostEqual(empirical, expected, delta=0.01)


if __name__ == "__main__":
    unittest.main()
