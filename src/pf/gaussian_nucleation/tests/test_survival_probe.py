"""Focused checks for the Gaussian forward-survival probe."""
import unittest

import numpy as np

from src.pf.gaussian_nucleation.config import GaussianModelParameters
from src.pf.gaussian_nucleation.survival_probe import (
    equilibrium_amplitude,
    interface_length_mm,
    local_stability_temperature,
    radial_nucleus,
)


class GaussianSurvivalProbeTests(unittest.TestCase):
    def test_local_stability_temperature_matches_analytic_condition(self):
        temperature = local_stability_temperature(1533.0)
        self.assertAlmostEqual(temperature, 1539.756, places=3)
        below, above = equilibrium_amplitude(
            np.asarray((temperature - 0.01, temperature + 0.01)),
            1533.0,
        )
        self.assertGreater(below, 0.0)
        self.assertEqual(above, 0.0)

    def test_interface_length_matches_model_parameters(self):
        parameters = GaussianModelParameters()
        expected = np.sqrt(parameters.kappa_g / parameters.m_g)
        self.assertAlmostEqual(interface_length_mm(parameters), expected)

    def test_radial_profiles_are_centered_and_bounded(self):
        shape = (9, 9, 9)
        single = radial_nucleus(
            shape, 0.002, 0.0, "single_cell", 0.0034
        )
        hard = radial_nucleus(
            shape, 0.002, 0.004, "hard", 0.0034
        )
        hard_radius_three = radial_nucleus(
            shape, 0.002, 0.006, "hard", 0.0034
        )
        diffuse = radial_nucleus(
            shape, 0.002, 0.004, "diffuse", 0.0034
        )
        self.assertEqual(int(np.count_nonzero(single)), 1)
        self.assertEqual(float(single[4, 4, 4]), 1.0)
        self.assertEqual(int(np.count_nonzero(hard)), 33)
        self.assertEqual(int(np.count_nonzero(hard_radius_three)), 123)
        self.assertTrue(np.all((diffuse >= 0.0) & (diffuse <= 1.0)))
        self.assertGreater(float(diffuse[4, 4, 4]), float(diffuse[0, 0, 0]))


if __name__ == "__main__":
    unittest.main()
