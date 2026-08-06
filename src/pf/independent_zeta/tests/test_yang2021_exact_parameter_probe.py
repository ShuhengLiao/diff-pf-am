import unittest

import numpy as np

from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    yang2021_coefficients,
)


class Yang2021CoefficientTests(unittest.TestCase):
    def test_coefficients_match_paper_equations_and_units(self):
        values = yang2021_coefficients()
        np.testing.assert_allclose(values["m_p"], 1.203125e-4, rtol=1.0e-12)
        np.testing.assert_allclose(values["m_g"], 2.40625e-4, rtol=1.0e-12)
        np.testing.assert_allclose(values["kappa_p"], 2.772e-9, rtol=1.0e-12)
        np.testing.assert_allclose(values["kappa_g"], 2.772e-9, rtol=1.0e-12)
        np.testing.assert_allclose(
            values["L0_mm3_per_J_s"],
            4.722222222222222e12,
            rtol=1.0e-12,
        )

    def test_width_sweep_preserves_energy_and_mobility_scales(self):
        widths = (4.0, 8.0, 16.0, 24.0)
        values = [yang2021_coefficients(width) for width in widths]
        products = [value["m_g"] * value["kappa_g"] for value in values]
        np.testing.assert_allclose(products, products[0], rtol=1.0e-12)
        np.testing.assert_allclose(
            [value["L0_mm3_per_J_s"] * width for value, width in zip(values, widths)],
            values[0]["L0_mm3_per_J_s"] * widths[0],
            rtol=1.0e-12,
        )
        for value, width in zip(values, widths):
            self.assertEqual(value["grain_width_um"], width)

    def test_nonpositive_width_is_rejected(self):
        with self.assertRaises(ValueError):
            yang2021_coefficients(0.0)


if __name__ == "__main__":
    unittest.main()
