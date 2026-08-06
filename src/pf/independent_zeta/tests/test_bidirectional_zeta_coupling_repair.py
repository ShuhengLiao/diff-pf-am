import unittest

import numpy as np

from src.pf.tasks.run_bidirectional_zeta_coupling_repair_probe import (
    _right_connected_front,
    coefficient_audit,
    critical_mp_over_mg,
    phase_fraction,
    thermal_transition_width_K,
)


class BidirectionalZetaCouplingRepairTests(unittest.TestCase):
    def test_yang_ratio_is_reconstructed_from_independent_definitions(self):
        values = coefficient_audit()["published_or_reconstructed_values"]
        self.assertAlmostEqual(values["mp_over_mg"], 0.5)
        self.assertAlmostEqual(values["mp_over_mg_from_physical_definitions"], 0.5)

    def test_high_temperature_spinodal_is_one_half(self):
        self.assertAlmostEqual(critical_mp_over_mg(0.0), 0.5, places=9)
        phi = phase_fraction(2000.0, 21.0)
        self.assertGreater(critical_mp_over_mg(phi), 0.5)

    def test_beta_21_has_wide_thermal_transition(self):
        self.assertGreater(thermal_transition_width_K(21.0), 160.0)
        self.assertLess(thermal_transition_width_K(100.0), 36.0)

    def test_right_connected_front_stops_at_gap(self):
        self.assertEqual(_right_connected_front([False, True, False, True, True]), 3)
        self.assertEqual(_right_connected_front([False, False]), 2)
        self.assertEqual(_right_connected_front([True, True]), 0)

    def test_published_mobility_units_give_finite_positive_times(self):
        audit = coefficient_audit()
        rows = audit["mobility_by_temperature"]
        times = np.asarray([row["eta_local_relaxation_time_us"] for row in rows])
        self.assertTrue(np.all(np.isfinite(times)))
        self.assertTrue(np.all(times > 0.0))
        bounds = audit["explicit_eta_multiplier_bounds_at_2000K"]
        self.assertGreater(bounds["one_dimensional_absolute_upper"], 4.0)
        self.assertGreater(bounds["three_dimensional_absolute_upper"], 4.0)


if __name__ == "__main__":
    unittest.main()
