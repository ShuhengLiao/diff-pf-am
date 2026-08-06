import unittest

import numpy as np

from src.pf.tasks.run_bidirectional_zeta_melting_gate import (
    _local_gradient,
    _right_connected,
    local_stationary_points,
)


class BidirectionalMeltingGateTests(unittest.TestCase):
    def test_current_coupling_has_stable_mixed_high_temperature_minimum(self):
        points = local_stationary_points(2000.0, 1.0)
        mixed = [
            row
            for row in points
            if row["stable_local_minimum"] and row["mixed"]
        ]
        self.assertEqual(len(mixed), 1)
        np.testing.assert_allclose(mixed[0]["zeta"], 0.50248, atol=1.0e-4)
        np.testing.assert_allclose(mixed[0]["q"], 0.50495, atol=1.0e-4)
        np.testing.assert_allclose(
            _local_gradient(
                [mixed[0]["zeta"], mixed[0]["eta"]], 2000.0, 1.0
            ),
            0.0,
            atol=1.0e-10,
        )

    def test_one_way_control_has_no_stable_mixed_high_temperature_minimum(self):
        points = local_stationary_points(2000.0, 0.0)
        self.assertFalse(
            any(row["stable_local_minimum"] and row["mixed"] for row in points)
        )

    def test_right_connection_stops_at_first_gap(self):
        np.testing.assert_array_equal(
            _right_connected([True, False, True, True]),
            [False, False, True, True],
        )


if __name__ == "__main__":
    unittest.main()
