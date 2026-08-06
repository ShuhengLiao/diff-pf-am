import unittest

import jax.numpy as jnp
import numpy as np

from experimental_code.ss316l_hunt_nucleation_compare.core import (
    exponential_thresholds,
    first_front_step,
    hunt_schedule_score,
    poisson_site_increment,
    screen_poisson_history,
)


class HuntNucleationComparisonTests(unittest.TestCase):
    def test_exponential_threshold_is_monotone(self):
        values = exponential_thresholds(np.asarray([0.1, 0.5, 0.9]))
        self.assertTrue(np.all(np.diff(values) > 0.0))

    def test_rate_scale_multiplies_fixed_site_hazard(self):
        temperature = jnp.asarray([1700.0, 1680.0])
        low = np.asarray(poisson_site_increment(temperature, 0.1, 1.5e14))
        high = np.asarray(poisson_site_increment(temperature, 1.0, 1.5e14))
        np.testing.assert_allclose(high, 10.0 * low, rtol=1e-6)

    def test_hunt_score_rewards_lower_suppression_and_upper_growth(self):
        event = np.asarray([10, 10], dtype=np.int32)
        front = np.asarray([11, 210], dtype=np.int32)
        score = hunt_schedule_score(event, front, np.asarray([40.0, 80.0]))
        self.assertGreater(score["separation"], 0.9)

    def test_poisson_schedule_fires_no_later_at_higher_rate(self):
        temperature = np.asarray(
            [[1800.0], [1750.0], [1700.0], [1680.0], [1650.0]], dtype=float
        )
        q = np.zeros_like(temperature)
        low = screen_poisson_history(
            temperature,
            q,
            np.asarray([0.2]),
            rate_scale=1e8,
            candidate_density_m3=1.5e14,
            q_candidate_max=0.1,
            structure="liquid_cooling",
        )
        high = screen_poisson_history(
            temperature,
            q,
            np.asarray([0.2]),
            rate_scale=1e12,
            candidate_density_m3=1.5e14,
            q_candidate_max=0.1,
            structure="liquid_cooling",
            unit_cumulative=low["unit_cumulative"],
        )
        if low["event_step"][0] >= 0:
            self.assertLessEqual(high["event_step"][0], low["event_step"][0])
        else:
            self.assertGreaterEqual(high["event_step"][0], -1)

    def test_front_step_is_strictly_after_event(self):
        q = np.asarray([[0.0], [0.05], [0.1], [0.2]])
        result = first_front_step(q, np.asarray([1]))
        self.assertEqual(int(result[0]), 2)


if __name__ == "__main__":
    unittest.main()
