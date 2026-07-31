import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.common import (
    gaussian_event_step,
    initialize_lifecycle,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.gaussian_nucleation.tests.helpers import manual_bank


class GaussianLifecycleTest(unittest.TestCase):
    shape = (1, 1, 1)
    config = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=2,
    )
    bank = manual_bank(shape, [0], [10.0], [1], [0.5])

    def initial(self, eta):
        return initialize_lifecycle(eta)

    def advance(self, eta, previous, current, hard, soft):
        return gaussian_event_step(
            eta,
            jnp.asarray([previous]),
            jnp.asarray([current]),
            hard,
            soft,
            self.bank,
            self.config,
        )

    def test_unmelted_site_cannot_activate(self):
        eta_liquid = jnp.zeros((1, 2), dtype=jnp.float32)
        hard, soft = self.initial(eta_liquid)
        result = self.advance(
            eta_liquid, 1600.0, 1590.0, hard, soft
        )
        self.assertFalse(bool(np.asarray(result[4])[0]))
        self.assertFalse(bool(np.asarray(result[0].armed)[0]))

    def test_arm_cool_activate_once(self):
        eta_liquid = jnp.zeros((1, 2), dtype=jnp.float32)
        hard, soft = self.initial(eta_liquid)
        hard, soft, *first = self.advance(
            eta_liquid, 1620.0, 1615.0, hard, soft
        )
        self.assertTrue(bool(np.asarray(hard.armed)[0]))
        self.assertFalse(bool(np.asarray(first[2])[0]))

        hard, soft, *second = self.advance(
            eta_liquid, 1615.0, 1598.0, hard, soft
        )
        self.assertTrue(bool(np.asarray(second[2])[0]))
        self.assertTrue(bool(np.asarray(hard.activated)[0]))
        activation_after_event = float(np.asarray(soft.activation_prev)[0])

        hard, soft, *third = self.advance(
            eta_liquid, 1598.0, 1590.0, hard, soft
        )
        self.assertFalse(bool(np.asarray(third[2])[0]))
        self.assertAlmostEqual(
            float(np.asarray(soft.activation_prev)[0]),
            activation_after_event,
        )

    def test_heating_cannot_activate(self):
        eta_liquid = jnp.zeros((1, 2), dtype=jnp.float32)
        hard, soft = self.initial(eta_liquid)
        hard = hard._replace(armed=jnp.asarray([True]))
        result = self.advance(
            eta_liquid, 1590.0, 1600.0, hard, soft
        )
        self.assertFalse(bool(np.asarray(result[4])[0]))

    def test_columnar_capture_is_permanent(self):
        eta_solid = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
        hard, soft = self.initial(eta_solid)
        hard = hard._replace(armed=jnp.asarray([True]))
        result = self.advance(
            eta_solid, 1600.0, 1599.0, hard, soft
        )
        hard, soft = result[:2]
        self.assertTrue(bool(np.asarray(result[6])[0]))
        self.assertTrue(bool(np.asarray(hard.captured)[0]))

        eta_liquid = jnp.zeros((1, 2), dtype=jnp.float32)
        result = self.advance(
            eta_liquid, 1599.0, 1580.0, hard, soft
        )
        self.assertFalse(bool(np.asarray(result[4])[0]))

    def test_threshold_event_is_time_step_independent(self):
        eta_liquid = jnp.zeros((1, 2), dtype=jnp.float32)

        def run(temperatures):
            hard, soft = self.initial(eta_liquid)
            hard, soft, *_ = self.advance(
                eta_liquid, 1620.0, 1615.0, hard, soft
            )
            events = []
            previous = 1615.0
            for current in temperatures:
                result = self.advance(
                    eta_liquid, previous, current, hard, soft
                )
                hard, soft = result[:2]
                events.append(bool(np.asarray(result[4])[0]))
                previous = current
            return bool(np.asarray(hard.activated)[0]), sum(events)

        coarse = run([1605.0, 1598.0])
        refined = run([1610.0, 1605.0, 1601.5, 1598.0])
        self.assertEqual(coarse, (True, 1))
        self.assertEqual(refined, coarse)


if __name__ == "__main__":
    unittest.main()
