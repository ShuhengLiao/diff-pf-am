import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.tasks.run_yang_survival_existence_probes import (
    yang_interface_decision,
)


class YangInterfaceDecisionTests(unittest.TestCase):
    def _decision(self, q, previous, current, fired=False, captured=False):
        return yang_interface_decision(
            jnp.asarray([q]),
            jnp.asarray([previous]),
            jnp.asarray([current]),
            jnp.asarray([True]),
            jnp.asarray([True]),
            jnp.asarray([fired]),
            jnp.asarray([captured]),
            jnp.asarray([10.0]),
            jnp.asarray(1609.0),
        )

    def test_interface_cell_fires_after_threshold_on_cooling(self):
        _, event, captured = self._decision(0.5, 1601.0, 1598.0)
        self.assertTrue(bool(np.asarray(event[0])))
        self.assertFalse(bool(np.asarray(captured[0])))

    def test_solid_cell_is_captured_not_implanted(self):
        _, event, captured = self._decision(0.95, 1601.0, 1598.0)
        self.assertFalse(bool(np.asarray(event[0])))
        self.assertTrue(bool(np.asarray(captured[0])))

    def test_decisions_are_one_shot_and_mutually_exclusive(self):
        _, event, captured = self._decision(
            0.5, 1601.0, 1598.0, fired=True
        )
        self.assertFalse(bool(np.asarray(event[0])))
        self.assertFalse(bool(np.asarray(captured[0])))


if __name__ == "__main__":
    unittest.main()
