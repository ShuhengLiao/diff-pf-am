import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.independent_zeta.liquid_memory import (
    erase_fully_liquid_orientation,
    propagate_epitaxial_owners,
    update_fully_liquid_history,
)


class LiquidMemoryTests(unittest.TestCase):
    def test_full_liquid_history_is_irreversible_and_eta_is_held_at_zero(self):
        eta = jnp.ones((3, 2), dtype=jnp.float32)
        above, fully = update_fully_liquid_history(
            jnp.array([0.9, 0.04, 0.9]),
            jnp.array([1700.0, 1580.0, 1500.0]),
            jnp.array([False, True, False]),
            jnp.zeros((3,), dtype=bool),
            1609.0,
        )
        np.testing.assert_array_equal(above, [True, True, False])
        np.testing.assert_array_equal(fully, [False, True, False])
        erased, held = erase_fully_liquid_orientation(
            eta, jnp.array([0.9, 0.49, 0.9]), fully
        )
        np.testing.assert_array_equal(held, [False, True, False])
        np.testing.assert_allclose(erased[1], 0.0)

        _, fully_next = update_fully_liquid_history(
            jnp.ones((3,)),
            jnp.full((3,), 1400.0),
            above,
            fully,
            1609.0,
        )
        np.testing.assert_array_equal(fully_next, fully)

    def test_owner_propagates_one_cell_and_marks_disconnected_birth_orphan(self):
        shape = (1, 1, 5)
        owner = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)
        owner_orientation = jnp.array([-1, 2], dtype=jnp.int32)
        dominant = jnp.array([2, 2, 2, 2, 2], dtype=jnp.int32)
        previous = jnp.array([True, False, False, False, False])
        current = jnp.array([True, True, False, False, True])
        owner_next, epitaxial, orphan = propagate_epitaxial_owners(
            owner,
            owner_orientation,
            dominant,
            previous,
            current,
            jnp.zeros((5,), dtype=bool),
            shape,
        )
        np.testing.assert_array_equal(owner_next, [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(epitaxial, [False, True, False, False, False])
        np.testing.assert_array_equal(orphan, [False, False, False, False, True])

    def test_owner_is_erased_with_liquid_memory(self):
        owner_next, _, _ = propagate_epitaxial_owners(
            jnp.array([1], dtype=jnp.int32),
            jnp.array([-1, 0], dtype=jnp.int32),
            jnp.array([0], dtype=jnp.int32),
            jnp.array([True]),
            jnp.array([False]),
            jnp.array([True]),
            (1, 1, 1),
        )
        self.assertEqual(int(owner_next[0]), 0)

    def test_partial_melt_retains_owner_until_the_cell_resolidifies(self):
        owner_orientation = jnp.array([-1, 2], dtype=jnp.int32)
        owner_mushy, _, _ = propagate_epitaxial_owners(
            jnp.array([1], dtype=jnp.int32),
            owner_orientation,
            jnp.array([0], dtype=jnp.int32),
            jnp.array([True]),
            jnp.array([False]),
            jnp.array([False]),
            (1, 1, 1),
        )
        self.assertEqual(int(owner_mushy[0]), 1)
        owner_solid, epitaxial, orphan = propagate_epitaxial_owners(
            owner_mushy,
            owner_orientation,
            jnp.array([2], dtype=jnp.int32),
            jnp.array([False]),
            jnp.array([True]),
            jnp.array([False]),
            (1, 1, 1),
        )
        self.assertEqual(int(owner_solid[0]), 1)
        self.assertTrue(bool(epitaxial[0]))
        self.assertFalse(bool(orphan[0]))

    def test_stability_release_precedes_half_solid_release(self):
        eta = jnp.ones((1, 1), dtype=jnp.float32)
        fully = jnp.array([True])
        zeta = jnp.array([0.4])
        erased_half, held_half = erase_fully_liquid_orientation(
            eta, zeta, fully, release_zeta_min=0.5
        )
        erased_stable, held_stable = erase_fully_liquid_orientation(
            eta,
            zeta,
            fully,
            release_zeta_min=1.0 - 1.0 / np.sqrt(2.0),
        )
        self.assertTrue(bool(held_half[0]))
        self.assertFalse(bool(held_stable[0]))
        self.assertEqual(float(erased_half[0, 0]), 0.0)
        self.assertEqual(float(erased_stable[0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
