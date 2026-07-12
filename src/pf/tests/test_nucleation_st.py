import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.config import ModelConfig, ModelParameters, NucleationConfig
from src.pf.nucleation.common import CONFLICT_OFFSETS, CUBE27_OFFSETS
from src.pf.nucleation.hard import expand_seed_cubes, suppress_overlapping_seeds
from src.pf.nucleation.straight_through import straight_through


class CubeNucleationTest(unittest.TestCase):
    shape = (5, 5, 5)
    cells = 125
    orientations = 3

    def setUp(self):
        self.eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), self.orientations
        )

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def test_cube_and_conflict_geometry(self):
        self.assertEqual(len(CUBE27_OFFSETS), 27)
        self.assertEqual(len(CONFLICT_OFFSETS), 125)

    def test_internal_seed_writes_all_27_cells(self):
        center = self.index(2, 2, 2)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        orientation = jnp.ones((self.cells,), dtype=jnp.int32)
        eta_next, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            orientation,
            jnp.ones((self.cells,), dtype=bool),
            jnp.zeros((self.cells,), dtype=bool),
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 27)
        self.assertFalse(bool(np.asarray(truncated)[center]))
        self.assertTrue(np.all(np.argmax(np.asarray(eta_next)[np.asarray(nucleus)], axis=1) == 1))

    def test_boundary_is_truncated_without_periodic_wrap(self):
        corner = self.index(0, 0, 0)
        opposite = self.index(4, 4, 4)
        seed = jnp.zeros((self.cells,), dtype=bool).at[corner].set(True)
        _, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            jnp.ones((self.cells,), dtype=jnp.int32),
            jnp.ones((self.cells,), dtype=bool),
            jnp.zeros((self.cells,), dtype=bool),
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 8)
        self.assertTrue(bool(np.asarray(truncated)[corner]))
        self.assertFalse(bool(np.asarray(nucleus)[opposite]))

    def test_existing_nucleus_and_ineligible_cells_clip_cube(self):
        center = self.index(2, 2, 2)
        blocked = self.index(2, 2, 3)
        ineligible = self.index(2, 3, 2)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        existing = jnp.zeros((self.cells,), dtype=bool).at[blocked].set(True)
        eligible = jnp.ones((self.cells,), dtype=bool).at[ineligible].set(False)
        _, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            jnp.ones((self.cells,), dtype=jnp.int32),
            eligible,
            existing,
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 25)
        self.assertTrue(bool(np.asarray(truncated)[center]))
        self.assertFalse(bool(np.asarray(nucleus)[blocked]))
        self.assertFalse(bool(np.asarray(nucleus)[ineligible]))

    def test_priority_keeps_one_of_overlapping_cubes(self):
        left = self.index(2, 2, 1)
        right = self.index(2, 2, 3)
        proposed = jnp.zeros((self.cells,), dtype=bool).at[left].set(True).at[right].set(True)
        priority = jnp.zeros((self.cells,)).at[left].set(0.9).at[right].set(0.1)
        selected = np.asarray(suppress_overlapping_seeds(proposed, priority, self.shape))
        self.assertTrue(selected[left])
        self.assertFalse(selected[right])

    def test_st_value_and_gradient(self):
        hard_value = jnp.asarray([3.0, -2.0])
        soft_fn = lambda x: jnp.asarray([x**2, 4.0 * x])
        output = straight_through(hard_value, soft_fn(jnp.asarray(2.0)))
        np.testing.assert_array_equal(np.asarray(output), np.asarray(hard_value))
        st_gradient = jax.grad(
            lambda x: jnp.sum(straight_through(hard_value, soft_fn(x)))
        )(jnp.asarray(2.0))
        soft_gradient = jax.grad(lambda x: jnp.sum(soft_fn(x)))(jnp.asarray(2.0))
        self.assertEqual(float(st_gradient), float(soft_gradient))


if __name__ == "__main__":
    unittest.main()
