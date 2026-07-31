import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation import cube27, single_cell
from src.pf.gaussian_nucleation.config import GaussianModelConfig
from src.pf.gaussian_nucleation.tests.helpers import manual_bank


class GaussianImplantationTest(unittest.TestCase):
    shape = (5, 5, 5)
    cells = 125
    config = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=3,
    )

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def test_single_cell_keeps_adjacent_events_without_conflict(self):
        left = self.index(2, 2, 2)
        right = self.index(2, 2, 3)
        bank = manual_bank(
            self.shape,
            [left, right],
            [12.0, 12.0],
            [1, 2],
            [0.1, 0.9],
        )
        eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), 3
        )
        event_hard = (
            jnp.zeros((self.cells,), dtype=bool)
            .at[left].set(True)
            .at[right].set(True)
        )
        event_soft = event_hard.astype(jnp.float32) * 0.4
        result = single_cell.apply(
            eta,
            jnp.zeros((self.cells,)),
            event_hard,
            event_soft,
            bank,
            single_cell.initialize_state(self.cells, eta.dtype),
            self.config,
        )
        eta_next, _, seed_hard, seed_soft, nucleus_hard, _, truncated = result
        np.testing.assert_array_equal(
            np.asarray(seed_hard), np.asarray(event_hard)
        )
        np.testing.assert_array_equal(
            np.asarray(nucleus_hard), np.asarray(event_hard)
        )
        np.testing.assert_allclose(
            np.asarray(seed_soft), np.asarray(event_soft)
        )
        self.assertFalse(np.any(np.asarray(truncated)))
        self.assertEqual(int(np.argmax(np.asarray(eta_next)[left])), 1)
        self.assertEqual(int(np.argmax(np.asarray(eta_next)[right])), 2)
        unchanged = np.ones((self.cells,), dtype=bool)
        unchanged[[left, right]] = False
        self.assertTrue(
            np.all(np.argmax(np.asarray(eta_next)[unchanged], axis=1) == 0)
        )

    def test_single_cell_st_gradient_is_direct_and_finite(self):
        center = self.index(2, 2, 2)
        bank = manual_bank(
            self.shape, [center], [12.0], [1], [0.5]
        )
        eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), 3
        )
        hard = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        weights = jnp.zeros_like(eta).at[center, 1].set(1.0)
        state = single_cell.initialize_state(self.cells, eta.dtype)

        def loss(mass):
            soft = jnp.zeros((self.cells,)).at[center].set(mass)
            eta_next = single_cell.apply(
                eta,
                jnp.zeros((self.cells,)),
                hard,
                soft,
                bank,
                state,
                self.config,
            )[0]
            return jnp.sum(eta_next * weights)

        gradient = jax.grad(loss)(jnp.asarray(0.4))
        self.assertTrue(np.isfinite(float(gradient)))
        self.assertAlmostEqual(float(gradient), 1.0)

    def test_cube27_priority_keeps_one_overlapping_seed(self):
        left = self.index(2, 2, 1)
        right = self.index(2, 2, 3)
        proposed = (
            jnp.zeros((self.cells,), dtype=bool)
            .at[left].set(True)
            .at[right].set(True)
        )
        priority = (
            jnp.zeros((self.cells,))
            .at[left].set(0.2)
            .at[right].set(0.9)
        )
        selected = cube27.suppress_overlapping_seeds(
            proposed, priority, self.shape
        )
        self.assertFalse(bool(np.asarray(selected)[left]))
        self.assertTrue(bool(np.asarray(selected)[right]))

    def test_cube27_boundary_truncates_without_wrap(self):
        corner = self.index(0, 0, 0)
        opposite = self.index(4, 4, 4)
        eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), 3
        )
        seed = jnp.zeros((self.cells,), dtype=bool).at[corner].set(True)
        _, nucleus, truncated = cube27.expand_hard_cubes(
            eta,
            seed,
            jnp.ones((self.cells,), dtype=jnp.int32),
            jnp.ones((self.cells,), dtype=bool),
            jnp.zeros((self.cells,), dtype=bool),
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 8)
        self.assertTrue(bool(np.asarray(truncated)[corner]))
        self.assertFalse(bool(np.asarray(nucleus)[opposite]))


if __name__ == "__main__":
    unittest.main()
