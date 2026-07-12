import unittest

import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.nucleation import expand_seed_kernels, suppress_overlapping_seeds


def flat_index(z, y, x, shape):
    return np.ravel_multi_index((z, y, x), shape)


class FiniteNucleusKernelTest(unittest.TestCase):
    shape = (5, 5, 5)
    num_oris = 3

    def setUp(self):
        cells = int(np.prod(self.shape))
        self.eta = jnp.eye(self.num_oris, dtype=jnp.float32)[jnp.zeros(cells, dtype=jnp.int32)]
        self.melted = jnp.ones(cells, dtype=bool)
        self.empty_nucleus = jnp.zeros(cells, dtype=bool)

    def _expand(self, center, melted=None, nucleus=None):
        cells = int(np.prod(self.shape))
        seed = jnp.zeros(cells, dtype=bool).at[flat_index(*center, self.shape)].set(True)
        seed_oris = jnp.zeros(cells, dtype=jnp.int32).at[flat_index(*center, self.shape)].set(1)
        return expand_seed_kernels(
            self.eta,
            seed,
            seed_oris,
            self.melted if melted is None else melted,
            self.empty_nucleus if nucleus is None else nucleus,
            self.shape,
        )

    def test_interior_seed_assigns_seven_same_orientation_cells(self):
        eta_next, kernel, truncated = self._expand((2, 2, 2))
        kernel_np = np.asarray(kernel).reshape(self.shape)
        self.assertEqual(int(kernel_np.sum()), 7)
        self.assertFalse(bool(np.asarray(truncated).any()))
        self.assertTrue(np.all(np.asarray(eta_next)[np.asarray(kernel)] == np.array([0.0, 1.0, 0.0])))

    def test_boundary_seed_never_wraps(self):
        _, kernel, truncated = self._expand((0, 0, 0))
        kernel_np = np.asarray(kernel).reshape(self.shape)
        self.assertEqual(int(kernel_np.sum()), 4)
        self.assertTrue(bool(np.asarray(truncated)[flat_index(0, 0, 0, self.shape)]))
        self.assertFalse(bool(kernel_np[-1, 0, 0]))
        self.assertFalse(bool(kernel_np[0, -1, 0]))
        self.assertFalse(bool(kernel_np[0, 0, -1]))

    def test_unmelted_and_existing_nucleus_cells_are_preserved(self):
        blocked_melt = self.melted.at[flat_index(2, 2, 3, self.shape)].set(False)
        occupied = self.empty_nucleus.at[flat_index(2, 3, 2, self.shape)].set(True)
        eta_next, kernel, truncated = self._expand((2, 2, 2), blocked_melt, occupied)
        kernel_np = np.asarray(kernel)
        self.assertEqual(int(kernel_np.sum()), 5)
        self.assertTrue(bool(np.asarray(truncated)[flat_index(2, 2, 2, self.shape)]))
        for index in (flat_index(2, 2, 3, self.shape), flat_index(2, 3, 2, self.shape)):
            self.assertFalse(bool(kernel_np[index]))
            self.assertTrue(np.all(np.asarray(eta_next)[index] == np.array([1.0, 0.0, 0.0])))

    def test_nearby_seed_proposals_are_suppressed(self):
        cells = int(np.prod(self.shape))
        proposed = jnp.zeros(cells, dtype=bool)
        proposed = proposed.at[flat_index(2, 2, 2, self.shape)].set(True)
        proposed = proposed.at[flat_index(2, 2, 3, self.shape)].set(True)
        priority = jnp.zeros(cells, dtype=jnp.float32)
        priority = priority.at[flat_index(2, 2, 2, self.shape)].set(0.9)
        priority = priority.at[flat_index(2, 2, 3, self.shape)].set(0.1)
        accepted = np.asarray(suppress_overlapping_seeds(proposed, priority, self.shape))
        self.assertEqual(int(accepted.sum()), 1)
        self.assertTrue(bool(accepted[flat_index(2, 2, 2, self.shape)]))


if __name__ == "__main__":
    unittest.main()
