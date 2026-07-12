import unittest

import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_kernel7 import (
    expand_seed_kernel_offsets,
    suppress_overlapping_seeds_with_offsets,
)
from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_shape_scan import (
    CUBE27_CONFLICT_OFFSETS,
    CUBE27_OFFSETS,
    ROUND19_CONFLICT_OFFSETS,
    ROUND19_OFFSETS,
)


class Yang2021ShapeKernelTest(unittest.TestCase):
    shape = (7, 7, 7)

    def setUp(self):
        self.cells = int(np.prod(self.shape))
        self.eta = jnp.zeros((self.cells, 3), dtype=jnp.float32)
        self.eta = self.eta.at[:, 0].set(1.0)
        self.melted = jnp.ones((self.cells,), dtype=bool)
        self.empty = jnp.zeros((self.cells,), dtype=bool)

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def expand(self, offsets):
        center = self.index(3, 3, 3)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        orientation = jnp.zeros((self.cells,), dtype=jnp.int32).at[center].set(1)
        return expand_seed_kernel_offsets(
            self.eta,
            seed,
            orientation,
            self.melted,
            self.empty,
            self.shape,
            offsets,
        )

    def test_kernel_sizes_and_membership(self):
        self.assertEqual(len(CUBE27_OFFSETS), 27)
        self.assertEqual(len(ROUND19_OFFSETS), 19)
        self.assertIn((1, 1, 1), CUBE27_OFFSETS)
        self.assertNotIn((1, 1, 1), ROUND19_OFFSETS)
        self.assertIn((1, 1, 0), ROUND19_OFFSETS)

    def test_cube_and_round_expand_exact_cell_counts(self):
        for offsets, expected in ((CUBE27_OFFSETS, 27), (ROUND19_OFFSETS, 19)):
            eta_next, nucleus, truncated = self.expand(offsets)
            nucleus = np.asarray(nucleus)
            self.assertEqual(int(nucleus.sum()), expected)
            self.assertFalse(bool(np.asarray(truncated).any()))
            np.testing.assert_array_equal(
                np.asarray(eta_next)[nucleus],
                np.tile(np.asarray([0.0, 1.0, 0.0]), (expected, 1)),
            )

    def test_boundary_is_truncated_without_wrap(self):
        center = self.index(0, 0, 0)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        orientation = jnp.zeros((self.cells,), dtype=jnp.int32).at[center].set(1)
        _, nucleus, truncated = expand_seed_kernel_offsets(
            self.eta,
            seed,
            orientation,
            self.melted,
            self.empty,
            self.shape,
            CUBE27_OFFSETS,
        )
        nucleus = np.asarray(nucleus).reshape(self.shape)
        self.assertEqual(int(nucleus.sum()), 8)
        self.assertTrue(bool(np.asarray(truncated)[center]))
        self.assertFalse(bool(nucleus[-1, 0, 0]))
        self.assertFalse(bool(nucleus[0, -1, 0]))
        self.assertFalse(bool(nucleus[0, 0, -1]))

    def test_overlapping_centers_use_one_priority_winner(self):
        first = self.index(3, 3, 2)
        second = self.index(3, 3, 4)
        proposed = jnp.zeros((self.cells,), dtype=bool)
        proposed = proposed.at[first].set(True).at[second].set(True)
        priority = jnp.zeros((self.cells,), dtype=jnp.float32)
        priority = priority.at[first].set(0.9).at[second].set(0.1)
        for conflicts in (CUBE27_CONFLICT_OFFSETS, ROUND19_CONFLICT_OFFSETS):
            accepted = np.asarray(
                suppress_overlapping_seeds_with_offsets(
                    proposed, priority, self.shape, conflicts
                )
            )
            self.assertEqual(int(accepted.sum()), 1)
            self.assertTrue(bool(accepted[first]))


if __name__ == "__main__":
    unittest.main()
