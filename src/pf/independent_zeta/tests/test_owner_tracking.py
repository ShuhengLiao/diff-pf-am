import unittest
from types import SimpleNamespace

import numpy as np

from src.pf.independent_zeta.owner_tracking import (
    descendant_mask_from_summary,
    owner_event_step_grid,
    unique_nucleus_owner_map,
)


class OwnerTrackingTests(unittest.TestCase):
    def stencil(self):
        return SimpleNamespace(
            num_sites=2,
            orientations=np.asarray([1, 1], dtype=np.int32),
            target_cell_indices=np.asarray(
                [[12, 13, 17], [32, 33, 37]], dtype=np.int32
            ),
            target_valid=np.ones((2, 3), dtype=bool),
            kernel_weights=np.asarray(
                [[1.0, 0.7, 0.7], [1.0, 0.7, 0.7]], dtype=np.float64
            ),
        )

    def test_two_embryos_partition_one_connected_descendant(self):
        shape = (2, 5, 5)
        dominant = np.ones(shape, dtype=np.int16)
        descendants = np.ones(shape, dtype=bool)
        owner = unique_nucleus_owner_map(
            descendants,
            dominant,
            np.asarray([True, True]),
            self.stencil(),
        )
        self.assertEqual(set(np.unique(owner)), {1, 2})
        self.assertEqual(owner.reshape(-1)[12], 1)
        self.assertEqual(owner.reshape(-1)[32], 2)
        self.assertTrue(np.all(owner > 0))

    def test_reduced_summary_requires_control_difference_and_support_connection(self):
        shape = (2, 5, 5)
        dominant = np.ones(shape, dtype=np.int16)
        solid = np.ones(shape, dtype=bool)
        delta = np.full(shape, 0.2, dtype=np.float64)
        delta[:, :, 3] = 0.0
        descendants = descendant_mask_from_summary(
            dominant,
            solid,
            delta,
            np.asarray([True, False]),
            self.stencil(),
        )
        self.assertTrue(descendants.reshape(-1)[12])
        self.assertFalse(np.any(descendants[:, :, 4]))

    def test_owner_event_steps_follow_one_based_site_ids(self):
        owner = np.asarray([[[0, 1], [2, 2]]], dtype=np.int32)
        steps = owner_event_step_grid(owner, np.asarray([140, 260]))
        np.testing.assert_array_equal(
            steps, np.asarray([[[-1, 140], [260, 260]]], dtype=np.int32)
        )


if __name__ == "__main__":
    unittest.main()
