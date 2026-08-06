import unittest
from types import SimpleNamespace

import numpy as np

from src.pf.independent_zeta.history_channels import (
    classify_gate_failed_channels,
    deep_liquid_track,
    direct_owner_support_masks,
)
from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)


class HistoryChannelTests(unittest.TestCase):
    def test_failure_cause_and_timing_are_mutually_interpretable(self):
        descendant = np.ones((1, 1, 5), dtype=bool)
        qualified = np.array([[[True, False, False, False, False]]])
        columnar = np.array([[[False, True, True, True, True]]])
        owner_step = np.full((1, 1, 5), 10)
        first_strict = np.array([[[4, 12, -1, -1, -1]]])
        min_q = np.array([[[0.01, 0.01, 0.2, 0.01, 0.2]]])
        min_zeta = np.array([[[0.01, 0.01, 0.01, 0.2, 0.2]]])
        masks = classify_gate_failed_channels(
            descendant,
            qualified,
            columnar,
            owner_step,
            first_strict,
            min_q,
            min_zeta,
        )
        np.testing.assert_array_equal(
            masks["late_strict"], np.array([[[False, True, False, False, False]]])
        )
        np.testing.assert_array_equal(
            masks["q_only_failure"], np.array([[[False, False, True, False, False]]])
        )
        np.testing.assert_array_equal(
            masks["zeta_only_failure"], np.array([[[False, False, False, True, False]]])
        )
        np.testing.assert_array_equal(
            masks["both_failure"], np.array([[[False, False, False, False, True]]])
        )
        self.assertEqual(int(np.count_nonzero(masks["never_strict"])), 3)
        self.assertTrue(bool(masks["timing_oracle_qualified"][0, 0, 1]))

    def test_direct_support_uses_matching_one_based_owner(self):
        stencil = SimpleNamespace(
            num_sites=2,
            target_cell_indices=np.array([[0, 1], [1, 2]], dtype=np.int32),
            target_valid=np.ones((2, 2), dtype=bool),
        )
        owner = np.array([[[1, 2, 2]]], dtype=np.int32)
        direct, multiplicity = direct_owner_support_masks(
            owner, np.array([True, True]), stencil
        )
        np.testing.assert_array_equal(direct, np.array([[[True, True, True]]]))
        np.testing.assert_array_equal(multiplicity, np.array([[[1, 2, 1]]]))

    def test_deep_liquid_track_excludes_never_qualified_shell(self):
        track = np.ones((1, 2, 2), dtype=bool)
        first_step = np.array([[[3, -1], [8, -1]]])
        np.testing.assert_array_equal(
            deep_liquid_track(track, first_step),
            np.array([[[True, False], [True, False]]]),
        )

    def test_never_liquid_shell_is_removed_from_deep_liquid_candidate(self):
        shape = (5, 5, 5)
        final_solid = np.ones(shape, dtype=bool)
        thermal_track = np.zeros(shape, dtype=bool)
        thermal_track[1:, :, :] = True
        qualified = np.zeros(shape, dtype=bool)
        qualified[2, 1:4, :] = True
        first_step = np.full(shape, -1, dtype=np.int32)
        first_step[1:, 1:4, :] = 3

        thermal_columnar = substrate_connected_columnar_mask(
            final_solid, thermal_track, qualified
        )
        strict_track = deep_liquid_track(thermal_track, first_step)
        strict_columnar = substrate_connected_columnar_mask(
            final_solid, first_step >= 0, qualified & strict_track
        )
        self.assertTrue(bool(np.any(thermal_columnar[2])))
        self.assertFalse(bool(np.any(strict_columnar[2])))
        self.assertLess(
            int(np.count_nonzero(strict_columnar)),
            int(np.count_nonzero(thermal_columnar)),
        )


if __name__ == "__main__":
    unittest.main()
