"""Pure NumPy tests for the image-only VGG collapse probe."""

import unittest

import numpy as np

from src.pf.vgg_design.probe_boundary_vgg_collapse import (
    PLANES,
    _build_states,
    _morphology_metrics,
    _spearman,
)


class BoundaryVggCollapseProbeTests(unittest.TestCase):
    def setUp(self):
        shapes = {
            "xz": (2, 5, 7),
            "yz": (2, 5, 5),
            "xy": (2, 7, 7),
        }
        self.target = {
            plane: np.zeros(shape, dtype=np.float32)
            for plane, shape in shapes.items()
        }
        for values in self.target.values():
            values[:, values.shape[1] // 2, :] = 1.0
        self.archive = {}
        for plane in PLANES:
            for prefix in (
                "initial_soft_beta100",
                "initial_hard",
                "final_soft_beta100",
                "final_hard",
            ):
                self.archive[f"{prefix}_{plane}"] = self.target[plane].copy()

    def test_controlled_states_include_named_collapse_cases(self):
        states = _build_states(self.target, self.archive)
        self.assertIn("amplitude_0p25", states)
        self.assertIn("delete_0p50", states)
        self.assertIn("blur_2p0", states)
        self.assertIn("same_density_noise", states)
        for plane in PLANES:
            np.testing.assert_array_equal(
                states["identity"]["values"][plane],
                self.target[plane],
            )
            self.assertFalse(
                np.any(states["blank"]["values"][plane])
            )

    def test_morphology_metrics_separate_identity_and_blank(self):
        states = _build_states(self.target, self.archive)
        identity = _morphology_metrics(
            self.target,
            states["identity"]["values"],
        )
        blank = _morphology_metrics(
            self.target,
            states["blank"]["values"],
        )
        self.assertEqual(identity["hard_f1"], 1.0)
        self.assertEqual(identity["soft_dice_error"], 0.0)
        self.assertEqual(blank["hard_f1"], 0.0)
        self.assertGreater(blank["soft_dice_error"], 0.99)
        self.assertEqual(blank["symmetric_chamfer"], 1.0)

    def test_spearman_handles_order_and_ties(self):
        self.assertAlmostEqual(
            _spearman([0.0, 1.0, 2.0], [4.0, 5.0, 6.0]),
            1.0,
        )
        self.assertAlmostEqual(
            _spearman([0.0, 1.0, 2.0], [6.0, 5.0, 4.0]),
            -1.0,
        )
        self.assertEqual(
            _spearman([1.0, 1.0, 1.0], [0.0, 1.0, 2.0]),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
