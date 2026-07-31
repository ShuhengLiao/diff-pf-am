import unittest

import jax.numpy as jnp
import numpy as np

from src.pf.tasks.audit_reduced_allen_cahn_capability import (
    _masked_run_lengths,
    constant_power_schedule,
    local_morphology_profiles,
    morphology_metrics,
    perturbed_bin_schedule,
    select_endpoint_pair,
    step_power_schedule,
)


class PowerScheduleTest(unittest.TestCase):
    def test_constant_and_step_schedules(self):
        time = jnp.linspace(0.0, 1.0, 5)
        np.testing.assert_array_equal(
            np.asarray(constant_power_schedule(time, 175.0)),
            np.full(5, 175.0),
        )
        np.testing.assert_array_equal(
            np.asarray(
                step_power_schedule(
                    time,
                    100.0,
                    300.0,
                    switch_time=0.5,
                )
            ),
            np.asarray([100.0, 100.0, 300.0, 300.0, 300.0]),
        )

    def test_one_power_bin_is_perturbed(self):
        time = jnp.linspace(0.0, 5.0e-4, 9)
        values = np.asarray(
            perturbed_bin_schedule(
                time,
                200.0,
                bin_index=1,
                bin_count=4,
                delta_power_w=10.0,
            )
        )
        np.testing.assert_array_equal(
            values,
            np.asarray(
                [200.0, 200.0, 210.0, 210.0, 200.0, 200.0, 200.0, 200.0, 200.0]
            ),
        )


class MorphologyMetricTest(unittest.TestCase):
    def test_masked_runs_break_at_labels_and_mask_gaps(self):
        labels = np.asarray([[[0, 0, 1, 1, 1, 2]]])
        mask = np.asarray([[[True, True, True, False, True, True]]])
        lengths = _masked_run_lengths(
            labels,
            mask,
            axis=2,
            spacing=2.0,
        )
        np.testing.assert_array_equal(
            lengths,
            np.asarray([4.0, 2.0, 2.0, 2.0]),
        )

    def test_columnar_domains_have_larger_z_over_x_ratio(self):
        z, y, x = np.indices((6, 2, 8))
        initial = np.zeros((6, 2, 8), dtype=np.int16)
        mask = np.ones_like(initial, dtype=bool)
        columnar = (x % 2).astype(np.int16)
        checker = ((x + z) % 2).astype(np.int16)
        columnar_metrics = morphology_metrics(
            columnar,
            initial,
            mask,
            dx=1.0,
            dz=1.0,
        )
        checker_metrics = morphology_metrics(
            checker,
            initial,
            mask,
            dx=1.0,
            dz=1.0,
        )
        self.assertGreater(
            columnar_metrics["columnarity_ratio_z_over_x"],
            checker_metrics["columnarity_ratio_z_over_x"],
        )
        self.assertGreater(
            columnar_metrics["directional_anisotropy_z_minus_x"],
            checker_metrics["directional_anisotropy_z_minus_x"],
        )

    def test_local_profiles_report_x_resolved_changes(self):
        initial = np.zeros((3, 2, 5), dtype=np.int16)
        final = initial.copy()
        final[:, :, 3:] = 1
        mask = np.ones_like(final, dtype=bool)
        profiles = local_morphology_profiles(final, initial, mask)
        self.assertEqual(profiles["boundary_density"].shape, (5,))
        np.testing.assert_array_equal(
            profiles["orientation_change_fraction"],
            np.asarray([0.0, 0.0, 0.0, 1.0, 1.0]),
        )
        self.assertEqual(profiles["boundary_x"][3], 1.0)


class EndpointSelectionTest(unittest.TestCase):
    def test_selects_pair_with_largest_hard_change(self):
        z, y, x = np.indices((5, 5, 6))
        initial = np.zeros((5, 5, 6), dtype=np.int16)
        mask = np.ones_like(initial, dtype=bool)
        cases = [
            {
                "power_w": 100.0,
                "melt_cells": int(mask.sum()),
                "melt_mask": mask,
                "orientation_ids": initial,
            },
            {
                "power_w": 200.0,
                "melt_cells": int(mask.sum()),
                "melt_mask": mask,
                "orientation_ids": (x >= 4).astype(np.int16),
            },
            {
                "power_w": 300.0,
                "melt_cells": int(mask.sum()),
                "melt_mask": mask,
                "orientation_ids": (x % 2).astype(np.int16),
            },
        ]
        selected, rows = select_endpoint_pair(cases, initial)
        self.assertEqual(selected["first_power_w"], 100.0)
        self.assertEqual(selected["second_power_w"], 300.0)
        self.assertEqual(len(rows), 3)
        self.assertTrue(selected["eligible"])


if __name__ == "__main__":
    unittest.main()
