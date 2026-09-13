"""Targeted fixed-bank radius and morphology checks; run on compute only."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
from src.pf.tasks.analyze_in718_nucleation_baseline import (
    boundary_metrics, component_counts, scale_decision,
)


class FixedBankRadiusTests(unittest.TestCase):
    def test_archive_and_radius_stencils(self):
        path = os.environ['IN718_FIXED_INPUTS']
        fixed, bank = case.load_frozen(path)
        self.assertEqual(case.SPHERE.radius_um, 8.)
        self.assertEqual(case.SPHERE.interface_width_um, 4.)
        self.assertEqual(bank.accepted_count, 156)
        self.assertEqual(bank.minimum_center_spacing_um, 22.)
        for radius, core_count in ((4., 7), (6., 33)):
            sphere = case.SPHERE._replace(radius_um=radius)
            problem = case.build_problem(path, sphere_config=sphere)
            self.assertEqual(problem['sphere_config'], sphere)
            for key in bank._fields:
                np.testing.assert_array_equal(getattr(problem['bank'], key), getattr(bank, key))
            stencil = build_compact_sphere_stencil(problem['config'], bank, sphere)
            weights = np.asarray(stencil.kernel_weights[0])
            self.assertEqual(int(np.count_nonzero(weights == 1)), core_count)
            self.assertTrue(np.all((weights > 0) & (weights <= 1)))
            coords = np.array(np.unravel_index(np.asarray(stencil.target_cell_indices[0]), (100,)*3)).T
            center = np.array(np.unravel_index(int(bank.site_linear_indices[0]), (100,)*3))
            distances = np.linalg.norm((coords-center)*2., axis=1)
            self.assertTrue(np.all(distances < radius+2.))
            print(dict(radius_um=radius, core_cells=core_count, support_cells=weights.size,
                       maximum_support_distance_um=float(distances.max())), flush=True)
            del problem
        # Round-trip precisely the mixed frozen dtypes used by the next forward.
        with tempfile.TemporaryDirectory() as temp:
            restored_path = Path(temp) / 'fixed.npz'
            np.savez_compressed(restored_path, **fixed)
            restored, restored_bank = case.load_frozen(restored_path)
            for key, value in fixed.items():
                self.assertEqual(value.dtype, restored[key].dtype)
                self.assertEqual(value.shape, restored[key].shape)
                np.testing.assert_array_equal(value, restored[key])
            np.testing.assert_array_equal(bank.threshold_uniform, restored_bank.threshold_uniform)

    def test_metrics_and_decision_boundaries(self):
        mask = np.ones((11, 11), bool)
        boundary = np.zeros_like(mask)
        empty, _ = boundary_metrics(boundary, mask)
        self.assertIsNone(empty['intercept_y_um'])
        self.assertIsNone(empty['intercept_z_um'])
        boundary[:, 5] = True
        metrics, _ = boundary_metrics(boundary, mask)
        self.assertEqual(metrics['intercept_y_count'], 11)
        self.assertEqual(metrics['intercept_y_um'], 11.)
        islands = np.zeros_like(mask)
        islands[1:3, 1:3] = True
        islands[7:9, 7:9] = True
        self.assertEqual(component_counts(np.zeros(mask.shape), islands)['section_component_count'], 2)
        reference = dict(intercept_y_um=10., intercept_z_um=10., boundary_density_per_um=.1)
        self.assertTrue(scale_decision(reference, reference)[0].startswith('near_'))
        fine = dict(intercept_y_um=5., intercept_z_um=5., boundary_density_per_um=.2)
        self.assertTrue(scale_decision(reference, fine)[0].startswith('too_fine_'))
        coarse = dict(intercept_y_um=20., intercept_z_um=20., boundary_density_per_um=.05)
        self.assertEqual(scale_decision(reference, coarse)[0], 'stop_coarse_or_mixed')


if __name__ == '__main__':
    unittest.main()
