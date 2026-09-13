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
        for radius, core_count in ((4., 7),):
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

    def test_new_parameters_and_observer_primal_parity(self):
        import jax
        import jax.numpy as jnp
        from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
        from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
        from src.pf.gaussian_nucleation.hard_v2.backward_solver import make_hard_v2_backward_forward
        sphere = case.SPHERE._replace(radius_um=4.)
        problem = case.build_problem(os.environ['IN718_FIXED_INPUTS'], sphere_config=sphere,
                                     mean_undercooling_K=9.5, std_undercooling_K=2.)
        parameters = problem['parameters']
        self.assertEqual(parameters.mean_undercooling_K, 9.5)
        self.assertEqual(parameters.std_undercooling_K, 2.)
        critical = np.asarray(truncated_gaussian_undercooling(
            problem['bank'].threshold_uniform, 9.5, 2.))
        self.assertTrue(np.isfinite(critical).all() and (critical > 0).all())
        print(dict(threshold_K_quantiles=np.quantile(critical, [0, .25, .5, .75, 1]).tolist()), flush=True)
        shape = (16, 16, 16)
        center = np.ravel_multi_index((8, 8, 8), shape)
        bank = CompactSphereBank(jnp.asarray([center], jnp.int32), jnp.asarray([.5], jnp.float32),
            jnp.asarray([1], jnp.int32), jnp.asarray([.3], jnp.float32), 1, 1, 7e13, 1e14, 1., 22.)
        def thermal(n, q):
            return jnp.full((4096, 1), jnp.maximum(1400., 1650. - 30. * n) + q[0])
        for occupied in (False, True):
            short = dict(config=case.model_config(shape), sphere_config=sphere, bank=bank,
                shape_zyx=shape, initial_eta=jnp.zeros((4096, 30), jnp.float32).at[:, 0].set(
                    1. if occupied else .02), temperature_for_process=thermal)
            def observer(eta, state):
                return dict(amplitude=eta[center, 1], fired=state.fired[0])
            def run(observe):
                f = make_hard_v2_backward_forward(short, n_steps=12, capacity=1,
                    backward_kind='time_only', remat_mode='three_level',
                    remat_inner_steps=2, remat_chunks_per_block=2,
                    pf_integrator='custom_vjp', fixed_pf_parameters=parameters, observe_step=observe)
                return jax.device_get(jax.jit(f)(jnp.zeros(2, jnp.float32), parameters))
            original, recorded = run(None), run(observer)
            for a, b in zip(jax.tree.leaves(original), jax.tree.leaves(
                    {k: v for k, v in recorded.items() if k != 'observations'})):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
                self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(bool(recorded['state'].fired[0]), not occupied)
            self.assertEqual(bool(recorded['blocked'][0]), occupied)
            self.assertEqual(recorded['observations']['amplitude'].shape, (12,))
            print(dict(observer_primal_parity=True, occupied=occupied), flush=True)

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
        self.assertEqual(scale_decision(reference, reference)[0], 'descriptive_only_not_a_nucleation_acceptance_test')
        fine = dict(intercept_y_um=5., intercept_z_um=5., boundary_density_per_um=.2)
        self.assertEqual(scale_decision(reference, fine)[0], scale_decision(reference, reference)[0])
        coarse = dict(intercept_y_um=20., intercept_z_um=20., boundary_density_per_um=.05)
        self.assertEqual(scale_decision(reference, coarse)[0], 'descriptive_only_not_a_nucleation_acceptance_test')


if __name__ == '__main__':
    unittest.main()
