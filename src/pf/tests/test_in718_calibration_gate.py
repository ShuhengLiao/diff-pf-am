"""Small interface tests; no production PF evaluations."""
from pathlib import Path
import tempfile
import unittest

from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.check_in718_material_gradient import (
    coordinate_gradients, direction_check, event_changes, material_from_u,
)
from src.pf.tasks.stochastic_gradient.mirror_d1_evaluator import Evaluator
from src.pf.tasks.run_in718_wd_tao import save_yz, solve_tao


class CalibrationGateTests(unittest.TestCase):
    def test_mapping_and_chain_rule(self):
        reference = np.array([2.4e-4, 2.77e-9], np.float32)
        np.testing.assert_array_equal(material_from_u([.5, .5]), reference)
        np.testing.assert_allclose(material_from_u([0., 1.])/reference, [.25, 4.], rtol=1e-6)
        physical = np.array([-459.34814, 102574776.], np.float32)
        gs, gu = coordinate_gradients(reference, physical)
        actual = jax.grad(lambda u: jnp.sum(material_from_u(u)*physical))(jnp.full(2, .5))
        np.testing.assert_allclose(actual, gu, rtol=1e-6)
        np.testing.assert_allclose(gs, reference*physical, rtol=1e-6)

    def test_gate_decisions_and_event_identity(self):
        for ad, fd in [(1., 1.), (-1., -2.), (2., 1.)]:
            self.assertTrue(direction_check(ad, fd)['passed'])
        for ad, fd in [(1., -1.), (0., 0.), (1., 0.), (3., 1.), (np.nan, 1.)]:
            self.assertFalse(direction_check(ad, fd)['passed'])
        a = {key: [True, False] for key in ('eligible', 'resolved', 'fired', 'blocked')}
        b = {key: [False, True] for key in a}
        self.assertEqual(event_changes(a, b)['fired'], [0, 1])

    def test_two_dimensional_cache_bounds_and_archive(self):
        q0 = np.array([.5, .5], np.float32)
        calls = []
        def forward(q):
            calls.append('F')
            return float(q@q), float(q@q)
        def gradient(q):
            calls.append('G')
            value, raw = forward(q)
            return value, raw, 2*q
        evaluator = Evaluator(forward, gradient, q0, .5, .5, 2*q0, max_f=None, max_g=None)
        evaluator.value_and_grad(q0)
        self.assertEqual(calls, [])
        q1 = np.array([.6, .4], np.float32)
        evaluator.value(q1)
        evaluator.value(q1.astype(np.float64))
        evaluator.value_and_grad(q1)
        evaluator.value_and_grad(q1)
        self.assertEqual((evaluator.f_count, evaluator.g_count), (1, 1))
        for bad in ([-.1, .5], [.5, 1.1], [.5], [np.nan, .5]):
            with self.assertRaises(ValueError):
                evaluator.value(bad)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'state.npz'
            eta = np.zeros((100, 100, 30), np.float32)
            save_yz(path, eta, q1, .5, 13., 2*q1, 'best', 1)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved['eta_yz'].shape, eta.shape)
                self.assertEqual(saved['eta_yz'].dtype, eta.dtype)
                np.testing.assert_array_equal(saved['u'], q1)
                self.assertEqual(str(saved['role']), 'best')
            with self.assertRaises(ValueError):
                save_yz(path, eta.astype(np.float64), q1, .5, 13., 2*q1, 'best', 1)

    def test_native_two_dimensional_tao_callbacks(self):
        # Synthetic callback integration only: no PF and no calibration trajectory.
        from mirror_d1_evaluator import Evaluator as ProductionEvaluator
        from run_mirror_tao_diagnostic import OPTIONS
        target = np.array([.3, .7], np.float32)
        def forward(q):
            value = float(np.sum((q-target)**2))
            return value, value
        def gradient(q):
            value, raw = forward(q)
            return value, raw, 2*(q-target)
        q0 = np.full(2, .5, np.float32)
        with tempfile.TemporaryDirectory() as folder:
            initial, raw, grad = gradient(q0)
            e = ProductionEvaluator(forward, gradient, q0, initial, raw, grad,
                                    output=folder, max_f=None, max_g=None)
            summary, rows = solve_tao(e, max_updates=300)
            self.assertGreater(summary['native']['reason'], 0)
            self.assertLess(summary['current_raw_wd'], 1e-12)
            self.assertEqual(rows[0]['native_iteration'], 0)
            import json
            config = json.loads((Path(folder)/'tao_config.json').read_text())
            self.assertEqual(config['native_max_iterations'], 300)
            self.assertEqual(config['control_dimension'], 2)
            self.assertEqual(config['lmvm']['history_size'], 5)
            self.assertEqual(config['line_search_type'], 'armijo')
            self.assertEqual(config['native_tolerances'], dict(gatol=1e-8, grtol=1e-8, gttol=0.))
            self.assertEqual(OPTIONS['tao_ls_max_funcs'], 10)


if __name__ == '__main__':
    unittest.main()
