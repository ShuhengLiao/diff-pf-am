"""Mapping and native initial-step checks; no PF or finite differences."""
import json
from pathlib import Path
import tempfile
import unittest

from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.check_in718_material_gradient import (
    material_from_u, u_from_ratios, coordinate_gradients,
)
from src.pf.tasks.run_in718_wd_tao import solve_tao
from mirror_d1_evaluator import Evaluator


class ExpandedTaoTests(unittest.TestCase):
    def test_mapping_and_native_step(self):
        bounds = np.array([[.25, 8.], [.125, 4.]], np.float32)
        reference = np.array([2.4e-4, 2.77e-9], np.float32)
        u0 = u_from_ratios([1., 1.], bounds)
        old_best = u_from_ratios([4., .25], bounds)
        np.testing.assert_allclose(u0, [.4, .6], rtol=1e-7)
        np.testing.assert_allclose(old_best, [.8, .2], rtol=1e-7)
        assert np.all((old_best > 0) & (old_best < 1))
        np.testing.assert_allclose(material_from_u(u0, bounds), reference, rtol=2e-7, atol=0.)
        physical = np.array([-459.34814453125, 102574776.], np.float32)
        gs, gu = coordinate_gradients(reference, physical, bounds)
        analytic = jax.grad(lambda u: jnp.sum(material_from_u(u, bounds)*physical))(u0)
        np.testing.assert_allclose(analytic, gu, rtol=1e-6, atol=0.)
        # Test native API using a cheap algebraic objective, never the PF.
        target = np.array([.3, .7], np.float32)
        def forward(q):
            value = float(np.sum((q-target)**2))
            return value, value
        def gradient(q):
            value, raw = forward(q)
            return value, raw, 2*(q-target)
        with tempfile.TemporaryDirectory() as folder:
            value, raw, grad = gradient(u0)
            evaluator = Evaluator(forward, gradient, u0, value, raw, grad,
                                  output=folder, max_f=None, max_g=None)
            summary, rows = solve_tao(evaluator, max_updates=2, initial_line_search_step=.1)
            assert len(rows) == 3
            assert rows[1]['accepted_line_search_step'] == .1
            config = json.loads((Path(folder)/'tao_config.json').read_text())
            assert config['initial_line_search_step'] == .1
            assert config['lmvm']['history_size'] == 5
            assert config['options']['tao_ls_armijo_alpha'] == '1.0'
        print(json.dumps(dict(round_trip_passed=True, u0=u0.tolist(),
            old_best_interior_u=old_best.tolist(), reference_gradient_s=gs.tolist(),
            initial_gradient_u=gu.tolist(), native_accepted_step=.1,
            setter='TAOLineSearch.setInitialStepLength', full_F=0, full_G=0)), flush=True)


if __name__ == '__main__':
    unittest.main()
