import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.ex1_forward import THERMAL, build_ex1_forward
from src.legacy.pf_sim.ex2_forward import DT as EX2_DT
from src.legacy.pf_sim.ex2_forward import P_ground_truth, build_ex2_forward


def make_prepared(grid_shape=(2, 2, 2), num_oris=3):
    nz, ny, nx = grid_shape
    cells = nz * ny * nx
    zyx = np.array(
        [[z, y, x] for z in range(nz) for y in range(ny) for x in range(nx)],
        dtype=np.float32,
    )
    ori_inds = np.arange(cells, dtype=np.int32) % num_oris

    class Mesh:
        cell_data = {"ori_inds": ori_inds}

        def cell_centers(self):
            return SimpleNamespace(points=zyx)

    poly = SimpleNamespace(
        mesh=Mesh(),
        unique_oris_rgb={2: np.linspace(0.0, 1.0, num_oris * 3, dtype=np.float32).reshape(num_oris, 3)},
    )
    y0 = jnp.eye(num_oris, dtype=jnp.float32)[jnp.asarray(ori_inds)]
    return poly, zyx, y0


class PfSimForwardBuilderTest(unittest.TestCase):
    def test_ex1_builder_preserves_parameter_vector_forward(self):
        prepared = make_prepared()
        forward = build_ex1_forward(
            n_steps=1,
            chunk=1,
            prepared=prepared,
            grid_shape=(2, 2, 2),
            num_oris=3,
        )
        eta = forward.simulate(jnp.asarray([1.0, 1.0, *THERMAL], dtype=jnp.float32))
        self.assertEqual(eta.shape, prepared[2].shape)
        self.assertTrue(callable(forward.run_nucleation))
        eta_diff = forward.simulate_diff_nucleation(
            jnp.asarray([1.0, 1.0, *THERMAL], dtype=jnp.float32)
        )
        self.assertEqual(eta_diff.shape, prepared[2].shape)
        self.assertEqual(forward.diff_nucleation_noise.event_threshold.shape, (prepared[2].shape[0],))

    def test_ex2_builder_preserves_power_schedule_forward(self):
        prepared = make_prepared()
        forward = build_ex2_forward(
            "reduced",
            n_steps=1,
            chunk=1,
            prepared=prepared,
            grid_shape=(2, 2, 2),
            num_oris=3,
        )
        t_grid = jnp.arange(2) * EX2_DT
        eta = forward.simulate(P_ground_truth(t_grid))
        self.assertEqual(eta.shape, prepared[2].shape)
        self.assertTrue(callable(forward.run_nucleation))
        eta_diff = forward.simulate_diff_nucleation(P_ground_truth(t_grid))
        self.assertEqual(eta_diff.shape, prepared[2].shape)
        self.assertEqual(forward.diff_nucleation_noise.orientation_onehot.shape, prepared[2].shape)

    def test_tiny_ex1_diff_nucleation_keeps_material_gradients(self):
        poly, _, y0 = make_prepared()
        centroids = np.tile(np.array([[-0.0998, 0.1, 0.2]], dtype=np.float32), (y0.shape[0], 1))
        forward = build_ex1_forward(
            n_steps=151,
            chunk=1,
            prepared=(poly, centroids, y0),
            grid_shape=(2, 2, 2),
            num_oris=3,
        )
        params = jnp.asarray([1.0, 1.0, *THERMAL], dtype=jnp.float32)
        cell_weight = jnp.linspace(0.5, 1.5, y0.shape[0])
        orientation_weight = jnp.linspace(-1.0, 1.0, y0.shape[1])

        def loss(values):
            eta = forward.simulate_diff_nucleation(values)
            return jnp.sum(eta * cell_weight[:, None] * orientation_weight[None, :])

        gradient = np.asarray(jax.grad(loss)(params))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertNotEqual(float(gradient[0]), 0.0)
        self.assertNotEqual(float(gradient[1]), 0.0)

    def test_ex2_no_nucleation_matches_deterministic_forward(self):
        prepared = make_prepared()
        forward = build_ex2_forward(
            "reduced",
            n_steps=1,
            chunk=1,
            prepared=prepared,
            grid_shape=(2, 2, 2),
            num_oris=3,
        )
        P_sched = P_ground_truth(jnp.arange(2) * EX2_DT)
        eta_det = np.asarray(forward.simulate(P_sched))
        eta_scan = np.asarray(forward.run_nucleation(P_sched, enable_nucleation=False).eta_final)
        np.testing.assert_allclose(eta_scan, eta_det, rtol=1e-6, atol=1e-6)

    def test_ex1_nucleation_path_runs_with_ex2_style_defaults(self):
        prepared = make_prepared()
        forward = build_ex1_forward(
            n_steps=1,
            chunk=1,
            prepared=prepared,
            grid_shape=(2, 2, 2),
            num_oris=3,
        )
        result = forward.run_nucleation(jnp.asarray([1.0, 1.0, *THERMAL], dtype=jnp.float32), seed=0)
        self.assertEqual(result.eta_final.shape, prepared[2].shape)
        self.assertEqual(result.seed_any.shape, (prepared[2].shape[0],))


if __name__ == "__main__":
    unittest.main()
