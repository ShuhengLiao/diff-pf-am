import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_rhs
from src.checkpoint import remat_scan
from src.pf.calibration.boundary import (
    EDGE_CENTERED_RENDERER,
    hard_boundary_from_ids,
)
from src.pf.shsh_design import config as problem_config
from src.pf.shsh_design.problem import build_forward_problem
from src.pf.vgg_design import boundaries, experiment, vgg_bridge
from src.pf.vgg_design.profile_performance import (
    _make_dense_temperature,
    make_profile_rhs,
    make_separable_temperature,
)


class VggBoundaryTest(unittest.TestCase):
    def test_edge_centered_hard_values_are_not_rethresholded(self):
        ids = jnp.asarray([[0, 0], [0, 1]], dtype=jnp.int32)
        rendered = hard_boundary_from_ids(
            ids,
            boundary_renderer=EDGE_CENTERED_RENDERER,
        )
        np.testing.assert_array_equal(
            np.unique(np.asarray(rendered)),
            np.asarray([0.0, 0.75, 1.0], dtype=np.float32),
        )

    def test_fixed_roi_has_all_32_native_edge_centered_slices(self):
        z, y, x = np.indices(
            (
                problem_config.NZ,
                problem_config.NY,
                problem_config.NX,
            )
        )
        ids = (z + 2 * y + 3 * x) % problem_config.NUM_ORIENTATIONS
        eta = jax.nn.one_hot(
            jnp.asarray(ids),
            problem_config.NUM_ORIENTATIONS,
            dtype=jnp.float32,
        )
        rendered = boundaries.hard_xz_boundaries(
            eta,
            (3, 24, 0, 96),
        )
        self.assertEqual(rendered.shape, (32, 43, 193))

    def test_soft_renderer_has_finite_nonzero_gradient(self):
        shape = (2, 2, 2, 3)
        eta = jnp.sin(
            jnp.arange(np.prod(shape), dtype=jnp.float32) * 0.37
        ).reshape(shape)
        weights = jnp.linspace(0.2, 1.0, 2 * 5 * 5).reshape(2, 5, 5)

        def loss(values):
            rendered = boundaries.soft_xz_boundaries(
                values,
                (0, 2, 0, 2),
                20.0,
                shape=shape,
            )
            return jnp.vdot(rendered, weights)

        gradient = np.asarray(jax.grad(loss)(eta))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.any(gradient != 0.0))

    def test_prepare_target_reuses_target_melt_roi(self):
        shape = (
            problem_config.NZ,
            problem_config.NY,
            problem_config.NX,
            problem_config.NUM_ORIENTATIONS,
        )
        ids = jnp.zeros(shape[:-1], dtype=jnp.int32)
        eta = jax.nn.one_hot(
            ids,
            problem_config.NUM_ORIENTATIONS,
            dtype=jnp.float32,
        )
        problem = SimpleNamespace(
            seed=1,
            ground_truth_power=jnp.ones(
                (problem_config.NUM_STEPS + 1,),
                dtype=jnp.float32,
            ),
            simulate=lambda _: eta,
        )
        expected_roi = (3, 24, 0, 96)
        melted = np.zeros(
            (
                problem_config.NZ,
                problem_config.NY,
                problem_config.NX,
            ),
            dtype=bool,
        )
        with (
            mock.patch.object(
                experiment,
                "build_forward_problem",
                return_value=problem,
            ),
            mock.patch.object(
                experiment,
                "target_melt_roi",
                return_value=(expected_roi, melted),
            ) as roi_function,
        ):
            prepared = experiment.prepare_target()
        roi_function.assert_called_once_with(problem)
        self.assertEqual(prepared.roi, expected_roi)
        self.assertEqual(prepared.hard_boundaries.shape, (32, 43, 193))


class VggPerformanceProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = build_forward_problem(1)

    def test_separable_temperature_matches_dense_value_and_direction(self):
        dense = _make_dense_temperature()
        separable = make_separable_temperature()
        step = jnp.asarray(
            problem_config.NUM_STEPS // 2,
            dtype=jnp.int32,
        )
        power = self.problem.ground_truth_power
        dense_temperature = np.asarray(dense(step, power))
        separable_temperature = np.asarray(separable(step, power))
        relative_value_error = np.linalg.norm(
            separable_temperature - dense_temperature
        ) / np.linalg.norm(dense_temperature)
        self.assertLess(relative_value_error, 1.0e-5)

        dense_gradient = np.asarray(
            jax.grad(lambda values: jnp.mean(dense(step, values) ** 2))(
                power
            )
        )
        separable_gradient = np.asarray(
            jax.grad(
                lambda values: jnp.mean(separable(step, values) ** 2)
            )(power)
        )
        relative_gradient_error = np.linalg.norm(
            separable_gradient - dense_gradient
        ) / np.linalg.norm(dense_gradient)
        cosine = np.vdot(dense_gradient, separable_gradient) / (
            np.linalg.norm(dense_gradient)
            * np.linalg.norm(separable_gradient)
        )
        self.assertLess(relative_gradient_error, 1.0e-3)
        self.assertGreater(cosine, 0.9999)

    def test_direct_laplacian_matches_legacy_stack_forward_and_gradients(self):
        shape = (
            problem_config.NZ,
            problem_config.NY,
            problem_config.NX,
            problem_config.NUM_ORIENTATIONS,
        )
        spacing = (
            problem_config.DOMAIN_LENGTH / problem_config.NX,
            problem_config.DOMAIN_WIDTH / problem_config.NY,
            problem_config.DOMAIN_HEIGHT / problem_config.NZ,
        )
        current = make_rhs(
            shape,
            spacing,
            L0=problem_config.L0,
            Qg=problem_config.QG,
            gas_const=problem_config.GAS_CONSTANT,
            T_melt=problem_config.T_MELT,
        )
        stack_reference = make_profile_rhs("autodiff", "stack")
        temperature = _make_dense_temperature()(
            jnp.asarray(problem_config.NUM_STEPS // 2, dtype=jnp.int32),
            self.problem.ground_truth_power,
        )
        eta = 0.91 * self.problem.initial_eta + 0.01
        current_rate = np.asarray(
            current(
                eta,
                temperature,
                problem_config.M_G,
                problem_config.KAPPA_G,
            )
        )
        reference_rate = np.asarray(
            stack_reference(
                eta,
                temperature,
                problem_config.M_G,
                problem_config.KAPPA_G,
            )
        )
        relative_error = np.linalg.norm(
            reference_rate - current_rate
        ) / np.linalg.norm(current_rate)
        self.assertLess(relative_error, 1.0e-6)

        weights = (
            0.5
            + jnp.sin(
                jnp.arange(eta.size, dtype=eta.dtype).reshape(eta.shape)
                * 1.0e-3
            )
        )

        def contracted(rhs_function, values, kappa):
            rate = rhs_function(
                values,
                temperature,
                problem_config.M_G,
                kappa,
            )
            return jnp.vdot(rate, weights) / rate.size

        current_gradients = jax.grad(
            lambda values, kappa: contracted(
                current,
                values,
                kappa,
            ),
            argnums=(0, 1),
        )(eta, problem_config.KAPPA_G)
        reference_gradients = jax.grad(
            lambda values, kappa: contracted(
                stack_reference,
                values,
                kappa,
            ),
            argnums=(0, 1),
        )(eta, problem_config.KAPPA_G)
        tolerances = (1.0e-6, 1.0e-3)
        for current_gradient, reference_gradient, tolerance in zip(
            current_gradients,
            reference_gradients,
            tolerances,
        ):
            current_host = np.asarray(current_gradient, dtype=np.float64)
            reference_host = np.asarray(
                reference_gradient,
                dtype=np.float64,
            )
            gradient_error = np.linalg.norm(
                current_host - reference_host
            ) / max(np.linalg.norm(reference_host), np.finfo(float).tiny)
            self.assertLess(gradient_error, tolerance)

    def test_inner_scan_unroll_preserves_value_and_gradient(self):
        initial = jnp.linspace(-0.4, 0.7, 12, dtype=jnp.float32)

        def make_loss(scan_function):
            def loss(parameter):
                def step(state, index):
                    scale = 0.97 + 0.01 * jnp.sin(
                        parameter + index.astype(state.dtype)
                    )
                    return jnp.tanh(scale * state + 0.02 * parameter)

                final = scan_function(step, initial, 20, 5)
                return jnp.mean(final**2)

            return loss

        def reference_scan(step, y0, n_steps, chunk_size):
            @jax.checkpoint
            def one(state, index):
                return step(state, index), None

            @jax.checkpoint
            def chunk_function(state, first_index):
                state, _ = jax.lax.scan(
                    one,
                    state,
                    first_index + jnp.arange(chunk_size),
                )
                return state, None

            state, _ = jax.lax.scan(
                chunk_function,
                y0,
                jnp.arange(0, n_steps, chunk_size),
            )
            return state

        parameter = jnp.asarray(0.31, dtype=jnp.float32)
        current = jax.value_and_grad(make_loss(remat_scan))(parameter)
        reference = jax.value_and_grad(make_loss(reference_scan))(parameter)
        np.testing.assert_allclose(
            np.asarray(current),
            np.asarray(reference),
            rtol=1.0e-6,
            atol=1.0e-7,
        )


class VggOptimizationContractTest(unittest.TestCase):
    def test_beta_partition_is_balanced_and_ordered(self):
        for iterations in range(4, 18):
            betas = [
                experiment.beta_for_iteration(index, iterations)
                for index in range(iterations)
            ]
            counts = [
                betas.count(beta)
                for beta in (10.0, 20.0, 50.0, 100.0)
            ]
            self.assertLessEqual(max(counts) - min(counts), 1)
            self.assertEqual(betas, sorted(betas))
        self.assertEqual(
            [
                experiment.beta_for_iteration(index, 7)
                for index in range(7)
            ],
            [10.0, 10.0, 20.0, 20.0, 50.0, 50.0, 100.0],
        )
        with self.assertRaises(ValueError):
            experiment.beta_for_iteration(0, 3)

    def test_two_runs_get_identical_parameters_and_fresh_adam_states(self):
        parameters_a, _, state_a = experiment.initialize_training_state(8)
        parameters_b, _, state_b = experiment.initialize_training_state(8)
        self.assertIsNot(state_a, state_b)
        for first, second in zip(
            jax.tree_util.tree_leaves(parameters_a),
            jax.tree_util.tree_leaves(parameters_b),
        ):
            np.testing.assert_array_equal(
                np.asarray(first),
                np.asarray(second),
            )
        for first, second in zip(
            jax.tree_util.tree_leaves(state_a),
            jax.tree_util.tree_leaves(state_b),
        ):
            np.testing.assert_array_equal(
                np.asarray(first),
                np.asarray(second),
            )

    def test_state_evaluator_construction_does_not_run_without_parameters(self):
        problem = SimpleNamespace(
            time_grid=jnp.linspace(0.0, 1.0, 4),
            simulate=lambda power: power,
        )
        evaluator = experiment._make_state_evaluator(
            problem,
            (3, 24, 0, 96),
        )
        self.assertTrue(callable(evaluator))

    def test_slice_components_use_equal_weight_mean(self):
        aggregate = vgg_bridge.aggregate_slice_components(
            np.asarray([1.0, 3.0, 8.0], dtype=np.float32),
            np.asarray([0.5, 1.5, 4.0], dtype=np.float32),
            np.asarray([10.0, 30.0, 80.0], dtype=np.float32),
        )
        self.assertAlmostEqual(float(aggregate["total"]), 4.0)
        self.assertAlmostEqual(float(aggregate["style"]), 2.0)
        self.assertAlmostEqual(float(aggregate["content"]), 40.0)
        with self.assertRaises(ValueError):
            vgg_bridge.aggregate_slice_components(
                np.ones((2, 2)),
                np.ones(4),
                np.ones(4),
            )

    def test_output_directory_must_be_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment.assert_output_available(root / "new")
            (root / "occupied").mkdir()
            (root / "occupied" / "existing.txt").write_text(
                "keep",
                encoding="utf-8",
            )
            with self.assertRaises(FileExistsError):
                experiment.assert_output_available(root / "occupied")


class VggResultContractTest(unittest.TestCase):
    def _make_result(self, root):
        for name in ("checkpoints", "reports", "numpy"):
            (root / name).mkdir(parents=True)
        for name in ("best.pkl", "latest.pkl", "final.pkl"):
            (root / "checkpoints" / name).write_bytes(b"checkpoint")
        report = {
            "stage": "same_init",
            "target_seed": 1,
            "candidate_seed": 1,
            "iterations": 4,
            "roi_zx": [3, 24, 0, 96],
            "native_boundary_shape": [32, 43, 193],
            "best_beta": 20.0,
            "vgg": {},
            "optimizer": {},
        }
        (root / "reports" / "report.json").write_text(
            json.dumps(report),
            encoding="utf-8",
        )
        (root / "reports" / "loss_history.csv").write_text(
            "iteration,beta,total,style,content,gradient_norm,"
            "step_seconds,elapsed_seconds\n"
            "0,10,1,0.5,10,2,3,3\n",
            encoding="utf-8",
        )
        time = np.linspace(0.0, 1.0, 5)
        np.savez_compressed(
            root / "numpy" / "power.npz",
            **{
                key: time
                for key in experiment.POWER_KEYS
            },
        )
        boundary = np.zeros((32, 43, 193), dtype=np.float32)
        boundary_values = {
            key: boundary
            for key in experiment.BOUNDARY_KEYS[:9]
        }
        boundary_values.update(
            {
                "roi_zx": np.asarray([3, 24, 0, 96]),
                "y_indices": np.arange(32),
                "initial_objective_beta": np.asarray(10.0),
                "best_objective_beta": np.asarray(20.0),
                "final_beta": np.asarray(100.0),
            }
        )
        np.savez_compressed(
            root / "numpy" / "boundaries.npz",
            **boundary_values,
        )
        vgg_values = {
            f"{state}_{component}": np.zeros(32)
            for state in (
                "target_hard",
                "initial_soft_objective",
                "initial_soft_beta100",
                "initial_hard",
                "best_soft_objective",
                "best_soft_beta100",
                "best_hard",
                "final_soft_beta100",
                "final_hard",
            )
            for component in ("total", "style", "content")
        }
        np.savez_compressed(
            root / "numpy" / "per_slice_vgg.npz",
            **vgg_values,
        )
        metric_values = {
            f"{state}_{name}": np.zeros(32)
            for state in ("initial", "best", "final")
            for name in experiment.PER_SLICE_METRIC_NAMES
        }
        np.savez_compressed(
            root / "numpy" / "per_slice_metrics.npz",
            **metric_values,
        )
        np.save(
            root / "numpy" / "target_melt_projection.npy",
            np.zeros((24, 96), dtype=bool),
        )

    def test_result_contract_accepts_complete_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_result(root)
            report = experiment.validate_result_directory(root)
            self.assertEqual(report["best_beta"], 20.0)

    def test_result_contract_rejects_missing_array_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._make_result(root)
            with np.load(root / "numpy/power.npz") as values:
                incomplete = {
                    key: values[key]
                    for key in values.files
                    if key != "final"
                }
            np.savez_compressed(
                root / "numpy/power.npz",
                **incomplete,
            )
            with self.assertRaisesRegex(ValueError, "final"):
                experiment.validate_result_directory(root)


if __name__ == "__main__":
    unittest.main()
