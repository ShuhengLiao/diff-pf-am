import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.config import MaterialConfig, ModelConfig


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = (
    ROOT
    / "src/pf/tasks/collect_allen_cahn_anisotropy_gradient_validation.py"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collect = load_module("allen_cahn_gradient_validation_collect", SCRIPT_PATH)


class AllenCahnAnisotropyGradientValidationTest(unittest.TestCase):
    @staticmethod
    def tiny_problem():
        shape = (3, 3, 3)
        cells = int(np.prod(shape))
        config = ModelConfig(
            grid_shape=shape,
            spacing=(1.0, 1.0, 1.0),
            dt=1e-2,
            num_orientations=3,
            material=MaterialConfig(
                L0=1.0,
                Qg=0.0,
                gas_const=1.0,
                melting_temperature=900.0,
            ),
            anisotropy_epsilon=1.0,
        )
        values = jnp.linspace(
            0.05,
            0.85,
            cells * config.num_orientations,
            dtype=jnp.float32,
        )
        initial_eta = jnp.reshape(values, (cells, config.num_orientations))
        temperature_history = jnp.stack(
            (
                jnp.full((cells,), 850.0, dtype=jnp.float32),
                jnp.full((cells,), 875.0, dtype=jnp.float32),
                jnp.full((cells,), 925.0, dtype=jnp.float32),
            )
        )

        def temperature_at_step(step, process_inputs):
            return process_inputs[step]

        return config, initial_eta, temperature_history, temperature_at_step

    def test_simulator_never_calls_hard_or_soft_nucleation(self):
        config, initial_eta, temperatures, temperature_at_step = self.tiny_problem()
        simulate = collect.make_allen_cahn_simulator(
            temperature_at_step,
            n_steps=2,
            config=config,
            chunk=1,
        )
        parameters = collect.parameters_from_log_offsets(
            jnp.zeros((2,), dtype=jnp.float32),
            base_values=(0.2, 0.05),
        )
        with mock.patch(
            "src.pf.nucleation.hard.step",
            side_effect=AssertionError("hard nucleation was called"),
        ), mock.patch(
            "src.pf.nucleation.soft.step",
            side_effect=AssertionError("soft nucleation was called"),
        ):
            final_eta = simulate(initial_eta, temperatures, parameters)
        self.assertEqual(final_eta.shape, initial_eta.shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(final_eta))))

    def test_jvp_matches_centered_finite_difference_for_both_parameters(self):
        config, initial_eta, temperatures, temperature_at_step = self.tiny_problem()
        simulate = collect.make_allen_cahn_simulator(
            temperature_at_step,
            n_steps=2,
            config=config,
            chunk=1,
        )

        def final_eta(offsets):
            parameters = collect.parameters_from_log_offsets(
                offsets,
                base_values=(0.2, 0.05),
            )
            return simulate(initial_eta, temperatures, parameters)

        offsets = jnp.zeros((2,), dtype=jnp.float32)
        basis = jnp.eye(2, dtype=jnp.float32)
        active_mask = jnp.ones((initial_eta.shape[0],), dtype=bool)
        for parameter_index in range(2):
            _, ad_tangent = jax.jvp(
                final_eta,
                (offsets,),
                (basis[parameter_index],),
            )
            fd_tangent = collect.finite_difference_tangent(
                final_eta,
                offsets,
                parameter_index,
                delta=1e-2,
            )
            reductions = collect.tangent_reductions(
                ad_tangent,
                fd_tangent,
                active_mask,
            )
            metrics = collect.metrics_from_reductions(
                *(float(value) for value in reductions)
            )
            self.assertEqual(metrics["metric_status"], "ok")
            self.assertGreater(metrics["cosine_similarity"], 0.99998)
            self.assertLess(abs(metrics["norm_ratio"] - 1.0), 2e-3)
            self.assertLess(metrics["relative_l2"], 6e-3)

    def test_metrics_report_identical_nonzero_tangents(self):
        tangent = jnp.asarray([[1.0, -2.0], [3.0, 4.0]], dtype=jnp.float32)
        mask = jnp.asarray([True, True])
        reductions = collect.tangent_reductions(tangent, tangent, mask)
        metrics = collect.metrics_from_reductions(
            *(float(value) for value in reductions)
        )
        self.assertEqual(metrics["metric_status"], "ok")
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0)
        self.assertAlmostEqual(metrics["norm_ratio"], 1.0)
        self.assertAlmostEqual(metrics["relative_l2"], 0.0)

    def test_default_schema_is_deterministic_and_has_twelve_rows(self):
        self.assertEqual(collect.PARAMETER_NAMES, ("m_g", "kappa_g"))
        self.assertEqual(collect.expected_row_count(), 12)
        self.assertNotIn("seed", collect.CSV_FIELDS)
        self.assertIn("ad_norm", collect.CSV_FIELDS)

    def test_tiny_end_to_end_collection_writes_complete_deterministic_data(self):
        _, initial_eta, _, _ = self.tiny_problem()
        cells = initial_eta.shape[0]
        config = ModelConfig(
            grid_shape=(3, 3, 3),
            spacing=(2e-3, 2e-3, 2e-3),
            dt=2e-7,
            num_orientations=3,
            material=MaterialConfig(
                L0=3.5e12,
                Qg=1.4e5,
                gas_const=8.314,
                melting_temperature=1533.0,
            ),
            anisotropy_epsilon=1.0,
        )
        temperatures = jnp.stack(
            (
                jnp.full((cells,), 1800.0, dtype=jnp.float32),
                jnp.full((cells,), 1800.0, dtype=jnp.float32),
                jnp.full((cells,), 1450.0, dtype=jnp.float32),
            )
        )

        def temperature_at_step(step, process_inputs):
            return process_inputs[step]

        problem = {
            "initial_eta": initial_eta,
            "thermal_parameters": temperatures,
            "temperature_at_step": temperature_at_step,
            "config": config,
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "data"
            namespace = SimpleNamespace(
                output_dir=output_dir,
                deltas=(0.01, 0.02),
                n_steps=2,
                chunk=1,
                overwrite=False,
            )
            with mock.patch(
                "src.pf.calibration.ambbench_case0.build_case0_problem",
                return_value=problem,
            ), mock.patch(
                "src.pf.nucleation.hard.step",
                side_effect=AssertionError("hard nucleation was called"),
            ), mock.patch(
                "src.pf.nucleation.soft.step",
                side_effect=AssertionError("soft nucleation was called"),
            ):
                metadata = collect.run(namespace)

            self.assertEqual(metadata["status"], "complete")
            self.assertFalse(metadata["comparison"]["nucleation_enabled"])
            self.assertEqual(metadata["model"]["nucleation"], "disabled")
            self.assertEqual(metadata["sampling"]["actual_rows"], 4)
            self.assertEqual(metadata["sampling"]["status_counts"]["ok"], 4)
            with (output_dir / "source_data.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["parameter"] for row in rows}, {"m_g", "kappa_g"})
            saved_metadata = json.loads((output_dir / "metadata.json").read_text())
            self.assertEqual(saved_metadata["sampling"]["actual_rows"], 4)
            self.assertGreater((output_dir / "active_mask.npz").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
