import csv
import importlib.util
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

from src.pf.allen_cahn import initialization
from src.pf.config import MaterialConfig, ModelConfig, NucleationConfig
from src.pf.solver import make_simulator


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[3]
FIGURE_DIR = ROOT / "figures/icces_figs/phase_field_model_gradient_validation"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collect = load_module("pf_gradient_validation_collect", FIGURE_DIR / "collect/collect.py")
plot_module = load_module("pf_gradient_validation_plot", FIGURE_DIR / "plot/plot.py")


class PhaseFieldGradientValidationTest(unittest.TestCase):
    @staticmethod
    def tiny_problem():
        shape = (3, 3, 3)
        cells = int(np.prod(shape))
        config = ModelConfig(
            grid_shape=shape,
            spacing=(2e-3, 2e-3, 2e-3),
            dt=2e-7,
            num_orientations=3,
            material=MaterialConfig(
                L0=3.5e12,
                Qg=1.4e5,
                gas_const=8.314,
                melting_temperature=1533.0,
            ),
            nucleation=NucleationConfig(
                liquidus_temperature=1609.0,
                sigma_p=1e-9,
                effective_site_prefactor=1e20,
                liquid_q_max=0.99,
                solid_q_min=0.999,
            ),
            anisotropy_epsilon=1.0,
        )
        orientation_indices = jnp.arange(cells, dtype=jnp.int32) % 3
        initial_eta = initialization(orientation_indices, 3)
        temperature_history = jnp.stack(
            (
                jnp.full((cells,), 1800.0, dtype=jnp.float32),
                jnp.full((cells,), 1800.0, dtype=jnp.float32),
                jnp.full((cells,), 1450.0, dtype=jnp.float32),
            )
        )

        def temperature_at_step(step, process_inputs):
            return process_inputs[step]

        return config, initial_eta, temperature_history, temperature_at_step

    def test_hard_only_matches_st_hard_forward_without_calling_soft_step(self):
        config, initial_eta, temperatures, temperature_at_step = self.tiny_problem()
        st_simulate = make_simulator(temperature_at_step, 2, config, chunk=1)
        hard_simulate = collect.make_pure_hard_simulator(
            temperature_at_step, 2, config, chunk=1
        )
        parameters = collect.parameters_from_log_offsets(jnp.zeros((3,)))
        key = jax.random.PRNGKey(7)
        with mock.patch(
            "src.pf.nucleation.soft.step",
            side_effect=AssertionError("pure-hard path called soft.step"),
        ):
            hard_eta = hard_simulate(initial_eta, temperatures, parameters, key)
        st_state = st_simulate(initial_eta, temperatures, parameters, key)
        st_eta = st_state.eta
        self.assertTrue(bool(np.asarray(st_state.hard.nucleus_any).any()))
        np.testing.assert_allclose(
            np.asarray(hard_eta), np.asarray(st_eta), rtol=1e-6, atol=1e-6
        )

    def test_st_jvp_has_final_state_shape_and_finite_values(self):
        config, initial_eta, temperatures, temperature_at_step = self.tiny_problem()
        simulate = make_simulator(temperature_at_step, 2, config, chunk=1)
        key = jax.random.PRNGKey(3)

        def final_eta(offsets):
            parameters = collect.parameters_from_log_offsets(offsets)
            return simulate(initial_eta, temperatures, parameters, key).eta

        primal, tangent = jax.jvp(
            final_eta,
            (jnp.zeros((3,), dtype=jnp.float32),),
            (jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32),),
        )
        self.assertEqual(primal.shape, initial_eta.shape)
        self.assertEqual(tangent.shape, initial_eta.shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(tangent))))

    def test_finite_difference_uses_symmetric_offsets_and_identical_key(self):
        calls = []

        def hard_eta(offsets, key):
            calls.append((np.asarray(offsets), np.asarray(key)))
            return offsets

        key = jax.random.PRNGKey(11)
        tangent = collect.finite_difference_tangent(
            hard_eta,
            jnp.zeros((3,), dtype=jnp.float32),
            parameter_index=1,
            delta=0.02,
            rng_key=key,
        )
        np.testing.assert_allclose(np.asarray(tangent), [0.0, 1.0, 0.0])
        np.testing.assert_array_equal(calls[0][0], -calls[1][0])
        np.testing.assert_array_equal(calls[0][1], calls[1][1])
        np.testing.assert_array_equal(calls[0][1], np.asarray(key))

    def test_log_parameterization_scales_each_physical_parameter(self):
        scales = jnp.asarray([2.0, 0.5, 1.25], dtype=jnp.float32)
        parameters = collect.parameters_from_log_offsets(jnp.log(scales))
        actual = np.asarray(
            [parameters.m_g, parameters.kappa_g, parameters.rate_scale]
        )
        expected = np.asarray(collect.DEFAULT_PARAMETER_VALUES) * np.asarray(scales)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_temperature_mask_is_defined_without_parameters_or_seed(self):
        history = jnp.asarray(
            [
                [1400.0, 1400.0, 1600.0],
                [1540.0, 1400.0, 1500.0],
                [1450.0, 1533.0, 1400.0],
            ],
            dtype=jnp.float32,
        )

        def temperature_at_step(step, process_inputs):
            return process_inputs[step]

        active = collect.thermal_active_mask(
            temperature_at_step, history, n_steps=2, temperature_threshold=1533.0
        )
        np.testing.assert_array_equal(np.asarray(active), [True, True, True])
        arguments = inspect.signature(collect.thermal_active_mask).parameters
        self.assertNotIn("parameters", arguments)
        self.assertNotIn("seed", arguments)

    def test_metrics_and_zero_norm_statuses(self):
        metrics = collect.metrics_from_reductions(28.0, 14.0, 56.0, 14.0)
        self.assertEqual(metrics["metric_status"], "ok")
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0)
        self.assertAlmostEqual(metrics["norm_ratio"], 0.5)
        self.assertAlmostEqual(metrics["relative_l2"], 0.5)

        st_zero = collect.metrics_from_reductions(0.0, 0.0, 1.0, 1.0)
        self.assertEqual(st_zero["metric_status"], "st_zero")
        self.assertIsNone(st_zero["cosine_similarity"])
        self.assertEqual(st_zero["norm_ratio"], 0.0)
        self.assertEqual(st_zero["relative_l2"], 1.0)
        fd_zero = collect.metrics_from_reductions(0.0, 1.0, 0.0, 1.0)
        self.assertEqual(fd_zero["metric_status"], "fd_zero")
        self.assertIsNone(fd_zero["norm_ratio"])
        both_zero = collect.metrics_from_reductions(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(both_zero["metric_status"], "both_zero")

    def test_formal_schema_has_sixty_rows(self):
        self.assertEqual(collect.expected_row_count(), 60)
        self.assertNotIn("rate_scale", collect.PARAMETER_NAMES)
        self.assertEqual(
            set(("cosine_similarity", "norm_ratio", "relative_l2"))
            <= set(collect.CSV_FIELDS),
            True,
        )

    def test_plot_builds_three_panels_and_na_rails_in_temporary_directory(self):
        fieldnames = (
            "seed",
            "delta_log",
            "parameter",
            "cosine_similarity",
            "norm_ratio",
            "relative_l2",
            "metric_status",
        )
        rows = []
        for parameter in collect.PARAMETER_NAMES:
            for delta in collect.DEFAULT_DELTAS:
                for seed in (0, 1):
                    is_na = parameter == "kappa_g" and delta == 0.05 and seed == 1
                    rows.append(
                        {
                            "seed": seed,
                            "delta_log": delta,
                            "parameter": parameter,
                            "cosine_similarity": "" if is_na else 0.8 - 0.05 * seed,
                            "norm_ratio": "" if is_na else 0.9 + 0.1 * seed,
                            "relative_l2": "" if is_na else 0.3 + 0.05 * seed,
                            "metric_status": "fd_zero" if is_na else "ok",
                        }
                    )

        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            data_dir = temporary / "data"
            output_dir = temporary / "rendered"
            data_dir.mkdir()
            with (data_dir / "source_data.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            metadata = {"sampling": {"expected_rows": len(rows)}}
            (data_dir / "metadata.json").write_text(json.dumps(metadata))

            loaded = plot_module.load_rows(data_dir / "source_data.csv")
            plot_module.validate(loaded, metadata)
            figure, axes = plot_module.build_figure(loaded)
            self.assertEqual(len(axes), 3)
            for axis in axes:
                self.assertTrue(
                    any(collection.get_label() == "_na_rail" for collection in axis.collections)
                )
            matplotlib.pyplot.close(figure)

            pdf_path, png_path = plot_module.plot(data_dir, output_dir)
            self.assertEqual(pdf_path, output_dir / "phase_field_model_gradient_validation.pdf")
            self.assertEqual(png_path, output_dir / "phase_field_model_gradient_validation.png")
            self.assertGreater(pdf_path.stat().st_size, 0)
            self.assertGreater(png_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
