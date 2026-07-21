import unittest
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.calibration.vgg_soft_objective import (
    BASE_PARAMETERS,
    initial_q,
    parameters_from_q,
    project_q,
    scales_from_q,
)
from src.pf.tasks.calibrate_vgg_soft_boundary import stable_l2_norm
from src.pf.config import (
    MaterialConfig,
    ModelConfig,
    ModelParameters,
    NucleationConfig,
)


COLLECTOR_PATH = (
    Path(__file__).resolve().parents[3]
    / "figures/icces_figs/phase_field_model_gradient_validation/collect/collect.py"
)
COLLECTOR_SPEC = importlib.util.spec_from_file_location(
    "phase_field_model_gradient_validation_collect", COLLECTOR_PATH
)
COLLECTOR = importlib.util.module_from_spec(COLLECTOR_SPEC)
COLLECTOR_SPEC.loader.exec_module(COLLECTOR)
central_offsets = COLLECTOR.central_offsets
metrics_from_reductions = COLLECTOR.metrics_from_reductions
parameters_from_log_offsets = COLLECTOR.parameters_from_log_offsets
from src.pf.nucleation.common import (
    _log_rate,
    candidate_fields,
    nucleation_intensity,
)


class CalibrationParameterTest(unittest.TestCase):
    def test_log_physical_offsets_scale_all_three_parameters(self):
        point = jnp.asarray([2.4e-4, 2.77e-9, 1e-3], dtype=jnp.float32)
        offsets = jnp.log(jnp.asarray([2.0, 0.5, 1.25], dtype=jnp.float32))
        parameters = parameters_from_log_offsets(offsets, point)

        np.testing.assert_allclose(float(parameters.m_g), 4.8e-4, rtol=1e-6)
        np.testing.assert_allclose(float(parameters.kappa_g), 1.385e-9, rtol=1e-6)
        np.testing.assert_allclose(float(parameters.rate_scale), 1.25e-3, rtol=1e-6)

    def test_central_offsets_are_symmetric_and_parameter_specific(self):
        for index in range(3):
            minus, plus = central_offsets(index, 0.02)
            np.testing.assert_array_equal(minus, -plus)
            self.assertAlmostEqual(float(plus[index]), 0.02)
            self.assertEqual(int(np.count_nonzero(plus)), 1)

    def test_gradient_metrics_handle_direction_and_zero_norm(self):
        metrics = metrics_from_reductions(
            dot_product=28.0,
            st_squared_norm=14.0,
            fd_squared_norm=56.0,
            difference_squared_norm=14.0,
        )
        self.assertAlmostEqual(metrics["cosine_similarity"], 1.0)
        self.assertAlmostEqual(metrics["norm_ratio"], 0.5)
        self.assertAlmostEqual(metrics["relative_l2"], 0.5)
        zero = metrics_from_reductions(0.0, 0.0, 1.0, 1.0)
        self.assertEqual(zero["metric_status"], "st_zero")
        self.assertIsNone(zero["cosine_similarity"])

    def test_stable_gradient_norm_does_not_overflow(self):
        gradient = jnp.asarray(
            [-2.7040809e28, 6.6575628e29, 3.4507591e30], dtype=jnp.float32
        )
        norm = jax.jit(stable_l2_norm)(gradient)

        self.assertTrue(np.isfinite(float(norm)))
        self.assertAlmostEqual(float(norm) / 3.5144987e30, 1.0, places=5)

    def test_initial_mapping_uses_relative_scales(self):
        parameters = parameters_from_q(initial_q())
        self.assertAlmostEqual(float(parameters.m_g), BASE_PARAMETERS.m_g)
        self.assertAlmostEqual(float(parameters.kappa_g), BASE_PARAMETERS.kappa_g)
        self.assertAlmostEqual(float(parameters.rate_scale), BASE_PARAMETERS.rate_scale)
        np.testing.assert_allclose(np.asarray(scales_from_q(initial_q())), 1.0)

    def test_projection_preserves_positive_bounded_scales(self):
        q = project_q(jnp.asarray([-100.0, 100.0]))
        scales = np.asarray(scales_from_q(q))
        np.testing.assert_allclose(scales, [0.05, 20.0], rtol=1e-6)
        parameters = parameters_from_q(q)
        self.assertGreater(float(parameters.m_g), 0.0)
        self.assertGreater(float(parameters.kappa_g), 0.0)
        self.assertGreater(float(parameters.rate_scale), 0.0)

    def test_material_parameter_gradient_matches_finite_difference_without_nucleation(self):
        config = ModelConfig(
            grid_shape=(2, 2, 2),
            spacing=(2e-3, 2e-3, 2e-3),
            dt=1e-7,
            num_orientations=2,
            material=MaterialConfig(melting_temperature=1533.0),
            nucleation=NucleationConfig(),
        )
        eta = jnp.asarray(
            [[0.2, 0.7], [0.4, 0.1], [0.8, 0.3], [0.6, 0.5],
             [0.1, 0.9], [0.3, 0.2], [0.7, 0.4], [0.5, 0.8]],
            dtype=jnp.float32,
        )
        temperature = jnp.full((8,), 1400.0)
        rhs = make_allen_cahn_rhs(config)
        weights = jnp.linspace(0.2, 1.0, 16).reshape(8, 2)

        def loss(q):
            parameters = parameters_from_q(q)
            return jnp.sum(rhs(eta, temperature, parameters) * weights)

        q = jnp.asarray([0.0, 0.0])
        gradient = np.asarray(jax.grad(loss)(q))
        step = 1e-2
        finite_difference = np.asarray([
            (loss(q.at[index].add(step)) - loss(q.at[index].add(-step))) / (2.0 * step)
            for index in (0, 1)
        ])
        self.assertTrue(np.all(np.isfinite(gradient[:2])))
        np.testing.assert_allclose(gradient[:2], finite_difference, rtol=3e-2, atol=1e-8)

    def test_rate_scale_is_fixed_outside_optimization_vector(self):
        q = jnp.asarray([jnp.log(2.0), jnp.log(0.5)])
        parameters = parameters_from_q(q)

        self.assertEqual(initial_q().shape, (2,))
        self.assertAlmostEqual(float(parameters.rate_scale), 1e-3)

    def test_cnt_uses_separate_liquidus_without_changing_allen_cahn(self):
        shared = dict(
            grid_shape=(2, 2, 2),
            spacing=(2e-3, 2e-3, 2e-3),
            dt=2e-7,
            num_orientations=2,
            material=MaterialConfig(
                gas_const=8.314,
                melting_temperature=1533.0,
            ),
        )
        baseline = ModelConfig(
            **shared,
            nucleation=NucleationConfig(liquidus_temperature=1533.0),
        )
        scheme_a = ModelConfig(
            **shared,
            nucleation=NucleationConfig(liquidus_temperature=1609.0),
        )
        temperature = jnp.full((8,), 1520.0)
        eta = jnp.asarray(
            [[0.2, 0.7], [0.4, 0.1], [0.8, 0.3], [0.6, 0.5],
             [0.1, 0.9], [0.3, 0.2], [0.7, 0.4], [0.5, 0.8]],
            dtype=jnp.float32,
        )
        parameters = ModelParameters(rate_scale=3e-3)

        baseline_intensity, baseline_soft = nucleation_intensity(
            temperature, parameters, baseline
        )
        scheme_a_intensity, scheme_a_soft = nucleation_intensity(
            temperature, parameters, scheme_a
        )
        self.assertTrue(
            np.all(np.asarray(scheme_a_intensity) > np.asarray(baseline_intensity))
        )
        self.assertTrue(
            np.all(np.asarray(scheme_a_soft) > np.asarray(baseline_soft))
        )

        baseline_rhs = make_allen_cahn_rhs(baseline)(eta, temperature, parameters)
        scheme_a_rhs = make_allen_cahn_rhs(scheme_a)(eta, temperature, parameters)
        np.testing.assert_array_equal(
            np.asarray(scheme_a_rhs), np.asarray(baseline_rhs)
        )

        q = jnp.full((8,), 0.5)
        episode_ready = jnp.ones((8,), dtype=bool)
        baseline_candidate = candidate_fields(
            q, episode_ready, temperature, baseline
        )
        scheme_a_candidate = candidate_fields(
            q, episode_ready, temperature, scheme_a
        )
        for scheme_a_field, baseline_field in zip(
            scheme_a_candidate, baseline_candidate
        ):
            np.testing.assert_array_equal(
                np.asarray(scheme_a_field), np.asarray(baseline_field)
            )

    def test_si_volume_and_rescaled_rate_preserve_calibration_intensity(self):
        config = ModelConfig(
            grid_shape=(2, 2, 2),
            spacing=(2e-3, 2e-3, 2e-3),
            dt=2e-7,
            num_orientations=2,
            material=MaterialConfig(
                gas_const=8.314,
                melting_temperature=1533.0,
            ),
        )
        temperature = jnp.asarray([1450.0])
        intensity, _ = nucleation_intensity(
            temperature, ModelParameters(rate_scale=3e-3), config
        )

        undercooling = config.material.melting_temperature - temperature
        old_log_events = (
            _log_rate(temperature, undercooling, config)
            + jnp.log(config.dt)
            + 3.0 * jnp.log(min(config.spacing))
            + jnp.log(3e-12)
        )
        np.testing.assert_allclose(
            np.asarray(intensity), np.asarray(jnp.exp(old_log_events)), rtol=5e-6
        )


if __name__ == "__main__":
    unittest.main()
