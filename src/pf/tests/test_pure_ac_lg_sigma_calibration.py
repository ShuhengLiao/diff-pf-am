import inspect
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.calibration import boundary
from src.pf.calibration.lg_sigma_reparameterization import (
    decode_lg_sigma,
    normalized_oob_loss,
)
from src.pf.calibration.pure_ac_vgg import (
    BOUNDARY_RENDERER,
    HARD_BOUNDARY_DEFINITION,
    KAPPA_G_REF,
    M_G_REF,
    SOFT_BOUNDARY_DEFINITION,
    align_boundary,
    boundary_native_shape,
    hard_boundary_from_eta,
    initial_q,
    make_dynamic_l0_isotropic_rhs,
    make_objective,
    make_pure_ac_simulator,
    parameters_from_q,
    soft_boundary_from_eta,
    time_step_for_n_steps,
)
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters
from src.pf.tasks.compare_vgg_pure_ac_calibrations import (
    _hard_boundary_metrics,
    _validate_boundary_contract,
)
from src.pf.tasks.probe_pure_ac_lg_sigma_stability import (
    make_diagnostic_rhs_components,
    make_instrumented_simulator,
)


def tiny_problem():
    config = ModelConfig(
        grid_shape=(2, 2, 2),
        spacing=(2e-3, 2e-3, 2e-3),
        dt=1e-7,
        num_orientations=2,
        material=MaterialConfig(melting_temperature=1533.0),
        anisotropy_epsilon=0.0,
    )
    orientation = jnp.asarray([0, 0, 1, 1, 0, 1, 0, 1], dtype=jnp.int32)
    initial_eta = jax.nn.one_hot(orientation, 2, dtype=jnp.float32)

    def temperature_at_step(step, thermal_parameters):
        del thermal_parameters
        return jnp.full((8,), 1500.0 + 0.0 * step, dtype=jnp.float32)

    return {
        "config": config,
        "initial_eta": initial_eta,
        "temperature_at_step": temperature_at_step,
        "thermal_parameters": (),
        "n_steps": 2,
        "chunk": 1,
    }


class PureAcLgSigmaCalibrationTest(unittest.TestCase):
    def test_edge_centered_soft_and_unmasked_hard_contract(self):
        problem = tiny_problem()
        config = problem["config"]
        eta = jnp.full((2, 2, 2, 2), 1e-8, dtype=jnp.float32)
        eta = eta.at[0, 0, 1, 0].set(1e-4)
        eta = eta.at[0, 1, 1, 1].set(1e-4)
        eta = eta.at[1, 0, 1, 1].set(1e-4)
        eta = eta.at[1, 1, 1, 0].set(1e-4)
        eta = eta.reshape((-1, 2))

        soft = soft_boundary_from_eta(eta, config=config)
        hard = hard_boundary_from_eta(eta, config=config)
        expected_soft, _ = boundary.solid_only_boundary_maps_from_eta(
            eta,
            beta=100.0,
            solid_mask_tau=2.5e-4,
            detach_solid_mask_gradient=False,
            liquid_q_max=config.nucleation.liquid_q_max,
            x_slice=config.grid_shape[2] // 2,
            shape=(*config.grid_shape, config.num_orientations),
            boundary_renderer=boundary.EDGE_CENTERED_RENDERER,
        )

        self.assertEqual(BOUNDARY_RENDERER, "edge_centered")
        self.assertEqual(boundary_native_shape(config), (5, 5))
        self.assertEqual(soft.shape, (5, 5))
        self.assertEqual(hard.shape, (5, 5))
        self.assertLess(float(jnp.max(soft)), 0.01)
        self.assertEqual(float(jnp.max(hard)), 1.0)
        np.testing.assert_allclose(np.asarray(soft), np.asarray(expected_soft))

    def test_alignment_rejects_non_native_edge_centered_shape(self):
        with self.assertRaisesRegex(ValueError, "expected native shape"):
            align_boundary(jnp.zeros((100, 100)), {}, "linear")

    def test_objective_source_has_no_image_st_or_stop_gradient(self):
        source = inspect.getsource(make_objective)
        self.assertNotIn("image_st", source)
        self.assertNotIn("stop_gradient", source)
        self.assertNotIn("hard_boundary_from_eta", source)
        self.assertNotIn("boundary_maps_from_eta", source)

    def test_comparison_rejects_non_edge_centered_report(self):
        config = {
            "n_iters": 200,
            "boundary_renderer": "edge_centered",
            "boundary_native_shape": [201, 201],
            "soft_boundary_definition": SOFT_BOUNDARY_DEFINITION,
            "hard_boundary_definition": HARD_BOUNDARY_DEFINITION,
            "image_st": False,
        }
        report = {"config": config, "straight_through": False}
        state = {
            "boundary_renderer": np.asarray("edge_centered"),
            "boundary_native_shape": np.asarray([201, 201]),
            "soft_boundary_definition": np.asarray(SOFT_BOUNDARY_DEFINITION),
            "hard_boundary_definition": np.asarray(HARD_BOUNDARY_DEFINITION),
            "image_st": np.asarray(False),
            "soft_boundary": np.zeros((201, 201), dtype=np.float32),
            "hard_boundary": np.zeros((201, 201), dtype=np.float32),
        }
        states = {name: state for name in ("baseline", "raw", "lg_sigma")}
        _validate_boundary_contract(report, report, states)
        wrong = {"config": {**config, "boundary_renderer": "two_sided"},
                 "straight_through": False}
        with self.assertRaisesRegex(ValueError, "edge-centered"):
            _validate_boundary_contract(wrong, report, states)

    def test_hard_metrics_use_only_valid_roi_pixels(self):
        state = {
            "roi_mask": np.asarray([[True, True], [False, True]]),
            "hard_roi": np.asarray([[1.0, 1.0], [1.0, 0.0]]),
            "experimental_roi": np.asarray([[1.0, 0.0], [1.0, 1.0]]),
        }
        metrics = _hard_boundary_metrics(state)
        self.assertEqual(metrics["true_positive_pixels"], 1)
        self.assertEqual(metrics["false_positive_pixels"], 1)
        self.assertEqual(metrics["false_negative_pixels"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["valid_roi_pixels"], 3)
        self.assertFalse(metrics["gate"])

    def test_decode_preserves_baseline_and_expected_invariants(self):
        dx = 2e-3
        lg_ref = 5.0 * dx
        decoded = decode_lg_sigma(
            jnp.log(jnp.asarray(5.0)),
            jnp.asarray(0.0),
            dx=dx,
            lg_ref=lg_ref,
            m_g_ref=M_G_REF,
            kappa_g_ref=KAPPA_G_REF,
            L0_ref=3.5e12,
        )
        self.assertAlmostEqual(float(decoded["m_g"]) / M_G_REF, 1.0, places=6)
        self.assertAlmostEqual(
            float(decoded["kappa_g"]) / KAPPA_G_REF, 1.0, places=6
        )
        self.assertAlmostEqual(float(decoded["L0_eff"]) / 3.5e12, 1.0, places=6)

        moved = decode_lg_sigma(
            jnp.log(jnp.asarray(8.0)),
            jnp.log(jnp.asarray(1.5)),
            dx=dx,
            lg_ref=lg_ref,
            m_g_ref=M_G_REF,
            kappa_g_ref=KAPPA_G_REF,
            L0_ref=3.5e12,
        )
        np.testing.assert_allclose(
            float(moved["kappa_g"] / moved["m_g"]),
            (8.0 / 5.0) ** 2 * KAPPA_G_REF / M_G_REF,
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            float(moved["kappa_g"] * moved["m_g"]),
            1.5**2 * KAPPA_G_REF * M_G_REF,
            rtol=2e-6,
        )

    def test_oob_loss_is_zero_inside_and_squared_outside(self):
        inside = normalized_oob_loss(jnp.log(5.0), jnp.log(1.0))
        at_bounds = normalized_oob_loss(jnp.log(4.0), jnp.log(1.5))
        outside = normalized_oob_loss(jnp.log(2.0), jnp.log(3.0))
        self.assertEqual(float(inside), 0.0)
        self.assertEqual(float(at_bounds), 0.0)
        self.assertGreater(float(outside), 0.0)
        gradient = jax.grad(lambda q: normalized_oob_loss(q[0], q[1]))(
            jnp.log(jnp.asarray([2.0, 3.0]))
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))

    def test_dynamic_l0_rhs_matches_existing_isotropic_rhs(self):
        problem = tiny_problem()
        config = problem["config"]
        eta = problem["initial_eta"].at[0].set(jnp.asarray([0.3, 0.7]))
        temperature = jnp.full((8,), 1500.0)
        parameters = ModelParameters(
            m_g=M_G_REF,
            kappa_g=KAPPA_G_REF,
            anisotropy_epsilon=0.0,
        )
        expected = make_allen_cahn_rhs(config)(eta, temperature, parameters)
        actual = make_dynamic_l0_isotropic_rhs(config)(
            eta,
            temperature,
            parameters.m_g,
            parameters.kappa_g,
            config.material.L0,
        )
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=2e-6)

    def test_stability_probe_rhs_decomposition_matches_production_rhs(self):
        problem = tiny_problem()
        config = problem["config"]
        eta = problem["initial_eta"].at[0].set(jnp.asarray([0.3, 0.7]))
        temperature = jnp.full((8,), 1500.0)
        expected = make_dynamic_l0_isotropic_rhs(config)(
            eta,
            temperature,
            M_G_REF,
            KAPPA_G_REF,
            config.material.L0,
        )
        local_rhs, gradient_rhs, _, _ = make_diagnostic_rhs_components(config)(
            eta,
            temperature,
            M_G_REF,
            KAPPA_G_REF,
            config.material.L0,
        )
        np.testing.assert_allclose(
            np.asarray(local_rhs + gradient_rhs),
            np.asarray(expected),
            rtol=2e-6,
            atol=1e-6,
        )

    def test_stability_probe_instrumented_forward_is_finite_on_tiny_case(self):
        problem = tiny_problem()
        simulate = make_instrumented_simulator(problem, n_steps=2)
        trace, active = simulate(
            jnp.asarray(M_G_REF),
            jnp.asarray(KAPPA_G_REF),
            jnp.asarray(problem["config"].material.L0),
        )
        self.assertEqual(trace.shape, (2, 15))
        self.assertTrue(bool(active))
        self.assertTrue(np.all(np.isfinite(np.asarray(trace))))
        np.testing.assert_array_equal(np.asarray(trace[:, 12]), 0.0)

    def test_raw_and_lg_sigma_baselines_have_identical_forward_and_finite_gradients(self):
        problem = tiny_problem()
        config = problem["config"]
        lg_ref = 5.0 * config.spacing[0]
        simulate = make_pure_ac_simulator(
            problem, n_steps=2, chunk=1
        )
        base = parameters_from_q(
            initial_q("raw", config=config, lg_ref=lg_ref),
            parameterization="raw",
            config=config,
            lg_ref=lg_ref,
        )
        eta, _ = simulate(base["m_g"], base["kappa_g"], base["L0_eff"])
        bridge = SimpleNamespace(
            vgg_feature_loss=lambda image: jnp.sum(image**2) + 1.0,
        )
        from src.pf.calibration.pure_ac_vgg import boundary_maps_from_eta

        soft, _ = boundary_maps_from_eta(eta, config=config)
        reference_loss = float(bridge.vgg_feature_loss(soft))
        outputs = []
        for parameterization in ("raw", "lg_sigma"):
            functions = make_objective(
                problem,
                bridge,
                parameterization=parameterization,
                lg_ref=lg_ref,
                reference_vgg_loss=reference_loss,
                n_steps=2,
                chunk=1,
            )
            q0 = initial_q(parameterization, config=config, lg_ref=lg_ref)
            (loss, aux), gradient = jax.value_and_grad(
                functions["objective_with_aux"], has_aux=True
            )(q0)
            state_eta, _ = functions["state_from_q"](q0)
            outputs.append((np.asarray(state_eta), float(loss)))
            self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
            self.assertAlmostEqual(float(aux["normalized_vgg_loss"]), 1.0, places=6)
        np.testing.assert_allclose(outputs[0][0], outputs[1][0], rtol=0.0, atol=1e-6)
        self.assertAlmostEqual(outputs[0][1], outputs[1][1], places=6)

    def test_fixed_total_time_grid_derives_one_time_step(self):
        self.assertEqual(time_step_for_n_steps(7500), 2e-7)
        self.assertEqual(time_step_for_n_steps(10000), 1.5e-7)


if __name__ == "__main__":
    unittest.main()
