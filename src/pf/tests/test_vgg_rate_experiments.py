import unittest
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from src.pf.calibration.boundary import EDGE_CENTERED_RENDERER
from src.pf.calibration.vgg_rate_anisotropy_objective import (
    ANISOTROPY_EPSILON_MAX,
    ANISOTROPY_EPSILON_MIN,
    initial_q as anisotropy_initial_q,
    make_objective as make_anisotropy_objective,
    parameters_from_q as anisotropy_parameters_from_q,
    project_q as project_anisotropy_q,
    scales_from_q as anisotropy_scales_from_q,
)
from src.pf.calibration.vgg_rate_objective import (
    FIXED_INTERVAL_PENALTY_WEIGHT,
    OBSERVED_MAX_VGG_RATE_GRADIENT,
    RATE_INITIAL,
    RATE_LOWER_BOUND,
    RATE_UPPER_BOUND,
    calibrated_penalty_weight,
    initial_q,
    interval_initial_q,
    interval_parameters_from_q,
    interval_scales_from_q,
    make_objective,
    make_interval_objective,
    normalized_rate_penalty,
    parameters_from_q,
    project_interval_q,
    project_q,
    rate_interval_relu_penalty,
    rate_scale_from_relative,
)
from src.pf.config import ModelConfig
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_clip import (
    GRADIENT_CLIP_NORM,
    INITIAL_RATE_SCALE as CLIP_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_clip_init1e2 import (
    GRADIENT_CLIP_NORM as CLIP_INIT1E2_GRADIENT_CLIP_NORM,
    INITIAL_RATE_SCALE as CLIP_INIT1E2_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_penalty import (
    INITIAL_RATE_SCALE as INTERVAL_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_anisotropy import (
    INITIAL_RATE_SCALE as ANISOTROPY_INTERVAL_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_edge_centered import (
    INITIAL_RATE_SCALE as EDGE_CENTERED_INTERVAL_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_unmasked_rate_penalty import (
    INITIAL_RATE_SCALE as UNMASKED_INTERVAL_INITIAL_RATE_SCALE,
)
from src.pf.tasks.calibrate_vgg_single_st_solid_rate_penalty_legacy import (
    INITIAL_RATE_SCALE as LEGACY_PENALTY_INITIAL_RATE_SCALE,
)
from src.pf.tasks.vgg_single_st_solid_rate_common import (
    BETA_SCHEDULE,
    PENALTY_PROBE_RELATIVES,
    _history_arrays,
    _row,
    _save_trend,
    clip_by_stable_l2_norm,
    parse_args,
)


class _HardState(NamedTuple):
    nucleus_any: jax.Array
    melted_any: jax.Array


class _SoftState(NamedTuple):
    nucleus_occupancy: jax.Array


class _FinalState(NamedTuple):
    eta: jax.Array
    hard: _HardState
    soft: _SoftState


class _FakeVggBridge:
    @staticmethod
    def vgg_feature_loss(boundary_map):
        return jnp.mean(boundary_map**2)


def _tiny_problem(initial_rate_scale):
    config = ModelConfig(
        grid_shape=(2, 2, 2),
        spacing=(1e-3, 1e-3, 1e-3),
        dt=1e-7,
        num_orientations=2,
    )
    initial_eta = jnp.asarray(
        [
            0.03, 0.01, 0.02, 0.04,
            0.05, 0.02, 0.01, 0.06,
            0.04, 0.03, 0.06, 0.01,
            0.02, 0.05, 0.03, 0.04,
        ],
        dtype=jnp.float32,
    ).reshape(2, 2, 2, 2)
    spatial_weights = jnp.linspace(0.2, 1.0, initial_eta.size).reshape(
        initial_eta.shape
    )

    def simulate(eta, thermal_parameters, parameters, key):
        del thermal_parameters, key
        m_scale = parameters.m_g / 2.4e-4
        kappa_scale = parameters.kappa_g / 2.77e-9
        rate_scale = parameters.rate_scale / initial_rate_scale
        epsilon_scale = (
            1.0
            if parameters.anisotropy_epsilon is None
            else parameters.anisotropy_epsilon
        )
        final_eta = eta * m_scale + spatial_weights * (
            0.01 * kappa_scale + 0.02 * rate_scale + 0.005 * epsilon_scale
        )
        return _FinalState(
            eta=final_eta,
            hard=_HardState(
                nucleus_any=jnp.ones((8,), dtype=bool),
                melted_any=jnp.ones((8,), dtype=bool),
            ),
            soft=_SoftState(nucleus_occupancy=jnp.full((8,), 0.5)),
        )

    return {
        "simulate": simulate,
        "initial_eta": initial_eta,
        "thermal_parameters": None,
        "config": config,
    }


class VggRateExperimentTest(unittest.TestCase):
    def test_trend_axis_ends_at_actual_iteration(self):
        rows = [
            {
                "iteration": iteration,
                "total_loss": 2.0 - 0.001 * iteration,
                "objective_vgg_loss": 1.5 - 0.001 * iteration,
                "rate_penalty_loss": 0.5,
                "m_g_scale": 1.0,
                "kappa_g_scale": 1.0,
                "rate_scale_scale": 1.0,
                "anisotropy_epsilon_scale": np.nan,
                "raw_gradient_q_norm": 1.0,
                "applied_gradient_q_norm": 1.0,
            }
            for iteration in range(301)
        ]
        with patch("matplotlib.figure.Figure.savefig"), patch(
            "matplotlib.pyplot.close"
        ):
            _save_trend(Path("unused.png"), rows)
            figure = plt.gcf()

        iteration_axes = [
            axis for axis in figure.axes if axis.get_xlabel() == "iteration"
        ]
        self.assertEqual(len(iteration_axes), 3)
        for axis in iteration_axes:
            np.testing.assert_allclose(axis.get_xlim(), (0.0, 300.0))
            self.assertIn(300, axis.get_xticks())
        plt.close(figure)

    def test_cli_defaults_match_main_and_legacy_experiments(self):
        with patch("sys.argv", ["rate-interval"]):
            namespace = parse_args(
                Path("unused"),
                "test parser",
                default_n_iters=500,
            )

        self.assertEqual(namespace.n_iters, 500)
        self.assertEqual(namespace.lr, 1e-2)
        self.assertFalse(hasattr(namespace, "rate_penalty_weight"))
        with patch("sys.argv", ["rate-legacy"]):
            legacy = parse_args(
                Path("unused"),
                "legacy parser",
                include_rate_penalty_weight=True,
            )
        self.assertEqual(legacy.n_iters, 300)
        self.assertEqual(legacy.rate_penalty_weight, 100.0)
        self.assertEqual(
            BETA_SCHEDULE,
            ((0, 10.0), (50, 20.0), (100, 50.0), (150, 100.0)),
        )
        self.assertEqual(len(BETA_SCHEDULE) * len(PENALTY_PROBE_RELATIVES), 20)

    def test_entrypoints_use_three_parameters_and_requested_initial_rates(self):
        self.assertEqual(initial_q().shape, (3,))
        self.assertEqual(GRADIENT_CLIP_NORM, 100.0)
        self.assertEqual(CLIP_INIT1E2_GRADIENT_CLIP_NORM, 100.0)
        self.assertAlmostEqual(CLIP_INITIAL_RATE_SCALE, 1e-3)
        self.assertAlmostEqual(CLIP_INIT1E2_INITIAL_RATE_SCALE, 1e-2)
        self.assertAlmostEqual(INTERVAL_INITIAL_RATE_SCALE, 1e-3)
        self.assertAlmostEqual(ANISOTROPY_INTERVAL_INITIAL_RATE_SCALE, 1e-3)
        self.assertAlmostEqual(UNMASKED_INTERVAL_INITIAL_RATE_SCALE, 1e-3)
        self.assertEqual(FIXED_INTERVAL_PENALTY_WEIGHT, 400.0)
        self.assertAlmostEqual(OBSERVED_MAX_VGG_RATE_GRADIENT, 33.6102257)
        self.assertAlmostEqual(LEGACY_PENALTY_INITIAL_RATE_SCALE, 1e-2)
        self.assertAlmostEqual(
            float(parameters_from_q(initial_q(), CLIP_INITIAL_RATE_SCALE).rate_scale),
            1e-3,
        )
        self.assertAlmostEqual(
            float(
                parameters_from_q(
                    initial_q(), LEGACY_PENALTY_INITIAL_RATE_SCALE
                ).rate_scale
            ),
            1e-2,
        )

    def test_projection_uses_relative_bounds_for_all_three_parameters(self):
        q = project_q(jnp.asarray([-100.0, 0.0, 100.0]))
        clip_parameters = parameters_from_q(q, CLIP_INITIAL_RATE_SCALE)
        penalty_parameters = parameters_from_q(
            q,
            LEGACY_PENALTY_INITIAL_RATE_SCALE,
        )

        np.testing.assert_allclose(np.exp(np.asarray(q)), [0.05, 1.0, 20.0])
        self.assertAlmostEqual(float(clip_parameters.rate_scale), 2e-2)
        self.assertAlmostEqual(float(penalty_parameters.rate_scale), 2e-1)

    def test_stable_global_clip_handles_huge_gradient_and_preserves_direction(self):
        gradient = jnp.asarray(
            [-2.7040809e28, 6.6575628e29, 3.4507591e30],
            dtype=jnp.float32,
        )
        clipped = jax.jit(clip_by_stable_l2_norm)(gradient, 100.0)
        gradient_host = np.asarray(gradient, dtype=np.float64)
        clipped_host = np.asarray(clipped, dtype=np.float64)

        self.assertAlmostEqual(
            float(np.linalg.norm(clipped_host)),
            100.0,
            delta=2e-5,
        )
        np.testing.assert_allclose(
            clipped_host / np.linalg.norm(clipped_host),
            gradient_host / np.linalg.norm(gradient_host),
            rtol=2e-6,
            atol=2e-7,
        )
        small = jnp.asarray([3.0, 4.0, 0.0])
        np.testing.assert_array_equal(
            np.asarray(clip_by_stable_l2_norm(small, 100.0)),
            np.asarray(small),
        )

    def test_normalized_square_penalty_value_and_gradient(self):
        q = initial_q()
        penalty = normalized_rate_penalty(q, 100.0)
        gradient = jax.grad(normalized_rate_penalty)(q, 100.0)

        self.assertAlmostEqual(float(penalty), 100.0)
        np.testing.assert_allclose(np.asarray(gradient), [0.0, 0.0, 200.0])

    def test_interval_rate_mapping_and_projection(self):
        np.testing.assert_allclose(
            np.asarray(
                rate_scale_from_relative(jnp.asarray([0.0, 0.5, 1.0]))
            ),
            [RATE_LOWER_BOUND, RATE_INITIAL, RATE_UPPER_BOUND],
            rtol=2e-6,
        )
        self.assertEqual(interval_initial_q().shape, (3,))
        self.assertAlmostEqual(float(interval_initial_q()[2]), 0.5)
        self.assertGreater(float(rate_scale_from_relative(-3.0)), 0.0)
        projected = project_interval_q(jnp.asarray([-100.0, 100.0, 3.0]))
        np.testing.assert_allclose(
            np.asarray(projected),
            [np.log(0.05), np.log(20.0), 3.0],
            rtol=2e-6,
        )

    def test_anisotropy_parameterization_and_projection(self):
        q = anisotropy_initial_q()
        parameters = anisotropy_parameters_from_q(q)
        self.assertEqual(q.shape, (4,))
        self.assertAlmostEqual(float(parameters.rate_scale), RATE_INITIAL)
        self.assertAlmostEqual(float(parameters.anisotropy_epsilon), 1.0)
        np.testing.assert_allclose(
            np.asarray(anisotropy_scales_from_q(q)),
            [1.0, 1.0, 1.0, 1.0],
            rtol=2e-6,
        )
        lower = project_anisotropy_q(
            jnp.asarray([-100.0, 100.0, 3.0, -100.0])
        )
        upper = project_anisotropy_q(
            jnp.asarray([0.0, 0.0, -2.0, 100.0])
        )
        self.assertAlmostEqual(
            float(anisotropy_parameters_from_q(lower).anisotropy_epsilon),
            ANISOTROPY_EPSILON_MIN,
            places=6,
        )
        self.assertAlmostEqual(
            float(anisotropy_parameters_from_q(upper).anisotropy_epsilon),
            ANISOTROPY_EPSILON_MAX,
            places=5,
        )
        self.assertAlmostEqual(float(lower[2]), 3.0)
        self.assertAlmostEqual(float(upper[2]), -2.0)

    def test_interval_relu_penalty_values_and_gradients(self):
        values = jnp.asarray([-0.25, 0.0, 0.5, 1.0, 1.2])
        penalties = jax.vmap(rate_interval_relu_penalty, in_axes=(0, None))(
            values,
            40.0,
        )
        np.testing.assert_allclose(
            np.asarray(penalties),
            [10.0, 0.0, 0.0, 0.0, 8.0],
            rtol=2e-6,
        )
        gradient = jax.grad(rate_interval_relu_penalty)
        self.assertAlmostEqual(float(gradient(-0.25, 40.0)), -40.0)
        self.assertAlmostEqual(float(gradient(1.2, 40.0)), 40.0)

    def test_penalty_weight_uses_observed_gradient_safety_factor(self):
        self.assertAlmostEqual(
            float(calibrated_penalty_weight(jnp.asarray([-2.0, 3.0]), 10.0)),
            30.0,
        )
        self.assertAlmostEqual(
            float(calibrated_penalty_weight(jnp.asarray([0.01]), 10.0)),
            1.0,
        )

    def test_history_serializes_three_parameter_raw_and_applied_gradients(self):
        aux = {
            "total_loss": 101.0,
            "objective_vgg_loss": 1.0,
            "rate_penalty_loss": 100.0,
            "m_g": 2.4e-4,
            "kappa_g": 2.77e-9,
            "rate_scale": 1e-2,
            "m_g_scale": 1.0,
            "kappa_g_scale": 1.0,
            "rate_scale_scale": 1.0,
            "soft_boundary_density": 0.2,
            "objective_boundary_density": 0.2,
            "hard_nucleus_fraction": 0.3,
            "soft_nucleus_fraction": 0.4,
            "melted_fraction": 0.5,
            "nucleus_coverage_of_melted_cells": 0.6,
        }
        row = _row(
            0,
            aux,
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([0.1, 0.2, 0.3]),
            1.0,
            10.0,
        )
        final_row = _row(1, aux, None, None, 2.0, 10.0)
        history = _history_arrays([row, final_row])

        self.assertEqual(history["raw_gradient_q"].shape, (2, 3))
        self.assertEqual(history["applied_gradient_q"].shape, (2, 3))
        self.assertEqual(row["raw_grad_q_rate"], 3.0)
        self.assertEqual(row["applied_grad_q_rate"], 0.3)
        self.assertTrue(np.isnan(history["raw_gradient_q"][1]).all())

    def test_history_serializes_anisotropy_value_and_gradient(self):
        aux = {
            "total_loss": 1.0,
            "objective_vgg_loss": 1.0,
            "rate_penalty_loss": 0.0,
            "m_g": 2.4e-4,
            "kappa_g": 2.77e-9,
            "rate_scale": 1e-3,
            "anisotropy_epsilon": 1.0,
            "m_g_scale": 1.0,
            "kappa_g_scale": 1.0,
            "rate_scale_scale": 1.0,
            "anisotropy_epsilon_scale": 1.0,
            "soft_boundary_density": 0.2,
            "objective_boundary_density": 0.2,
            "hard_nucleus_fraction": 0.3,
            "soft_nucleus_fraction": 0.4,
            "melted_fraction": 0.5,
            "nucleus_coverage_of_melted_cells": 0.6,
        }
        row = _row(
            0,
            aux,
            np.asarray([1.0, 2.0, 3.0, 4.0]),
            np.asarray([0.1, 0.2, 0.3, 0.4]),
            1.0,
            10.0,
        )
        final_row = _row(1, aux, None, None, 2.0, 10.0)
        history = _history_arrays([row, final_row])

        self.assertEqual(history["raw_gradient_q"].shape, (2, 4))
        self.assertEqual(row["raw_grad_q_epsilon"], 4.0)
        self.assertEqual(row["applied_grad_q_epsilon"], 0.4)
        self.assertEqual(row["anisotropy_epsilon"], 1.0)

    def test_tiny_objective_updates_three_parameters_and_separates_losses(self):
        initial_rate_scale = LEGACY_PENALTY_INITIAL_RATE_SCALE
        functions = make_objective(
            _tiny_problem(initial_rate_scale),
            _FakeVggBridge(),
            target={},
            initial_rate_scale=initial_rate_scale,
            rate_penalty_weight=100.0,
            boundary_beta=10.0,
        )
        value_and_grad = jax.jit(
            jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
        )
        q = initial_q()
        (total_loss, aux), gradient = value_and_grad(q)

        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertEqual(gradient.shape, (3,))
        self.assertAlmostEqual(
            float(total_loss),
            float(aux["objective_vgg_loss"] + aux["rate_penalty_loss"]),
            places=5,
        )
        self.assertAlmostEqual(float(aux["rate_penalty_loss"]), 100.0)

        optimizer = optax.adam(1e-2)
        optimizer_state = optimizer.init(q)
        updates, _ = optimizer.update(gradient, optimizer_state, q)
        q_next = project_q(optax.apply_updates(q, updates))
        self.assertTrue(np.any(np.asarray(q_next) != np.asarray(q)))

        clip_functions = make_objective(
            _tiny_problem(CLIP_INITIAL_RATE_SCALE),
            _FakeVggBridge(),
            target={},
            initial_rate_scale=CLIP_INITIAL_RATE_SCALE,
            rate_penalty_weight=0.0,
            boundary_beta=10.0,
        )
        (_, clip_aux), clip_gradient = jax.value_and_grad(
            clip_functions["objective_with_aux"], has_aux=True
        )(initial_q())
        self.assertEqual(float(clip_aux["rate_penalty_loss"]), 0.0)
        clipped_gradient = clip_by_stable_l2_norm(clip_gradient, 100.0)
        self.assertLessEqual(
            float(np.linalg.norm(np.asarray(clipped_gradient, dtype=np.float64))),
            100.0 + 1e-5,
        )

    def test_interval_objective_updates_three_parameters_with_one_loss(self):
        functions = make_interval_objective(
            _tiny_problem(RATE_INITIAL),
            _FakeVggBridge(),
            target={},
            rate_penalty_weight=50.0,
            boundary_beta=10.0,
        )
        q = interval_initial_q()
        (total_loss, aux), gradient = jax.value_and_grad(
            functions["objective_with_aux"],
            has_aux=True,
        )(q)
        self.assertEqual(gradient.shape, (3,))
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertAlmostEqual(float(aux["rate_relative"]), 0.5)
        self.assertAlmostEqual(float(aux["constraint_violation"]), 0.0)
        self.assertAlmostEqual(float(aux["rate_penalty_loss"]), 0.0)
        self.assertAlmostEqual(float(total_loss), float(aux["objective_vgg_loss"]))
        parameters = interval_parameters_from_q(q)
        self.assertAlmostEqual(float(parameters.rate_scale), RATE_INITIAL)
        np.testing.assert_allclose(
            np.asarray(interval_scales_from_q(q)),
            [1.0, 1.0, 1.0],
            rtol=2e-6,
        )

    def test_edge_centered_interval_objective_updates_three_parameters(self):
        problem = _tiny_problem(EDGE_CENTERED_INTERVAL_INITIAL_RATE_SCALE)
        functions = make_interval_objective(
            problem,
            _FakeVggBridge(),
            target={},
            rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
            boundary_beta=10.0,
            solid_only=True,
            boundary_renderer=EDGE_CENTERED_RENDERER,
        )
        q = interval_initial_q()
        (loss, aux), gradient = jax.value_and_grad(
            functions["objective_with_aux"],
            has_aux=True,
        )(q)
        boundary_map = functions["soft_boundary_from_eta"](
            problem["simulate"](
                problem["initial_eta"],
                None,
                interval_parameters_from_q(q),
                jax.random.PRNGKey(0),
            ).eta
        )
        self.assertEqual(functions["boundary_renderer"], EDGE_CENTERED_RENDERER)
        self.assertEqual(boundary_map.shape, (5, 5))
        self.assertTrue(np.isfinite(float(loss)))
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())
        self.assertTrue(np.all(np.asarray(gradient) != 0.0))
        self.assertAlmostEqual(float(aux["rate_penalty_loss"]), 0.0)

    def test_anisotropy_objective_updates_all_four_parameters(self):
        functions = make_anisotropy_objective(
            _tiny_problem(RATE_INITIAL),
            _FakeVggBridge(),
            target={},
            rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
            boundary_beta=10.0,
            solid_only=True,
        )
        q = anisotropy_initial_q()
        (total_loss, aux), gradient = jax.value_and_grad(
            functions["objective_with_aux"],
            has_aux=True,
        )(q)
        gradient_host = np.asarray(gradient)
        self.assertEqual(gradient.shape, (4,))
        self.assertTrue(np.isfinite(gradient_host).all())
        self.assertTrue(np.all(gradient_host != 0.0))
        self.assertAlmostEqual(float(aux["anisotropy_epsilon"]), 1.0)
        self.assertAlmostEqual(float(aux["rate_penalty_loss"]), 0.0)
        self.assertAlmostEqual(float(total_loss), float(aux["objective_vgg_loss"]))

        optimizer = optax.adam(1e-2)
        optimizer_state = optimizer.init(q)
        updates, _ = optimizer.update(gradient, optimizer_state, q)
        q_next = project_anisotropy_q(optax.apply_updates(q, updates))
        self.assertTrue(np.all(np.asarray(q_next) != np.asarray(q)))

    def test_unmasked_interval_objective_disables_only_the_solid_mask(self):
        with patch(
            "src.pf.calibration.vgg_rate_objective.make_soft_boundary_objective"
        ) as builder:
            builder.return_value = {
                "objective_with_aux": lambda q: (jnp.asarray(0.0), {}),
            }
            make_interval_objective(
                _tiny_problem(RATE_INITIAL),
                _FakeVggBridge(),
                target={},
                rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
                boundary_beta=10.0,
                solid_only=False,
            )

        self.assertFalse(builder.call_args.kwargs["solid_only"])
        self.assertFalse(builder.call_args.kwargs["image_st"])
        self.assertFalse(builder.call_args.kwargs["detach_solid_mask_gradient"])


if __name__ == "__main__":
    unittest.main()
