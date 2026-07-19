import inspect
import unittest
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.calibration.agi_single_section_objective import (
    DEPTH_AGI_Y_BAND,
    WIDTH_AGI_Z_BAND,
    make_objective,
    single_section_softmax_agi,
)
from src.pf.calibration.vgg_rate_objective import (
    FIXED_INTERVAL_PENALTY_WEIGHT,
    interval_initial_q,
    project_interval_q,
)
from src.pf.config import ModelConfig
from src.pf.tasks.calibrate_agi_single_st_rate_penalty import (
    BEST_START_ITERATION,
    TARGET_AGI_A,
    TARGET_AGI_B,
    parse_args,
    run,
)
from src.pf.tasks.calibrate_vgg_soft_boundary import _boundary_beta_at_iteration
from src.pf.tasks.vgg_single_st_solid_rate_common import BETA_SCHEDULE


class _HardState(NamedTuple):
    nucleus_any: jax.Array
    melted_any: jax.Array


class _SoftState(NamedTuple):
    nucleus_occupancy: jax.Array


class _FinalState(NamedTuple):
    eta: jax.Array
    hard: _HardState
    soft: _SoftState


def _random_eta(shape):
    return jax.random.uniform(
        jax.random.PRNGKey(7),
        shape,
        minval=0.01,
        maxval=0.2,
    )


def _tiny_problem():
    shape = (6, 7, 3, 3)
    config = ModelConfig(
        grid_shape=shape[:3],
        spacing=(1e-3, 1e-3, 1e-3),
        dt=1e-7,
        num_orientations=shape[-1],
    )
    initial_eta = _random_eta(shape)
    kappa_pattern = jnp.linspace(0.01, 0.18, initial_eta.size).reshape(shape)
    rate_pattern = jnp.roll(kappa_pattern, shift=1, axis=-1)
    num_cells = shape[0] * shape[1] * shape[2]

    def simulate(eta, thermal_parameters, parameters, key):
        del thermal_parameters, key
        m_scale = parameters.m_g / 2.4e-4
        kappa_scale = parameters.kappa_g / 2.77e-9
        rate_scale = parameters.rate_scale / 1e-3
        final_eta = (
            eta * m_scale
            + kappa_pattern * kappa_scale
            + rate_pattern * rate_scale
        )
        return _FinalState(
            eta=final_eta,
            hard=_HardState(
                nucleus_any=jnp.ones((num_cells,), dtype=bool),
                melted_any=jnp.ones((num_cells,), dtype=bool),
            ),
            soft=_SoftState(
                nucleus_occupancy=jnp.full((num_cells,), 0.5)
            ),
        )

    return {
        "simulate": simulate,
        "initial_eta": initial_eta,
        "thermal_parameters": None,
        "config": config,
        "melt_pool_mask": jnp.ones(shape[:2], dtype=jnp.float32),
    }


class SingleSectionAgiTest(unittest.TestCase):
    def setUp(self):
        self.shape = (6, 7, 3, 3)
        self.mask = jnp.ones(self.shape[:2], dtype=jnp.float32)
        self.kwargs = {
            "shape": self.shape,
            "beta": 20.0,
            "width_z_band": (1, 5),
            "depth_y_band": (1, 6),
            "pixel_size_um": 2.0,
        }

    def test_only_center_x_section_changes_agi(self):
        eta = _random_eta(self.shape)
        reference = single_section_softmax_agi(eta, self.mask, **self.kwargs)
        outside_changed = eta.at[:, :, (0, 2), :].set(10.0)
        unchanged = single_section_softmax_agi(
            outside_changed, self.mask, **self.kwargs
        )
        center_changed = eta.at[:, :, 1, 0].add(
            jnp.arange(42, dtype=eta.dtype).reshape(6, 7) * 0.01
        )
        changed = single_section_softmax_agi(
            center_changed, self.mask, **self.kwargs
        )

        np.testing.assert_allclose(np.asarray(unchanged), np.asarray(reference))
        self.assertFalse(
            np.allclose(np.asarray(changed), np.asarray(reference), rtol=1e-5)
        )

    def test_direction_bands_units_and_return_order_match_definition(self):
        eta = _random_eta(self.shape)
        agi_a, agi_b = single_section_softmax_agi(
            eta, self.mask, **self.kwargs
        )
        field = eta[:, :, 1, :]
        norm = jnp.maximum(jnp.linalg.norm(field, axis=-1, keepdims=True), 1e-3)
        probabilities = jax.nn.softmax(20.0 * field / norm, axis=-1)
        crossings_y = 0.5 * jnp.sum(
            jnp.abs(probabilities[:, 1:] - probabilities[:, :-1]), axis=-1
        ).sum(axis=1)
        crossings_z = 0.5 * jnp.sum(
            jnp.abs(probabilities[1:] - probabilities[:-1]), axis=-1
        ).sum(axis=0)
        expected_b = (
            (self.mask.sum(axis=1) * 2.0)[1:5]
            / jnp.maximum(crossings_y[1:5], 1e-8)
        ).mean()
        expected_a = (
            (self.mask.sum(axis=0) * 2.0)[1:6]
            / jnp.maximum(crossings_z[1:6], 1e-8)
        ).mean()

        self.assertAlmostEqual(float(agi_b), float(expected_b), places=5)
        self.assertAlmostEqual(float(agi_a), float(expected_a), places=5)
        self.assertEqual(WIDTH_AGI_Z_BAND, (58, 63))
        self.assertEqual(DEPTH_AGI_Y_BAND, (40, 45))
        self.assertEqual(TARGET_AGI_B, 8.94)
        self.assertEqual(TARGET_AGI_A, 9.17)

    def test_static_mask_is_the_only_observation_mask(self):
        signature = inspect.signature(single_section_softmax_agi)
        self.assertNotIn("solid_mask", signature.parameters)
        eta = _random_eta(self.shape)
        full = single_section_softmax_agi(eta, self.mask, **self.kwargs)
        static_mask = self.mask.at[0, :].set(0.0).at[:, 0].set(0.0)
        masked = single_section_softmax_agi(eta, static_mask, **self.kwargs)
        self.assertFalse(np.allclose(np.asarray(full), np.asarray(masked)))

    def test_scheduled_objective_has_one_loss_and_three_gradients(self):
        functions = make_objective(
            _tiny_problem(),
            vgg_bridge=None,
            target=None,
            rate_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
            beta=20.0,
            width_z_band=(1, 5),
            depth_y_band=(1, 6),
        )
        q = interval_initial_q()
        value_and_grad = jax.jit(
            jax.value_and_grad(functions["objective_with_aux"], has_aux=True)
        )
        (total, aux), gradient = value_and_grad(q)

        self.assertEqual(gradient.shape, (3,))
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertTrue(np.all(np.abs(np.asarray(gradient)) > 1e-8))
        self.assertAlmostEqual(float(aux["rate_penalty_loss"]), 0.0)
        self.assertAlmostEqual(float(total), float(aux["objective_agi_loss"]))
        optimizer = optax.adam(1e-2)
        optimizer_state = optimizer.init(q)
        updates, _ = optimizer.update(gradient, optimizer_state, q)
        q_next = project_interval_q(optax.apply_updates(q, updates))
        self.assertTrue(np.all(np.asarray(q_next) != np.asarray(q)))

        outside_q = q.at[2].set(1.2)
        outside_total, outside_aux = functions["objective_with_aux"](outside_q)
        self.assertAlmostEqual(
            float(outside_aux["rate_penalty_loss"]), 80.0, places=3
        )
        self.assertAlmostEqual(
            float(outside_total),
            float(
                outside_aux["objective_agi_loss"]
                + outside_aux["rate_penalty_loss"]
            ),
            places=5,
        )

    def test_schedule_best_window_cli_and_no_clip_semantics(self):
        expected = {
            0: 10.0,
            49: 10.0,
            50: 20.0,
            99: 20.0,
            100: 50.0,
            149: 50.0,
            150: 100.0,
            500: 100.0,
        }
        for iteration, beta in expected.items():
            self.assertEqual(
                _boundary_beta_at_iteration(BETA_SCHEDULE, iteration), beta
            )
        self.assertEqual(BEST_START_ITERATION, 150)
        with patch("sys.argv", ["agi-single-section"]):
            args = parse_args()
        self.assertEqual(args.n_iters, 500)
        self.assertEqual(args.n_steps, 7500)
        self.assertEqual(args.lr, 1e-2)
        self.assertEqual(args.seed, 0)
        self.assertFalse(hasattr(args, "gradient_clip"))
        self.assertFalse(hasattr(args, "rate_penalty_weight"))
        source = inspect.getsource(run)
        self.assertNotIn("clip_by", source)
        projected = project_interval_q(jnp.asarray([-100.0, 100.0, 2.5]))
        self.assertAlmostEqual(float(projected[2]), 2.5)


if __name__ == "__main__":
    unittest.main()
