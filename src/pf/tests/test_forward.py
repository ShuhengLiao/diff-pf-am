import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.anisotropy import (
    anisotropy_shape_factors,
    build_anisotropy_coefficients,
    normalized_anisotropy_coefficients,
)
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters, NucleationConfig
from src.pf.orientations import build_orientation_bank
from src.pf.solver import initialize_state, phase_field_step


def tiny_config():
    return ModelConfig(
        grid_shape=(3, 3, 3),
        spacing=(2e-3, 2e-3, 2e-3),
        dt=1e-7,
        num_orientations=3,
        material=MaterialConfig(melting_temperature=1723.0),
        nucleation=NucleationConfig(hazard_width=1.0),
    )


class ForwardTest(unittest.TestCase):
    def test_anisotropy_matches_reference(self):
        expected = np.asarray([
            0.94409704,
            0.95917350,
            1.17348650,
            1.02145860,
            0.93728200,
            0.91441380,
            1.07021940,
            0.97986820,
        ])
        actual = np.asarray(build_anisotropy_coefficients(8))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=5e-7)

    def test_anisotropy_is_normalized_and_preserves_orientation_order(self):
        bank = build_orientation_bank(8)
        shape_factors = anisotropy_shape_factors(bank.euler_angles)
        actual = np.asarray(normalized_anisotropy_coefficients(shape_factors, 1.0))
        direct = (1.0 + np.asarray(shape_factors)) / np.mean(
            1.0 + np.asarray(shape_factors)
        )
        np.testing.assert_allclose(actual, direct, rtol=0.0, atol=3e-7)
        self.assertAlmostEqual(float(actual.mean()), 1.0, places=6)
        self.assertTrue(np.all(actual >= 0.75))
        self.assertTrue(np.all(actual <= 4.0 / 3.0))

        epsilon_gradient = jax.grad(
            lambda epsilon: jnp.sum(
                normalized_anisotropy_coefficients(shape_factors, epsilon) ** 2
            )
        )(jnp.asarray(1.0))
        self.assertTrue(np.isfinite(float(epsilon_gradient)))

    def test_zero_epsilon_is_isotropic(self):
        shape_factors = anisotropy_shape_factors(
            build_orientation_bank(8).euler_angles
        )
        actual = np.asarray(normalized_anisotropy_coefficients(shape_factors, 0.0))
        np.testing.assert_array_equal(actual, np.ones_like(actual))

    def test_allen_cahn_has_finite_material_gradients(self):
        config = tiny_config()
        eta = jax.nn.one_hot(jnp.arange(27) % 3, 3, dtype=jnp.float32)
        temperature = jnp.full((27,), 1600.0)
        rhs = make_allen_cahn_rhs(config)

        def loss(values):
            parameters = ModelParameters(values[0], values[1], 1e-3)
            return jnp.sum(rhs(eta, temperature, parameters) * jnp.linspace(0.5, 1.5, 27)[:, None])

        gradient = np.asarray(jax.grad(loss)(jnp.asarray([2.4e-4, 2.77e-9])))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.all(gradient != 0.0))

    def test_allen_cahn_has_finite_dynamic_anisotropy_gradient(self):
        config = tiny_config()
        eta = jax.nn.one_hot(jnp.arange(27) % 3, 3, dtype=jnp.float32)
        temperature = jnp.full((27,), 1600.0)
        rhs = make_allen_cahn_rhs(config)
        cotangent = jnp.linspace(0.5, 1.5, eta.size).reshape(eta.shape)

        def loss(log_epsilon):
            parameters = ModelParameters(
                anisotropy_epsilon=jnp.exp(log_epsilon)
            )
            return jnp.sum(rhs(eta, temperature, parameters) * cotangent)

        gradient = jax.grad(loss)(jnp.asarray(0.0))
        self.assertTrue(np.isfinite(float(gradient)))
        self.assertNotEqual(float(gradient), 0.0)

    def test_episode_draws_change_only_on_new_episode(self):
        config = tiny_config()
        eta_solid = jax.nn.one_hot(jnp.zeros((27,), dtype=jnp.int32), 3)
        initial = initialize_state(
            eta_solid, jnp.full((27,), 1800.0), jax.random.PRNGKey(4), config
        )
        self.assertNotIn("seed_any", initial.hard._fields)
        self.assertNotIn("truncated_seed_any", initial.hard._fields)
        self.assertNotIn("liquid_occupancy", initial.soft._fields)
        threshold_initial = np.asarray(initial.hard.event_threshold)
        eta_liquid = jnp.zeros_like(eta_solid)
        liquid_state = initial._replace(eta=eta_liquid)
        next_state, diagnostics = phase_field_step(
            liquid_state,
            jnp.full((27,), 1700.0),
            ModelParameters(),
            config,
            1,
            rhs=lambda eta, temperature, parameters: jnp.zeros_like(eta),
        )
        self.assertTrue(np.all(np.asarray(diagnostics.new_episode)))
        self.assertEqual(diagnostics.truncated_seed_hard.shape, (27,))
        self.assertFalse(np.array_equal(threshold_initial, np.asarray(next_state.hard.event_threshold)))
        same_state, diagnostics = phase_field_step(
            next_state,
            jnp.full((27,), 1700.0),
            ModelParameters(),
            config,
            2,
            rhs=lambda eta, temperature, parameters: jnp.zeros_like(eta),
        )
        self.assertFalse(np.any(np.asarray(diagnostics.new_episode)))
        np.testing.assert_array_equal(
            np.asarray(same_state.hard.event_threshold),
            np.asarray(next_state.hard.event_threshold),
        )


if __name__ == "__main__":
    unittest.main()
