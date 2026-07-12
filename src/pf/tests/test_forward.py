import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.anisotropy import build_anisotropy_coefficients
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters, NucleationConfig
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
            1.5577439,
            1.5967009,
            1.6083106,
            1.6339940,
            1.6692483,
            1.7400995,
            1.8231657,
            1.9990855,
        ])
        actual = np.asarray(build_anisotropy_coefficients(8))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=5e-7)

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
