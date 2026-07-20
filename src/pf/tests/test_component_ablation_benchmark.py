import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import initialization, make_allen_cahn_rhs
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters, NucleationConfig
from src.pf.solver import make_simulator
from src.pf.tasks.benchmark_component_ablations import (
    make_ablation_simulator,
    make_isotropic_allen_cahn_rhs,
    parameters_from_log_scales,
)


def tiny_config(anisotropy_epsilon=1.0):
    return ModelConfig(
        grid_shape=(3, 3, 3),
        spacing=(2e-3, 2e-3, 2e-3),
        dt=1e-7,
        num_orientations=3,
        material=MaterialConfig(melting_temperature=1723.0),
        nucleation=NucleationConfig(hazard_width=1.0),
        anisotropy_epsilon=anisotropy_epsilon,
    )


def temperature_at_step(step, temperatures):
    return temperatures[step]


class ComponentAblationBenchmarkTest(unittest.TestCase):
    def test_isotropic_rhs_matches_zero_epsilon_anisotropy(self):
        config = tiny_config(anisotropy_epsilon=0.0)
        eta = jax.nn.softmax(
            jnp.linspace(-1.0, 1.0, 81, dtype=jnp.float32).reshape((27, 3)),
            axis=1,
        )
        temperature = jnp.linspace(1500.0, 1750.0, 27)
        parameters = ModelParameters()
        expected = make_allen_cahn_rhs(config)(eta, temperature, parameters)
        actual = make_isotropic_allen_cahn_rhs(config)(
            eta, temperature, parameters
        )
        np.testing.assert_allclose(
            np.asarray(actual), np.asarray(expected), rtol=2e-6, atol=1e-6
        )

    def test_full_variant_matches_shared_solver(self):
        config = tiny_config()
        orientation_ids = jnp.arange(27, dtype=jnp.int32) % 3
        initial_eta = initialization(orientation_ids, 3)
        temperatures = jnp.stack(
            (
                jnp.full((27,), 1650.0),
                jnp.full((27,), 1700.0),
                jnp.full((27,), 1600.0),
            )
        )
        parameters = ModelParameters()
        rng_key = jax.random.PRNGKey(7)
        expected_simulate = make_simulator(
            temperature_at_step, n_steps=2, config=config, chunk=1
        )
        actual_simulate = make_ablation_simulator(
            temperature_at_step,
            n_steps=2,
            config=config,
            chunk=1,
            use_anisotropy=True,
            use_nucleation=True,
        )
        expected = expected_simulate(
            initial_eta, temperatures, parameters, rng_key
        ).eta
        actual = actual_simulate(initial_eta, temperatures, parameters, rng_key)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_no_nucleation_has_zero_rate_gradient(self):
        config = tiny_config()
        orientation_ids = jnp.arange(27, dtype=jnp.int32) % 3
        initial_eta = initialization(orientation_ids, 3)
        temperatures = jnp.stack(
            (
                jnp.full((27,), 1600.0),
                jnp.full((27,), 1650.0),
                jnp.full((27,), 1550.0),
            )
        )
        simulate = make_ablation_simulator(
            temperature_at_step,
            n_steps=2,
            config=config,
            chunk=1,
            use_anisotropy=True,
            use_nucleation=False,
        )

        def loss(log_scales):
            eta = simulate(
                initial_eta,
                temperatures,
                parameters_from_log_scales(log_scales),
                jax.random.PRNGKey(0),
            )
            return jnp.mean(eta**2)

        gradient = np.asarray(jax.grad(loss)(jnp.zeros((3,), dtype=jnp.float32)))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertEqual(float(gradient[2]), 0.0)


if __name__ == "__main__":
    unittest.main()
