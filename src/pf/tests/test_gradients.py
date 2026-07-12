import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.config import MaterialConfig, ModelConfig, ModelParameters, NucleationConfig
from src.pf.solver import make_simulator


class GradientTest(unittest.TestCase):
    def test_multistep_power_gradient_is_finite_and_nonzero(self):
        shape = (3, 3, 3)
        cells = 27
        config = ModelConfig(
            grid_shape=shape,
            spacing=(2e-3, 2e-3, 2e-3),
            dt=1e-7,
            num_orientations=3,
            material=MaterialConfig(melting_temperature=1723.0),
            nucleation=NucleationConfig(hazard_width=1.0),
        )
        initial_eta = jax.nn.one_hot(jnp.arange(cells) % 3, 3, dtype=jnp.float32)

        def temperature_at_step(step, power):
            spatial = jnp.linspace(-1.0, 1.0, cells)
            return 1680.0 + 0.25 * power[step] + spatial

        simulate = make_simulator(temperature_at_step, 4, config, chunk=2)
        weights = jnp.linspace(-1.0, 1.0, cells)[:, None] * jnp.asarray([[0.2, -0.4, 0.7]])

        def loss(power):
            state = simulate(
                initial_eta,
                power,
                ModelParameters(rate_scale=1e-3),
                jax.random.PRNGKey(0),
            )
            return jnp.sum(state.eta * weights)

        power = jnp.asarray([100.0, 140.0, 180.0, 160.0, 120.0])
        loss_value, gradient = jax.value_and_grad(loss)(power)
        gradient = np.asarray(gradient)
        self.assertTrue(np.isfinite(float(loss_value)))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.any(gradient != 0.0))


if __name__ == "__main__":
    unittest.main()
