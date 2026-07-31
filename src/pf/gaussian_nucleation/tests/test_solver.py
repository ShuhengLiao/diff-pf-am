import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianModelParameters,
)
from src.pf.gaussian_nucleation.solver import make_gaussian_simulator
from src.pf.gaussian_nucleation.tests.helpers import manual_bank


class GaussianSolverTest(unittest.TestCase):
    def test_dynamic_single_cell_st_gradient_matches_hard_fd_sign(self):
        shape = (3, 3, 3)
        cells = 27
        center = 13
        config = GaussianModelConfig(
            grid_shape=shape,
            spacing=(0.002, 0.002, 0.002),
            dt=2e-7,
            num_orientations=2,
            material=GaussianMaterialConfig(L0=1e13),
        )
        bank = manual_bank(
            shape, [center], [10.0], [1], [0.5]
        )
        hold = jnp.full((61,), 1650.0, dtype=jnp.float32)
        cooling = jnp.linspace(
            1650.0, 1599.0, 52, dtype=jnp.float32
        )[1:]
        schedule = jnp.concatenate((hold, cooling))
        cooling_mask = (
            jnp.arange(schedule.size) >= hold.size
        ).astype(jnp.float32)

        def temperature_at_step(step, offset):
            return jnp.full(
                (cells,),
                schedule[step] + cooling_mask[step] * offset,
            )

        simulate = make_gaussian_simulator(
            temperature_at_step,
            n_steps=schedule.size - 1,
            config=config,
            bank=bank,
            implantation="single_cell",
            chunk=1,
        )
        initial_eta = jax.nn.one_hot(
            jnp.zeros((cells,), dtype=jnp.int32), 2
        )
        weights = jnp.zeros_like(initial_eta).at[center, 1].set(1.0)
        parameters = GaussianModelParameters()

        def loss(offset):
            state = simulate(initial_eta, offset, parameters)
            return jnp.sum(state.eta * weights)

        value, gradient = jax.jit(jax.value_and_grad(loss))(
            jnp.asarray(0.0)
        )
        plus = loss(jnp.asarray(1.0))
        minus = loss(jnp.asarray(-1.0))
        hard_finite_difference = (plus - minus) / 2.0

        self.assertTrue(np.isfinite(float(value)))
        self.assertTrue(np.isfinite(float(gradient)))
        self.assertNotEqual(float(gradient), 0.0)
        self.assertNotEqual(float(hard_finite_difference), 0.0)
        self.assertEqual(
            np.sign(float(gradient)),
            np.sign(float(hard_finite_difference)),
        )


if __name__ == "__main__":
    unittest.main()
