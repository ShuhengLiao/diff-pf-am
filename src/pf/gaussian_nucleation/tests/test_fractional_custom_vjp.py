from math import prod
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_custom_vjp_integrator,
    make_fractional_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig


class FractionalCustomVjpTests(unittest.TestCase):
    def setUp(self):
        self.shape = (3, 3, 3)
        self.cells = int(prod(self.shape))
        self.config = GaussianModelConfig(
            grid_shape=self.shape,
            spacing=(0.005, 0.005, 0.005),
            dt=2.0e-7,
            num_orientations=2,
            anisotropy_epsilon=0.0,
        )
        self.sphere = CompactSphereConfig(ac_substeps=4)
        self.parameters = CompactSphereParameters(
            kinetic_scale=1.0,
            anisotropy_epsilon=0.0,
        )
        base = jax.nn.one_hot(
            jnp.arange(self.cells, dtype=jnp.int32) % 2,
            2,
            dtype=jnp.float32,
        )
        perturbation = 0.01 * jnp.sin(
            jnp.arange(base.size, dtype=jnp.float32).reshape(base.shape)
        )
        self.eta = base + perturbation
        self.previous = jnp.linspace(
            1580.0, 1610.0, self.cells, dtype=jnp.float32
        )
        self.next = self.previous - jnp.linspace(
            0.5, 3.0, self.cells, dtype=jnp.float32
        )
        self.start = jnp.asarray(0.12, dtype=jnp.float32)
        self.end = jnp.asarray(0.88, dtype=jnp.float32)

    def _integrators(self):
        baseline = make_fractional_subcycled_ac_integrator(
            self.config, self.sphere
        )
        custom = make_fractional_subcycled_ac_custom_vjp_integrator(
            self.config, self.sphere, self.parameters
        )
        return baseline, custom

    def test_primal_and_all_active_cotangents_match(self):
        baseline, custom = self._integrators()

        def apply(integrator, eta, previous, following, start, end):
            return integrator(
                eta,
                previous,
                following,
                self.parameters,
                start,
                end,
            )

        baseline_output, baseline_pullback = jax.vjp(
            lambda *values: apply(baseline, *values),
            self.eta,
            self.previous,
            self.next,
            self.start,
            self.end,
        )
        custom_output, custom_pullback = jax.vjp(
            lambda *values: apply(custom, *values),
            self.eta,
            self.previous,
            self.next,
            self.start,
            self.end,
        )
        cotangent = jnp.cos(
            0.07
            * jnp.arange(
                baseline_output.size, dtype=baseline_output.dtype
            ).reshape(baseline_output.shape)
        )
        baseline_vjp = baseline_pullback(cotangent)
        custom_vjp = custom_pullback(cotangent)

        np.testing.assert_allclose(
            custom_output, baseline_output, rtol=1.0e-6, atol=1.0e-6
        )
        for custom_value, baseline_value in zip(custom_vjp, baseline_vjp):
            np.testing.assert_allclose(
                custom_value,
                baseline_value,
                rtol=1.0e-6,
                atol=1.0e-6,
            )

    def test_custom_vjp_jits_inside_rematerialization(self):
        baseline, custom = self._integrators()

        def objective(integrator, scale):
            def advance(field):
                return integrator(
                    field,
                    self.previous,
                    self.next,
                    self.parameters,
                    self.start,
                    self.end,
                )

            output = jax.checkpoint(advance)(self.eta * scale)
            return jnp.mean(output**2)

        baseline_value = jax.jit(
            jax.value_and_grad(lambda scale: objective(baseline, scale))
        )(jnp.asarray(1.0, dtype=jnp.float32))
        custom_value = jax.jit(
            jax.value_and_grad(lambda scale: objective(custom, scale))
        )(jnp.asarray(1.0, dtype=jnp.float32))
        np.testing.assert_allclose(
            custom_value[0], baseline_value[0], rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            custom_value[1], baseline_value[1], rtol=1.0e-6, atol=1.0e-6
        )


if __name__ == "__main__":
    unittest.main()
