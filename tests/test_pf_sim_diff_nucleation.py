import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.diff_nucleation import (
    DEFAULT_DIFF_NUCLEATION_CONFIG,
    DiffNucleationConfig,
    DiffNucleationNoise,
    apply_diff_nucleation,
    compact_smoothstep,
    expand_soft_nuclei,
    initial_diff_nucleation_carry,
    make_diff_nucleation_noise,
    make_differentiable_nucleation_forward,
    nucleation_probability,
)
from src.legacy.pf_sim.nucleation import nucleation_probability as legacy_nucleation_probability


class DifferentiableNucleationTest(unittest.TestCase):
    shape = (5, 5, 5)
    num_oris = 3
    tl = 1533.0

    def setUp(self):
        self.cells = int(np.prod(self.shape))
        self.y0 = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32),
            self.num_oris,
            dtype=jnp.float32,
        )
        self.nc_args = {
            "Tl": self.tl,
            "dt": 2e-7,
            "dx": 2e-6,
            "sigma_p": 0.385,
            "Qd": 140e3,
            "theta": 4.0,
            "Lm": 1.7e9,
            "N_atom": 1.25e12,
            "max_undercooling": 37.0,
        }

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def noise(self, thresholds, priorities=None):
        thresholds = jnp.asarray(thresholds, dtype=jnp.float32)
        if priorities is None:
            priorities = jnp.linspace(0.0, 1.0, self.cells, endpoint=False)
        orientation_ids = jnp.ones((self.cells,), dtype=jnp.int32)
        orientation_onehot = jax.nn.one_hot(
            orientation_ids,
            self.num_oris,
            dtype=self.y0.dtype,
        )
        return DiffNucleationNoise(
            thresholds,
            jnp.asarray(priorities, dtype=jnp.float32),
            orientation_ids,
            orientation_onehot,
        )

    def test_fixed_noise_is_reproducible_and_excludes_initial_orientation(self):
        noise_a = make_diff_nucleation_noise(7, self.y0, self.num_oris)
        noise_b = make_diff_nucleation_noise(7, self.y0, self.num_oris)
        for a, b in zip(noise_a, noise_b):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        initial_orientation = np.argmax(np.asarray(self.y0), axis=1)
        self.assertTrue(np.all(np.asarray(noise_a.orientation_ids) != initial_orientation))

    def test_hard_probability_matches_legacy_formula(self):
        temperatures = jnp.asarray([1496.0, 1503.0, 1513.0, 1523.0], dtype=jnp.float32)
        hard_probability, _ = nucleation_probability(temperatures, self.nc_args)
        legacy_probability = legacy_nucleation_probability(temperatures, self.nc_args)
        np.testing.assert_allclose(
            np.asarray(hard_probability),
            np.asarray(legacy_probability),
            rtol=2e-6,
            atol=1e-10,
        )

    def test_compact_smoothstep_has_exact_compact_support(self):
        values = compact_smoothstep(jnp.asarray([-2.0, -1.0, 0.0, 1.0, 2.0]))
        np.testing.assert_allclose(
            np.asarray(values),
            np.asarray([0.0, 0.0, 0.5, 1.0, 1.0]),
            atol=1e-7,
        )
        gradient = jax.vmap(jax.grad(compact_smoothstep))(
            jnp.asarray([-2.0, 0.0, 2.0])
        )
        np.testing.assert_allclose(np.asarray(gradient), [0.0, 0.75, 0.0], atol=1e-7)

    def test_full_soft_nucleus_uses_configured_strength(self):
        center = self.index(2, 2, 2)
        seed = jnp.zeros((self.cells,), dtype=self.y0.dtype).at[center].set(1.0)
        config = DiffNucleationConfig(nucleus_strength=5.0)
        nucleus, _ = expand_soft_nuclei(
            seed,
            jax.nn.one_hot(jnp.ones((self.cells,), dtype=jnp.int32), self.num_oris),
            jnp.ones((self.cells,), dtype=self.y0.dtype),
            jnp.zeros((self.cells,), dtype=self.y0.dtype),
            self.shape,
            config,
        )
        expected = 1.0 - np.exp(-config.nucleus_strength)
        self.assertAlmostEqual(float(nucleus[center]), expected, places=6)

    def test_conflict_loser_is_consumed_and_does_not_retry(self):
        first = self.index(2, 2, 1)
        second = self.index(2, 2, 3)
        thresholds = jnp.full((self.cells,), 10.0).at[first].set(1e-4).at[second].set(1e-4)
        priorities = jnp.zeros((self.cells,), dtype=jnp.float32)
        priorities = priorities.at[first].set(0.9).at[second].set(0.1)
        noise = self.noise(thresholds, priorities)
        carry = initial_diff_nucleation_carry(
            self.y0,
            jnp.full((self.cells,), self.tl + 10.0),
            noise,
            self.nc_args,
        )

        carry, diagnostics = apply_diff_nucleation(
            self.y0,
            carry.T_prev,
            jnp.full((self.cells,), self.tl - 20.0),
            carry,
            noise,
            self.nc_args,
            self.num_oris,
            self.shape,
        )
        self.assertTrue(bool(np.asarray(diagnostics.seed_hard)[first]))
        self.assertFalse(bool(np.asarray(diagnostics.seed_hard)[second]))
        self.assertFalse(bool(np.asarray(carry.nucleus_any_hard)[second]))

        carry, diagnostics = apply_diff_nucleation(
            carry.eta,
            carry.T_prev,
            jnp.full((self.cells,), self.tl - 21.0),
            carry,
            noise,
            self.nc_args,
            self.num_oris,
            self.shape,
        )
        self.assertFalse(bool(np.asarray(diagnostics.seed_hard)[second]))
        self.assertEqual(int(np.asarray(diagnostics.seed_hard).sum()), 0)

    def test_st_value_is_hard_and_soft_gradient_matches_finite_difference_direction(self):
        center = self.index(2, 2, 2)
        thresholds = jnp.full((self.cells,), 10.0).at[center].set(1e-4)
        noise = self.noise(thresholds)
        carry0 = initial_diff_nucleation_carry(
            self.y0,
            jnp.full((self.cells,), self.tl + 10.0),
            noise,
            self.nc_args,
        )

        def outputs(temperature_shift):
            temperature = jnp.full((self.cells,), self.tl - 20.0 + temperature_shift)
            carry, diagnostics = apply_diff_nucleation(
                self.y0,
                carry0.T_prev,
                temperature,
                carry0,
                noise,
                self.nc_args,
                self.num_oris,
                self.shape,
            )
            return carry, diagnostics

        carry, diagnostics = outputs(jnp.asarray(0.0))
        np.testing.assert_array_equal(np.asarray(carry.eta), np.asarray(diagnostics.eta_hard))

        st_loss = lambda shift: jnp.sum(outputs(shift)[0].eta[:, 1])
        soft_loss = lambda shift: jnp.sum(outputs(shift)[1].eta_soft[:, 1])
        st_gradient = float(jax.grad(st_loss)(jnp.asarray(0.0)))
        soft_gradient = float(jax.grad(soft_loss)(jnp.asarray(0.0)))
        epsilon = 0.1
        finite_difference = float(
            (soft_loss(jnp.asarray(epsilon)) - soft_loss(jnp.asarray(-epsilon)))
            / (2.0 * epsilon)
        )
        self.assertTrue(np.isfinite(st_gradient))
        self.assertNotEqual(st_gradient, 0.0)
        self.assertTrue(np.isfinite(soft_gradient))
        self.assertTrue(np.isfinite(finite_difference))
        self.assertGreater(soft_gradient * finite_difference, 0.0)

    def test_multistep_remat_is_deterministic_with_finite_nonzero_gradients(self):
        shape = (3, 3, 3)
        cells = int(np.prod(shape))
        y0 = jax.nn.one_hot(
            jnp.arange(cells, dtype=jnp.int32) % self.num_oris,
            self.num_oris,
            dtype=jnp.float32,
        )
        center = np.ravel_multi_index((1, 1, 1), shape)
        thresholds = jnp.full((cells,), 10.0).at[center].set(1e-4)
        orientation_ids = (jnp.argmax(y0, axis=1) + 1) % self.num_oris
        noise = DiffNucleationNoise(
            thresholds,
            jnp.linspace(0.0, 1.0, cells, endpoint=False),
            orientation_ids,
            jax.nn.one_hot(orientation_ids, self.num_oris, dtype=y0.dtype),
        )

        def get_temperature(step, inputs):
            return jnp.full((cells, 1), self.tl + 10.0 - 10.0 * step + inputs[0])

        def rhs(eta, _temperature, inputs):
            return inputs[1] * (1.0 - eta) - inputs[2] * eta

        simulate = make_differentiable_nucleation_forward(
            y0,
            get_temperature,
            rhs,
            n_steps=4,
            dt=1e-3,
            nc_args=self.nc_args,
            num_oris=self.num_oris,
            grid_shape=shape,
            noise=noise,
            chunk=2,
            config=DEFAULT_DIFF_NUCLEATION_CONFIG,
        )
        inputs = jnp.asarray([0.0, 0.02, 0.01], dtype=jnp.float32)
        eta_a = simulate(inputs)
        eta_b = simulate(inputs)
        np.testing.assert_array_equal(np.asarray(eta_a), np.asarray(eta_b))

        orientation_weight = jnp.linspace(-1.0, 1.0, self.num_oris)
        loss = lambda values: jnp.sum(simulate(values) * orientation_weight[None, :])
        gradient = np.asarray(jax.grad(loss)(inputs))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.all(gradient != 0.0))


if __name__ == "__main__":
    unittest.main()
