import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.diff_nucleation import (
    DiffNucleationNoise,
    apply_diff_nucleation,
    initial_diff_nucleation_carry,
)
from src.legacy.pf_sim.soft_nucleation import (
    SoftNucleationNoise,
    apply_soft_nucleation,
    initial_soft_nucleation_carry,
    make_soft_nucleation_forward,
)


class PureSoftNucleationTest(unittest.TestCase):
    shape = (3, 3, 3)
    num_oris = 3
    cells = 27
    nc_args = {
        "Tl": 1533.0,
        "dt": 2e-7,
        "dx": 2e-6,
        "sigma_p": 0.385,
        "Qd": 140e3,
        "theta": 4.0,
        "Lm": 1.7e9,
        "N_atom": 1.25e12,
        "max_undercooling": 37.0,
    }

    def setUp(self):
        orientation = jnp.arange(self.cells, dtype=jnp.int32) % self.num_oris
        self.y0 = jax.nn.one_hot(orientation, self.num_oris, dtype=jnp.float32)
        thresholds = jnp.full((self.cells,), 10.0).at[self.cells // 2].set(1e-4)
        priority = jnp.linspace(0.0, 1.0, self.cells, endpoint=False)
        new_orientation = (orientation + 1) % self.num_oris
        onehot = jax.nn.one_hot(new_orientation, self.num_oris, dtype=self.y0.dtype)
        self.soft_noise = SoftNucleationNoise(thresholds, priority, new_orientation, onehot)
        self.diff_noise = DiffNucleationNoise(thresholds, priority, new_orientation, onehot)

    def test_one_step_matches_existing_soft_branch(self):
        T0 = jnp.full((self.cells,), 1543.0)
        T1 = jnp.full((self.cells,), 1513.0)
        soft_carry = initial_soft_nucleation_carry(
            self.y0, T0, self.soft_noise, self.nc_args,
        )
        diff_carry = initial_diff_nucleation_carry(
            self.y0, T0, self.diff_noise, self.nc_args,
        )
        soft_next, soft = apply_soft_nucleation(
            self.y0,
            T0,
            T1,
            soft_carry,
            self.soft_noise,
            self.nc_args,
            self.shape,
        )
        _, diff = apply_diff_nucleation(
            self.y0,
            T0,
            T1,
            diff_carry,
            self.diff_noise,
            self.nc_args,
            self.num_oris,
            self.shape,
        )
        for actual, expected in (
            (soft.candidate, diff.candidate_soft),
            (soft.intensity, diff.intensity_soft),
            (soft.seed, diff.seed_soft),
            (soft.nucleus, diff.nucleus_soft),
            (soft_next.eta, diff.eta_soft),
        ):
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=2e-6, atol=1e-8)
        self.assertGreaterEqual(float(np.min(np.asarray(soft.seed_event))), -1e-7)

    def test_ranges_and_monotone_state(self):
        carry = initial_soft_nucleation_carry(
            self.y0,
            jnp.full((self.cells,), 1543.0),
            self.soft_noise,
            self.nc_args,
        )
        old_hazard = carry.hazard
        old_occupancy = carry.nucleus_occupancy
        carry, diagnostics = apply_soft_nucleation(
            self.y0,
            carry.T_prev,
            jnp.full((self.cells,), 1513.0),
            carry,
            self.soft_noise,
            self.nc_args,
            self.shape,
        )
        for values in (
            carry.melted,
            diagnostics.candidate,
            diagnostics.activation,
            diagnostics.nucleus,
            carry.nucleus_occupancy,
        ):
            values = np.asarray(values)
            self.assertTrue(np.all(values >= 0.0))
            self.assertTrue(np.all(values <= 1.0))
        self.assertTrue(np.all(np.asarray(carry.hazard) >= np.asarray(old_hazard)))
        self.assertTrue(np.all(np.asarray(carry.nucleus_occupancy) >= np.asarray(old_occupancy)))

    def test_multistep_gradient_is_finite_and_nonzero(self):
        def get_temperature(step, inputs):
            return jnp.full((self.cells, 1), 1543.0 - 10.0 * step + inputs[0])

        def rhs(eta, _temperature, inputs):
            return inputs[1] * (1.0 - eta) - inputs[2] * eta

        simulate = make_soft_nucleation_forward(
            self.y0,
            get_temperature,
            rhs,
            n_steps=4,
            dt=1e-3,
            nc_args=self.nc_args,
            num_oris=self.num_oris,
            grid_shape=self.shape,
            noise=self.soft_noise,
            chunk=2,
        )
        orientation_weight = jnp.linspace(-1.0, 1.0, self.num_oris)
        loss = lambda values: jnp.sum(simulate(values) * orientation_weight[None, :])
        inputs = jnp.asarray([0.0, 0.02, 0.01], dtype=jnp.float32)
        gradient = np.asarray(jax.grad(loss)(inputs))
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertTrue(np.all(gradient != 0.0))


if __name__ == "__main__":
    unittest.main()
