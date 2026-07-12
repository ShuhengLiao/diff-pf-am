import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.legacy.pf_sim.ex2_yang2021_diff_nucleation_kernel7 import (
    DEFAULT_CONFIG,
    apply_yang2021_kernel7_nucleation,
    hazard_activation,
    initial_yang2021_kernel7_carry,
    make_yang2021_kernel7_forward,
    yang2021_nucleation_intensity,
)


class Yang2021Kernel7Test(unittest.TestCase):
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
        }

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def prepared_case(
        self,
        centers,
        *,
        shape=None,
        y0=None,
        melted=None,
        occupied=None,
        priorities=None,
        thresholds=None,
        config=None,
    ):
        shape = self.shape if shape is None else shape
        y0 = self.y0 if y0 is None else y0
        config = DEFAULT_CONFIG._replace(rate_scale=1e12) if config is None else config
        cells = y0.shape[0]
        center_indices = [np.ravel_multi_index(center, shape) for center in centers]
        eta = y0
        for center in center_indices:
            eta = eta.at[center].set(jnp.asarray([jnp.sqrt(0.5), 0.0, 0.0]))
        carry = initial_yang2021_kernel7_carry(
            y0,
            jnp.full((cells,), self.tl + 10.0),
            seed=7,
            num_oris=y0.shape[1],
            config=config,
        )
        episode_ready = jnp.zeros((cells,), dtype=bool).at[
            jnp.asarray(center_indices)
        ].set(True)
        if melted is None:
            melted = jnp.ones((cells,), dtype=bool)
        if occupied is None:
            occupied = jnp.zeros((cells,), dtype=bool)
        if priorities is None:
            priorities = jnp.linspace(0.0, 1.0, cells, endpoint=False)
        if thresholds is None:
            thresholds = jnp.ones((cells,), dtype=y0.dtype)
        carry = carry._replace(
            episode_ready=episode_ready,
            liquid_prev=jnp.zeros((cells,), dtype=bool),
            current_threshold=jnp.asarray(thresholds, dtype=y0.dtype),
            current_raw_orientation=jnp.zeros((cells,), dtype=jnp.int32),
            current_priority=jnp.asarray(priorities, dtype=y0.dtype),
            activation_soft_prev=hazard_activation(
                -jnp.asarray(thresholds, dtype=y0.dtype), config
            ),
            melted_any_hard=jnp.asarray(melted, dtype=bool),
            melted_occupancy_soft=jnp.asarray(melted, dtype=y0.dtype),
            nucleus_any_hard=jnp.asarray(occupied, dtype=bool),
            nucleus_occupancy_soft=jnp.asarray(occupied, dtype=y0.dtype),
        )
        return eta, carry, config, center_indices

    def apply(self, eta, carry, config, shape=None, temperature=None):
        shape = self.shape if shape is None else shape
        temperature = self.tl - 10.0 if temperature is None else temperature
        return apply_yang2021_kernel7_nucleation(
            eta,
            jnp.full((eta.shape[0],), temperature),
            carry,
            self.nc_args,
            eta.shape[1],
            shape,
            jnp.asarray(1, dtype=jnp.int32),
            config=config,
        )

    def test_interior_event_writes_seven_cells_and_excludes_local_orientation(self):
        eta, carry, config, centers = self.prepared_case([(2, 2, 2)])
        carry, diagnostics = self.apply(eta, carry, config)
        center = centers[0]
        nucleus = np.asarray(diagnostics.nucleus_hard)
        self.assertEqual(int(nucleus.sum()), 7)
        self.assertTrue(bool(np.asarray(diagnostics.seed_hard)[center]))
        self.assertFalse(bool(np.asarray(diagnostics.truncated_seed_hard)[center]))
        self.assertNotEqual(
            int(np.asarray(diagnostics.seed_orientation)[center]),
            int(np.asarray(jnp.argmax(eta, axis=1))[center]),
        )
        expected = np.asarray([0.0, 1.0, 0.0])
        self.assertTrue(np.all(np.asarray(carry.eta)[nucleus] == expected))
        np.testing.assert_array_equal(
            np.asarray(carry.eta), np.asarray(diagnostics.eta_hard)
        )

    def test_boundary_truncates_without_wrap(self):
        eta, carry, config, centers = self.prepared_case([(0, 0, 0)])
        _, diagnostics = self.apply(eta, carry, config)
        nucleus = np.asarray(diagnostics.nucleus_hard).reshape(self.shape)
        self.assertEqual(int(nucleus.sum()), 4)
        self.assertTrue(
            bool(np.asarray(diagnostics.truncated_seed_hard)[centers[0]])
        )
        self.assertFalse(bool(nucleus[-1, 0, 0]))
        self.assertFalse(bool(nucleus[0, -1, 0]))
        self.assertFalse(bool(nucleus[0, 0, -1]))

    def test_unmelted_and_existing_nucleus_neighbours_are_preserved(self):
        blocked = self.index(2, 2, 3)
        occupied_index = self.index(2, 3, 2)
        melted = jnp.ones((self.cells,), dtype=bool).at[blocked].set(False)
        occupied = jnp.zeros((self.cells,), dtype=bool).at[occupied_index].set(True)
        eta, carry, config, centers = self.prepared_case(
            [(2, 2, 2)], melted=melted, occupied=occupied
        )
        carry_next, diagnostics = self.apply(eta, carry, config)
        nucleus = np.asarray(diagnostics.nucleus_hard)
        self.assertEqual(int(nucleus.sum()), 5)
        self.assertTrue(
            bool(np.asarray(diagnostics.truncated_seed_hard)[centers[0]])
        )
        for index in (blocked, occupied_index):
            self.assertFalse(bool(nucleus[index]))
            np.testing.assert_array_equal(
                np.asarray(carry_next.eta)[index], np.asarray(eta)[index]
            )

    def test_conflict_loser_is_consumed_and_does_not_retry(self):
        first = self.index(2, 2, 1)
        second = self.index(2, 2, 3)
        priorities = jnp.zeros((self.cells,), dtype=jnp.float32)
        priorities = priorities.at[first].set(0.9).at[second].set(0.1)
        eta, carry, config, _ = self.prepared_case(
            [(2, 2, 1), (2, 2, 3)], priorities=priorities
        )
        carry, diagnostics = self.apply(eta, carry, config)
        proposed = np.asarray(diagnostics.proposed_seed_hard)
        accepted = np.asarray(diagnostics.seed_hard)
        self.assertEqual(int(proposed.sum()), 2)
        self.assertEqual(int(accepted.sum()), 1)
        self.assertTrue(bool(accepted[first]))
        self.assertFalse(bool(np.asarray(carry.episode_ready)[second]))

        carry, diagnostics = self.apply(
            carry.eta, carry, config, temperature=self.tl - 11.0
        )
        self.assertEqual(int(np.asarray(diagnostics.seed_hard).sum()), 0)

    def test_st_gradient_is_finite_nonzero_and_matches_soft_direction(self):
        config = DEFAULT_CONFIG._replace(rate_scale=1e10, hazard_width=1.0)
        temperature = self.tl - 3.0
        intensity_hard, _ = yang2021_nucleation_intensity(
            jnp.asarray([temperature]), self.nc_args, config
        )
        thresholds = jnp.full(
            (self.cells,), 10.0, dtype=jnp.float32
        ).at[self.index(2, 2, 2)].set(intensity_hard[0])
        eta, carry, config, _ = self.prepared_case(
            [(2, 2, 2)], thresholds=thresholds, config=config
        )

        def outputs(shift):
            return apply_yang2021_kernel7_nucleation(
                eta,
                jnp.full((self.cells,), temperature + shift),
                carry,
                self.nc_args,
                self.num_oris,
                self.shape,
                jnp.asarray(1, dtype=jnp.int32),
                config=config,
            )

        carry_next, diagnostics = outputs(jnp.asarray(0.0))
        np.testing.assert_array_equal(
            np.asarray(carry_next.eta), np.asarray(diagnostics.eta_hard)
        )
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
        self.assertGreater(soft_gradient * finite_difference, 0.0)

    def test_fixed_seed_and_rematerialized_forward_are_reproducible(self):
        shape = (3, 3, 3)
        cells = int(np.prod(shape))
        y0 = jax.nn.one_hot(
            jnp.arange(cells, dtype=jnp.int32) % self.num_oris,
            self.num_oris,
            dtype=jnp.float32,
        )
        config = DEFAULT_CONFIG._replace(rate_scale=0.01)
        carry_a = initial_yang2021_kernel7_carry(
            y0, jnp.full((cells,), self.tl + 10.0), 19, self.num_oris, config
        )
        carry_b = initial_yang2021_kernel7_carry(
            y0, jnp.full((cells,), self.tl + 10.0), 19, self.num_oris, config
        )
        for a, b in zip(carry_a, carry_b):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

        def get_temperature(step, inputs):
            return jnp.full((cells, 1), self.tl + inputs[0] - 5.0 * step)

        def rhs(eta, _temperature, inputs):
            return inputs[1] * (1.0 - eta) - inputs[2] * eta

        simulate = make_yang2021_kernel7_forward(
            y0,
            get_temperature,
            rhs,
            n_steps=4,
            dt=1e-3,
            nc_args=self.nc_args,
            num_oris=self.num_oris,
            grid_shape=shape,
            chunk=2,
            config=config,
            seed=19,
        )
        inputs = jnp.asarray([10.0, 0.02, 0.01], dtype=jnp.float32)
        eta_a = simulate(inputs)
        eta_b = simulate(inputs)
        np.testing.assert_array_equal(np.asarray(eta_a), np.asarray(eta_b))
        gradient = np.asarray(jax.grad(lambda x: jnp.sum(simulate(x)))(inputs))
        self.assertTrue(np.all(np.isfinite(gradient)))


if __name__ == "__main__":
    unittest.main()
