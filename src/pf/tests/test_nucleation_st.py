import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.config import ModelConfig, ModelParameters, NucleationConfig
from src.pf.nucleation.common import CONFLICT_OFFSETS, CUBE27_OFFSETS, shift_no_wrap
from src.pf.nucleation.hard import expand_seed_cubes, suppress_overlapping_seeds
from src.pf.nucleation.soft import expand_soft_cubes, step as soft_step
from src.pf.nucleation.straight_through import straight_through
from src.pf.state import SoftNucleationState


class CubeNucleationTest(unittest.TestCase):
    shape = (5, 5, 5)
    cells = 125
    orientations = 3

    def setUp(self):
        self.eta = jax.nn.one_hot(
            jnp.zeros((self.cells,), dtype=jnp.int32), self.orientations
        )

    def index(self, z, y, x):
        return np.ravel_multi_index((z, y, x), self.shape)

    def test_cube_and_conflict_geometry(self):
        self.assertEqual(len(CUBE27_OFFSETS), 27)
        self.assertEqual(len(CONFLICT_OFFSETS), 125)

    def test_internal_seed_writes_all_27_cells(self):
        center = self.index(2, 2, 2)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        orientation = jnp.ones((self.cells,), dtype=jnp.int32)
        eta_next, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            orientation,
            jnp.ones((self.cells,), dtype=bool),
            jnp.zeros((self.cells,), dtype=bool),
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 27)
        self.assertFalse(bool(np.asarray(truncated)[center]))
        self.assertTrue(np.all(np.argmax(np.asarray(eta_next)[np.asarray(nucleus)], axis=1) == 1))

    def test_boundary_is_truncated_without_periodic_wrap(self):
        corner = self.index(0, 0, 0)
        opposite = self.index(4, 4, 4)
        seed = jnp.zeros((self.cells,), dtype=bool).at[corner].set(True)
        _, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            jnp.ones((self.cells,), dtype=jnp.int32),
            jnp.ones((self.cells,), dtype=bool),
            jnp.zeros((self.cells,), dtype=bool),
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 8)
        self.assertTrue(bool(np.asarray(truncated)[corner]))
        self.assertFalse(bool(np.asarray(nucleus)[opposite]))

    def test_existing_nucleus_and_ineligible_cells_clip_cube(self):
        center = self.index(2, 2, 2)
        blocked = self.index(2, 2, 3)
        ineligible = self.index(2, 3, 2)
        seed = jnp.zeros((self.cells,), dtype=bool).at[center].set(True)
        existing = jnp.zeros((self.cells,), dtype=bool).at[blocked].set(True)
        eligible = jnp.ones((self.cells,), dtype=bool).at[ineligible].set(False)
        _, nucleus, truncated = expand_seed_cubes(
            self.eta,
            seed,
            jnp.ones((self.cells,), dtype=jnp.int32),
            eligible,
            existing,
            self.shape,
        )
        self.assertEqual(int(np.asarray(nucleus).sum()), 25)
        self.assertTrue(bool(np.asarray(truncated)[center]))
        self.assertFalse(bool(np.asarray(nucleus)[blocked]))
        self.assertFalse(bool(np.asarray(nucleus)[ineligible]))

    def test_priority_keeps_one_of_overlapping_cubes(self):
        left = self.index(2, 2, 1)
        right = self.index(2, 2, 3)
        proposed = jnp.zeros((self.cells,), dtype=bool).at[left].set(True).at[right].set(True)
        priority = jnp.zeros((self.cells,)).at[left].set(0.9).at[right].set(0.1)
        selected = np.asarray(suppress_overlapping_seeds(proposed, priority, self.shape))
        self.assertTrue(selected[left])
        self.assertFalse(selected[right])

    def test_priority_tie_keeps_larger_linear_index(self):
        left = self.index(2, 2, 1)
        right = self.index(2, 2, 3)
        proposed = (
            jnp.zeros((self.cells,), dtype=bool)
            .at[left].set(True)
            .at[right].set(True)
        )
        priority = jnp.zeros((self.cells,)).at[left].set(0.5).at[right].set(0.5)
        selected = np.asarray(
            suppress_overlapping_seeds(proposed, priority, self.shape)
        )
        self.assertFalse(selected[left])
        self.assertTrue(selected[right])

    def test_window_suppression_matches_pairwise_reference(self):
        rng = np.random.RandomState(3)
        proposed = rng.uniform(size=self.cells) < 0.2
        priority = rng.randint(0, 4, size=self.cells).astype(np.float32)
        expected = proposed.copy()
        proposed_grid = proposed.reshape(self.shape)
        priority_grid = priority.reshape(self.shape)
        for z, y, x in np.argwhere(proposed_grid):
            center = np.ravel_multi_index((z, y, x), self.shape)
            for other_z in range(max(0, z - 2), min(self.shape[0], z + 3)):
                for other_y in range(max(0, y - 2), min(self.shape[1], y + 3)):
                    for other_x in range(max(0, x - 2), min(self.shape[2], x + 3)):
                        other = np.ravel_multi_index(
                            (other_z, other_y, other_x), self.shape
                        )
                        if proposed[other] and (
                            priority[other] > priority[center]
                            or (priority[other] == priority[center] and other > center)
                        ):
                            expected[center] = False
        actual = suppress_overlapping_seeds(
            jnp.asarray(proposed), jnp.asarray(priority), self.shape
        )
        np.testing.assert_array_equal(np.asarray(actual), expected)

    def test_st_value_and_gradient(self):
        hard_value = jnp.asarray([3.0, -2.0])
        soft_fn = lambda x: jnp.asarray([x**2, 4.0 * x])
        output = straight_through(hard_value, soft_fn(jnp.asarray(2.0)))
        np.testing.assert_array_equal(np.asarray(output), np.asarray(hard_value))
        st_gradient = jax.grad(
            lambda x: jnp.sum(straight_through(hard_value, soft_fn(x)))
        )(jnp.asarray(2.0))
        soft_gradient = jax.grad(lambda x: jnp.sum(soft_fn(x)))(jnp.asarray(2.0))
        self.assertEqual(float(st_gradient), float(soft_gradient))

        stopped_gradient = jax.grad(
            lambda x: jnp.sum(
                straight_through(hard_value, jax.lax.stop_gradient(soft_fn(x)))
            )
        )(jnp.asarray(2.0))
        self.assertEqual(float(stopped_gradient), 0.0)

    def test_soft_cube_expansion_matches_shift_reference(self):
        config = ModelConfig(
            grid_shape=self.shape,
            spacing=(1.0, 1.0, 1.0),
            dt=1.0,
            num_orientations=self.orientations,
        )
        key = jax.random.PRNGKey(3)
        seed = jax.random.uniform(key, (self.cells,), dtype=jnp.float32) * 0.1
        orientation_onehot = jax.nn.one_hot(
            jnp.arange(self.cells) % self.orientations,
            self.orientations,
            dtype=jnp.float32,
        )
        eligible = jax.random.uniform(jax.random.fold_in(key, 1), (self.cells,))
        occupancy = (
            jax.random.uniform(jax.random.fold_in(key, 2), (self.cells,)) * 0.2
        )

        def shift_reference(seed_values, eligible_values, occupancy_values):
            oriented = jnp.reshape(
                seed_values[:, None] * orientation_onehot,
                self.shape + (self.orientations,),
            )
            contribution = jnp.zeros_like(oriented)
            for offset in CUBE27_OFFSETS:
                contribution += shift_no_wrap(oriented, offset, 0.0)
            available = jnp.reshape(
                eligible_values * (1.0 - occupancy_values), self.shape
            )
            contribution = jnp.reshape(
                contribution * available[..., None],
                (-1, self.orientations),
            )
            total = jnp.sum(contribution, axis=1)
            nucleus = -jnp.expm1(-config.nucleation.nucleus_strength * total)
            orientation = contribution / (
                total[:, None] + config.nucleation.eps_orientation
            )
            return nucleus, orientation

        expected_nucleus, expected_orientation = shift_reference(
            seed, eligible, occupancy
        )
        actual_nucleus, actual_orientation = expand_soft_cubes(
            seed,
            orientation_onehot,
            eligible,
            occupancy,
            self.shape,
            config,
        )
        np.testing.assert_allclose(
            np.asarray(actual_nucleus),
            np.asarray(expected_nucleus),
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.asarray(actual_orientation),
            np.asarray(expected_orientation),
            rtol=1e-5,
            atol=1e-6,
        )
        nucleus_cotangent = jax.random.normal(
            jax.random.fold_in(key, 3), (self.cells,), dtype=jnp.float32
        )
        orientation_cotangent = jax.random.normal(
            jax.random.fold_in(key, 4),
            (self.cells, self.orientations),
            dtype=jnp.float32,
        )

        def contract(expansion, seed_values, eligible_values, occupancy_values):
            nucleus_values, orientation_values = expansion(
                seed_values, eligible_values, occupancy_values
            )
            return jnp.vdot(nucleus_values, nucleus_cotangent) + jnp.vdot(
                orientation_values, orientation_cotangent
            )

        expected_gradients = jax.grad(
            lambda seed_values, eligible_values, occupancy_values: contract(
                shift_reference, seed_values, eligible_values, occupancy_values
            ),
            argnums=(0, 1, 2),
        )(seed, eligible, occupancy)

        def actual_expansion(seed_values, eligible_values, occupancy_values):
            return expand_soft_cubes(
                seed_values,
                orientation_onehot,
                eligible_values,
                occupancy_values,
                self.shape,
                config,
            )

        actual_gradients = jax.grad(
            lambda seed_values, eligible_values, occupancy_values: contract(
                actual_expansion, seed_values, eligible_values, occupancy_values
            ),
            argnums=(0, 1, 2),
        )(seed, eligible, occupancy)
        for actual_gradient, expected_gradient in zip(
            actual_gradients, expected_gradients
        ):
            np.testing.assert_allclose(
                np.asarray(actual_gradient),
                np.asarray(expected_gradient),
                rtol=1e-5,
                atol=1e-6,
            )

    def test_nucleus_occupancy_controls_forward_without_cross_step_gradient(self):
        shape = (3, 3, 3)
        cells = 27
        orientations = 3
        config = ModelConfig(
            grid_shape=shape,
            spacing=(1.0, 1.0, 1.0),
            dt=1.0,
            num_orientations=orientations,
            nucleation=NucleationConfig(hazard_width=1.0),
        )
        eta_ac = jnp.full((cells, orientations), 0.3, dtype=jnp.float32)
        zeros = jnp.zeros((cells,), dtype=jnp.float32)
        true = jnp.ones((cells,), dtype=bool)
        false = jnp.zeros((cells,), dtype=bool)
        orientation_onehot = jax.nn.one_hot(
            jnp.arange(cells) % orientations, orientations, dtype=jnp.float32
        )

        def output(occupancy):
            state = SoftNucleationState(
                hazard=zeros,
                activation_prev=zeros,
                melted_occupancy=jnp.ones((cells,), dtype=jnp.float32),
                nucleus_occupancy=occupancy,
            )
            eta_soft, next_state, _ = soft_step(
                eta_ac,
                state,
                true,
                false,
                jnp.ones((cells,), dtype=jnp.float32),
                jnp.sum(eta_ac**2, axis=1),
                jnp.full((cells,), 1400.0, dtype=jnp.float32),
                jnp.full((cells,), 0.1, dtype=jnp.float32),
                jnp.linspace(0.0, 1.0, cells, dtype=jnp.float32),
                orientation_onehot,
                jnp.full((cells,), 0.2, dtype=jnp.float32),
                config,
            )
            return eta_soft, next_state.nucleus_occupancy

        occupancy_empty = jnp.zeros((cells,), dtype=jnp.float32)
        occupancy_half = jnp.full((cells,), 0.5, dtype=jnp.float32)
        eta_empty, next_empty = output(occupancy_empty)
        eta_half, next_half = output(occupancy_half)
        self.assertFalse(np.array_equal(np.asarray(eta_empty), np.asarray(eta_half)))
        self.assertFalse(np.array_equal(np.asarray(next_empty), np.asarray(next_half)))

        def output_sum(occupancy):
            eta_soft, nucleus_occupancy = output(occupancy)
            return jnp.sum(eta_soft) + jnp.sum(nucleus_occupancy)

        gradient = jax.grad(output_sum)(occupancy_half)
        np.testing.assert_array_equal(np.asarray(gradient), np.zeros((cells,)))


if __name__ == "__main__":
    unittest.main()
