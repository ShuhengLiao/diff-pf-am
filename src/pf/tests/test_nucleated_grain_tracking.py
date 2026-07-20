import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import initialization
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters, NucleationConfig
from src.pf.nucleation.grain_ids import (
    assign_seed_ids,
    classify_seed_status,
    expand_nucleus_ids,
    initialize_lineage_tracking,
    update_lineage_ids,
)
from src.pf.solver import make_simulator
from src.pf.tasks.record_nucleated_grain_trajectory import (
    initialize_record,
    make_hard_forward_chunk,
)
from src.pf.tasks.render_nucleated_grain_animation import track_bounds


def tiny_config():
    return ModelConfig(
        grid_shape=(3, 3, 3),
        spacing=(2e-3, 2e-3, 2e-3),
        dt=1e-7,
        num_orientations=3,
        material=MaterialConfig(melting_temperature=1723.0),
        nucleation=NucleationConfig(hazard_width=1.0),
    )


def temperature_at_step(step, temperatures):
    return temperatures[step]


class NucleatedGrainTrackingTest(unittest.TestCase):
    def test_track_bounds_crop_around_ever_liquid_history(self):
        liquid = np.zeros((3, 10, 10, 10), dtype=np.uint8)
        liquid[1, 4:6, 3:7, 1:9] = 1
        bounds, ever_liquid = track_bounds(liquid, padding_cells=1)
        np.testing.assert_allclose(
            bounds, (0.0, 0.2, 0.04, 0.16, 0.06, 0.14)
        )
        self.assertEqual(int(np.count_nonzero(ever_liquid)), 64)

    def test_seed_ids_are_sorted_by_birth_then_linear_index(self):
        shape = (2, 2, 3)
        seed_step = np.full(shape, -1, dtype=np.int32)
        seed_orientation = np.full(shape, -1, dtype=np.int32)
        seed_step.flat[[8, 2, 5]] = [7, 3, 3]
        seed_orientation.flat[[8, 2, 5]] = [2, 1, 0]
        id_grid, table = assign_seed_ids(
            seed_step, seed_orientation, shape
        )
        np.testing.assert_array_equal(table[:, 1], [3, 3, 7])
        np.testing.assert_array_equal(table[:, 6], [2, 5, 8])
        self.assertEqual(int(id_grid.flat[2]), 1)
        self.assertEqual(int(id_grid.flat[5]), 2)
        self.assertEqual(int(id_grid.flat[8]), 3)

    def test_nucleus_cells_map_to_their_seed_id(self):
        shape = (5, 5, 9)
        seed_step = np.full(shape, -1, dtype=np.int32)
        seed_orientation = np.full(shape, -1, dtype=np.int32)
        nucleus_step = np.full(shape, -1, dtype=np.int32)
        seed_step[2, 2, 2] = 4
        seed_step[2, 2, 7] = 9
        seed_orientation[2, 2, 2] = 1
        seed_orientation[2, 2, 7] = 2
        nucleus_step[1:4, 1:4, 1:4] = 4
        nucleus_step[1:4, 1:4, 6:9] = 9
        seed_ids, _ = assign_seed_ids(seed_step, seed_orientation, shape)
        nucleus_ids = expand_nucleus_ids(
            seed_ids, seed_step, nucleus_step
        )
        self.assertEqual(int(np.count_nonzero(nucleus_ids == 1)), 27)
        self.assertEqual(int(np.count_nonzero(nucleus_ids == 2)), 27)

    def test_lineage_marks_same_orientation_merger(self):
        shape = (1, 1, 5)
        state = initialize_lineage_tracking(
            np.zeros(shape, dtype=np.int16),
            np.zeros(shape, dtype=bool),
        )
        orientation = np.ones(shape, dtype=np.int16)
        solid = np.zeros(shape, dtype=bool)
        solid[0, 0, 0:2] = True
        new_ids = np.zeros(shape, dtype=np.int32)
        new_ids[0, 0, 0] = 1
        owner = update_lineage_ids(state, orientation, solid, new_ids)
        np.testing.assert_array_equal(owner[0, 0, :2], [1, 1])

        solid[0, 0, 4] = True
        new_ids.fill(0)
        new_ids[0, 0, 4] = 2
        owner = update_lineage_ids(state, orientation, solid, new_ids)
        self.assertEqual(int(owner[0, 0, 4]), 2)

        solid[:] = True
        new_ids.fill(0)
        owner = update_lineage_ids(state, orientation, solid, new_ids)
        self.assertTrue(np.all(owner < -1))
        seed_table = np.asarray(
            [
                [1, 1, 1, 0, 0, 0, 0],
                [2, 2, 1, 0, 0, 4, 4],
            ],
            dtype=np.int32,
        )
        status = classify_seed_status(owner, state["groups"], seed_table, 3)
        np.testing.assert_array_equal(status, [2, 2])

    def test_liquid_interval_cuts_preexisting_lineage_source(self):
        shape = (1, 1, 2)
        orientation = np.ones(shape, dtype=np.int16)
        state = initialize_lineage_tracking(
            orientation,
            np.ones(shape, dtype=bool),
        )
        new_ids = np.zeros(shape, dtype=np.int32)
        new_ids[0, 0, 0] = 1
        owner = update_lineage_ids(
            state,
            orientation,
            np.ones(shape, dtype=bool),
            new_ids,
            previous_invalid=np.ones(shape, dtype=bool),
        )
        np.testing.assert_array_equal(owner, np.ones(shape, dtype=np.int32))

    def test_pure_hard_forward_matches_current_primal(self):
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
        rng_key = jax.random.PRNGKey(7)
        parameters = ModelParameters()
        expected = make_simulator(
            temperature_at_step, n_steps=2, config=config, chunk=1
        )(initial_eta, temperatures, parameters, rng_key)
        record = initialize_record(initial_eta, temperatures[0], rng_key, config)
        run_chunk = make_hard_forward_chunk(
            temperature_at_step, config, chunk=2
        )
        actual = run_chunk(
            record,
            temperatures,
            jnp.asarray(0, dtype=jnp.int32),
            parameters,
        )
        np.testing.assert_array_equal(
            np.asarray(actual.eta), np.asarray(expected.eta)
        )
        for actual_field, expected_field in zip(actual.hard, expected.hard):
            np.testing.assert_array_equal(
                np.asarray(actual_field), np.asarray(expected_field)
            )


if __name__ == "__main__":
    unittest.main()
