import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_get_T
from src.pf.shsh_design import config
from src.pf.tasks.probe_reduced_allen_cahn_pv_morphology import (
    SWITCH_POSITION_MM,
    TRACK_START_MM,
    TRACK_STOP_MM,
    _program_matching,
    _replicate_assessment,
    binary_mask_iou,
    build_spatial_schedule,
    constant_program,
    hard_morphology_metrics,
    make_scheduled_temperature,
    two_stage_program,
)


class SpatialScheduleTest(unittest.TestCase):
    def test_constant_program_is_monotone_and_stops_exactly(self):
        program = constant_program(200.0, 750.0)
        active = program["active_steps"]
        position = program["source_position_schedule"][:active]
        self.assertTrue(np.all(np.diff(position) >= 0.0))
        distance = np.sum(program["velocity_schedule"][:active]) * config.DT
        self.assertAlmostEqual(
            TRACK_START_MM + float(distance),
            TRACK_STOP_MM,
            places=7,
        )
        self.assertEqual(program["num_steps"] % config.CHECKPOINT_CHUNK, 0)

    def test_two_stage_program_switches_at_spatial_midpoint(self):
        program = two_stage_program((100.0, 500.0), (300.0, 1500.0))
        switch_index = program["switch_indices"][0]
        traveled = (
            np.sum(program["velocity_schedule"][:switch_index]) * config.DT
        )
        self.assertAlmostEqual(
            TRACK_START_MM + float(traveled),
            SWITCH_POSITION_MM,
            places=7,
        )
        self.assertTrue(
            np.all(program["power_schedule"][:switch_index] == 100.0)
        )
        self.assertTrue(
            np.all(
                program["power_schedule"][switch_index : program["active_steps"]]
                == 300.0
            )
        )

    def test_invalid_velocity_is_rejected(self):
        with self.assertRaises(ValueError):
            build_spatial_schedule(((TRACK_STOP_MM, 200.0, 0.0),))


class ScheduledTemperatureTest(unittest.TestCase):
    def setUp(self):
        self.centroids = np.asarray(
            [
                [0.25, 0.10, 0.05],
                [0.35, 0.10, 0.08],
            ],
            dtype=np.float32,
        )
        self.program = constant_program(200.0, config.VELOCITY)

    def test_constant_schedule_matches_existing_goldak_field(self):
        reference = make_get_T(
            self.centroids,
            config.POWER_MAX,
            config.VELOCITY,
            alpha=config.ALPHA,
            rho=config.RHO,
            cp=config.CP,
            total_time=config.TOTAL_TIME,
            t_off=config.T_OFF,
            dt=config.DT,
            integral_steps=config.INTEGRAL_STEPS,
            z_surface=config.DOMAIN_HEIGHT,
            y_track=0.5 * config.DOMAIN_WIDTH,
            x_start=config.X_START,
            T0=config.T_AMBIENT,
            axes=config.GOLDAK_AXES,
        )
        scheduled = make_scheduled_temperature(
            self.centroids,
            total_time=self.program["num_steps"] * config.DT,
            integral_steps=self.program["integral_steps"],
        )
        power = jnp.asarray(self.program["power_schedule"])
        velocity = jnp.asarray(self.program["velocity_schedule"])
        duration = jnp.asarray(self.program["active_duration_s"], jnp.float32)
        for step in (500, 1500, 2400, 3000):
            expected = reference(
                step * config.DT,
                config.POWER_FRACTION,
                0.0,
                0.0,
                power,
            )[:, 0]
            actual = scheduled(step, power, velocity, duration)
            np.testing.assert_allclose(
                np.asarray(actual),
                np.asarray(expected),
                rtol=5.0e-5,
                atol=2.0e-4,
            )

    def test_jit_and_joint_power_velocity_jvp_are_finite(self):
        scheduled = make_scheduled_temperature(
            self.centroids,
            total_time=self.program["num_steps"] * config.DT,
            integral_steps=self.program["integral_steps"],
        )
        power = jnp.asarray(self.program["power_schedule"])
        velocity = jnp.asarray(self.program["velocity_schedule"])
        duration = jnp.asarray(self.program["active_duration_s"], jnp.float32)

        def objective(power_schedule, velocity_schedule):
            return jnp.sum(
                scheduled(
                    jnp.asarray(1500, jnp.int32),
                    power_schedule,
                    velocity_schedule,
                    duration,
                )
            )

        value, tangent = jax.jit(
            lambda p, v: jax.jvp(
                objective,
                (p, v),
                (jnp.ones_like(p) * 1.0e-3, jnp.ones_like(v) * 1.0e-3),
            )
        )(power, velocity)
        self.assertTrue(np.isfinite(float(value)))
        self.assertTrue(np.isfinite(float(tangent)))


class MorphologyMetricTest(unittest.TestCase):
    def test_empty_binary_masks_have_unit_iou(self):
        empty = np.zeros((3, 4, 5), dtype=bool)
        self.assertEqual(binary_mask_iou(empty, empty), 1.0)
        occupied = empty.copy()
        occupied[1, 2, 3] = True
        self.assertEqual(binary_mask_iou(empty, occupied), 0.0)

    def test_build_columns_have_larger_build_chord_ratio(self):
        z, y, x = np.indices((12, 8, 16))
        mask = np.ones((12, 8, 16), dtype=bool)
        initial = ((x + y + z) % 2).astype(np.int16)
        columns = (x % 2).astype(np.int16)
        equiaxed_metrics = hard_morphology_metrics(initial, initial, mask)
        columnar_metrics = hard_morphology_metrics(columns, initial, mask)
        self.assertGreater(
            columnar_metrics["build_chord_ratio_z_over_sqrt_xy"],
            equiaxed_metrics["build_chord_ratio_z_over_sqrt_xy"],
        )
        self.assertGreater(
            columnar_metrics["mean_chord_z_mm"],
            equiaxed_metrics["mean_chord_z_mm"],
        )

    def test_common_remelt_synthetic_case_passes_strong_gate(self):
        z, y, x = np.indices((config.NZ, config.NY, config.NX))
        initial = ((x + y + z) % 2).astype(np.int16)
        columns = (x % 2).astype(np.int16)
        mask = np.ones_like(initial, dtype=bool)
        replicates = {
            seed: {
                "initial": initial,
                "near": initial,
                "columnar": columns,
            }
            for seed in range(1, 6)
        }
        result = _replicate_assessment(
            replicates,
            {"near": mask, "columnar": mask},
            mask,
        )
        self.assertTrue(result["strong_success"])
        self.assertEqual(result["classification"], "remelted_morphology_separable")

    def test_forward_and_reverse_programs_match_correct_endpoints(self):
        z, y, x = np.indices((config.NZ, config.NY, config.NX))
        initial = ((x + y + z) % 2).astype(np.int16)
        columns = (x % 2).astype(np.int16)
        split = np.searchsorted(
            (np.arange(config.NX) + 0.5) * config.DOMAIN_LENGTH / config.NX,
            SWITCH_POSITION_MM,
        )
        forward = initial.copy()
        forward[:, :, split:] = columns[:, :, split:]
        reverse = columns.copy()
        reverse[:, :, split:] = initial[:, :, split:]
        endpoints = {
            seed: {"initial": initial, "near": initial, "columnar": columns}
            for seed in range(1, 6)
        }
        dynamic = {
            seed: {
                "near_to_columnar": forward,
                "columnar_to_near": reverse,
            }
            for seed in range(1, 6)
        }
        result = _program_matching(
            dynamic,
            endpoints,
            np.ones_like(initial, dtype=bool),
        )
        self.assertTrue(result["success"])
        self.assertTrue(all(row["passed"] for row in result["rows"]))


if __name__ == "__main__":
    unittest.main()
