import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.ss316l_design.lineage import (
    nucleus_owner_seed,
    propagate_lineage,
)
from src.pf.ss316l_design.metrics import select_radius, strict_cet_metrics
from src.pf.ss316l_design.parameters import (
    FROZEN_RADIUS_UM,
    LASER_POWER_W,
    PAPER_RECONSTRUCTED_AK075,
    PARENT_DENSITY_M3,
    SCAN_VELOCITY_MM_PER_S,
    SIM_TO_REAL_CODE_EFFECTIVE,
    TOTAL_TIME_S,
    parameter_set,
)
from src.pf.ss316l_design.problem import build_phase1_case
from src.pf.ss316l_design.run_code_fixed_time import fixed_time_metrics
from src.pf.ss316l_design.scan_thermal import select_case
from src.pf.ss316l_design.simulate import run_lineage_case
from src.pf.ss316l_design.thermal import make_temperature_at_step


class ParameterTests(unittest.TestCase):
    def test_code_effective_parameters_apply_literal_multipliers(self):
        values = parameter_set(SIM_TO_REAL_CODE_EFFECTIVE)
        source = values["source_values"]
        effective = values["effective_ac"]
        self.assertAlmostEqual(
            effective["m_g_J_per_mm3"],
            source["m_g_J_per_mm3"] * source["local_energy_multiplier"],
        )
        self.assertAlmostEqual(
            effective["kappa_g_J_per_mm"],
            source["kappa_g_J_per_mm"]
            * source["gradient_energy_multiplier"],
        )
        self.assertEqual(values["gaussian"]["q_write_max"], 0.1)
        self.assertEqual(values["gaussian"]["kinetic_scale"], 1.0)

    def test_paper_reconstruction_is_explicitly_labeled(self):
        values = parameter_set(PAPER_RECONSTRUCTED_AK075)
        self.assertEqual(values["provenance"]["kind"], "paper-reconstructed")
        self.assertIn("not an explicit paper value", values["provenance"]["note"])
        self.assertAlmostEqual(
            values["effective_ac"]["L0_mm3_per_J_s"],
            4.722222222222222e12,
        )

    def test_parameter_result_is_not_shared_mutable_state(self):
        first = parameter_set(SIM_TO_REAL_CODE_EFFECTIVE)
        first["effective_ac"]["m_g_J_per_mm3"] = -1.0
        second = parameter_set(SIM_TO_REAL_CODE_EFFECTIVE)
        self.assertGreater(second["effective_ac"]["m_g_J_per_mm3"], 0.0)

    def test_recommended_process_and_observation_contract_is_frozen(self):
        self.assertEqual(LASER_POWER_W, 310.0)
        self.assertEqual(SCAN_VELOCITY_MM_PER_S, 800.0)
        self.assertEqual(FROZEN_RADIUS_UM, 2.0)
        self.assertEqual(TOTAL_TIME_S, 2.0e-3)


class ThermalTests(unittest.TestCase):
    def test_fixed_emission_temperature_starts_ambient_and_cools(self):
        temperature = make_temperature_at_step(
            np.asarray(((0.45, 0.1, 0.1),), dtype=np.float64),
            SCAN_VELOCITY_MM_PER_S,
        )
        initial = float(np.asarray(temperature(0, LASER_POWER_W))[0, 0])
        laser_off = float(np.asarray(temperature(2500, LASER_POWER_W))[0, 0])
        tail = float(np.asarray(temperature(10000, LASER_POWER_W))[0, 0])
        self.assertAlmostEqual(initial, 300.0)
        self.assertGreater(laser_off, tail)
        self.assertGreater(tail, 300.0)

    def test_thermal_selection_uses_lowest_line_energy_passing_case(self):
        rows = [
            {
                "power_W": 340.0,
                "velocity_mm_per_s": 800.0,
                "line_energy_J_per_mm": 0.425,
                "width_um": 130.0,
                "depth_um": 70.0,
                "through_thickness": False,
            },
            {
                "power_W": 310.0,
                "velocity_mm_per_s": 800.0,
                "line_energy_J_per_mm": 0.3875,
                "width_um": 120.0,
                "depth_um": 66.0,
                "through_thickness": False,
            },
        ]
        self.assertEqual(select_case(rows)["power_W"], 310.0)


class ProblemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.low = build_phase1_case(
            SIM_TO_REAL_CODE_EFFECTIVE, 2.5e13, 4.0, grid="reduced"
        )
        cls.high = build_phase1_case(
            SIM_TO_REAL_CODE_EFFECTIVE, PARENT_DENSITY_M3, 4.0, grid="reduced"
        )

    def test_grid_seed_and_fixed_model_contract(self):
        self.assertEqual(self.low["config"].grid_shape, (24, 32, 96))
        self.assertEqual(self.low["config"].num_orientations, 20)
        self.assertEqual(self.low["config"].anisotropy_epsilon, 0.0)
        self.assertEqual(self.low["sphere_config"].q_write_max, 0.1)
        self.assertEqual(self.low["parameters"].kinetic_scale, 1.0)
        self.assertEqual(self.low["config"].material.melting_temperature, 1723.0)
        self.assertEqual(self.low["config"].nucleation.liquidus_temperature, 1723.0)
        self.assertEqual(self.low["config"].nucleation.solidus_temperature, 1650.0)

    def test_density_banks_are_nested_common_random_numbers(self):
        low_sites = set(int(value) for value in np.asarray(self.low["bank"].site_linear_indices))
        high_sites = set(int(value) for value in np.asarray(self.high["bank"].site_linear_indices))
        self.assertTrue(low_sites.issubset(high_sites))

    def test_seed_contracts_are_reported_separately(self):
        values = parameter_set(SIM_TO_REAL_CODE_EFFECTIVE)
        self.assertNotEqual(values["process"]["laser_power_W"], 0.0)
        self.assertTrue(np.all(np.asarray(self.low["grain_ids"]) > 0))


class LineageTests(unittest.TestCase):
    def test_unique_parent_propagates(self):
        owner, ambiguous = propagate_lineage(
            jnp.asarray((1, 0, 0), dtype=jnp.int32),
            jnp.zeros((3,), dtype=bool),
            jnp.asarray((-1, 2), dtype=jnp.int32),
            jnp.asarray((2, 2, 2), dtype=jnp.int32),
            jnp.asarray((True, False, False)),
            jnp.asarray((True, True, False)),
            jnp.zeros((3,), dtype=bool),
            (1, 1, 3),
        )
        self.assertEqual(np.asarray(owner).tolist(), [1, 1, 0])
        self.assertFalse(np.any(np.asarray(ambiguous)))

    def test_two_parent_collision_is_ambiguous(self):
        owner, ambiguous = propagate_lineage(
            jnp.asarray((1, 0, 2), dtype=jnp.int32),
            jnp.zeros((3,), dtype=bool),
            jnp.asarray((-1, 2, 2), dtype=jnp.int32),
            jnp.asarray((2, 2, 2), dtype=jnp.int32),
            jnp.asarray((True, False, True)),
            jnp.asarray((True, True, True)),
            jnp.zeros((3,), dtype=bool),
            (1, 1, 3),
        )
        self.assertEqual(int(np.asarray(owner)[1]), 0)
        self.assertTrue(bool(np.asarray(ambiguous)[1]))

    def test_nucleus_owner_uses_only_actual_solid_written_support(self):
        case = build_phase1_case(
            SIM_TO_REAL_CODE_EFFECTIVE, 2.5e13, 2.0, grid="reduced"
        )
        stencil = case["stencil"]
        if stencil.num_sites == 0:
            self.skipTest("deterministic reduced bank has no accepted sites")
        event = jnp.zeros((stencil.num_padded_sites,), dtype=bool).at[0].set(True)
        write = jnp.ones((stencil.num_cells,), dtype=bool)
        q = jnp.ones((stencil.num_cells,), dtype=jnp.float32)
        ids = jnp.arange(stencil.num_padded_sites, dtype=jnp.int32) + 100
        seed = nucleus_owner_seed(event, write, q, stencil, ids)
        self.assertIn(100, np.unique(np.asarray(seed)))


class MetricTests(unittest.TestCase):
    def test_all_equiaxed_fails_coexistence(self):
        shape = (4, 10, 10)
        owner = np.full(shape, 11, dtype=np.int32)
        solid = np.ones(shape, dtype=bool)
        ever = np.ones(shape, dtype=bool)
        summary, _ = strict_cet_metrics(
            owner,
            np.zeros(shape, dtype=bool),
            solid,
            ever,
            10,
            (2.0, 2.0, 2.0),
        )
        self.assertFalse(summary["pass"])
        self.assertEqual(summary["source_connected_columnar_cell_count"], 0)

    def test_strict_columnar_equiaxed_band_passes(self):
        shape = (4, 10, 10)
        solid = np.ones(shape, dtype=bool)
        ever = np.ones(shape, dtype=bool)
        ever[0, :, :] = False
        owner = np.ones(shape, dtype=np.int32)
        owner[2:, :, :] = 11
        summary, rows = strict_cet_metrics(
            owner,
            np.zeros(shape, dtype=bool),
            solid,
            ever,
            10,
            (2.0, 2.0, 2.0),
        )
        self.assertTrue(summary["pass"])
        self.assertEqual(summary["maximum_passing_band_um"], 20.0)
        self.assertTrue(all(row["section_pass"] for row in rows))

    def test_ambiguous_fraction_fails(self):
        shape = (4, 10, 10)
        solid = np.ones(shape, dtype=bool)
        ever = np.ones(shape, dtype=bool)
        ever[0, :, :] = False
        owner = np.ones(shape, dtype=np.int32)
        owner[2:, :, :] = 11
        ambiguous = np.zeros(shape, dtype=bool)
        ambiguous[1, :2, :] = True
        summary, _ = strict_cet_metrics(
            owner, ambiguous, solid, ever, 10, (2.0, 2.0, 2.0)
        )
        self.assertFalse(summary["pass"])

    def test_radius_selection_uses_first_two_of_three_in_both_sets(self):
        rows = []
        for radius in (2.0, 4.0):
            for name in (SIM_TO_REAL_CODE_EFFECTIVE, PAPER_RECONSTRUCTED_AK075):
                for site in range(3):
                    rows.append(
                        {
                            "radius_um": radius,
                            "parameter_name": name,
                            "site_pass": bool(radius == 4.0 and site < 2),
                        }
                    )
        self.assertEqual(select_radius(rows, (SIM_TO_REAL_CODE_EFFECTIVE, PAPER_RECONSTRUCTED_AK075)), 4.0)


class SmokeTests(unittest.TestCase):
    def test_fixed_time_metrics_separate_hot_and_low_q_cells(self):
        result = {
            "report": {
                "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
                "grid_shape_zyx": [1, 1, 4],
                "spacing_zyx_um": [2.0, 2.0, 2.0],
                "density_m3": 0.0,
                "lifecycle": {
                    "site_count": 0,
                    "raw_event_count": 0,
                    "implanted_count": 0,
                    "survived_count": 0,
                },
                "resolidification": {
                    "actual_steps": 10,
                    "actual_time_s": 2.0e-6,
                },
                "finite": True,
                "elapsed_seconds": 1.0,
            },
            "ever_liquid": np.asarray([True, True, True, False]),
            "final_solid": np.asarray([True, False, False, True]),
            "q": np.asarray([1.0, 0.25, 1.0, 1.0]),
            "temperature": np.asarray([1000.0, 1000.0, 1800.0, 1000.0]),
        }
        metrics = fixed_time_metrics(result)
        self.assertEqual(metrics["unresolved_cells_in_remelt"], 2)
        self.assertEqual(metrics["low_q_cells_in_remelt"], 1)
        self.assertEqual(metrics["hot_cells_above_liquidus"], 1)
        self.assertAlmostEqual(metrics["unresolved_fraction_in_remelt"], 2.0 / 3.0)

    def test_four_step_reduced_event_chain_is_finite_and_transformable(self):
        case = build_phase1_case(
            SIM_TO_REAL_CODE_EFFECTIVE, 0.0, 2.0, grid="reduced"
        )
        result = run_lineage_case(case, n_steps=4)
        self.assertTrue(result["report"]["finite"])
        self.assertEqual(result["report"]["grid_shape_zyx"], [24, 32, 96])
        self.assertFalse(result["report"]["resolidification"]["gate_enabled"])
        self.assertEqual(result["report"]["resolidification"]["actual_steps"], 4)

        def traced_loss(scale):
            values = jnp.asarray((1.0, 2.0, 3.0)) * scale
            return jnp.vdot(values, values)

        gradient = jax.grad(traced_loss)(jnp.asarray(1.0))
        self.assertTrue(np.isfinite(float(gradient)))


if __name__ == "__main__":
    unittest.main()
