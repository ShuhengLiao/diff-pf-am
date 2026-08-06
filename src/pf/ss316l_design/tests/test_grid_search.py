import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.pf.ss316l_design.grid_config import (
    MAIN_BANK_SEED,
    MAIN_DENSITY_M3,
    TRACK_LENGTH_MM,
    laser_on_time_s,
    simulation_steps,
    simulation_time_s,
    thermal_integral_steps,
)
from src.pf.ss316l_design.grid_metrics import (
    build_common_core,
    domain_statistics,
    fixed_slice_indices,
    masked_run_lengths,
    normalized_histogram,
)
from src.pf.ss316l_design.grid_selection import evaluate_candidate_pairs
from src.pf.ss316l_design.grid_workflow import collect_main_atlas, write_json
from src.pf.ss316l_design.parameters import (
    AMBIENT_TEMPERATURE_K,
    DT_S,
    LASER_POWER_W,
    LASER_START_X_MM,
    LIQUIDUS_TEMPERATURE_K,
    SCAN_VELOCITY_MM_PER_S,
)
from src.pf.ss316l_design.problem import build_grid_case
from src.pf.ss316l_design.thermal import make_temperature_at_step


class GridTimingTests(unittest.TestCase):
    def test_every_velocity_scans_exactly_point_four_mm(self):
        for velocity in (600.0, 700.0, 800.0, 900.0, 1000.0):
            end = LASER_START_X_MM + velocity * laser_on_time_s(velocity)
            self.assertAlmostEqual(end, 0.45, places=12)
            self.assertLessEqual(
                laser_on_time_s(velocity) / thermal_integral_steps(velocity),
                10.0e-6,
            )

    def test_baseline_timing_is_unchanged(self):
        self.assertAlmostEqual(laser_on_time_s(800.0), 0.5e-3)
        self.assertEqual(thermal_integral_steps(800.0), 50)
        self.assertEqual(simulation_steps(800.0), 10000)
        self.assertAlmostEqual(simulation_time_s(800.0), 2.0e-3)
        self.assertAlmostEqual(simulation_steps(800.0) * DT_S, 2.0e-3)

    def test_baseline_temperature_helper_matches_explicit_contract(self):
        points = np.asarray(((0.25, 0.1, 0.1), (0.45, 0.08, 0.06)))
        legacy = make_temperature_at_step(points, SCAN_VELOCITY_MM_PER_S)
        explicit = make_temperature_at_step(
            points,
            SCAN_VELOCITY_MM_PER_S,
            laser_on_time_s=laser_on_time_s(800.0),
            integral_steps=thermal_integral_steps(800.0),
        )
        for step in (0, 500, 2500, 10000):
            np.testing.assert_allclose(
                np.asarray(legacy(step, LASER_POWER_W)),
                np.asarray(explicit(step, LASER_POWER_W)),
                rtol=0.0,
                atol=0.0,
            )

    def test_unit_power_reconstruction_preserves_liquidus_masks(self):
        points = np.asarray(
            tuple((x, y, z) for x in (0.15, 0.30, 0.45) for y in (0.08, 0.10) for z in (0.04, 0.08))
        )
        temperature = make_temperature_at_step(points, 800.0)
        for step in (500, 1500, 2500, 3500):
            unit = np.asarray(temperature(step, 1.0))
            for power in (220.0, 310.0, 370.0):
                reconstructed = AMBIENT_TEMPERATURE_K + power * (
                    unit - AMBIENT_TEMPERATURE_K
                )
                direct = np.asarray(temperature(step, power))
                np.testing.assert_array_equal(
                    reconstructed >= LIQUIDUS_TEMPERATURE_K,
                    direct >= LIQUIDUS_TEMPERATURE_K,
                )


class GridBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = build_grid_case(220.0, 600.0, 0, MAIN_DENSITY_M3, grid="reduced")
        cls.second = build_grid_case(370.0, 1000.0, 0, MAIN_DENSITY_M3, grid="reduced")
        cls.other_seed = build_grid_case(220.0, 600.0, 1, MAIN_DENSITY_M3, grid="reduced")

    def test_same_seed_is_exact_crn_bank_across_process_grid(self):
        for name in ("site_linear_indices", "threshold_uniform", "orientations", "priority"):
            np.testing.assert_array_equal(
                np.asarray(getattr(self.first["bank"], name)),
                np.asarray(getattr(self.second["bank"], name)),
            )

    def test_different_seed_changes_bank(self):
        self.assertFalse(
            np.array_equal(
                np.asarray(self.first["bank"].threshold_uniform),
                np.asarray(self.other_seed["bank"].threshold_uniform),
            )
        )

    def test_grid_case_keeps_frozen_model_and_chunk_divisibility(self):
        self.assertEqual(self.first["parameter_name"], "sim_to_real_code_effective")
        self.assertEqual(self.first["sphere_config"].radius_um, 2.0)
        self.assertEqual(self.first["parameters"].kinetic_scale, 1.0)
        self.assertEqual(self.first["n_steps"] % 50, 0)
        self.assertAlmostEqual(
            TRACK_LENGTH_MM,
            self.first["scan_velocity_mm_per_s"] * self.first["laser_on_time_s"],
        )


class ArgmaxMetricTests(unittest.TestCase):
    def test_columnar_and_equiaxed_chords_order_correctly(self):
        z, y, x = np.indices((12, 12, 12))
        columnar = (y // 3) * 4 + x // 3
        equiaxed = (z // 3) * 16 + (y // 3) * 4 + x // 3
        roi = np.ones_like(columnar, dtype=bool)
        columnar_z = np.mean(masked_run_lengths(columnar, roi, 0, 2.0))
        columnar_x = np.mean(masked_run_lengths(columnar, roi, 2, 2.0))
        equiaxed_z = np.mean(masked_run_lengths(equiaxed, roi, 0, 2.0))
        equiaxed_x = np.mean(masked_run_lengths(equiaxed, roi, 2, 2.0))
        self.assertGreater(columnar_z / columnar_x, equiaxed_z / equiaxed_x)
        self.assertAlmostEqual(equiaxed_z / equiaxed_x, 1.0)

    def test_interior_tall_domain_has_larger_vertical_elongation(self):
        roi = np.ones((16, 16, 16), dtype=bool)
        tall = np.zeros_like(roi, dtype=np.int32)
        tall[3:13, 6:10, 6:10] = 1
        cube = np.zeros_like(roi, dtype=np.int32)
        cube[6:10, 6:10, 6:10] = 1
        tall_stats = domain_statistics(tall, roi, (2.0, 2.0, 2.0))
        cube_stats = domain_statistics(cube, roi, (2.0, 2.0, 2.0))
        self.assertGreater(
            np.max(tall_stats["domain_vertical_elongation"]),
            np.max(cube_stats["domain_vertical_elongation"]),
        )

    def test_histograms_normalize_and_boundary_domains_are_excluded(self):
        pmf = normalized_histogram([1.0, 2.0, 4.0], [0.0, 2.0, 3.0, np.inf])
        self.assertAlmostEqual(float(np.sum(pmf)), 1.0)
        roi = np.ones((10, 10, 10), dtype=bool)
        labels = np.zeros_like(roi, dtype=np.int32)
        labels[3:7, 3:7, 3:7] = 1
        stats = domain_statistics(labels, roi, (2.0, 2.0, 2.0))
        self.assertEqual(stats["shape_domain_cell_counts"].tolist(), [64.0])
        self.assertGreaterEqual(stats["domain_boundary_excluded_count"], 1)

    def test_common_intersection_erodes_one_cell_and_fixed_slices(self):
        shape = (9, 11, 21)
        centroids = np.zeros((np.prod(shape), 3), dtype=np.float64)
        x = (np.indices(shape)[2] + 0.5) * 0.02
        centroids[:, 0] = x.reshape(-1)
        first = np.zeros(shape, dtype=bool)
        second = np.zeros(shape, dtype=bool)
        first[1:8, 1:10, 2:20] = True
        second[1:8, 1:10, 3:19] = True
        core = build_common_core((first, second), centroids, shape, (0.10, 0.40))
        self.assertTrue(np.any(core))
        self.assertFalse(np.any(core[0]))
        y_indices, x_indices = fixed_slice_indices(core, 5)
        self.assertEqual(y_indices.size, 5)
        self.assertEqual(x_indices.size, 5)


class EndpointSelectionTests(unittest.TestCase):
    def test_single_variable_near_matched_pair_is_ranked(self):
        first = {
            "case_key": "columnar",
            "power_W": 310.0,
            "velocity_mm_per_s": 800.0,
            "melt_depth_um": 70.0,
            "melt_width_um": 120.0,
            "through_thickness": False,
            "common_columnarity_chord_ratio": 3.0,
            "common_domain_vertical_elongation_median": 2.5,
        }
        second = {
            "case_key": "equiaxed",
            "power_W": 340.0,
            "velocity_mm_per_s": 800.0,
            "melt_depth_um": 74.0,
            "melt_width_um": 130.0,
            "through_thickness": False,
            "common_columnarity_chord_ratio": 1.4,
            "common_domain_vertical_elongation_median": 1.5,
        }
        edges = np.asarray([0.0, 2.0, 4.0, np.inf])
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "numpy/cases"
            folder.mkdir(parents=True)
            for key, pmf in (("columnar", [0.1, 0.2, 0.7]), ("equiaxed", [0.6, 0.3, 0.1])):
                arrays = {}
                for axis in "xyz":
                    arrays[f"common_chord_{axis}_edges_um"] = edges
                    arrays[f"common_chord_{axis}_count_pmf"] = np.asarray(pmf)
                    arrays[f"common_chord_{axis}_length_pmf"] = np.asarray(pmf)
                np.savez_compressed(folder / f"{key}.npz", **arrays)
            _, eligible = evaluate_candidate_pairs((first, second), temporary)
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0]["columnar_case"], "columnar")
        self.assertEqual(eligible[0]["equiaxed_case"], "equiaxed")


class ShardMergeTests(unittest.TestCase):
    def test_collect_requires_and_merges_every_manifest_case(self):
        cases = ((310.0, 800.0), (340.0, 800.0))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "reports/cases").mkdir(parents=True)
            (root / "numpy/cases").mkdir(parents=True)
            (root / "numpy/slices").mkdir(parents=True)
            write_json(
                root / "reports/grid_manifest.json",
                {
                    "main_bank_seed": MAIN_BANK_SEED,
                    "main_density_m3": MAIN_DENSITY_M3,
                    "cases": [
                        {"index": index, "power_W": power, "velocity_mm_per_s": velocity}
                        for index, (power, velocity) in enumerate(cases)
                    ],
                },
            )
            for power, velocity in cases:
                key = (
                    f"p{power:06.1f}_v{velocity:06.1f}_seed0_density1.500e14"
                )
                write_json(
                    root / f"reports/cases/{key}.json",
                    {"case_key": key, "finite": True, "status": "complete"},
                )
                np.savez_compressed(root / f"numpy/cases/{key}.npz", pmf=np.asarray([1.0]))
                np.savez_compressed(
                    root / f"numpy/slices/{key}.npz",
                    xz_argmax=np.zeros((5, 2, 3), dtype=np.uint8),
                    yz_argmax=np.zeros((5, 2, 2), dtype=np.uint8),
                )
            rows = collect_main_atlas(root)
            self.assertEqual(len(rows), 2)
            with np.load(root / "numpy/atlas_distributions.npz") as merged:
                self.assertEqual(len(merged.files), 2)


if __name__ == "__main__":
    unittest.main()
