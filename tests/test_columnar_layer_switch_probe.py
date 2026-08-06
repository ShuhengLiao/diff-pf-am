import unittest

import jax.numpy as jnp
import numpy as np

from experimental_code.ss316l_columnar_layer_switch_probe.core import (
    AMBIGUOUS_ORIGIN,
    INITIAL_GRAIN,
    NUCLEATED_GRAIN,
    OUTSIDE_REMELT,
    UNRESOLVED_FINAL,
    _spanning_component_3d,
    fixed_true_indices,
    origin_classification,
    pair_rows,
    top_xy_slice_indices,
)
from experimental_code.ss316l_hunt_nucleation_compare.core import (
    poisson_site_increment,
    screen_poisson_history,
)
from src.pf.ss316l_design.parameters import PARENT_DENSITY_M3
from src.pf.ss316l_design.problem import build_grid_case


class ColumnarLayerSwitchProbeTests(unittest.TestCase):
    def test_top_xy_slices_use_five_fixed_depths(self):
        indices, depths = top_xy_slice_indices(50, 2.0)
        np.testing.assert_array_equal(indices, np.asarray([49, 47, 45, 43, 41]))
        np.testing.assert_allclose(depths, np.asarray([1, 5, 9, 13, 17]))

    def test_fixed_xz_slices_stay_inside_remelted_width(self):
        mask = np.zeros(20, dtype=bool)
        mask[4:16] = True
        indices = fixed_true_indices(mask, 5)
        self.assertEqual(indices.size, 5)
        self.assertTrue(np.all(mask[indices]))
        self.assertGreater(indices[0], 3)
        self.assertLess(indices[-1], 16)

    def test_origin_classification_separates_all_states(self):
        result = {
            "owner": np.asarray([1, 5, 0, 2, 2]),
            "ambiguous": np.asarray([False, False, True, False, False]),
            "ever_liquid": np.asarray([False, True, True, True, True]),
            "final_q": np.asarray([1.0, 1.0, 1.0, 0.1, 1.0]),
            "maximum_initial_owner": 3,
        }
        origin, _, _, _ = origin_classification(result, (1, 1, 5))
        np.testing.assert_array_equal(
            origin.reshape(-1),
            np.asarray(
                [
                    OUTSIDE_REMELT,
                    NUCLEATED_GRAIN,
                    AMBIGUOUS_ORIGIN,
                    UNRESOLVED_FINAL,
                    INITIAL_GRAIN,
                ]
            ),
        )

    def test_propagated_origin_bits_override_owner_number(self):
        result = {
            "owner": np.asarray([9, 1, 0]),
            "ambiguous": np.asarray([True, True, True]),
            "ever_liquid": np.asarray([True, True, True]),
            "final_q": np.asarray([1.0, 1.0, 1.0]),
            "maximum_initial_owner": 3,
            "origin_bits": np.asarray([1, 2, 3], dtype=np.uint8),
        }
        origin, _, _, _ = origin_classification(result, (1, 1, 3))
        np.testing.assert_array_equal(
            origin.reshape(-1),
            np.asarray([INITIAL_GRAIN, NUCLEATED_GRAIN, AMBIGUOUS_ORIGIN]),
        )

    def test_isolated_nuclei_do_not_make_continuous_upper_region(self):
        target = np.zeros((5, 8, 16), dtype=bool)
        target[4, 1, 1] = True
        target[4, 6, 14] = True
        top = np.zeros_like(target)
        top[4] = True
        result = _spanning_component_3d(
            target,
            top,
            (2.0, 2.0, 20.0),
            minimum_x_span_um=240.0,
            minimum_y_fraction=0.5,
            roi_width_um=16.0,
        )
        self.assertFalse(result["found"])

    def test_connected_upper_region_is_detected(self):
        target = np.zeros((5, 8, 16), dtype=bool)
        target[4, 1:7, 1:15] = True
        top = np.zeros_like(target)
        top[4] = True
        result = _spanning_component_3d(
            target,
            top,
            (2.0, 2.0, 20.0),
            minimum_x_span_um=240.0,
            minimum_y_fraction=0.5,
            roi_width_um=16.0,
        )
        self.assertTrue(result["found"])

    def test_thin_upper_grain_is_not_a_continuous_layer(self):
        target = np.zeros((8, 8, 16), dtype=bool)
        target[:, 3, 2:15] = True
        top = np.zeros_like(target)
        top[-1] = True
        result = _spanning_component_3d(
            target,
            top,
            (2.0, 2.0, 20.0),
            minimum_x_span_um=240.0,
            minimum_y_fraction=0.5,
            roi_width_um=16.0,
        )
        self.assertFalse(result["found"])

    def test_same_seed_reuses_same_random_candidate_bank(self):
        first = build_grid_case(
            220.0, 1000.0, 0, PARENT_DENSITY_M3, grid="reduced"
        )
        second = build_grid_case(
            370.0, 600.0, 0, PARENT_DENSITY_M3, grid="reduced"
        )
        np.testing.assert_array_equal(
            np.asarray(first["bank"].site_linear_indices),
            np.asarray(second["bank"].site_linear_indices),
        )
        np.testing.assert_array_equal(
            np.asarray(first["bank"].threshold_uniform),
            np.asarray(second["bank"].threshold_uniform),
        )
        np.testing.assert_array_equal(
            np.asarray(first["bank"].orientations),
            np.asarray(second["bank"].orientations),
        )

    def test_barrier_delays_poisson_increment(self):
        temperature = jnp.asarray([1700.0])
        low_barrier = np.asarray(
            poisson_site_increment(
                temperature, 1.0, 1.5e14, barrier_scale=0.5
            )
        )
        high_barrier = np.asarray(
            poisson_site_increment(
                temperature, 1.0, 1.5e14, barrier_scale=2.0
            )
        )
        self.assertTrue(np.all(high_barrier < low_barrier))

    def test_cooling_rate_factor_is_monotone(self):
        temperature = jnp.asarray([1700.0])
        slow = np.asarray(
            poisson_site_increment(
                temperature,
                1.0,
                1.5e14,
                cooling_rate_K_per_s=jnp.asarray([1.0e6]),
                cooling_rate_power=1.0,
            )
        )
        fast = np.asarray(
            poisson_site_increment(
                temperature,
                1.0,
                1.5e14,
                cooling_rate_K_per_s=jnp.asarray([3.0e6]),
                cooling_rate_power=1.0,
            )
        )
        np.testing.assert_allclose(fast, 3.0 * slow, rtol=1e-6)

    def test_fast_poisson_crossing_matches_direct_boolean_search(self):
        temperature = np.full((6, 3), 1700.0)
        q = np.zeros_like(temperature)
        uniforms = np.asarray([0.01, 0.5, 0.99])
        cumulative = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.2],
                [0.2, 0.1, 0.4],
                [0.4, 0.2, 0.6],
                [0.8, 0.4, 0.8],
                [1.6, 0.8, 1.0],
            ]
        )
        result = screen_poisson_history(
            temperature,
            q,
            uniforms,
            rate_scale=2.0,
            candidate_density_m3=1.5e14,
            q_candidate_max=0.1,
            structure="liquid_cooling",
            unit_cumulative=cumulative,
        )
        thresholds = -np.log1p(-uniforms)
        crossed = cumulative * 2.0 >= thresholds[None, :]
        expected = np.where(
            np.any(crossed, axis=0), np.argmax(crossed, axis=0), -1
        )
        np.testing.assert_array_equal(result["event_step"], expected)

    def test_pair_filter_requires_one_process_variable_and_melt_match(self):
        common = {
            "nucleation_key": "same",
            "bank_seed": 0,
            "melt_depth_um": 70.0,
            "melt_width_um": 120.0,
            "through_thickness": False,
        }
        rows = [
            {
                **common,
                "case_key": "columnar",
                "automatic_mode": "columnar_candidate",
                "power_W": 310.0,
                "velocity_mm_per_s": 800.0,
            },
            {
                **common,
                "case_key": "layered",
                "automatic_mode": "layered_candidate",
                "power_W": 340.0,
                "velocity_mm_per_s": 800.0,
                "melt_depth_um": 76.0,
                "melt_width_um": 131.0,
            },
        ]
        pairs = pair_rows(rows)
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["strict_candidate"])


if __name__ == "__main__":
    unittest.main()
