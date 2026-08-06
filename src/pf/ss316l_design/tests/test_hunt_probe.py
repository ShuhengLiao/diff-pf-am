import unittest
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.ss316l_design.hunt_probe import (
    classify_volume_history,
    select_probe_sites,
    summarize_selected_run,
    threshold_uniform_for_undercooling,
)


class HuntProbeTests(unittest.TestCase):
    def test_uniform_maps_to_requested_truncated_gaussian_value(self):
        uniform = threshold_uniform_for_undercooling(12.0, 12.0, 6.0)
        value = truncated_gaussian_undercooling(
            jnp.asarray((uniform,), dtype=jnp.float32), 12.0, 6.0
        )
        self.assertAlmostEqual(float(np.asarray(value)[0]), 12.0, places=4)

    def test_fate_classification_separates_shrink_and_growth(self):
        steps = np.asarray((50, 100, 150, 200, 250), dtype=np.int32)
        shrunk = classify_volume_history(
            steps,
            np.asarray((0, 12, 7, 3, 2)),
            80,
            12,
            2,
        )
        grew = classify_volume_history(
            steps,
            np.asarray((0, 12, 20, 28, 30)),
            80,
            12,
            30,
        )
        self.assertEqual(shrunk["fate"], "shrunk")
        self.assertEqual(grew["fate"], "grew")

    def test_selection_uses_clock_groups_without_outcomes(self):
        count = 60
        rows = []
        for site_id in range(count):
            free = site_id + 1
            rows.append(
                {
                    "site_id": site_id,
                    "linear_index": site_id,
                    "x_mm": 0.2,
                    "y_mm": 0.002 * (site_id % 10),
                    "z_mm": 0.002 * (site_id // 10),
                    "event_step": 100,
                    "q01_step": 100 + free,
                    "q05_step": 150 + free,
                    "free_steps_q01": free,
                    "free_steps_q05": 50 + free,
                    "undercooling_exposure_K_s": free * 1.0e-6,
                    "support_q_at_event": 0.0,
                    "event_G_K_per_m": 1.0,
                    "event_R_m_per_s": 1.0,
                    "event_G_over_R_K_s_per_m2": 1.0,
                    "captured": False,
                }
            )
        stencil = SimpleNamespace(
            target_cell_indices=np.arange(count, dtype=np.int32)[:, None],
            target_valid=np.ones((count, 1), dtype=bool),
        )
        case = {
            "stencil": stencil,
            "initial_orientation_indices": np.zeros((count,), dtype=np.int32),
            "config": SimpleNamespace(num_orientations=20),
            "sphere_config": SimpleNamespace(q_write_max=0.1),
            "n_steps": 1000,
        }
        selected = select_probe_sites(
            case,
            rows,
            sites_per_group=4,
            minimum_separation_um=0.0,
        )
        self.assertEqual(len(selected), 12)
        self.assertEqual(
            {row["competition_group"] for row in selected},
            {"short", "middle", "long"},
        )
        self.assertTrue(all(row["probe_orientation"] != 0 for row in selected))
        short = [row["free_steps_q01"] for row in selected if row["competition_group"] == "short"]
        long = [row["free_steps_q01"] for row in selected if row["competition_group"] == "long"]
        self.assertLess(max(short), min(long))

    def test_sparse_pattern_is_separate_from_confirmation_gate(self):
        selection = []
        counts = []
        for probe_id, group in enumerate(("short",) * 4 + ("middle",) * 4 + ("long",) * 4):
            selection.append(
                {
                    "probe_id": probe_id,
                    "site_id": probe_id,
                    "competition_group": group,
                    "free_steps_q01": probe_id + 1,
                }
            )
            if group == "short":
                counts.append((10, 2))
            elif group == "long":
                counts.append((10, 40))
            else:
                counts.append((10, 15))
        result = {
            "sample_steps": np.asarray((50, 100), dtype=np.int32),
            "owner_counts": np.asarray([[value[0] for value in counts], [value[1] for value in counts]]),
            "event_step": np.full((12,), 25, dtype=np.int32),
            "initial_owner_cells": np.asarray([value[0] for value in counts]),
            "final_owner_cells": np.asarray([value[1] for value in counts]),
            "implanted": np.ones((12,), dtype=bool),
            "written_support_cells": np.full((12,), 10, dtype=np.int32),
        }
        summary = summarize_selected_run(selection, result)["summary"]
        self.assertTrue(summary["sparse_pattern_pass"])
        self.assertFalse(summary["capability_pass"])


if __name__ == "__main__":
    unittest.main()
