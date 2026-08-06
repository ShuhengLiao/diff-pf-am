"""Build and inspect the seed-0 radius-12 population bank without evolving it."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    _bank_diagnostics,
    _exact_problem,
    _radius12_sphere,
)


ZETA_SOLID_MIN = 0.99
REQUIRED_SITE_COUNT = 2


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_sites(extended_report):
    rows = []
    for site in extended_report["sites"]:
        observations = sorted(
            site["observations"], key=lambda row: row["relative_step"]
        )
        solid_index = next(
            (
                index
                for index, row in enumerate(observations)
                if row["support_zeta_mean"] >= ZETA_SOLID_MIN
            ),
            None,
        )
        if solid_index is None:
            rows.append(
                {
                    "site_panel_index": site["site_panel_index"],
                    "clearance_class": site["clearance_class"],
                    "initial_descendant_cell_count": site[
                        "initial_descendant_cell_count"
                    ],
                    "first_zeta_0p99_relative_step": None,
                    "first_zeta_0p99_mean": None,
                    "first_zeta_0p99_descendant_cell_count": None,
                    "next_observation_relative_step": None,
                    "next_observation_descendant_cell_count": None,
                    "not_smaller_than_initial": False,
                    "kept_growing_at_next_observation": False,
                    "pass": False,
                }
            )
            continue
        solid = observations[solid_index]
        following = (
            observations[solid_index + 1]
            if solid_index + 1 < len(observations)
            else None
        )
        initial_count = int(site["initial_descendant_cell_count"])
        solid_count = int(solid["descendant_visible_cell_count"])
        not_smaller = solid_count >= initial_count
        kept_growing = bool(
            following is not None
            and int(following["descendant_visible_cell_count"]) >= solid_count
        )
        rows.append(
            {
                "site_panel_index": site["site_panel_index"],
                "clearance_class": site["clearance_class"],
                "initial_descendant_cell_count": initial_count,
                "first_zeta_0p99_relative_step": int(solid["relative_step"]),
                "first_zeta_0p99_mean": float(solid["support_zeta_mean"]),
                "first_zeta_0p99_descendant_cell_count": solid_count,
                "next_observation_relative_step": (
                    int(following["relative_step"]) if following else None
                ),
                "next_observation_descendant_cell_count": (
                    int(following["descendant_visible_cell_count"])
                    if following
                    else None
                ),
                "not_smaller_than_initial": not_smaller,
                "kept_growing_at_next_observation": kept_growing,
                "pass": bool(not_smaller and kept_growing),
            }
        )
    passing_count = int(sum(row["pass"] for row in rows))
    return {
        "description": (
            "At the first saved observation where the mean zeta in the "
            "implanted support is at least 0.99, the connected descendant "
            "volume must be no smaller than immediately after implantation; "
            "it must also not decrease at the next saved observation."
        ),
        "zeta_threshold": ZETA_SOLID_MIN,
        "passing_site_count": passing_count,
        "required_site_count": REQUIRED_SITE_COUNT,
        "pass": bool(passing_count >= REQUIRED_SITE_COUNT),
        "sites": rows,
    }


def _accepted_site_rows(problem, stencil):
    bank = problem["bank"]
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing_zyx_um = np.asarray(
        [1000.0 * float(value) for value in problem["config"].spacing[::-1]]
    )
    indices = np.asarray(bank.site_linear_indices, dtype=np.int64)
    coordinates = np.stack(np.unravel_index(indices, shape), axis=1)
    physical = coordinates * spacing_zyx_um
    if len(physical) > 1:
        distances = np.sqrt(
            np.sum(
                (physical[:, None, :] - physical[None, :, :]) ** 2,
                axis=2,
            )
        )
        np.fill_diagonal(distances, np.inf)
        nearest = np.min(distances, axis=1)
    else:
        nearest = np.full((len(physical),), np.nan)
    targets = np.asarray(stencil.target_cell_indices)[: stencil.num_sites]
    valid = np.asarray(stencil.target_valid)[: stencil.num_sites]
    rows = []
    for site_id in range(stencil.num_sites):
        rows.append(
            {
                "accepted_site_id": site_id,
                "linear_index": int(indices[site_id]),
                "z_index": int(coordinates[site_id, 0]),
                "y_index": int(coordinates[site_id, 1]),
                "x_index": int(coordinates[site_id, 2]),
                "orientation": int(np.asarray(bank.orientations)[site_id]),
                "threshold_uniform": float(
                    np.asarray(bank.threshold_uniform)[site_id]
                ),
                "nearest_center_distance_um": float(nearest[site_id]),
                "support_cell_count": int(np.count_nonzero(valid[site_id])),
                "first_support_linear_index": int(
                    targets[site_id][valid[site_id]][0]
                ),
            }
        )
    return rows


def run(extended_report_path, out_dir):
    extended_report_path = Path(extended_report_path)
    out_dir = Path(out_dir)
    if out_dir.exists():
        live_log = out_dir / "logs" / "run.log"
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    extended_report = json.loads(extended_report_path.read_text())
    if not extended_report["complete"]:
        raise RuntimeError("extended observation is incomplete")
    if extended_report["population_executed"]:
        raise RuntimeError("extended observation unexpectedly ran a population")
    site_check = _evaluate_sites(extended_report)
    _write_csv(reports_dir / "site_solidification_check.csv", site_check["sites"])
    if not site_check["pass"]:
        raise RuntimeError("fewer than two sites passed after local solidification")

    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    problem, _, _, coefficients = _exact_problem(problem)
    bank = problem["bank"]
    bank_report = _bank_diagnostics(problem, sphere)
    stencil = build_compact_sphere_stencil(
        problem["config"], bank, sphere
    )
    targets = np.asarray(stencil.target_cell_indices)[: stencil.num_sites]
    valid = np.asarray(stencil.target_valid)[: stencil.num_sites]
    occupied = targets[valid]
    unique, multiplicity = np.unique(occupied, return_counts=True)
    del unique
    discrete_overlap_cell_count = int(np.count_nonzero(multiplicity > 1))
    accepted_rows = _accepted_site_rows(problem, stencil)
    _write_csv(reports_dir / "accepted_sites.csv", accepted_rows)

    proposal_count = int(bank.proposal_count)
    accepted_count = int(bank.accepted_count)
    bank_report.update(
        {
            "expected_unfiltered_site_count_from_requested_density": float(
                PROPOSAL_DENSITY_M3
                * problem["cell_volume_m3"]
                * np.prod(problem["config"].grid_shape)
            ),
            "hard_core_rejected_site_count": proposal_count - accepted_count,
            "accepted_fraction_of_boundary_safe_proposals": float(
                accepted_count / max(proposal_count, 1)
            ),
            "stencil_site_count": int(stencil.num_sites),
            "support_cells_per_site": (
                int(np.count_nonzero(valid[0])) if stencil.num_sites else 0
            ),
            "total_discrete_support_cell_assignments": int(occupied.size),
            "discrete_overlap_cell_count": discrete_overlap_cell_count,
            "discrete_nonoverlap_pass": bool(discrete_overlap_cell_count == 0),
        }
    )
    report = {
        "task": "radius-12 population-bank density and overlap inspection",
        "complete": True,
        "population_evolution_executed": False,
        "source_extended_report": str(extended_report_path),
        "site_check": site_check,
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": extended_report["fixed_parameters"]["zeta_L_p"],
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "ac_substeps": int(sphere.ac_substeps),
            "bank_seed": 0,
            "requested_proposal_density_m3": PROPOSAL_DENSITY_M3,
        },
        "bank": bank_report,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended-report", required=True)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.extended_report, arguments.out_dir)


if __name__ == "__main__":
    main()
