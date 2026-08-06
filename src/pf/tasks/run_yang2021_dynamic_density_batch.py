"""Run a CRN-nested density batch for the dynamic-zeta Yang CET model."""
import argparse
import csv
import gc
import json
from pathlib import Path
import time

import jax

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.independent_zeta.overlapping_compact import (
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
)
from src.pf.tasks.postprocess_yang2021_radius12_operational_cet import (
    write_rerun_operational_artifacts,
)
from src.pf.tasks.run_independent_cet_probes import CHUNK, N_STEPS
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    _exact_problem,
    _radius12_sphere,
    _run_population,
    _summarize_population,
)
from src.pf.tasks.run_yang2021_radius12_overlapping_population import (
    _bank_report,
    _make_overlap_d2_stepper,
)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _density_slug(density):
    return f"{density:.4e}".replace("+", "").replace(".", "p")


def _run_density(density, run_dir):
    reports_dir = run_dir / "reports"
    numpy_dir = run_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=False)
    numpy_dir.mkdir(parents=True, exist_ok=False)
    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=density,
        sphere_config=sphere,
    )
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
    bank = build_overlap_permitting_bank(
        problem["config"],
        sphere,
        problem["initial_orientation_indices"],
        density,
        seed=0,
    )
    problem["bank"] = bank
    problem["sphere_config"] = sphere
    stencil = build_overlap_permitting_stencil(problem["config"], bank, sphere)
    bank_report = _bank_report(problem, stencil, requested_density_m3=density)
    (reports_dir / "population_bank.json").write_text(
        json.dumps(bank_report, indent=2) + "\n", encoding="utf-8"
    )
    started = time.perf_counter()
    result, run_stencil = _run_population(
        problem,
        sphere,
        parameters,
        zeta_parameters,
        stepper_factory=_make_overlap_d2_stepper,
    )
    population = _summarize_population(
        problem, result, run_stencil, reports_dir, numpy_dir
    )
    operational = write_rerun_operational_artifacts(
        problem, result, run_stencil, reports_dir, numpy_dir
    )
    report = {
        "task": "dynamic-zeta Yang CET nucleation-density point",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "only_swept_parameter": "proposal_density_m3",
        "proposal_density_m3": float(density),
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": float(zeta_parameters.L_p),
            "zeta_phase_center_K": 1609.0,
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "q_write_max": float(sphere._replace(q_write_max=0.9).q_write_max),
            "ac_substeps": int(sphere.ac_substeps),
            "bank_seed": 0,
            "n_steps": N_STEPS,
        },
        "bank": bank_report,
        "population": population,
        "operational_cet": operational,
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    topology = operational["operational_topology"]
    return {
        "proposal_density_m3": float(density),
        "bank_site_count": int(bank.accepted_count),
        "implanted_site_count": int(population["implanted_site_count"]),
        "captured_site_count": int(population["captured_site_count"]),
        "equiaxed_track_fraction": float(population["equiaxed_track_fraction"]),
        "maximum_equiaxed_share": float(topology["maximum_equiaxed_share"]),
        "maximum_equiaxed_y_span_fraction": float(
            topology["maximum_equiaxed_y_span_fraction"]
        ),
        "minimum_columnar_z_reach_fraction": float(
            topology["minimum_columnar_z_reach_fraction"]
        ),
        "maximum_passing_band_um": float(topology["maximum_passing_band_um"]),
        "operational_cet": bool(operational["operational_success"]),
        "baseline_shifted": bool(operational["baseline_shifted"]),
        "finite": bool(population["finite"]),
        "run_dir": str(run_dir),
    }


def run(out_dir, densities):
    out_dir = Path(out_dir)
    live_log = out_dir / "logs" / "run.log"
    if out_dir.exists():
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    runs_dir = out_dir / "runs"
    reports_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, density in enumerate(densities, start=1):
        density = float(density)
        run_dir = runs_dir / f"{index:02d}_density_{_density_slug(density)}"
        row = _run_density(density, run_dir)
        rows.append(row)
        print(json.dumps({"density_result": row}), flush=True)
        jax.clear_caches()
        gc.collect()
    _write_csv(reports_dir / "batch_results.csv", rows)
    report = {
        "task": "dynamic-zeta Yang CET nucleation-density batch",
        "complete": True,
        "density_values_m3": [float(value) for value in densities],
        "same_seed_nested_crn": True,
        "rows": rows,
    }
    (reports_dir / "batch_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"batch_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--densities", nargs="+", type=float, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.densities)


if __name__ == "__main__":
    main()
