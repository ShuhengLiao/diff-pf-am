"""Run every code-effective density to one identical fixed final time."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.ss316l_design.parameters import (
    DENSITY_GRID_M3,
    DT_S,
    FROZEN_RADIUS_UM,
    GAUSSIAN_FIXED,
    LASER_POWER_W,
    LIQUIDUS_TEMPERATURE_K,
    N_STEPS,
    SCAN_VELOCITY_MM_PER_S,
    SIM_TO_REAL_CODE_EFFECTIVE,
)
from src.pf.ss316l_design.problem import build_phase1_case
from src.pf.ss316l_design.simulate import run_lineage_case


CODE_DENSITIES_M3 = (0.0, *DENSITY_GRID_M3)


def _density_label(density_m3):
    if float(density_m3) == 0.0:
        return "no_nucleation"
    return f"density_{float(density_m3):.3e}".replace("+", "")


def fixed_time_metrics(result):
    """Summarize thermal and phase-field closure at the fixed final step."""
    report = result["report"]
    shape = tuple(int(value) for value in report["grid_shape_zyx"])
    ever_liquid = np.asarray(result["ever_liquid"], dtype=bool).reshape(shape)
    final_solid = np.asarray(result["final_solid"], dtype=bool).reshape(shape)
    q = np.asarray(result["q"], dtype=float).reshape(shape)
    temperature = np.asarray(result["temperature"], dtype=float).reshape(shape)
    unresolved = ever_liquid & ~final_solid
    hot = ever_liquid & (temperature >= LIQUIDUS_TEMPERATURE_K)
    low_q = ever_liquid & (q < 0.5)
    y_index = shape[1] // 2
    center_ever = ever_liquid[:, y_index, :]
    center_unresolved = unresolved[:, y_index, :]
    unresolved_q = q[unresolved]
    return {
        "parameter_name": report["parameter_name"],
        "kinetic_scale": float(report.get("kinetic_scale", 1.0)),
        "density_m3": float(report["density_m3"]),
        "accepted_site_count": int(report["lifecycle"]["site_count"]),
        "raw_event_count": int(report["lifecycle"]["raw_event_count"]),
        "implanted_count": int(report["lifecycle"]["implanted_count"]),
        "survived_count": int(report["lifecycle"]["survived_count"]),
        "actual_steps": int(report["resolidification"]["actual_steps"]),
        "actual_time_s": float(report["resolidification"]["actual_time_s"]),
        "maximum_temperature_K": float(np.max(temperature)),
        "ever_liquid_cells": int(np.count_nonzero(ever_liquid)),
        "final_solid_cells_in_remelt": int(
            np.count_nonzero(final_solid & ever_liquid)
        ),
        "unresolved_cells_in_remelt": int(np.count_nonzero(unresolved)),
        "unresolved_fraction_in_remelt": float(
            np.count_nonzero(unresolved) / max(np.count_nonzero(ever_liquid), 1)
        ),
        "hot_cells_above_liquidus": int(np.count_nonzero(hot)),
        "low_q_cells_in_remelt": int(np.count_nonzero(low_q)),
        "minimum_q_in_unresolved": (
            float(np.min(unresolved_q)) if unresolved_q.size else None
        ),
        "maximum_q_in_unresolved": (
            float(np.max(unresolved_q)) if unresolved_q.size else None
        ),
        "center_y_index": int(y_index),
        "center_y_um": float(
            (y_index + 0.5) * report["spacing_zyx_um"][1]
        ),
        "center_section_remelt_cells": int(np.count_nonzero(center_ever)),
        "center_section_unresolved_cells": int(
            np.count_nonzero(center_unresolved)
        ),
        "center_section_unresolved_fraction": float(
            np.count_nonzero(center_unresolved)
            / max(np.count_nonzero(center_ever), 1)
        ),
        "finite": bool(report["finite"]),
        "elapsed_seconds": float(report["elapsed_seconds"]),
    }


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def run(output_dir, grid, n_steps, resume, kinetic_scale=None):
    output_dir = Path(output_dir)
    kinetic_scale = (
        float(GAUSSIAN_FIXED["kinetic_scale"])
        if kinetic_scale is None
        else float(kinetic_scale)
    )
    if kinetic_scale <= 0.0:
        raise ValueError("kinetic_scale must be positive")
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows_path = reports_dir / "fixed_time_rows.json"
    rows = (
        json.loads(rows_path.read_text(encoding="utf-8"))
        if resume and rows_path.exists()
        else []
    )
    completed = {float(row["density_m3"]) for row in rows}
    for density_m3 in CODE_DENSITIES_M3:
        if float(density_m3) in completed:
            print(
                json.dumps(
                    {
                        "stage": "fixed_time_case",
                        "status": "reused",
                        "density_m3": density_m3,
                    }
                ),
                flush=True,
            )
            continue
        print(
            json.dumps(
                {
                    "stage": "fixed_time_case",
                    "status": "started",
                    "density_m3": density_m3,
                    "n_steps": int(n_steps),
                }
            ),
            flush=True,
        )
        case = build_phase1_case(
            SIM_TO_REAL_CODE_EFFECTIVE,
            density_m3,
            FROZEN_RADIUS_UM,
            grid=grid,
        )
        case["parameters"] = case["parameters"]._replace(
            kinetic_scale=kinetic_scale
        )
        case_dir = output_dir / "cases" / _density_label(density_m3)
        result = run_lineage_case(
            case,
            case_dir,
            n_steps=int(n_steps),
            resolidification_gate=False,
        )
        result["report"]["kinetic_scale"] = kinetic_scale
        row = fixed_time_metrics(result)
        if row["actual_steps"] != int(n_steps):
            raise RuntimeError("fixed-time case stopped before the requested step")
        rows.append(row)
        rows.sort(key=lambda value: float(value["density_m3"]))
        _write_json(rows_path, rows)
        _write_csv(reports_dir / "fixed_time_rows.csv", rows)
        print(
            json.dumps(
                {
                    "stage": "fixed_time_case",
                    "status": "completed",
                    "density_m3": density_m3,
                    "unresolved_fraction": row[
                        "unresolved_fraction_in_remelt"
                    ],
                }
            ),
            flush=True,
        )
    report = {
        "complete": len(rows) == len(CODE_DENSITIES_M3),
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "grid": grid,
        "power_W": LASER_POWER_W,
        "scan_velocity_mm_per_s": SCAN_VELOCITY_MM_PER_S,
        "radius_um": FROZEN_RADIUS_UM,
        "kinetic_scale": kinetic_scale,
        "requested_steps": int(n_steps),
        "requested_time_s": float(n_steps * DT_S),
        "early_stopping": False,
        "densities_m3": list(CODE_DENSITIES_M3),
        "all_cases_reached_requested_time": all(
            int(row["actual_steps"]) == int(n_steps) for row in rows
        ),
        "all_cells_below_liquidus": all(
            int(row["hot_cells_above_liquidus"]) == 0 for row in rows
        ),
        "white_region_disappeared": all(
            int(row["unresolved_cells_in_remelt"]) == 0 for row in rows
        ),
        "case_count": len(rows),
    }
    _write_json(reports_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", choices=("reduced", "full"), default="full")
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--kinetic-scale", type=float, default=None)
    arguments = parser.parse_args()
    print(
        json.dumps(
            run(
                arguments.output_dir,
                arguments.grid,
                arguments.n_steps,
                arguments.resume,
                arguments.kinetic_scale,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
