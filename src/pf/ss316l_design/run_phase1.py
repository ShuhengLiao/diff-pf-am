"""Run the complete SS316L Gaussian-CET phase-one contract."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from src.pf.ss316l_design.gradients import (
    full_gradient_gate,
    reduced_gradient_gate,
)
from src.pf.ss316l_design.metrics import select_radius
from src.pf.ss316l_design.parameters import (
    DENSITY_GRID_M3,
    FROZEN_RADIUS_UM,
    LASER_POWER_W,
    PAPER_RECONSTRUCTED_AK075,
    PARAMETER_NAMES,
    PARENT_DENSITY_M3,
    RADIUS_GRID_UM,
    SCAN_VELOCITY_MM_PER_S,
    SIM_TO_REAL_CODE_EFFECTIVE,
    THERMAL_SELECTION,
    parameter_set,
)
from src.pf.ss316l_design.problem import build_phase1_case
from src.pf.ss316l_design.simulate import (
    case_with_bank,
    radius_site_rows,
    run_lineage_case,
    select_clearance_sites,
    subset_bank,
)
from src.pf.ss316l_design.vtk import export_vtk_series


FRAME_STRIDE = 700


def _progress(stage, status, **values):
    print(
        json.dumps({"stage": stage, "status": status, **values}),
        flush=True,
    )


def _write_csv(path, rows):
    if not rows:
        return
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


def _load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _case_label_density(density):
    return f"density_{float(density):.3e}".replace("+", "")


def _parameter_records():
    rows = []
    full = {}
    for name in PARAMETER_NAMES:
        values = parameter_set(name)
        full[name] = values
        effective = values["effective_ac"]
        rows.append(
            {
                "parameter_name": name,
                "m_g_J_per_mm3": effective["m_g_J_per_mm3"],
                "kappa_g_J_per_mm": effective["kappa_g_J_per_mm"],
                "L0_mm3_per_J_s": effective["L0_mm3_per_J_s"],
                "Qg_J_per_mol": effective["Qg_J_per_mol"],
                "gas_const_J_per_mol_K": effective["gas_const_J_per_mol_K"],
                "kinetic_scale": values["gaussian"]["kinetic_scale"],
                "anisotropy_epsilon": values["gaussian"]["anisotropy_epsilon"],
            }
        )
    return full, rows


def _prepare_output(output_dir, resume):
    output_dir = Path(output_dir)
    if output_dir.exists() and not resume:
        allowed = output_dir / "logs" / "run.log"
        existing = [
            path
            for path in output_dir.rglob("*")
            if path.is_file() and path != allowed
        ]
        if existing:
            raise FileExistsError(
                f"refusing to overwrite nonempty output directory {output_dir}"
            )
    for folder in ("logs", "reports", "figures"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_smoke(output_dir):
    stage = output_dir / "00_smoke" / "01_reduced_event_chain"
    report_path = stage / "reports" / "report.json"
    if report_path.exists():
        _progress("smoke", "reused")
        return _load_json(report_path)
    _progress("smoke", "started")
    case = build_phase1_case(
        SIM_TO_REAL_CODE_EFFECTIVE,
        DENSITY_GRID_M3[0],
        RADIUS_GRID_UM[0],
        grid="reduced",
    )
    result = run_lineage_case(case, stage, n_steps=4)
    if not result["report"]["finite"]:
        raise RuntimeError("reduced smoke produced non-finite eta")
    _progress("smoke", "completed")
    return result["report"]


def _run_controls(output_dir):
    reports = {}
    for name in PARAMETER_NAMES:
        stage = output_dir / "01_controls" / name
        report_path = stage / "reports" / "report.json"
        if report_path.exists():
            reports[name] = _load_json(report_path)
            _progress("control", "reused", parameter_name=name)
            continue
        _progress("control", "started", parameter_name=name)
        case = build_phase1_case(name, 0.0, RADIUS_GRID_UM[-1], grid="full")
        reports[name] = run_lineage_case(case, stage)["report"]
        _progress("control", "completed", parameter_name=name)
    return reports


def _selected_site_contract(output_dir, parent_case):
    path = output_dir / "02_radius_gate" / "reports" / "selected_sites.json"
    saved = _load_json(path)
    if saved is None:
        _progress("clearance_site_selection", "started")
        selected, candidates, selected_bank = select_clearance_sites(parent_case)
        saved = {
            "selection_before_survival": True,
            "clearance_definition": (
                "q_write_max minus maximum support q at the first hard event "
                "in the no-implantation code-effective control"
            ),
            "selected_sites": selected,
            "candidate_count": len(candidates),
        }
        _write_json(path, saved)
        _write_csv(
            output_dir / "02_radius_gate" / "reports" / "clearance_candidates.csv",
            candidates,
        )
        _progress(
            "clearance_site_selection",
            "completed",
            candidate_count=len(candidates),
        )
    else:
        selected = saved["selected_sites"]
        selected_bank = subset_bank(
            parent_case["bank"], [int(row["site_id"]) for row in selected]
        )
    return selected, selected_bank


def _run_radius_gate(output_dir, selected_sites, selected_bank):
    cache_path = output_dir / "02_radius_gate" / "reports" / "radius_rows.json"
    rows = _load_json(cache_path, [])
    completed = {
        (row["parameter_name"], float(row["radius_um"])) for row in rows
    }
    for radius in RADIUS_GRID_UM:
        for name in PARAMETER_NAMES:
            key = (name, float(radius))
            if key in completed:
                continue
            _progress(
                "radius_gate",
                "started",
                parameter_name=name,
                radius_um=radius,
            )
            case = build_phase1_case(name, 0.0, radius, grid="full")
            case = case_with_bank(case, selected_bank)
            stage = (
                output_dir
                / "02_radius_gate"
                / f"radius_{radius:g}um"
                / name
            )
            result = run_lineage_case(
                case,
                stage,
                track_post_counts=True,
            )
            rows.extend(radius_site_rows(result, selected_sites))
            _progress(
                "radius_gate",
                "completed",
                parameter_name=name,
                radius_um=radius,
            )
            _write_json(cache_path, rows)
            _write_csv(
                output_dir / "02_radius_gate" / "reports" / "radius_rows.csv",
                rows,
            )
    selected_radius = select_radius(rows, PARAMETER_NAMES)
    _write_json(
        output_dir / "02_radius_gate" / "reports" / "selection.json",
        {
            "selected_radius_um": selected_radius,
            "minimum_passing_sites_per_parameter_set": 2,
            "radii_um": list(RADIUS_GRID_UM),
            "pass": selected_radius is not None,
        },
    )
    return selected_radius, rows


def _run_density_scans(output_dir, radius_um):
    cache_path = output_dir / "03_density_scans" / "reports" / "density_rows.json"
    rows = _load_json(cache_path, [])
    completed = {
        (row["parameter_name"], float(row["density_m3"])) for row in rows
    }
    for name in PARAMETER_NAMES:
        for density in DENSITY_GRID_M3:
            key = (name, float(density))
            if key in completed:
                continue
            _progress(
                "density_scan",
                "started",
                parameter_name=name,
                density_m3=density,
            )
            case = build_phase1_case(name, density, radius_um, grid="full")
            stage = (
                output_dir
                / "03_density_scans"
                / name
                / _case_label_density(density)
            )
            result = run_lineage_case(case, stage)
            report = result["report"]
            resolidification = report["resolidification"]
            qualified_cet = bool(
                report["cet"]["pass"] and resolidification["converged"]
            )
            rows.append(
                {
                    "parameter_name": name,
                    "density_m3": float(density),
                    "accepted_site_count": int(case["bank"].accepted_count),
                    "raw_event_count": report["lifecycle"]["raw_event_count"],
                    "implanted_count": report["lifecycle"]["implanted_count"],
                    "survived_count": report["lifecycle"]["survived_count"],
                    "preempted_count": report["lifecycle"]["preempted_count"],
                    "maximum_passing_band_um": report["cet"][
                        "maximum_passing_band_um"
                    ],
                    "raw_cet_pass": bool(report["cet"]["pass"]),
                    "resolidification_converged": bool(
                        resolidification["converged"]
                    ),
                    "resolidified_fraction": float(
                        resolidification["final_fraction"]
                    ),
                    "actual_steps": int(resolidification["actual_steps"]),
                    "actual_time_s": float(resolidification["actual_time_s"]),
                    "cet_pass": qualified_cet,
                    "finite": bool(report["finite"]),
                    "elapsed_seconds": report["elapsed_seconds"],
                }
            )
            _progress(
                "density_scan",
                "completed",
                parameter_name=name,
                density_m3=density,
                cet_pass=qualified_cet,
                resolidification_converged=bool(
                    resolidification["converged"]
                ),
            )
            _write_json(cache_path, rows)
            _write_csv(
                output_dir / "03_density_scans" / "reports" / "density_rows.csv",
                rows,
            )
    return rows


def _representative_density(rows, parameter_name):
    relevant = sorted(
        (row for row in rows if row["parameter_name"] == parameter_name),
        key=lambda row: float(row["density_m3"]),
    )
    passing = [row for row in relevant if row["cet_pass"]]
    return float((passing[0] if passing else relevant[-1])["density_m3"])


def _export_selected_series(output_dir, radius_um, density_rows):
    selected = {}
    for name in PARAMETER_NAMES:
        density = _representative_density(density_rows, name)
        stage = output_dir / "04_selected_series" / name
        vtk_dir = stage / "vtk"
        pvd = vtk_dir / f"{name}.pvd"
        if pvd.exists():
            selected[name] = {
                "density_m3": density,
                "pvd": str(pvd),
                "rerun": False,
            }
            continue
        _progress(
            "selected_series",
            "started",
            parameter_name=name,
            density_m3=density,
        )
        case = build_phase1_case(name, density, radius_um, grid="full")
        result = run_lineage_case(
            case,
            stage,
            frame_stride=FRAME_STRIDE,
        )
        pvd = export_vtk_series(
            case,
            result["frames"],
            result["report"]["maximum_initial_owner"],
            vtk_dir,
            name,
        )
        selected[name] = {
            "density_m3": density,
            "cet_pass": bool(result["report"]["cet"]["pass"]),
            "pvd": str(pvd),
            "rerun": True,
        }
        _progress("selected_series", "completed", parameter_name=name)
    _write_json(
        output_dir / "04_selected_series" / "reports" / "selected_cases.json",
        selected,
    )
    return selected


def _run_gradient_gates(output_dir, radius_um, density_rows):
    main_rows = [
        row
        for row in density_rows
        if row["parameter_name"] == SIM_TO_REAL_CODE_EFFECTIVE
        and row["cet_pass"]
    ]
    if not main_rows:
        return {
            "executed": False,
            "reason": "code-effective has no strict CET passing density",
            "pass": False,
        }
    density = min(float(row["density_m3"]) for row in main_rows)
    stage = output_dir / "05_gradient"
    reduced_case = build_phase1_case(
        SIM_TO_REAL_CODE_EFFECTIVE, density, radius_um, grid="reduced"
    )
    reduced = reduced_gradient_gate(reduced_case, stage)
    if not reduced["pass"]:
        return {
            "executed": True,
            "density_m3": density,
            "reduced": reduced,
            "full": None,
            "pass": False,
        }
    full_case = build_phase1_case(
        SIM_TO_REAL_CODE_EFFECTIVE, density, radius_um, grid="full"
    )
    full = full_gradient_gate(full_case, stage)
    return {
        "executed": True,
        "density_m3": density,
        "reduced": reduced,
        "full": full,
        "pass": bool(reduced["pass"] and full["pass"]),
    }


def run(output_dir, *, resume=False, smoke_only=False):
    output_dir = _prepare_output(output_dir, resume)
    full_parameters, parameter_rows = _parameter_records()
    _write_json(output_dir / "reports" / "parameters.json", full_parameters)
    _write_csv(output_dir / "reports" / "parameters.csv", parameter_rows)
    smoke = _run_smoke(output_dir)
    if smoke_only:
        report = {
            "phase": "SS316L Gaussian CET phase one",
            "smoke_only": True,
            "smoke": smoke,
            "complete": bool(smoke["finite"]),
        }
        _write_json(output_dir / "reports" / "report.json", report)
        return report

    controls = _run_controls(output_dir)
    selected_radius = FROZEN_RADIUS_UM
    _write_json(
        output_dir / "02_radius_gate" / "reports" / "selection.json",
        {
            "selected_radius_um": selected_radius,
            "selection": "explicit_user_freeze_after_code_effective_survival_probe",
            "paper_comparator_blocks_mainline": False,
            "radius_gate_executed": False,
        },
    )

    density_rows = _run_density_scans(output_dir, selected_radius)
    selected_series = _export_selected_series(
        output_dir, selected_radius, density_rows
    )
    gradients = _run_gradient_gates(
        output_dir, selected_radius, density_rows
    )
    main_passes = [
        row
        for row in density_rows
        if row["parameter_name"] == SIM_TO_REAL_CODE_EFFECTIVE
        and row["cet_pass"]
    ]
    paper_passes = [
        row
        for row in density_rows
        if row["parameter_name"] == PAPER_RECONSTRUCTED_AK075
        and row["cet_pass"]
    ]
    phase_success = bool(main_passes and gradients["pass"])
    report = {
        "phase": "SS316L Gaussian CET phase one",
        "complete": True,
        "phase_success": phase_success,
        "terminal_reason": (
            "success"
            if phase_success
            else (
                "frozen_code_effective_contract_unreachable"
                if not main_passes
                else "gradient_gate_failed"
            )
        ),
        "power_W": LASER_POWER_W,
        "scan_velocity_mm_per_s": SCAN_VELOCITY_MM_PER_S,
        "thermal_selection": THERMAL_SELECTION,
        "smoke": smoke,
        "controls": controls,
        "selected_radius_um": selected_radius,
        "selected_radius_reason": "explicit user freeze at 2 um",
        "paper_comparator_nonblocking": True,
        "density_scan_count": len(density_rows),
        "code_effective_lowest_passing_density_m3": (
            min(float(row["density_m3"]) for row in main_passes)
            if main_passes
            else None
        ),
        "paper_lowest_passing_density_m3": (
            min(float(row["density_m3"]) for row in paper_passes)
            if paper_passes
            else None
        ),
        "selected_series": selected_series,
        "gradient_gates": gradients,
        "frozen_gaussian_and_ac_parameters_preserved": True,
        "process_and_observation_contract_updated": True,
    }
    _write_json(output_dir / "reports" / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def default_output_dir():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{stamp}_ss316l_design_phase1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    arguments = parser.parse_args()
    run(
        arguments.output_dir or default_output_dir(),
        resume=arguments.resume,
        smoke_only=arguments.smoke_only,
    )


if __name__ == "__main__":
    main()
