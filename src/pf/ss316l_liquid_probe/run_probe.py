"""Run the staged SS316L kinetic-scale-one low-q diagnostic probe."""
import argparse
import json
from pathlib import Path

from src.pf.ss316l_design.parameters import (
    FROZEN_RADIUS_UM,
    GAUSSIAN_FIXED,
    LASER_POWER_W,
    N_STEPS,
    PARENT_DENSITY_M3,
    SCAN_VELOCITY_MM_PER_S,
    SIM_TO_REAL_CODE_EFFECTIVE,
)
from src.pf.ss316l_liquid_probe.analysis import zero_dimensional_recovery
from src.pf.ss316l_liquid_probe.one_dimensional import (
    one_dimensional_front_matrix,
)
from src.pf.ss316l_liquid_probe.plot_probe import (
    render_all,
    render_zero_dimensional_gate,
)


def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _base_report(grid, n_steps):
    return {
        "task": "SS316L kinetic-scale-one low-q diagnostic probe",
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "kinetic_scale": float(GAUSSIAN_FIXED["kinetic_scale"]),
        "grid": grid,
        "requested_steps": int(n_steps),
        "power_W": LASER_POWER_W,
        "scan_velocity_mm_per_s": SCAN_VELOCITY_MM_PER_S,
        "radius_um": FROZEN_RADIUS_UM,
        "densities_m3": [0.0, PARENT_DENSITY_M3],
        "owner_used_for_attribution": False,
        "repair_variant_tested": False,
        "kinetic_scale4_used": False,
    }


def run(output_dir, *, grid="full", n_steps=N_STEPS):
    """Run gated 0D -> 1D -> 3D diagnostics in the prescribed order."""
    if float(GAUSSIAN_FIXED["kinetic_scale"]) != 1.0:
        raise RuntimeError("the frozen SS316L kinetic scale is not one")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = _base_report(grid, n_steps)

    zero = zero_dimensional_recovery(output_dir / "00_zero_d")
    report["zero_dimensional"] = zero["report"]
    if not zero["report"]["pass"]:
        report.update(
            {
                "complete": False,
                "valid_attribution": False,
                "stopped_stage": "zero_dimensional",
                "stop_reason": (
                    "production dt/substeps failed the prescribed analytic "
                    "recovery-error gate"
                ),
                "one_dimensional_run": False,
                "three_dimensional_run": False,
            }
        )
        _write_report(output_dir / "report.json", report)
        render_zero_dimensional_gate(output_dir)
        print(json.dumps(report, indent=2), flush=True)
        return report

    one = one_dimensional_front_matrix(output_dir / "01_one_d")
    report["one_dimensional"] = one["report"]
    if not one["report"]["pass"]:
        report.update(
            {
                "complete": False,
                "valid_attribution": False,
                "stopped_stage": "one_dimensional",
                "stop_reason": "the 1D finite/convergence gate failed",
                "one_dimensional_run": True,
                "three_dimensional_run": False,
            }
        )
        _write_report(output_dir / "report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return report

    from src.pf.ss316l_liquid_probe.three_dimensional import run_endpoint_pair

    cases = run_endpoint_pair(
        output_dir,
        one["report"]["gradient_threshold_per_mm2"],
        one["report"]["width_reference_um"],
        grid=grid,
        n_steps=n_steps,
    )
    case_reports = [result["report"] for result in cases]
    control = case_reports[0]["classification"]
    high = case_reports[1]["classification"]
    control_fraction = float(control["bulk_share_of_low_q"])
    high_fraction = float(high["bulk_share_of_low_q"])
    relative_reduction = (
        (control_fraction - high_fraction) / control_fraction
        if control_fraction > 0.0
        else None
    )
    control_distance = control["median_nearest_source_distance_um_in_bulk"]
    high_distance = high["median_nearest_source_distance_um_in_bulk"]
    distance_reduced = bool(
        control_distance is not None
        and high_distance is not None
        and float(high_distance) < float(control_distance)
    )
    gaussian_source_supported = bool(
        relative_reduction is not None
        and relative_reduction >= 0.20
        and distance_reduced
    )
    pooled_bulk = sum(int(row["bulk_low_q_cell_count"]) for row in (control, high))
    pooled_attributed = sum(
        int(row["bulk_no_source_cell_count"])
        + int(row["bulk_insufficient_exposure_cell_count"])
        for row in (control, high)
    )
    pooled_fraction = pooled_attributed / max(pooled_bulk, 1)
    report.update(
        {
            "complete": True,
            "valid_attribution": bool(
                all(case["finite"] for case in case_reports)
                and all(case["actual_steps"] == int(n_steps) for case in case_reports)
            ),
            "stopped_stage": None,
            "one_dimensional_run": True,
            "three_dimensional_run": True,
            "three_dimensional_cases": case_reports,
            "attribution": {
                "pooled_bulk_cell_count": pooled_bulk,
                "pooled_source_or_mobility_attributed_cell_count": pooled_attributed,
                "pooled_source_or_mobility_attributed_fraction": pooled_fraction,
                "mobility_source_window_confirmed": bool(
                    pooled_bulk > 0 and pooled_fraction >= 0.80
                ),
                "high_density_bulk_share_of_low_q_relative_reduction": (
                    relative_reduction
                ),
                "high_density_nearest_source_distance_reduced": distance_reduced,
                "gaussian_recovery_source_supported": gaussian_source_supported,
                "underresolution_confirmed": bool(
                    one["report"]["underresolution_confirmed"]
                ),
            },
        }
    )
    _write_report(output_dir / "report.json", report)
    render_all(output_dir)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", choices=("reduced", "full"), default="full")
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    arguments = parser.parse_args()
    run(arguments.output_dir, grid=arguments.grid, n_steps=arguments.n_steps)


if __name__ == "__main__":
    main()
