"""Probe Yang2021 grain-boundary resolution without nucleation or anisotropy.

The probe keeps the AM-Bench thermal history, initial Neper grains, grain-
boundary energy, activation energy and physical mobility scale fixed.  It
changes the numerical grain-boundary width and updates m_g, kappa_g and L0
together using Yang et al. (2021) Eqs. (14), (16) and (17).  It is independent
of the default solver.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from src.pf.gaussian_nucleation.ambbench_case0 import L
from src.pf.tasks.run_clean_algebraic_columnar_baseline import run as run_case
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    YANG_LG_UM,
    yang2021_coefficients,
)


DEFAULT_INTERFACE_CELLS = (2.0, 4.0, 8.0, 12.0)
YANG_ARTICLE_URL = "https://www.nature.com/articles/s41524-021-00524-6"
YANG_RESOLUTION_CONCLUSION = (
    "Yang et al. dispersed each grain boundary over about eight mesh elements, "
    "citing Fan et al. (1997): insufficient elements slow grain-growth kinetics, "
    "while more than seven elements make growth independent of boundary width."
)
CONVERGENCE_METRICS = (
    ("final_history", "eta_recovery_fraction"),
    ("final_history", "owned_recovered_fraction"),
    ("final_owner_morphology", "maximum_front_penetration_um"),
    ("final_owner_morphology", "long_columnar_volume_fraction"),
    ("final_owner_morphology", "source_volume_weighted_median_aspect_ratio"),
)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _case_name(cells):
    text = f"{float(cells):04.1f}".replace(".", "p")
    return f"interface_{text}_cells"


def _relative_difference(left, right):
    left = float(left)
    right = float(right)
    return abs(left - right) / max(abs(left), abs(right), 1.0e-12)


def _summary_row(case, report):
    history = report["final_history"]
    morphology = report["final_owner_morphology"]
    coefficients = report["fixed_yang2021_coefficients"]
    return {
        "case": case,
        "interface_cells": report["grain_interface_cells"],
        "interface_width_um": report["grain_interface_width_um"],
        "m_g_J_per_mm3": coefficients["m_g"],
        "kappa_g_J_per_mm": coefficients["kappa_g"],
        "L0_mm3_per_J_s": coefficients["L0_mm3_per_J_s"],
        "m_g_times_kappa_g": coefficients["m_g"] * coefficients["kappa_g"],
        "eta_recovery_fraction": history["eta_recovery_fraction"],
        "owned_recovered_fraction": history["owned_recovered_fraction"],
        "maximum_front_penetration_um": morphology[
            "maximum_front_penetration_um"
        ],
        "long_columnar_grain_count": morphology["long_columnar_grain_count"],
        "long_columnar_volume_fraction": morphology[
            "long_columnar_volume_fraction"
        ],
        "median_aspect_ratio": morphology[
            "source_volume_weighted_median_aspect_ratio"
        ],
        "columnar_pass": morphology["morphological_columnar_pass"],
        "finite": bool(
            np.all(
                np.isfinite(
                    [
                        history["eta_recovery_fraction"],
                        morphology["maximum_front_penetration_um"],
                        morphology["long_columnar_volume_fraction"],
                    ]
                )
            )
        ),
    }


def _resolved_pair_differences(reports, cells_values):
    eligible = sorted(
        (float(cells), report)
        for cells, report in zip(cells_values, reports)
        if float(cells) > 7.0
    )
    if len(eligible) < 2:
        return None
    (lower_cells, lower), (upper_cells, upper) = eligible[-2:]
    differences = {}
    for section, metric in CONVERGENCE_METRICS:
        differences[metric] = _relative_difference(
            lower[section][metric], upper[section][metric]
        )
    return {
        "lower_interface_cells": lower_cells,
        "upper_interface_cells": upper_cells,
        "relative_differences": differences,
        "all_within_10_percent": bool(
            all(value <= 0.10 for value in differences.values())
        ),
    }


def run(
    out_dir,
    interface_cells=DEFAULT_INTERFACE_CELLS,
    *,
    n_steps=10_000,
    frame_stride=250,
    grid_size=100,
    mesh_case="full1",
    regenerate_mesh=False,
    ac_substeps=4,
    n_grains=64_000,
    kinetic_scale=4.0,
):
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
    reports_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    cells_values = tuple(float(value) for value in interface_cells)
    if len(cells_values) < 2 or any(value <= 0.0 for value in cells_values):
        raise ValueError("interface_cells must contain at least two positive values")
    if len(set(cells_values)) != len(cells_values):
        raise ValueError("interface_cells values must be unique")
    cell_size_um = 1000.0 * float(L) / int(grid_size)

    reports = []
    rows = []
    for cells in cells_values:
        case = _case_name(cells)
        width_um = cells * cell_size_um
        coefficients = yang2021_coefficients(width_um)
        print(
            json.dumps(
                {
                    "starting_case": case,
                    "interface_cells": cells,
                    "interface_width_um": width_um,
                    "m_g": coefficients["m_g"],
                    "kappa_g": coefficients["kappa_g"],
                    "L0_mm3_per_J_s": coefficients["L0_mm3_per_J_s"],
                }
            ),
            flush=True,
        )
        report = run_case(
            out_dir / case,
            n_steps=n_steps,
            frame_stride=frame_stride,
            grid_size=grid_size,
            mesh_case=mesh_case,
            regenerate_mesh=regenerate_mesh,
            ac_substeps=ac_substeps,
            n_grains=n_grains,
            grain_interface_width_um=width_um,
            kinetic_scale=kinetic_scale,
        )
        reports.append(report)
        rows.append(_summary_row(case, report))

    products = np.asarray([row["m_g_times_kappa_g"] for row in rows])
    energy_scale_preserved = bool(
        np.allclose(products, products[0], rtol=1.0e-12, atol=0.0)
    )
    resolved_pair = _resolved_pair_differences(reports, cells_values)
    yang_cells_on_current_grid = YANG_LG_UM / cell_size_um
    report = {
        "task": "Yang2021 fixed-energy grain-boundary resolution probe",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": False,
        "temperature_only_zeta": True,
        "fixed_ac_substeps": int(ac_substeps),
        "fixed_kinetic_scale": float(kinetic_scale),
        "grid_size": int(grid_size),
        "cell_size_um": cell_size_um,
        "interface_cells": list(cells_values),
        "published_yang_width_um": YANG_LG_UM,
        "published_yang_width_cells_on_current_grid": yang_cells_on_current_grid,
        "published_yang_width_cells_on_paper_dx1um": YANG_LG_UM,
        "literature": {
            "article": "Yang et al., npj Computational Materials 7, 56 (2021)",
            "url": YANG_ARTICLE_URL,
            "conclusion": YANG_RESOLUTION_CONCLUSION,
            "threshold_interpretation": (
                "More than seven cells is a kinetic-resolution condition, not "
                "a guarantee of columnar morphology."
            ),
        },
        "controlled_quantities": {
            "grain_boundary_energy_J_per_m2": 0.385,
            "activation_energy_J_per_mol": 140_000.0,
            "D0_m4_per_J_s": 0.034,
            "thermal_history": "identical AM-Bench Case 0",
            "initial_grains": "identical seed-0 Neper field",
        },
        "energy_scale_preserved": energy_scale_preserved,
        "resolved_pair_convergence": resolved_pair,
        "cases": rows,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    _write_csv(reports_dir / "interface_resolution_cases.csv", rows)
    report_path = reports_dir / "interface_resolution_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_report": report}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--interface-cells",
        type=float,
        nargs="+",
        default=DEFAULT_INTERFACE_CELLS,
    )
    parser.add_argument("--n-steps", type=int, default=10_000)
    parser.add_argument("--frame-stride", type=int, default=250)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--mesh-case", default="full1")
    parser.add_argument("--regenerate-mesh", action="store_true")
    parser.add_argument("--ac-substeps", type=int, default=4)
    parser.add_argument("--n-grains", type=int, default=64_000)
    parser.add_argument("--kinetic-scale", type=float, default=4.0)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.interface_cells,
        n_steps=arguments.n_steps,
        frame_stride=arguments.frame_stride,
        grid_size=arguments.grid_size,
        mesh_case=arguments.mesh_case,
        regenerate_mesh=arguments.regenerate_mesh,
        ac_substeps=arguments.ac_substeps,
        n_grains=arguments.n_grains,
        kinetic_scale=arguments.kinetic_scale,
    )


if __name__ == "__main__":
    main()
