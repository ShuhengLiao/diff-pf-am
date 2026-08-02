"""Assess a rendered full diffuse-sphere trajectory against acceptance gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_BASELINE_ROOT = Path(
    "data/local_results/20260730_223357_gaussian_full_animations_cuhk100"
)


def _read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _read_last_csv_row(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows[-1]


def assess(run_dir, validation_root, baseline_root=DEFAULT_BASELINE_ROOT):
    run_dir = Path(run_dir)
    validation_root = Path(validation_root)
    baseline_root = Path(baseline_root)
    forward = _read_json(run_dir / "reports" / "forward_report.json")
    lineage = _read_json(run_dir / "reports" / "lineage_report.json")
    validation = _read_json(validation_root / "validation_summary.json")
    final_status = _read_last_csv_row(
        run_dir / "reports" / "lineage_status_by_frame.csv"
    )
    numpy_dir = run_dir / "numpy"
    final_solid = np.load(
        numpy_dir / "solid_frames.npy", mmap_mode="r"
    )[-1].astype(bool)
    liquid_frames = np.load(
        numpy_dir / "liquid_interval_frames.npy", mmap_mode="r"
    )
    ever_liquid = np.any(liquid_frames.astype(bool), axis=0)
    visible_new_cells = int(final_status["visible_individual_cells"]) + int(
        final_status["visible_merged_cells"]
    )
    solid_track_cells = int(np.count_nonzero(final_solid & ever_liquid))
    equiaxed_fraction = visible_new_cells / max(solid_track_cells, 1)

    final_orientation = np.load(
        numpy_dir / "dominant_orientation_frames.npy", mmap_mode="r"
    )[-1]
    baseline_differences = {}
    for child, name in (
        ("01_cuhk100_single_cell_full100_7500", "single_cell"),
        ("02_cuhk100_cube27_full100_7500", "cube27"),
    ):
        path = (
            baseline_root
            / child
            / "numpy"
            / "dominant_orientation_frames.npy"
        )
        if path.exists():
            baseline = np.load(path, mmap_mode="r")[-1]
            difference = final_orientation != baseline
            baseline_differences[name] = {
                "global_fraction": float(np.mean(difference)),
                "ever_liquid_fraction": float(
                    np.mean(difference[ever_liquid])
                ),
            }
        else:
            baseline_differences[name] = None

    full_forward_pass = bool(
        forward["eta_all_finite"]
        and forward["q_max"] <= 1.0 + 1e-5
        and forward["q_above_one_plus_tolerance_count"] == 0
        and visible_new_cells > 0
        and forward["unresolved_overlap_fraction"] < 0.1
        and forward["unresolved_domain_fraction"] < 0.001
        and forward["temperature_std_retention"] >= 0.8
    )
    prior_pass = bool(
        validation["stage_b_formal_pass"]
        and validation["stage_c_safety_pass"]
        and validation["stage_c_resolution_pass"]
        and validation["stage_d_pass"]
    )
    report = {
        "model": "Gaussian diffuse-sphere full-case acceptance",
        "forward_report": str(run_dir / "reports" / "forward_report.json"),
        "lineage_report": str(run_dir / "reports" / "lineage_report.json"),
        "validation_summary": str(
            validation_root / "validation_summary.json"
        ),
        "visible_new_cells": visible_new_cells,
        "final_new_grain_status": lineage["final_status"],
        "solid_track_cells": solid_track_cells,
        "equiaxed_region_fraction": equiaxed_fraction,
        "dominant_orientation_difference": baseline_differences,
        "full_forward_pass": full_forward_pass,
        "stages_a_to_d_pass": prior_pass,
        "switch_case0_default": bool(full_forward_pass and prior_pass),
        "failed_gates": [
            name
            for name, passed in (
                ("finite_eta", forward["eta_all_finite"]),
                ("q_bound", forward["q_max"] <= 1.0 + 1e-5),
                ("new_grains", visible_new_cells > 0),
                (
                    "overlap_fraction",
                    forward["unresolved_overlap_fraction"] < 0.1,
                ),
                (
                    "domain_mixed_fraction",
                    forward["unresolved_domain_fraction"] < 0.001,
                ),
                (
                    "gaussian_time_distribution",
                    forward["temperature_std_retention"] >= 0.8,
                ),
                ("stage_b", validation["stage_b_formal_pass"]),
                ("stage_c_safety", validation["stage_c_safety_pass"]),
                ("stage_c_resolution", validation["stage_c_resolution_pass"]),
                ("stage_d", validation["stage_d_pass"]),
            )
            if not passed
        ],
    }
    output = run_dir / "reports" / "acceptance_report.json"
    with output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument(
        "--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT
    )
    arguments = parser.parse_args()
    assess(
        arguments.run_dir,
        arguments.validation_root,
        arguments.baseline_root,
    )


if __name__ == "__main__":
    main()
