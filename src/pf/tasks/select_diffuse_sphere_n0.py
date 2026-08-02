"""Merge replicated diffuse-sphere N0 sweeps and select a robust density."""
import argparse
import json
from pathlib import Path

from src.pf.tasks.collect_diffuse_sphere_n0_sweep import (
    _aggregate,
    _experimental_targets,
    _plot,
    _write_csv,
    _write_json,
)


def select(input_dirs, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    rows = []
    for input_dir in input_dirs:
        for path in sorted((Path(input_dir) / "reports").glob("seed*_N0_*.json")):
            with path.open(encoding="utf-8") as stream:
                rows.append(json.load(stream))
    if not rows:
        raise ValueError("no per-run N0 reports found")

    for row in rows:
        unresolved_count = (
            int(row["mixed_low_cell_count"])
            + int(row["mixed_solid_cell_count"])
        )
        overlap_count = int(row["overlap_cell_count"])
        unresolved_overlap_fraction = (
            unresolved_count / max(overlap_count, 1)
        )
        domain_cell_count = (
            float(row["bank_summary"]["domain_volume_m3"])
            / float(row["bank_summary"]["cell_volume_m3"])
        )
        unresolved_domain_fraction = (
            unresolved_count / domain_cell_count
        )
        row["unresolved_overlap_fraction"] = unresolved_overlap_fraction
        row["unresolved_domain_fraction"] = unresolved_domain_fraction
        row["eligible"] = bool(
            row["eta_all_finite"]
            and row["q_bound_pass"]
            and int(row["visible_center_count"]) > 0
            and unresolved_overlap_fraction < 0.1
            and unresolved_domain_fraction < 0.001
            and float(row["temperature_std_retention"]) >= 0.8
        )

    seeds = sorted({int(row["bank_seed"]) for row in rows})
    densities = sorted({float(row["site_density_m3"]) for row in rows})
    expected_pairs = {
        (seed, density) for seed in seeds for density in densities
    }
    observed_pairs = {
        (int(row["bank_seed"]), float(row["site_density_m3"]))
        for row in rows
    }
    if observed_pairs != expected_pairs or len(rows) != len(observed_pairs):
        raise ValueError(
            "fine sweep is incomplete or contains duplicate seed-density pairs"
        )

    summary, selected, has_fully_eligible = _aggregate(rows)
    targets = _experimental_targets()
    result = {
        "model": "Gaussian diffuse-sphere replicated N0 selection",
        "selection_rule": (
            "minimum median morphology score among densities passing all "
            "safety gates for every bank seed"
        ),
        "densities_m3": densities,
        "bank_seeds": seeds,
        "has_fully_eligible_candidate": has_fully_eligible,
        "selected": selected,
        "summary": summary,
    }
    _write_csv(out_dir / "reports" / "runs.csv", rows)
    _write_csv(out_dir / "reports" / "summary.csv", summary)
    _write_json(out_dir / "reports" / "selection.json", result)
    _plot(summary, targets, out_dir / "figures" / "n0_fine_sweep")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    select(arguments.input_dir, arguments.out_dir)


if __name__ == "__main__":
    main()
