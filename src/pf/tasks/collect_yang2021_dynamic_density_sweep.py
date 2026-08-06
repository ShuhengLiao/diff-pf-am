"""Collect dynamic-zeta density batches and select the CET-constrained Pareto set."""
import argparse
import csv
import json
from pathlib import Path


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _pareto_rows(rows):
    passing = [row for row in rows if row["operational_cet"] and row["finite"]]
    pareto = []
    for candidate in passing:
        dominated = any(
            other["equiaxed_track_fraction"]
            <= candidate["equiaxed_track_fraction"]
            and other["implanted_site_count"]
            <= candidate["implanted_site_count"]
            and (
                other["equiaxed_track_fraction"]
                < candidate["equiaxed_track_fraction"]
                or other["implanted_site_count"]
                < candidate["implanted_site_count"]
            )
            for other in passing
        )
        if not dominated:
            pareto.append(candidate)
    return pareto


def collect(root):
    root = Path(root)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    batch_paths = sorted(root.glob("*/reports/batch_report.json"))
    if not batch_paths:
        raise FileNotFoundError(f"no batch reports below {root}")
    for path in batch_paths:
        with path.open(encoding="utf-8") as stream:
            batch = json.load(stream)
        if not batch.get("complete"):
            raise RuntimeError(f"incomplete density batch: {path}")
        rows.extend(batch["rows"])
    densities = [row["proposal_density_m3"] for row in rows]
    if len(densities) != len(set(densities)):
        raise RuntimeError("duplicate densities in collected batches")
    rows.sort(key=lambda row: row["proposal_density_m3"])
    pareto = _pareto_rows(rows)
    minimum_equiaxed = min(
        pareto,
        key=lambda row: (
            row["equiaxed_track_fraction"],
            row["implanted_site_count"],
            row["proposal_density_m3"],
        ),
    ) if pareto else None
    minimum_implanted = min(
        pareto,
        key=lambda row: (
            row["implanted_site_count"],
            row["equiaxed_track_fraction"],
            row["proposal_density_m3"],
        ),
    ) if pareto else None
    joint_minimum = (
        minimum_equiaxed
        if minimum_equiaxed == minimum_implanted
        else None
    )
    lower_tested = rows[0]
    extend_lower = bool(lower_tested["operational_cet"])
    output_rows = []
    pareto_densities = {
        row["proposal_density_m3"] for row in pareto
    }
    for row in rows:
        output_rows.append(
            {
                **row,
                "pareto_optimal": row["proposal_density_m3"] in pareto_densities,
                "minimum_equiaxed_fraction": bool(
                    minimum_equiaxed
                    and row["proposal_density_m3"]
                    == minimum_equiaxed["proposal_density_m3"]
                ),
                "minimum_implanted_count": bool(
                    minimum_implanted
                    and row["proposal_density_m3"]
                    == minimum_implanted["proposal_density_m3"]
                ),
            }
        )
    _write_csv(reports_dir / "density_sweep.csv", output_rows)
    report = {
        "task": "CET-constrained dynamic-zeta nucleation-density sweep",
        "complete": True,
        "objective": (
            "minimize global equiaxed track fraction and implanted nucleus count "
            "subject to all four operational CET gates"
        ),
        "only_swept_parameter": "proposal_density_m3",
        "same_seed_nested_crn": True,
        "rows": output_rows,
        "pareto_rows": pareto,
        "minimum_equiaxed_fraction_row": minimum_equiaxed,
        "minimum_implanted_count_row": minimum_implanted,
        "joint_minimum_row": joint_minimum,
        "tradeoff_required": bool(pareto and joint_minimum is None),
        "extend_below_tested_range": extend_lower,
    }
    path = reports_dir / "density_sweep_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    arguments = parser.parse_args()
    collect(arguments.root)


if __name__ == "__main__":
    main()
