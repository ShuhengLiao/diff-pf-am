"""Search radius and critical undercooling for a viable Case-0 nucleus."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import jax

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
)
from src.pf.tasks.run_compact_sphere_stage_d import (
    CHUNK,
    N_STEPS,
    _select_site,
    run as run_stage_d,
)


DEFAULT_RADII_UM = (5.0, 8.0, 10.0, 14.0, 18.0)
DEFAULT_UNDERCOOLINGS_K = (4.0, 8.0, 12.0)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_stage_b_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "spacing_um",
        "interface_width_um",
        "radius_um",
        "undercooling_K",
        "survived",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(
            f"{path} is not a Stage-B survival_rows.csv file"
        )
    return rows


def _stage_b_candidates(
    rows,
    interface_width_um,
    radii_um,
    undercoolings_K,
    required_spacings_um=(1.0, 2.0),
):
    candidates = []
    for undercooling_K in sorted(set(undercoolings_K)):
        for radius_um in sorted(set(radii_um)):
            matching = [
                row
                for row in rows
                if float(row["interface_width_um"])
                == float(interface_width_um)
                and float(row["radius_um"]) == float(radius_um)
                and float(row["undercooling_K"])
                == float(undercooling_K)
            ]
            survival_by_spacing = {
                float(row["spacing_um"]):
                row["survived"].strip().lower() == "true"
                for row in matching
            }
            if all(
                survival_by_spacing.get(float(spacing), False)
                for spacing in required_spacings_um
            ):
                candidates.append((float(radius_um), float(undercooling_K)))
    return candidates


def run(
    out_dir,
    stage_b_csv,
    interface_width_um=4.0,
    ac_substeps=4,
    radii_um=DEFAULT_RADII_UM,
    undercoolings_K=DEFAULT_UNDERCOOLINGS_K,
    minimum_liquid_guard_um=2.0,
):
    out_dir = Path(out_dir)
    stage_b_csv = Path(stage_b_csv)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    cases_dir = out_dir / "cases"
    reports.mkdir(parents=True, exist_ok=True)
    cases_dir.mkdir(parents=True, exist_ok=True)

    stage_b_rows = _load_stage_b_rows(stage_b_csv)
    candidates = _stage_b_candidates(
        stage_b_rows,
        interface_width_um,
        radii_um,
        undercoolings_K,
    )
    if not candidates:
        raise RuntimeError("Stage B left no radius-undercooling candidates")

    started = time.perf_counter()
    rows = []
    selected = None
    for case_index, (radius_um, undercooling_K) in enumerate(
        candidates, start=1
    ):
        case_name = (
            f"{case_index:02d}_r{radius_um:g}um_"
            f"dtc{undercooling_K:g}K"
        )
        sphere = CompactSphereConfig(
            radius_um=radius_um,
            interface_width_um=interface_width_um,
            ac_substeps=ac_substeps,
        )
        problem = build_compact_sphere_case0_problem(
            n_steps=N_STEPS,
            chunk=CHUNK,
            proposal_density_m3=0.0,
            sphere_config=sphere,
        )
        case_started = time.perf_counter()
        row = {
            "case": case_name,
            "radius_um": radius_um,
            "critical_undercooling_K": undercooling_K,
            "stage_b_survived_both_grids": True,
            "site_search_pass": False,
            "event_step": -1,
            "full_support_candidate_count": 0,
            "maximum_liquid_guard_um": -1.0,
            "minimum_liquid_guard_um": minimum_liquid_guard_um,
            "guard_gate_pass": False,
            "stage_d_run": False,
            "stage_d_pass": False,
            "elapsed_seconds": 0.0,
            "failure": "",
        }
        try:
            site = _select_site(
                problem,
                sphere,
                ac_substeps,
                selection_kinetic_scale=4.0,
                critical_undercooling_K=undercooling_K,
            )
            row.update(
                {
                    "site_search_pass": True,
                    "event_step": site["event_step"],
                    "full_support_candidate_count": site[
                        "same_time_full_support_candidate_count"
                    ],
                    "maximum_liquid_guard_um": site[
                        "liquid_buffer_guard_um"
                    ],
                }
            )
            row["guard_gate_pass"] = bool(
                site["liquid_buffer_guard_um"]
                >= minimum_liquid_guard_um
            )
            site_report = {
                "probe": "radius-threshold synchronous site search",
                "radius_um": radius_um,
                "critical_undercooling_K": undercooling_K,
                "site": site,
            }
            case_reports = cases_dir / case_name / "site_search" / "reports"
            case_reports.mkdir(parents=True, exist_ok=True)
            (case_reports / "report.json").write_text(
                json.dumps(site_report, indent=2), encoding="utf-8"
            )
            if row["guard_gate_pass"]:
                row["stage_d_run"] = True
                stage_d = run_stage_d(
                    cases_dir / case_name / "stage_d",
                    interface_width_um,
                    radius_um,
                    ac_substeps,
                    site_override=site,
                    critical_undercooling_K=undercooling_K,
                    raise_on_fail=False,
                )
                row["stage_d_pass"] = bool(stage_d["pass"])
                if stage_d["pass"]:
                    selected = {
                        "radius_um": radius_um,
                        "critical_undercooling_K": undercooling_K,
                        "site": site,
                        "stage_d_report": str(
                            cases_dir
                            / case_name
                            / "stage_d"
                            / "reports"
                            / "report.json"
                        ),
                    }
        except RuntimeError as error:
            row["failure"] = str(error)
        row["elapsed_seconds"] = time.perf_counter() - case_started
        rows.append(row)
        _write_csv(reports / "scan_rows.csv", rows)
        partial = {
            "probe": "compact-sphere radius-undercooling adaptive search",
            "complete": False,
            "selected": selected,
            "rows": rows,
        }
        (reports / "report.partial.json").write_text(
            json.dumps(partial, indent=2), encoding="utf-8"
        )
        print(json.dumps(row), flush=True)
        if selected is not None:
            break

    report = {
        "probe": "compact-sphere radius-undercooling adaptive search",
        "complete": True,
        "pass": selected is not None,
        "selection_rule": (
            "lowest critical undercooling first, then smallest radius; "
            "stop at the first Stage-D pass"
        ),
        "stage_b_csv": str(stage_b_csv),
        "stage_b_csv_sha256": _sha256(stage_b_csv),
        "interface_width_um": interface_width_um,
        "ac_substeps": ac_substeps,
        "minimum_liquid_guard_um": minimum_liquid_guard_um,
        "requested_radii_um": list(radii_um),
        "requested_undercoolings_K": list(undercoolings_K),
        "stage_b_candidates": [
            {
                "radius_um": radius,
                "critical_undercooling_K": undercooling,
            }
            for radius, undercooling in candidates
        ],
        "selected": selected,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if selected is None:
        raise SystemExit(5)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage-b-csv", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, default=4.0)
    parser.add_argument("--ac-substeps", type=int, default=4)
    parser.add_argument(
        "--radii-um", type=float, nargs="+", default=DEFAULT_RADII_UM
    )
    parser.add_argument(
        "--undercoolings-K",
        type=float,
        nargs="+",
        default=DEFAULT_UNDERCOOLINGS_K,
    )
    parser.add_argument(
        "--minimum-liquid-guard-um", type=float, default=2.0
    )
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.stage_b_csv,
        arguments.interface_width_um,
        arguments.ac_substeps,
        tuple(arguments.radii_um),
        tuple(arguments.undercoolings_K),
        arguments.minimum_liquid_guard_um,
    )


if __name__ == "__main__":
    main()
