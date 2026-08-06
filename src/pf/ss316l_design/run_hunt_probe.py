"""Run the isolated SS316L columnar-front/nucleus competition probe."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

from src.pf.ss316l_design.hunt_probe import (
    PROBE_THRESHOLD_K,
    analyze_existing_population,
    classify_volume_history,
    clone_bank,
    compact_lineage_slices,
    confirmation_site_ids,
    ghost_site_rows,
    run_ghost_bank,
    run_selected_lineage,
    save_compact_selected_arrays,
    select_probe_sites,
    summarize_selected_run,
    write_csv,
    write_json,
)
from src.pf.ss316l_design.parameters import PARENT_DENSITY_M3
from src.pf.ss316l_design.problem import build_grid_case
from src.pf.ss316l_design.simulate import case_with_bank


def _progress(stage, status, **values):
    print(
        json.dumps({"stage": stage, "status": status, **values}, default=str),
        flush=True,
    )


def _default_output():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{stamp}_ss316l_hunt_competition_probe"


def _prepare_output(path, *, resume=False):
    root = Path(path)
    if root.exists():
        allowed_log = root / "logs" / "run.log"
        existing = [
            item
            for item in root.rglob("*")
            if item.is_file() and item != allowed_log
        ]
        if existing and not resume:
            raise FileExistsError(f"refusing to overwrite nonempty output {root}")
    for relative in ("logs", "reports", "numpy", "figures"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    return root


def _load_ghost(root):
    arrays = np.load(root / "numpy" / "ghost_site_clocks.npz")
    summary = json.loads(
        (root / "reports" / "ghost_summary.json").read_text(encoding="utf-8")
    )
    result = {
        "critical_undercooling_natural_K": arrays[
            "critical_undercooling_natural_K"
        ],
        "critical_undercooling_clone12_K": arrays[
            "critical_undercooling_clone12_K"
        ],
        "finite": bool(summary["finite"]),
        "n_steps": int(summary["n_steps"]),
    }
    for name in ("natural", "clone12"):
        prefix = f"{name}_"
        result[name] = {
            key[len(prefix) :]: arrays[key]
            for key in arrays.files
            if key.startswith(prefix)
        }
    return result


def _save_ghost(root, case, ghost):
    arrays = {"critical_undercooling_natural_K": ghost["critical_undercooling_natural_K"]}
    arrays["critical_undercooling_clone12_K"] = ghost[
        "critical_undercooling_clone12_K"
    ]
    for name in ("natural", "clone12"):
        for key, value in ghost[name].items():
            arrays[f"{name}_{key}"] = np.asarray(value)
    np.savez_compressed(root / "numpy" / "ghost_site_clocks.npz", **arrays)
    rows = ghost_site_rows(case, ghost)
    write_csv(root / "reports" / "ghost_natural_sites.csv", rows["natural"])
    write_csv(root / "reports" / "ghost_clone12_sites.csv", rows["clone12"])
    write_json(
        root / "reports" / "ghost_summary.json",
        {
            "finite": ghost["finite"],
            "n_steps": ghost["n_steps"],
            "natural_event_count": int(
                np.count_nonzero(ghost["natural"]["event_step"] >= 0)
            ),
            "clone12_event_count": int(
                np.count_nonzero(ghost["clone12"]["event_step"] >= 0)
            ),
        },
    )


def _selected_case(case, selection):
    site_ids = [int(row["site_id"]) for row in selection]
    orientation = int(selection[0]["probe_orientation"])
    bank = clone_bank(
        case["bank"],
        threshold_K=PROBE_THRESHOLD_K,
        orientation=orientation,
        site_ids=site_ids,
    )
    return case_with_bank(case, bank)


def _load_selected_trajectory(path):
    arrays = np.load(path)
    return {key: arrays[key] for key in arrays.files}


def _save_selected(root, case, selection, result, prefix):
    save_compact_selected_arrays(
        root / "numpy" / f"{prefix}_trajectories.npz", result
    )
    slices = compact_lineage_slices(case, result)
    np.savez_compressed(
        root / "numpy" / f"{prefix}_lineage_slices.npz", **slices
    )
    write_json(
        root / "reports" / f"{prefix}_run.json",
        {
            "finite": result["finite"],
            "site_count": len(selection),
            "event_count": int(np.count_nonzero(result["event_step"] >= 0)),
            "implanted_count": int(np.count_nonzero(result["implanted"])),
            "n_steps": int(case["n_steps"]),
        },
    )


def run_full(args):
    root = _prepare_output(
        args.output_dir or _default_output(), resume=bool(args.resume)
    )
    started = time.perf_counter()
    _progress("case", "building", power_W=args.power, velocity=args.velocity)
    case = build_grid_case(
        args.power,
        args.velocity,
        args.bank_seed,
        PARENT_DENSITY_M3,
        grid="full",
    )
    ghost_path = root / "numpy" / "ghost_site_clocks.npz"
    if args.ghost_source:
        ghost = _load_ghost(Path(args.ghost_source))
        _save_ghost(root, case, ghost)
        _progress("ghost", "reused_external", source=args.ghost_source)
    elif args.resume and ghost_path.exists():
        ghost = _load_ghost(root)
        _progress("ghost", "reused", sites=int(case["bank"].accepted_count))
    else:
        _progress("ghost", "started", sites=int(case["bank"].accepted_count))
        ghost = run_ghost_bank(case)
        _save_ghost(root, case, ghost)
    if not ghost["finite"]:
        raise RuntimeError("ghost-bank control produced non-finite eta")
    _progress(
        "ghost",
        "completed",
        natural_events=int(np.count_nonzero(ghost["natural"]["event_step"] >= 0)),
        clone12_events=int(np.count_nonzero(ghost["clone12"]["event_step"] >= 0)),
    )

    selection_path = root / "reports" / "selected_sites.json"
    if args.resume and selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    else:
        clone_rows = ghost_site_rows(case, ghost)["clone12"]
        selection = select_probe_sites(
            case,
            clone_rows,
            sites_per_group=args.sites_per_group,
            minimum_separation_um=args.minimum_separation_um,
        )
        write_json(selection_path, selection)
        write_csv(root / "reports" / "selected_sites.csv", selection)
    _progress(
        "selection",
        "completed",
        orientation=int(selection[0]["probe_orientation"]),
        sites=len(selection),
    )

    sparse_case = _selected_case(case, selection)
    sparse_path = root / "numpy" / "sparse12_trajectories.npz"
    if args.resume and sparse_path.exists():
        sparse = _load_selected_trajectory(sparse_path)
        sparse["finite"] = True
        _progress("sparse", "reused", sites=len(selection))
    else:
        _progress("sparse", "started", sites=len(selection))
        sparse = run_selected_lineage(sparse_case)
        _save_selected(root, sparse_case, selection, sparse, "sparse12")
    if not sparse["finite"]:
        raise RuntimeError("sparse selected-site run produced non-finite eta")
    _progress(
        "sparse",
        "completed",
        implanted=int(np.count_nonzero(sparse["implanted"])),
    )

    confirmations = []
    confirmation_selection = (
        [] if args.skip_confirmations else confirmation_site_ids(selection)
    )
    for selected in confirmation_selection:
        probe_id = int(selected["probe_id"])
        expected = "shrunk" if selected["competition_group"] == "short" else "grew"
        bank = clone_bank(
            case["bank"],
            threshold_K=PROBE_THRESHOLD_K,
            orientation=int(selected["probe_orientation"]),
            site_ids=[int(selected["site_id"])],
        )
        single_case = case_with_bank(case, bank)
        trajectory_path = root / "numpy" / f"single_probe_{probe_id:02d}_trajectories.npz"
        if args.resume and trajectory_path.exists():
            result = _load_selected_trajectory(trajectory_path)
            _progress(
                "single_confirmation",
                "reused",
                probe_id=probe_id,
                expected=expected,
            )
        else:
            _progress(
                "single_confirmation",
                "started",
                probe_id=probe_id,
                expected=expected,
            )
            result = run_selected_lineage(single_case)
        fate = classify_volume_history(
            result["sample_steps"],
            result["owner_counts"][:, 0],
            result["event_step"][0],
            result["initial_owner_cells"][0],
            result["final_owner_cells"][0],
        )
        row = {
            "probe_id": probe_id,
            "original_site_id": int(selected["site_id"]),
            "competition_group": selected["competition_group"],
            "expected_fate": expected,
            "observed_fate": fate["fate"],
            "confirmed": bool(fate["fate"] == expected),
            **fate,
        }
        confirmations.append(row)
        if not (args.resume and trajectory_path.exists()):
            _save_selected(
                root,
                single_case,
                [selected],
                result,
                f"single_probe_{probe_id:02d}",
            )
        _progress(
            "single_confirmation",
            "completed",
            probe_id=probe_id,
            observed=fate["fate"],
            confirmed=row["confirmed"],
        )

    summary = summarize_selected_run(selection, sparse, confirmations)
    write_csv(root / "reports" / "selected_fates.csv", summary["rows"])
    write_csv(root / "reports" / "single_confirmations.csv", confirmations)
    write_json(root / "reports" / "capability_summary.json", summary["summary"])

    population_summary = None
    if args.existing_population:
        _progress("population", "started", source=args.existing_population)
        population = analyze_existing_population(
            case, ghost, args.existing_population
        )
        write_csv(
            root / "reports" / "population_sites.csv", population["site_rows"]
        )
        write_csv(
            root / "reports" / "population_z_bins.csv", population["bin_rows"]
        )
        write_json(
            root / "reports" / "population_summary.json", population["summary"]
        )
        population_summary = population["summary"]
        _progress("population", "completed", **population_summary)

    final = {
        "schema_version": 1,
        "complete": True,
        "power_W": float(args.power),
        "velocity_mm_per_s": float(args.velocity),
        "bank_seed": int(args.bank_seed),
        "probe_threshold_K": PROBE_THRESHOLD_K,
        "sites_per_group": int(args.sites_per_group),
        "minimum_separation_um": float(args.minimum_separation_um),
        "capability": summary["summary"],
        "population": population_summary,
        "elapsed_seconds": time.perf_counter() - started,
        "output_dir": str(root),
    }
    write_json(root / "reports" / "report.json", final)
    _progress(
        "probe",
        "completed",
        capability_pass=summary["summary"]["capability_pass"],
        output_dir=str(root),
    )
    return root


def run_smoke(args):
    root = _prepare_output(args.output_dir or _default_output())
    case = build_grid_case(
        args.power,
        args.velocity,
        args.bank_seed,
        PARENT_DENSITY_M3,
        grid="reduced",
    )
    ghost = run_ghost_bank(case, n_steps=args.smoke_steps)
    _save_ghost(root, case, ghost)
    report = {
        "schema_version": 1,
        "complete": True,
        "smoke": True,
        "finite": ghost["finite"],
        "n_steps": int(args.smoke_steps),
        "grid_shape_zyx": list(case["config"].grid_shape),
    }
    write_json(root / "reports" / "report.json", report)
    _progress("smoke", "completed", output_dir=str(root), finite=ghost["finite"])
    return root


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--power", type=float, default=310.0)
    value.add_argument("--velocity", type=float, default=800.0)
    value.add_argument("--bank-seed", type=int, default=0)
    value.add_argument("--output-dir", type=Path)
    value.add_argument("--existing-population", type=Path)
    value.add_argument("--smoke", action="store_true")
    value.add_argument("--smoke-steps", type=int, default=4)
    value.add_argument("--resume", action="store_true")
    value.add_argument("--skip-confirmations", action="store_true")
    value.add_argument("--sites-per-group", type=int, default=4)
    value.add_argument("--minimum-separation-um", type=float, default=30.0)
    value.add_argument("--ghost-source", type=Path)
    return value


def main():
    args = parser().parse_args()
    run_smoke(args) if args.smoke else run_full(args)


if __name__ == "__main__":
    main()
