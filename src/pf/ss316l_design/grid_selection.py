"""Near-matched-melt endpoint selection and robustness scheduling."""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from src.pf.ss316l_design.grid_config import (
    MAIN_BANK_SEED,
    MAIN_DENSITY_M3,
    MAX_MELT_DEPTH_DIFFERENCE_UM,
    MAX_MELT_WIDTH_DIFFERENCE_UM,
    ROBUSTNESS_BANK_SEEDS,
    case_key,
)
from src.pf.ss316l_design.grid_workflow import (
    collect_main_atlas,
    ensure_output_tree,
    load_common_contract,
    make_grid_runtime,
    read_json,
    run_and_save_case,
    write_csv,
    write_json,
)
from src.pf.ss316l_design.problem import build_grid_case


def _number(row, key):
    value = row.get(key)
    return float(value) if value is not None else math.nan


def _histogram_distance(output_dir, first_key, second_key):
    root = Path(output_dir) / "numpy/cases"
    total = 0.0
    for axis in "xyz":
        for weighting in ("count", "length"):
            with np.load(root / f"{first_key}.npz") as first:
                edges = np.asarray(first[f"common_chord_{axis}_edges_um"])
                first_pmf = np.asarray(first[f"common_chord_{axis}_{weighting}_pmf"])
            with np.load(root / f"{second_key}.npz") as second:
                second_pmf = np.asarray(second[f"common_chord_{axis}_{weighting}_pmf"])
            finite_edges = edges[np.isfinite(edges)]
            step = finite_edges[-1] - finite_edges[-2]
            support = np.concatenate(
                (0.5 * (finite_edges[:-1] + finite_edges[1:]), [finite_edges[-1] + 0.5 * step])
            )
            total += float(
                wasserstein_distance(
                    support,
                    support,
                    u_weights=first_pmf,
                    v_weights=second_pmf,
                )
            )
    return total


def _direction(first, second):
    first_chord = _number(first, "common_columnarity_chord_ratio")
    second_chord = _number(second, "common_columnarity_chord_ratio")
    first_domain = _number(first, "common_domain_vertical_elongation_median")
    second_domain = _number(second, "common_domain_vertical_elongation_median")
    if not all(np.isfinite((first_chord, second_chord, first_domain, second_domain))):
        return None, None, "nonfinite_columnarity"
    if first_chord <= 0.0 or second_chord <= 0.0:
        return None, None, "nonpositive_chord_ratio"
    first_distance = abs(math.log(first_chord))
    second_distance = abs(math.log(second_chord))
    if first_distance > second_distance and first_domain > second_domain:
        return first, second, None
    if second_distance > first_distance and second_domain > first_domain:
        return second, first, None
    return None, None, "chord_and_domain_not_codirectional"


def evaluate_candidate_pairs(rows, output_dir):
    candidates = []
    for first, second in itertools.combinations(rows, 2):
        same_power = _number(first, "power_W") == _number(second, "power_W")
        same_velocity = _number(first, "velocity_mm_per_s") == _number(second, "velocity_mm_per_s")
        record = {
            "case_a": first["case_key"],
            "case_b": second["case_key"],
            "same_power": same_power,
            "same_velocity": same_velocity,
            "varied_variable": "velocity" if same_power else "power" if same_velocity else "both",
            "melt_depth_difference_um": abs(_number(first, "melt_depth_um") - _number(second, "melt_depth_um")),
            "melt_width_difference_um": abs(_number(first, "melt_width_um") - _number(second, "melt_width_um")),
            "eligible": False,
            "reason": "",
        }
        reasons = []
        if same_power == same_velocity:
            reasons.append("not_exactly_one_process_variable")
        if bool(first.get("through_thickness")) or bool(second.get("through_thickness")):
            reasons.append("through_thickness")
        if record["melt_depth_difference_um"] > MAX_MELT_DEPTH_DIFFERENCE_UM:
            reasons.append("melt_depth_difference")
        if record["melt_width_difference_um"] > MAX_MELT_WIDTH_DIFFERENCE_UM:
            reasons.append("melt_width_difference")
        columnar, equiaxed, direction_reason = _direction(first, second)
        if direction_reason:
            reasons.append(direction_reason)
        if reasons:
            record["reason"] = ";".join(reasons)
            candidates.append(record)
            continue
        record.update(
            {
                "eligible": True,
                "reason": "eligible",
                "columnar_case": columnar["case_key"],
                "equiaxed_case": equiaxed["case_key"],
                "columnar_power_W": _number(columnar, "power_W"),
                "columnar_velocity_mm_per_s": _number(columnar, "velocity_mm_per_s"),
                "equiaxed_power_W": _number(equiaxed, "power_W"),
                "equiaxed_velocity_mm_per_s": _number(equiaxed, "velocity_mm_per_s"),
                "columnar_chord_ratio": _number(columnar, "common_columnarity_chord_ratio"),
                "equiaxed_chord_ratio": _number(equiaxed, "common_columnarity_chord_ratio"),
                "columnar_domain_vertical_elongation": _number(
                    columnar, "common_domain_vertical_elongation_median"
                ),
                "equiaxed_domain_vertical_elongation": _number(
                    equiaxed, "common_domain_vertical_elongation_median"
                ),
            }
        )
        record["columnarity_reduction"] = abs(math.log(record["columnar_chord_ratio"])) - abs(
            math.log(record["equiaxed_chord_ratio"])
        )
        record["chord_distribution_distance_um"] = _histogram_distance(
            output_dir, record["columnar_case"], record["equiaxed_case"]
        )
        record["melt_size_difference_um"] = math.hypot(
            record["melt_depth_difference_um"], record["melt_width_difference_um"]
        )
        candidates.append(record)
    eligible = [row for row in candidates if row["eligible"]]
    eligible.sort(
        key=lambda row: (
            -row["columnarity_reduction"],
            -row["chord_distribution_distance_um"],
            row["melt_size_difference_um"],
            row["columnar_case"],
            row["equiaxed_case"],
        )
    )
    for rank, row in enumerate(eligible, start=1):
        row["rank"] = rank
    return candidates, eligible


def select_endpoints(output_dir):
    root = ensure_output_tree(output_dir)
    rows = collect_main_atlas(root)
    candidates, eligible = evaluate_candidate_pairs(rows, root)
    write_csv(root / "reports/candidate_pairs.csv", candidates)
    payload = {
        "eligible_pair_count": len(eligible),
        "candidate_pair_count": len(candidates),
        "positive_programmability_found": bool(eligible),
        "conclusion": (
            "A single-variable, near-matched-melt CET-like endpoint pair was found."
            if eligible
            else "No single-variable, near-matched-melt CET-like control was found in this grid."
        ),
        "top_three": eligible[:3],
        "pairs": candidates,
    }
    write_json(root / "reports/candidate_pairs.json", payload)
    return payload


def robustness_tasks(selection):
    if not selection.get("top_three"):
        return []
    pair = selection["top_three"][0]
    endpoints = (
        (pair["columnar_power_W"], pair["columnar_velocity_mm_per_s"], "columnar"),
        (pair["equiaxed_power_W"], pair["equiaxed_velocity_mm_per_s"], "equiaxed"),
    )
    tasks = []
    for power, velocity, role in endpoints:
        for seed in ROBUSTNESS_BANK_SEEDS:
            tasks.append(
                {
                    "power_W": power,
                    "velocity_mm_per_s": velocity,
                    "role": role,
                    "bank_seed": seed,
                    "density_m3": MAIN_DENSITY_M3,
                    "control": "bank_seed",
                }
            )
        tasks.append(
            {
                "power_W": power,
                "velocity_mm_per_s": velocity,
                "role": role,
                "bank_seed": MAIN_BANK_SEED,
                "density_m3": 0.0,
                "control": "no_nucleation",
            }
        )
    for index, task in enumerate(tasks):
        task["index"] = index
    return tasks


def run_robustness_shard(output_dir, shard_index, shard_count):
    root = ensure_output_tree(output_dir)
    selection = read_json(root / "reports/candidate_pairs.json")
    tasks = robustness_tasks(selection)
    if not tasks:
        write_json(
            root / f"reports/robustness_shard_{int(shard_index):02d}.json",
            {"case_count": 0, "reason": "no eligible seed-0 endpoint pair"},
        )
        return []
    assigned = [task for task in tasks if task["index"] % int(shard_count) == int(shard_index)]
    manifest = read_json(root / "reports/grid_manifest.json")
    common = load_common_contract(root)
    rows = []
    for task in assigned:
        case = build_grid_case(
            task["power_W"],
            task["velocity_mm_per_s"],
            task["bank_seed"],
            task["density_m3"],
            grid=manifest["grid"],
        )
        runtime = make_grid_runtime(case)
        summary = run_and_save_case(
            case,
            runtime,
            common,
            root,
            density_m3=task["density_m3"],
            bank_seed=task["bank_seed"],
        )
        summary.update({"endpoint_role": task["role"], "control": task["control"]})
        write_json(root / f"reports/cases/{summary['case_key']}.json", summary)
        rows.append(summary)
    write_json(
        root / f"reports/robustness_shard_{int(shard_index):02d}.json",
        {"case_count": len(rows), "cases": [row["case_key"] for row in rows]},
    )
    return rows


def collect_robustness(output_dir):
    root = Path(output_dir)
    selection = read_json(root / "reports/candidate_pairs.json")
    tasks = robustness_tasks(selection)
    rows = []
    missing = []
    for task in tasks:
        key = case_key(
            task["power_W"],
            task["velocity_mm_per_s"],
            task["bank_seed"],
            task["density_m3"],
        )
        path = root / f"reports/cases/{key}.json"
        if not path.exists():
            missing.append(key)
        else:
            rows.append(read_json(path))
    write_csv(root / "reports/endpoint_robustness.csv", rows)
    write_json(
        root / "reports/endpoint_robustness.json",
        {
            "expected_case_count": len(tasks),
            "complete_case_count": len(rows),
            "missing_cases": missing,
            "ranking_source": "seed_0_only",
            "seed_results_are_descriptive_only": True,
            "cases": rows,
        },
    )
    if missing:
        raise RuntimeError(f"endpoint robustness is incomplete; missing {len(missing)} cases")
    return rows
