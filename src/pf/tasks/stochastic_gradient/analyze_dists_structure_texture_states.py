"""Decompose three retained DISTS boundaries on CPU, without PF calls."""
from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "0"

from src.pf.tasks.stochastic_gradient import dists_structure_texture as shared


def pairwise_rows(rows):
    result = []
    for left, right in itertools.combinations(rows, 2):
        row = {"from_state": left["state"], "to_state": right["state"]}
        for group in ("A", "B"):
            for kind in ("texture", "structure", "total"):
                row[f"delta_{kind}_{group}"] = right[f"{kind}_{group}"] - left[f"{kind}_{group}"]
        dt, ds = row["delta_texture_A"], row["delta_structure_A"]
        row["positive_structure_crossing_multiplier"] = (-dt / ds if dt * ds < 0 else None)
        row["ranking_changed_A_to_B"] = shared.signed(row["delta_total_A"]) != shared.signed(row["delta_total_B"])
        row["both_components_improve"] = dt < -shared.TOLERANCE and ds < -shared.TOLERANCE
        result.append(row)
    return result


def run(args, output, summary):
    started = time.perf_counter()
    cfg, target, states, sources = shared.load_references(args.comparison_root, args.target_boundary, args.target_archive)
    visual = shared.load_visual(target["boundary"], output)
    shared.require_score(visual.metadata == cfg["visual_loss"], "loaded visual model differs from training")
    self_score, _ = shared.score_boundary(visual, target["boundary"], state_name="target_self", recorded=0.)
    shared.require_score(abs(self_score["total_B"]) <= shared.TOLERANCE, "B self score is nonzero")
    rows, channels = [], []
    for name in ("u0", "u45", "fit"):
        shared.check_shared_failure(output)
        row, per_channel = shared.score_boundary(visual, states[name]["boundary"], state_name=name,
                                                  recorded=shared.EXPECTED_LOSSES[name])
        row.update(shared.common_metrics(states[name], target, states["fit"]))
        rows.append(row)
        channels.extend(per_channel)
        print(f"{name}: A={row['total_A']:.10f}, T={row['texture_A']:.10f}, S={row['structure_A']:.10f}; "
              f"B={row['total_B']:.10f}", flush=True)
        shared.memory_record(8)
    for group in ("A", "B"):
        for row, rank in zip(rows, shared.tolerant_ranks([r[f"total_{group}"] for r in rows])):
            row[f"rank_{group}"] = float(rank)
    pairs = pairwise_rows(rows)
    first = pairs[0]
    shared.require_score(abs(first["delta_texture_A"] + first["delta_structure_A"] + .0329686403) <= shared.TOLERANCE,
                         "u0 to u45 attribution does not close")
    reports = output / "reports"
    shared.io.write_csv(reports / "weights.csv", shared.weight_rows(visual))
    shared.io.write_csv(reports / "channel_contributions.csv", channels)
    shared.io.write_csv(reports / "state_scores.csv", rows)
    shared.io.write_csv(reports / "pairwise_attribution.csv", pairs)
    summary.update(complete=True, status="complete", physical_forward_calls=0, gradient_calls=0,
                   visual_loss=visual.metadata, fixed_structure_multipliers={"A": 1, "B": 2},
                   reference_for_unqualified_metrics="original Target", fit_metric_suffix="_to_fit",
                   boundary_beta=10., bbox=[0, 50, 4, 253], sources=sources, self_score=self_score,
                   states=rows, pairwise=pairs, elapsed_seconds=time.perf_counter() - started,
                   morphology_reference=str(Path(args.comparison_root) / "figures/morphology_with_fit_reference.png"),
                   **shared.memory_record(8))
    shared.io.write_json(reports / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison-root", "target-boundary", "target-archive", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    output = shared.prepare_output(args.output_dir)
    summary = {"complete": False, "status": "building", "source_commit": args.source_commit,
               "physical_forward_calls": 0, "gradient_calls": 0}
    shared.io.write_json(output / "reports/summary.json", summary)
    try:
        run(args, output, summary)
    except Exception as error:
        shared.record_failure(output, summary, error)
        raise


if __name__ == "__main__":
    main()
