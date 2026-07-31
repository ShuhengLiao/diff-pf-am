"""Render final continuation artifacts and merged loss histories locally."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.pf.shsh_design.plotting import (
    plot_ipf_sections,
    plot_loss_history,
    plot_power,
    plot_raw_loss_history,
    plot_shsh_modes,
)
from src.pf.shsh_design.render_results import _ipf_z_colors, _read_history


def _merge_histories(base_history, continuation_history):
    offset = int(base_history[-1]["iteration"]) + 1
    merged = list(base_history)
    for row in continuation_history:
        shifted = dict(row)
        shifted["iteration"] = int(row["iteration"]) + offset
        shifted["elapsed_seconds"] = (
            float(base_history[-1]["elapsed_seconds"])
            + float(row["elapsed_seconds"])
        )
        merged.append(shifted)
    return merged, offset


def _write_history(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def render(
    base_stage,
    continuation_stage,
    base_history_path=None,
    prior_restart_iterations=(),
):
    base_stage = Path(base_stage)
    continuation_stage = Path(continuation_stage)
    base_history_path = (
        base_stage / "reports" / "loss_history.csv"
        if base_history_path is None
        else Path(base_history_path)
    )
    base_history = _read_history(base_history_path)
    continuation_history = _read_history(
        continuation_stage / "reports" / "loss_history.csv"
    )
    merged_history, continuation_iteration = _merge_histories(
        base_history,
        continuation_history,
    )
    _write_history(
        base_stage
        / "reports"
        / f"loss_history_merged_{len(merged_history)}.csv",
        merged_history,
    )
    restart_iterations = (
        *prior_restart_iterations,
        continuation_iteration,
    )

    numpy_directory = continuation_stage / "numpy"
    visualization = np.load(numpy_directory / "visualization.npz")
    power = np.load(numpy_directory / "power.npz")
    colors = _ipf_z_colors(visualization["quaternions"])
    figure_directory = base_stage / "figures"

    plot_ipf_sections(
        visualization["initial_orientation_ids"],
        visualization["target_orientation_ids"],
        visualization["designed_orientation_ids"],
        colors,
        figure_directory / "ipf_xz_sections",
    )
    plot_shsh_modes(
        visualization["target_mean_shsh"],
        visualization["designed_mean_shsh"],
        figure_directory / "shsh_modes",
    )
    plot_power(
        power["time"],
        power["target"],
        power["designed"],
        figure_directory / "power_recovery",
    )
    plot_loss_history(
        merged_history,
        figure_directory / "loss_convergence",
        continuation_iteration=restart_iterations,
    )
    plot_raw_loss_history(
        merged_history,
        figure_directory / "raw_loss_convergence",
        continuation_iteration=restart_iterations,
    )
    print(
        f"rendered {len(merged_history)} iterations to "
        f"{figure_directory.resolve()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_stage", type=Path)
    parser.add_argument("continuation_stage", type=Path)
    parser.add_argument("--base-history", type=Path)
    parser.add_argument(
        "--prior-restart-iteration",
        action="append",
        default=[],
        type=int,
    )
    options = parser.parse_args()
    render(
        options.base_stage,
        options.continuation_stage,
        base_history_path=options.base_history,
        prior_restart_iterations=options.prior_restart_iteration,
    )


if __name__ == "__main__":
    main()
