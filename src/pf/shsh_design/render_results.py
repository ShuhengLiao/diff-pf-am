"""Render SHSH design figures locally from compact remote artifacts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from orix import plot
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d

from src.pf.shsh_design.plotting import (
    plot_ipf_sections,
    plot_loss_history,
    plot_power,
    plot_raw_loss_history,
    plot_shsh_modes,
)


def _ipf_z_colors(quaternions):
    orientations = Orientation(np.asarray(quaternions))
    color_key = plot.IPFColorKeyTSL(
        symmetry.Oh, Vector3d((0.0, 0.0, 1.0))
    )
    return np.asarray(color_key.orientation2color(orientations))


def _read_history(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = []
        for row in csv.DictReader(stream):
            rows.append(
                {
                    key: int(value) if key == "iteration" else float(value)
                    for key, value in row.items()
                }
            )
    return rows


def render_stage(stage_directory):
    stage_directory = Path(stage_directory)
    numpy_directory = stage_directory / "numpy"
    report_directory = stage_directory / "reports"
    figure_directory = stage_directory / "figures"
    visualization = np.load(numpy_directory / "visualization.npz")
    power = np.load(numpy_directory / "power.npz")
    history = _read_history(report_directory / "loss_history.csv")
    colors = _ipf_z_colors(visualization["quaternions"])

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
        history,
        figure_directory / "loss_convergence",
    )
    plot_raw_loss_history(
        history,
        figure_directory / "raw_loss_convergence",
    )
    print(f"rendered {figure_directory.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    options = parser.parse_args()
    root = options.result_directory
    if (root / "numpy" / "visualization.npz").exists():
        stage_directories = [root]
    else:
        stage_directories = sorted(
            path
            for path in root.iterdir()
            if (path / "numpy" / "visualization.npz").exists()
        )
    if not stage_directories:
        raise FileNotFoundError(
            f"no compact stage artifacts found under {root}"
        )
    for stage_directory in stage_directories:
        render_stage(stage_directory)


if __name__ == "__main__":
    main()
