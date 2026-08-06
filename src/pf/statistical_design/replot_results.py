"""Recreate completed statistical-design diagnostics from saved artifacts."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np

from src.pf.statistical_design.config import make_reduced_descriptor_config
from src.pf.statistical_design.descriptors import describe_statistical_volume
from src.pf.statistical_design.plotting import plot_diagnostics
from src.pf.statistical_design.problem import (
    initialize_power_controls,
    load_initial_eta,
    power_control_values,
)
from src.pf.statistical_design.workflow import evaluation_config, harden_eta


def _history(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return [
            {name: float(value) for name, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def _descriptor(arrays, prefix):
    return SimpleNamespace(
        aspect_xz_by_x=arrays[f"{prefix}_aspect_xz_by_x"],
        aspect_yz_by_x=arrays[f"{prefix}_aspect_yz_by_x"],
    )


def _initial_descriptor(result_directory):
    report = json.loads(
        (result_directory / "reports" / "report.json").read_text(encoding="utf-8")
    )
    seed = int(report.get("seed", report.get("candidate_seed")))
    training_config = make_reduced_descriptor_config(tuple(report["roi"]))
    config = evaluation_config(training_config)
    eta = load_initial_eta(seed)
    return jax.jit(
        lambda field: describe_statistical_volume(harden_eta(field), config)
    )(eta)


def replot_result(result_directory):
    result_directory = Path(result_directory)
    history = _history(result_directory / "logs" / "history.csv")
    with np.load(result_directory / "numpy" / "evaluation.npz") as arrays:
        control_indices = arrays["control_indices"] if "control_indices" in arrays else None
        if "target_power" in arrays:
            initial = (
                _descriptor(arrays, "initial_hard")
                if "initial_hard_aspect_xz_by_x" in arrays
                else _initial_descriptor(result_directory)
            )
            plot_diagnostics(
                result_directory / "figures" / "diagnostics.png",
                history,
                arrays["recovered_power"],
                _descriptor(arrays, "target_hard"),
                _descriptor(arrays, "candidate_hard"),
                initial=initial,
                initial_power=(
                    arrays["initial_power"] if "initial_power" in arrays else None
                ),
                comparison_power=arrays["target_power"],
                control_indices=control_indices,
                reference_control_values=(
                    arrays["target_control_values_w"]
                    if "target_control_values_w" in arrays
                    else None
                ),
                candidate_control_values=(
                    arrays["recovered_control_values_w"]
                    if "recovered_control_values_w" in arrays
                    else None
                ),
                initial_control_values=(
                    arrays["initial_control_values_w"]
                    if "initial_control_values_w" in arrays
                    else None
                ),
                power_stop_index=(
                    int(control_indices[-1]) if control_indices is not None else None
                ),
                reference_label="Target",
                candidate_label="Recovered",
            )
        else:
            initial = (
                _descriptor(arrays, "initial_hard")
                if "initial_hard_aspect_xz_by_x" in arrays
                else _initial_descriptor(result_directory)
            )
            power = arrays["power"]
            initial_controls = (
                arrays["initial_control_values_w"]
                if "initial_control_values_w" in arrays
                else np.asarray(
                    power_control_values(
                        initialize_power_controls(jax.random.PRNGKey(1))
                    )
                )
            )
            initial_power = (
                arrays["initial_power"]
                if "initial_power" in arrays
                else np.interp(
                    np.arange(power.size),
                    control_indices,
                    initial_controls,
                )
            )
            plot_diagnostics(
                result_directory / "figures" / "diagnostics.png",
                history,
                power,
                _descriptor(arrays, "baseline_hard"),
                _descriptor(arrays, "candidate_hard"),
                initial=initial,
                initial_power=initial_power,
                comparison_power=np.full_like(power, 200.0),
                control_indices=control_indices,
                reference_control_values=(
                    arrays["baseline_control_values_w"]
                    if "baseline_control_values_w" in arrays
                    else None
                ),
                candidate_control_values=(
                    arrays["designed_control_values_w"]
                    if "designed_control_values_w" in arrays
                    else None
                ),
                initial_control_values=initial_controls,
                power_stop_index=(
                    int(control_indices[-1]) if control_indices is not None else None
                ),
                reference_label="Baseline",
                candidate_label="Design",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_directories", nargs="+", type=Path)
    arguments = parser.parse_args()
    for result_directory in arguments.result_directories:
        replot_result(result_directory)


if __name__ == "__main__":
    main()
