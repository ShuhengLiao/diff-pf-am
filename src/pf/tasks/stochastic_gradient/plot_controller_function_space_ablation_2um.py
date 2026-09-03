"""Render the controller function-space ablation from saved artifacts only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    plot_swiglu_function_space_2um as base_plotter,
)


CASE_ORDER = (
    "production_swiglu",
    "swiglu_no_output_bias",
    "mozaffar_repo",
)
CASE_LABELS = {
    "production_swiglu": "Production",
    "swiglu_no_output_bias": "No output bias",
    "mozaffar_repo": "Mozaffar repo",
}
CASE_SHORT_LABELS = {
    "production_swiglu": "Prod.",
    "swiglu_no_output_bias": "No bias",
    "mozaffar_repo": "Mozaffar",
}
CASE_COLORS = {
    "production_swiglu": "#4D4D4D",
    "swiglu_no_output_bias": "#2166AC",
    "mozaffar_repo": "#B2182B",
}
SWEEP_KEYS = {
    "production_swiglu": (
        "production_sweep_power",
        "production_sweep_is_reference",
    ),
    "swiglu_no_output_bias": (
        "no_bias_sweep_power",
        "no_bias_sweep_is_reference",
    ),
    "mozaffar_repo": (
        "mozaffar_sweep_power",
        "mozaffar_sweep_is_reference",
    ),
}
SPECTRUM_KEYS = {
    "production_swiglu": "production_singular_values",
    "swiglu_no_output_bias": "no_bias_singular_values",
    "mozaffar_repo": "mozaffar_singular_values",
}
MODE_KEYS = {
    "production_swiglu": "production_leading_left_modes",
    "swiglu_no_output_bias": "no_bias_leading_left_modes",
    "mozaffar_repo": "mozaffar_leading_left_modes",
}


def _load_artifacts(arrays_path, summary_path):
    with np.load(Path(arrays_path), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if arrays["tau_active"].shape != (134,):
        raise RuntimeError("expected 134 active time bins")
    for case in CASE_ORDER:
        power_key, reference_key = SWEEP_KEYS[case]
        if arrays[power_key].shape != (100, 134):
            raise RuntimeError(f"{case} seed sweep shape changed")
        if int(np.sum(arrays[reference_key])) != 1:
            raise RuntimeError(f"{case} must identify one reference seed")
        if arrays[SPECTRUM_KEYS[case]].shape != (134,):
            raise RuntimeError(f"{case} singular spectrum shape changed")
        if arrays[MODE_KEYS[case]].shape != (134, 6):
            raise RuntimeError(f"{case} leading-mode shape changed")
    if set(summary["cases"]) != set(CASE_ORDER):
        raise RuntimeError("summary cases changed")
    return arrays, summary


def render_seed_sweep_compare(arrays, output_path):
    base_plotter._configure_style()
    tau = arrays["tau_active"]
    figure, axes = plt.subplots(
        1,
        3,
        sharex=True,
        sharey=True,
        figsize=(180.0 / 25.4, 60.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for axis, case in zip(axes, CASE_ORDER, strict=True):
        power_key, reference_key = SWEEP_KEYS[case]
        power = arrays[power_key]
        reference = arrays[reference_key].astype(bool)
        for curve in power[~reference]:
            axis.plot(
                tau,
                curve,
                color=CASE_COLORS[case],
                alpha=0.10,
                linewidth=0.55,
            )
        axis.plot(
            tau,
            power[reference][0],
            color=CASE_COLORS[case],
            linewidth=1.75,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1000.0)
        axis.set_xlabel(r"Normalized time $\tau$")
        axis.set_title(CASE_LABELS[case])
        base_plotter._style_axis(axis)
    axes[0].set_ylabel(r"$P$ (W)")
    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.86)
    base_plotter._apply_relative_frame_style(axes)
    base_plotter._save(figure, output_path)


def render_jacobian_spectrum_compare(arrays, output_path):
    base_plotter._configure_style()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(166.0 / 25.4, 62.0 / 25.4),
        gridspec_kw={"wspace": 0.31},
    )
    for case in CASE_ORDER:
        singular_values = arrays[SPECTRUM_KEYS[case]].astype(np.float64)
        index = np.arange(1, singular_values.size + 1)
        positive = singular_values > 0.0
        axes[0].plot(
            index[positive],
            singular_values[positive],
            color=CASE_COLORS[case],
            label=CASE_LABELS[case],
        )
        axes[1].plot(
            index[positive],
            singular_values[positive] / singular_values[0],
            color=CASE_COLORS[case],
            label=CASE_LABELS[case],
        )
    for axis in axes:
        axis.set_yscale("log")
        axis.set_xlim(1, 134)
        axis.set_xlabel("Mode index")
        base_plotter._style_axis(axis)
    axes[0].set_ylabel("Singular value (W)")
    axes[0].set_title("Physical-W Jacobian")
    axes[1].set_ylabel(r"Relative singular value $s_i/s_1$")
    axes[1].set_title("Normalized spectrum")
    axes[1].legend(loc="best", frameon=False)
    figure.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.87)
    base_plotter._apply_relative_frame_style(axes)
    base_plotter._save(figure, output_path)


def render_leading_modes_compare(arrays, output_path):
    base_plotter._configure_style()
    tau = arrays["tau_active"]
    all_modes = np.concatenate(
        [arrays[MODE_KEYS[case]].reshape(-1) for case in CASE_ORDER]
    )
    limit = 1.05 * float(np.max(np.abs(all_modes)))
    figure, axes = plt.subplots(
        3,
        6,
        sharex=True,
        sharey=True,
        figsize=(180.0 / 25.4, 112.0 / 25.4),
        gridspec_kw={"hspace": 0.25, "wspace": 0.15},
    )
    for row, case in enumerate(CASE_ORDER):
        modes = arrays[MODE_KEYS[case]]
        for mode in range(6):
            axis = axes[row, mode]
            axis.plot(tau, modes[:, mode], color=CASE_COLORS[case], linewidth=1.1)
            axis.axhline(0.0, color="#A6A6A6", linewidth=0.55)
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(-limit, limit)
            if row == 0:
                axis.set_title(rf"$U_{{{mode + 1}}}$")
            if row == 2:
                axis.set_xlabel(r"$\tau$")
            if mode == 0:
                axis.set_ylabel(CASE_SHORT_LABELS[case])
            base_plotter._style_axis(axis)
    figure.subplots_adjust(left=0.07, right=0.995, bottom=0.12, top=0.93)
    base_plotter._apply_relative_frame_style(axes.ravel())
    base_plotter._save(figure, output_path)


def _case_metric(summary, case, path):
    value = summary["cases"][case]
    for key in path:
        value = value[key]
    return float(value)


def render_function_space_summary(summary, output_path):
    base_plotter._configure_style()
    x = np.arange(len(CASE_ORDER))
    colors = [CASE_COLORS[case] for case in CASE_ORDER]
    labels = [CASE_SHORT_LABELS[case] for case in CASE_ORDER]
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(180.0 / 25.4, 102.0 / 25.4),
        gridspec_kw={"hspace": 0.47, "wspace": 0.34},
    )

    standard_deviation = [
        _case_metric(summary, case, ("curve", "power_std_W"))
        for case in CASE_ORDER
    ]
    peak_to_peak = [
        _case_metric(summary, case, ("curve", "power_peak_to_peak_W"))
        for case in CASE_ORDER
    ]
    width = 0.35
    axes[0, 0].bar(
        x - width / 2,
        standard_deviation,
        width,
        color=colors,
        alpha=0.75,
        label="Std.",
    )
    axes[0, 0].bar(
        x + width / 2,
        peak_to_peak,
        width,
        color=colors,
        alpha=1.0,
        hatch="///",
        label="Peak-to-peak",
    )
    axes[0, 0].set_ylabel(r"Reference $P$ variation (W)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend(loc="best", frameon=False)

    metrics = (
        (
            axes[0, 1],
            ("participation_ratio_effective_rank",),
            "Effective rank",
            False,
            1.0,
        ),
        (
            axes[0, 2],
            ("squared_energy_fractions", "top_1"),
            "Top-1 squared energy (%)",
            False,
            100.0,
        ),
        (
            axes[1, 0],
            ("couplings", "constant"),
            "Constant coupling",
            True,
            1.0,
        ),
        (
            axes[1, 1],
            ("couplings", "high_low"),
            "High-to-Low coupling",
            True,
            1.0,
        ),
        (
            axes[1, 2],
            ("couplings", "high_low_over_constant"),
            "HL / constant (%)",
            False,
            100.0,
        ),
    )
    for axis, path, ylabel, log_scale, scale in metrics:
        values = [_case_metric(summary, case, path) * scale for case in CASE_ORDER]
        axis.bar(x, values, color=colors, width=0.64)
        axis.set_ylabel(ylabel)
        if log_scale:
            axis.set_yscale("log")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=18, ha="right", rotation_mode="anchor")
        base_plotter._style_axis(axis)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.15, top=0.98)
    base_plotter._apply_relative_frame_style(axes.ravel())
    base_plotter._save(figure, output_path)


def render_all(arrays_path, summary_path, figure_dir):
    arrays, summary = _load_artifacts(arrays_path, summary_path)
    output = Path(figure_dir)
    paths = {
        "controller_seed_sweep_compare": output
        / "controller_seed_sweep_compare.png",
        "controller_jacobian_spectrum_compare": output
        / "controller_jacobian_spectrum_compare.png",
        "controller_leading_modes_compare": output
        / "controller_leading_modes_compare.png",
        "controller_function_space_summary": output
        / "controller_function_space_summary.png",
    }
    render_seed_sweep_compare(arrays, paths["controller_seed_sweep_compare"])
    render_jacobian_spectrum_compare(
        arrays, paths["controller_jacobian_spectrum_compare"]
    )
    render_leading_modes_compare(arrays, paths["controller_leading_modes_compare"])
    render_function_space_summary(summary, paths["controller_function_space_summary"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    for name, path in render_all(
        arguments.arrays,
        arguments.summary,
        arguments.figure_dir,
    ).items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
