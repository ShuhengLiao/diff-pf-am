"""Render the saved Mozaffar initialization-strength diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    plot_swiglu_function_space_2um as base_plotter,
)


ALPHA_COLOR = "#2166AC"
ALPHA_ONE_COLOR = "#B2182B"
PRODUCTION_COLOR = "#4D4D4D"
TARGET_COLOR = "#202124"
LOW_BOUND_COLOR = "#2166AC"
HIGH_BOUND_COLOR = "#B2182B"


def _load_artifacts(arrays_path, summary_path):
    with np.load(Path(arrays_path), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    expected = {
        "alphas": (6,),
        "seeds": (100,),
        "tau_active": (134,),
        "target_power": (134,),
        "sweep_raw": (6, 100, 134),
        "sweep_power": (6, 100, 134),
        "reference_raw": (6, 134),
        "reference_power": (6, 134),
        "singular_values": (6, 134),
        "leading_left_modes": (6, 134, 6),
    }
    for name, shape in expected.items():
        if name not in arrays or arrays[name].shape != shape:
            raise RuntimeError(f"artifact {name} shape changed")
        if not np.all(np.isfinite(arrays[name])):
            raise RuntimeError(f"artifact {name} is nonfinite")
    np.testing.assert_allclose(
        arrays["alphas"], summary["alphas"], rtol=0.0, atol=1.0e-7
    )
    if arrays["seeds"].tolist() != list(range(100)):
        raise RuntimeError("seed order changed")
    return arrays, summary


def _case(summary, alpha):
    return summary["alpha_cases"][f"{float(alpha):.2f}"]


def render_seed_sweeps(arrays, output_path):
    base_plotter._configure_style()
    alphas = arrays["alphas"]
    tau = arrays["tau_active"]
    target = arrays["target_power"]
    power = arrays["sweep_power"]
    figure, axes = plt.subplots(
        2,
        3,
        sharex=True,
        sharey=True,
        figsize=(180.0 / 25.4, 108.0 / 25.4),
        gridspec_kw={"hspace": 0.22, "wspace": 0.14},
    )
    for index, (axis, alpha) in enumerate(zip(axes.ravel(), alphas, strict=True)):
        color = ALPHA_ONE_COLOR if np.isclose(alpha, 1.0) else ALPHA_COLOR
        for seed, curve in enumerate(power[index]):
            if seed == 1:
                continue
            axis.plot(tau, curve, color=color, alpha=0.075, linewidth=0.45)
        axis.plot(
            tau,
            power[index, 1],
            color=color,
            linewidth=1.45,
            label="Seed 1" if index == 0 else None,
            zorder=3,
        )
        axis.plot(
            tau,
            target,
            color=TARGET_COLOR,
            linewidth=1.0,
            linestyle="--",
            label="600 to 100 W" if index == 0 else None,
            zorder=4,
        )
        axis.text(
            0.04,
            0.92,
            rf"$\alpha={alpha:.2f}$",
            transform=axis.transAxes,
            ha="left",
            va="top",
            color=TARGET_COLOR,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1000.0)
        base_plotter._style_axis(axis)
    for axis in axes[-1]:
        axis.set_xlabel(r"Normalized time $\tau$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$P$ (W)")
    axes[0, 0].legend(loc="lower left", frameon=False)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.13, top=0.98)
    base_plotter._apply_relative_frame_style(axes.ravel())
    base_plotter._save(figure, output_path)


def render_alpha_statistics(arrays, summary, output_path):
    base_plotter._configure_style()
    alphas = arrays["alphas"].astype(np.float64)
    standard_deviation = np.asarray(
        [
            _case(summary, alpha)["seed_sweep"]["distributions"]["power_std_W"][
                "median"
            ]
            for alpha in alphas
        ]
    )
    peak_to_peak = np.asarray(
        [
            _case(summary, alpha)["seed_sweep"]["distributions"][
                "power_peak_to_peak_W"
            ]["median"]
            for alpha in alphas
        ]
    )
    low_count = np.asarray(
        [
            _case(summary, alpha)["seed_sweep"]["low_bound_seed_count"]
            for alpha in alphas
        ]
    )
    high_count = np.asarray(
        [
            _case(summary, alpha)["seed_sweep"]["high_bound_seed_count"]
            for alpha in alphas
        ]
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(180.0 / 25.4, 60.0 / 25.4),
        gridspec_kw={"wspace": 0.32},
    )
    axes[0].plot(alphas, standard_deviation, color=ALPHA_COLOR, marker="o")
    axes[0].scatter(
        [alphas[-1]], [standard_deviation[-1]], color=ALPHA_ONE_COLOR, zorder=3
    )
    axes[0].set_ylabel(r"Median std. of $P$ (W)")
    axes[1].plot(alphas, peak_to_peak, color=ALPHA_COLOR, marker="o")
    axes[1].scatter(
        [alphas[-1]], [peak_to_peak[-1]], color=ALPHA_ONE_COLOR, zorder=3
    )
    axes[1].set_ylabel(r"Median peak-to-peak $P$ (W)")
    axes[2].plot(
        alphas,
        low_count,
        color=LOW_BOUND_COLOR,
        marker="o",
        label=r"$P_{\min}<50$ W",
    )
    axes[2].plot(
        alphas,
        high_count,
        color=HIGH_BOUND_COLOR,
        marker="s",
        label=r"$P_{\max}>950$ W",
    )
    axes[2].set_ylabel("Seed count")
    axes[2].set_ylim(bottom=0.0)
    axes[2].legend(loc="best", frameon=False)
    for axis in axes:
        axis.set_xlim(0.22, 1.03)
        axis.set_xticks(alphas)
        axis.set_xlabel(r"Strength $\alpha$")
        base_plotter._style_axis(axis)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.20, top=0.98)
    base_plotter._apply_relative_frame_style(axes)
    base_plotter._save(figure, output_path)


def render_function_space(arrays, summary, output_path):
    base_plotter._configure_style()
    alphas = arrays["alphas"].astype(np.float64)
    production = summary["production_baseline"]["reference"]
    effective_rank = np.asarray(
        [
            _case(summary, alpha)["reference"][
                "participation_ratio_effective_rank"
            ]
            for alpha in alphas
        ]
    )
    top_one = 100.0 * np.asarray(
        [
            _case(summary, alpha)["reference"]["squared_energy_fractions"][
                "top_1"
            ]
            for alpha in alphas
        ]
    )
    high_low_ratio = 100.0 * np.asarray(
        [
            _case(summary, alpha)["reference"]["couplings"][
                "high_low_over_constant"
            ]
            for alpha in alphas
        ]
    )
    production_values = (
        production["participation_ratio_effective_rank"],
        100.0 * production["squared_energy_fractions"]["top_1"],
        100.0 * production["couplings"]["high_low_over_constant"],
    )
    values = (effective_rank, top_one, high_low_ratio)
    labels = ("Effective rank", "Top-1 energy (%)", "HL / constant (%)")
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(180.0 / 25.4, 60.0 / 25.4),
        gridspec_kw={"wspace": 0.32},
    )
    for index, (axis, metric, label, baseline) in enumerate(
        zip(axes, values, labels, production_values, strict=True)
    ):
        axis.plot(
            alphas,
            metric,
            color=ALPHA_COLOR,
            marker="o",
            label="Mozaffar scaled" if index == 0 else None,
        )
        axis.scatter(
            [alphas[-1]], [metric[-1]], color=ALPHA_ONE_COLOR, zorder=3
        )
        axis.axhline(
            baseline,
            color=PRODUCTION_COLOR,
            linestyle="--",
            linewidth=1.0,
            label="Production" if index == 0 else None,
        )
        axis.set_xlim(0.22, 1.03)
        axis.set_xticks(alphas)
        axis.set_xlabel(r"Strength $\alpha$")
        axis.set_ylabel(label)
        base_plotter._style_axis(axis)
    axes[0].legend(loc="best", frameon=False)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.20, top=0.98)
    base_plotter._apply_relative_frame_style(axes)
    base_plotter._save(figure, output_path)


def render_all(arrays_path, summary_path, figure_dir):
    arrays, summary = _load_artifacts(arrays_path, summary_path)
    output = Path(figure_dir)
    paths = {
        "mozaffar_alpha_seed_sweeps": output / "mozaffar_alpha_seed_sweeps.png",
        "mozaffar_alpha_statistics": output / "mozaffar_alpha_statistics.png",
        "mozaffar_alpha_function_space": output
        / "mozaffar_alpha_function_space.png",
    }
    render_seed_sweeps(arrays, paths["mozaffar_alpha_seed_sweeps"])
    render_alpha_statistics(arrays, summary, paths["mozaffar_alpha_statistics"])
    render_function_space(arrays, summary, paths["mozaffar_alpha_function_space"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    for name, path in render_all(
        arguments.arrays, arguments.summary, arguments.figure_dir
    ).items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
