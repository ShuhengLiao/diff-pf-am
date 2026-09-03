"""Render the saved production SwiGLU function-space diagnostic artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PRODUCTION_COLOR = "#B2182B"
PRIMARY_COLOR = "#2166AC"
SECONDARY_COLOR = "#4D9221"
NEUTRAL_COLOR = "#7A7A7A"
FRAME_COLOR = "#202124"


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "lines.linewidth": 1.35,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        direction="in",
        top=False,
        right=False,
        color=FRAME_COLOR,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _apply_relative_frame_style(axes):
    if hasattr(axes, "spines"):
        axes = (axes,)
    else:
        axes = tuple(axes)
    for figure in {axis.figure for axis in axes}:
        figure.canvas.draw()
    for axis in axes:
        bounds = axis.get_window_extent()
        short_side_points = min(bounds.width, bounds.height) * 72.0 / axis.figure.dpi
        frame_width = 0.011 * short_side_points
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(FRAME_COLOR)
            spine.set_linewidth(frame_width)
        axis.tick_params(
            axis="both",
            which="major",
            direction="in",
            width=0.70 * frame_width,
            length=2.60 * frame_width,
            top=False,
            right=False,
        )


def _save(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _load_artifacts(arrays_path, summary_path):
    with np.load(Path(arrays_path), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if arrays["sweep_power"].shape != (100, 134):
        raise RuntimeError("seed sweep must contain 100 curves on 134 active bins")
    if int(np.sum(arrays["sweep_is_production"])) != 1:
        raise RuntimeError("seed sweep must identify one production curve")
    if arrays["leading_left_modes"].shape != (134, 6):
        raise RuntimeError("six leading left singular modes are required")
    return arrays, summary


def render_kaiming_seed_sweep_power(arrays, output_path):
    _configure_style()
    tau = arrays["tau_active"]
    power = arrays["sweep_power"]
    production = arrays["sweep_is_production"].astype(bool)
    figure, axis = plt.subplots(figsize=(92.0 / 25.4, 62.0 / 25.4))
    for curve in power[~production]:
        axis.plot(tau, curve, color=NEUTRAL_COLOR, alpha=0.14, linewidth=0.65)
    axis.plot(
        tau,
        power[production][0],
        color=PRODUCTION_COLOR,
        linewidth=1.8,
        label="Production seed",
        zorder=3,
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save(figure, output_path)


def render_kaiming_seed_statistics(arrays, output_path):
    _configure_style()
    power = arrays["sweep_power"].astype(np.float64)
    production = arrays["sweep_is_production"].astype(bool)
    means = np.mean(power, axis=1)
    standard_deviations = np.std(power, axis=1)
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 62.0 / 25.4))
    axis.scatter(
        means[~production],
        standard_deviations[~production],
        s=15.0,
        color=PRIMARY_COLOR,
        alpha=0.55,
        edgecolors="none",
        label="Diagnostic seeds",
    )
    axis.scatter(
        means[production],
        standard_deviations[production],
        s=32.0,
        facecolor=PRODUCTION_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Production seed",
    )
    axis.set_xlabel(r"Mean $P$ (W)")
    axis.set_ylabel(r"Temporal std. of $P$ (W)")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save(figure, output_path)


def render_hidden_temporal_activity(arrays, output_path):
    _configure_style()
    tau = arrays["tau_active"]
    hidden = (arrays["hidden1"].T, arrays["hidden2"].T)
    limits = [max(float(np.max(np.abs(values))), 1.0e-8) for values in hidden]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(178.0 / 25.4, 66.0 / 25.4),
        gridspec_kw={"wspace": 0.31},
    )
    for axis, values, limit, label in zip(
        axes,
        hidden,
        limits,
        ("First SwiGLU block", "Second SwiGLU block"),
        strict=True,
    ):
        image = axis.imshow(
            values,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=(float(tau[0]), float(tau[-1]), 0.5, 16.5),
            interpolation="nearest",
        )
        axis.set_xlabel(r"Normalized time $\tau$")
        axis.set_ylabel("Channel")
        axis.set_yticks((1, 4, 8, 12, 16))
        axis.set_title(label)
        colorbar = figure.colorbar(image, ax=axis, pad=0.025, fraction=0.05)
        colorbar.set_label("Activation")
        colorbar.ax.tick_params(direction="in", width=0.7, length=2.0)
        colorbar.outline.set_linewidth(0.7)
        _style_axis(axis)
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.18, top=0.88)
    _apply_relative_frame_style(axes)
    _save(figure, output_path)


def render_output_head_contributions(arrays, output_path):
    _configure_style()
    tau = arrays["tau_active"]
    contributions = arrays["output_head_contributions"]
    contribution_sum = arrays["output_head_contribution_sum"]
    random_power = arrays["random_head_power"].astype(np.float64)
    production_power = arrays["production_power"].astype(np.float64)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(178.0 / 25.4, 66.0 / 25.4),
        gridspec_kw={"wspace": 0.30},
    )
    colors = plt.get_cmap("tab20")(np.linspace(0.0, 1.0, 16))
    for channel in range(16):
        axes[0].plot(
            tau,
            contributions[:, channel],
            color=colors[channel],
            linewidth=0.75,
            alpha=0.82,
        )
    axes[0].plot(
        tau,
        contribution_sum,
        color=PRIMARY_COLOR,
        linewidth=1.7,
        label=r"$\sum_j c_j$",
    )
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel(r"Normalized time $\tau$")
    axes[0].set_ylabel("Raw contribution")
    axes[0].set_title("Production head contributions")
    axes[0].legend(loc="best", frameon=False)

    random_std = np.std(random_power, axis=1)
    random_peak_to_peak = np.ptp(random_power, axis=1)
    axes[1].scatter(
        random_std,
        random_peak_to_peak,
        s=16.0,
        color=SECONDARY_COLOR,
        alpha=0.58,
        edgecolors="none",
        label="Random heads",
    )
    axes[1].scatter(
        [np.std(production_power)],
        [np.ptp(production_power)],
        s=34.0,
        color=PRODUCTION_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Production head",
    )
    axes[1].set_xlabel(r"Temporal std. of $P$ (W)")
    axes[1].set_ylabel(r"Peak-to-peak $P$ (W)")
    axes[1].set_title("Fixed hidden representation")
    axes[1].legend(loc="best", frameon=False)
    for axis in axes:
        _style_axis(axis)
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.88)
    _apply_relative_frame_style(axes)
    _save(figure, output_path)


def render_jacobian_singular_spectrum(arrays, output_path):
    _configure_style()
    singular_values = arrays["singular_values"].astype(np.float64)
    index = np.arange(1, singular_values.size + 1)
    cumulative = np.cumsum(singular_values**2) / np.sum(singular_values**2)
    positive = singular_values > 0.0
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(166.0 / 25.4, 62.0 / 25.4),
        gridspec_kw={"wspace": 0.30},
    )
    axes[0].plot(index[positive], singular_values[positive], color=PRIMARY_COLOR)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Mode index")
    axes[0].set_ylabel("Singular value")
    axes[0].set_xlim(1, singular_values.size)
    axes[0].set_title("Jacobian spectrum")
    leading_count = 10
    axes[1].plot(
        index[:leading_count],
        cumulative[:leading_count],
        color=PRODUCTION_COLOR,
        marker="o",
        markersize=2.8,
    )
    axes[1].set_xlabel("Mode index")
    axes[1].set_ylabel("Cumulative squared energy")
    axes[1].set_xlim(1, leading_count)
    axes[1].set_ylim(0.99, 1.0002)
    axes[1].set_title("Leading-mode energy")
    for axis in axes:
        _style_axis(axis)
    figure.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.88)
    _apply_relative_frame_style(axes)
    _save(figure, output_path)


def render_jacobian_leading_power_modes(arrays, output_path):
    _configure_style()
    tau = arrays["tau_active"]
    modes = arrays["leading_left_modes"]
    singular_values = arrays["singular_values"]
    figure, axes = plt.subplots(
        2,
        3,
        sharex=True,
        figsize=(178.0 / 25.4, 104.0 / 25.4),
        gridspec_kw={"hspace": 0.42, "wspace": 0.28},
    )
    for mode, axis in enumerate(axes.ravel()):
        axis.plot(tau, modes[:, mode], color=PRIMARY_COLOR)
        axis.axhline(0.0, color="#A0A0A0", linewidth=0.7)
        axis.set_xlim(0.0, 1.0)
        axis.set_title(f"Mode {mode + 1}, s={singular_values[mode]:.2g}")
        axis.set_xlabel(r"Normalized time $\tau$")
        axis.set_ylabel(rf"$U_{{{mode + 1}}}$")
        _style_axis(axis)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.11, top=0.93)
    _apply_relative_frame_style(axes.ravel())
    _save(figure, output_path)


def render_all(arrays_path, summary_path, figure_dir):
    arrays, _ = _load_artifacts(arrays_path, summary_path)
    output = Path(figure_dir)
    paths = {
        "kaiming_seed_sweep_power": output / "kaiming_seed_sweep_power.png",
        "kaiming_seed_statistics": output / "kaiming_seed_statistics.png",
        "hidden_temporal_activity": output / "hidden_temporal_activity.png",
        "output_head_contributions": output / "output_head_contributions.png",
        "jacobian_singular_spectrum": output / "jacobian_singular_spectrum.png",
        "jacobian_leading_power_modes": output / "jacobian_leading_power_modes.png",
    }
    render_kaiming_seed_sweep_power(arrays, paths["kaiming_seed_sweep_power"])
    render_kaiming_seed_statistics(arrays, paths["kaiming_seed_statistics"])
    render_hidden_temporal_activity(arrays, paths["hidden_temporal_activity"])
    render_output_head_contributions(arrays, paths["output_head_contributions"])
    render_jacobian_singular_spectrum(arrays, paths["jacobian_singular_spectrum"])
    render_jacobian_leading_power_modes(
        arrays, paths["jacobian_leading_power_modes"]
    )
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
