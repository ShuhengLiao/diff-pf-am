"""Publication-ready diagnostic figures for SHSH power design."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

def _set_style():
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_name = next(
        name
        for name in ("Arial", "Helvetica", "DejaVu Sans")
        if name in available_fonts
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_name,
            "mathtext.it": f"{font_name}:italic",
            "mathtext.bf": f"{font_name}:bold",
            "mathtext.cal": f"{font_name}:italic",
            "mathtext.sf": font_name,
            "mathtext.tt": font_name,
            "mathtext.fallback": "stix",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "axes.linewidth": 1.2,
            "axes.grid": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _frame(axis):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#111111")
    axis.tick_params(width=1.1, length=4.5, colors="#111111")


def _save_all(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_ipf_sections(
    initial_orientation_ids,
    target_orientation_ids,
    designed_orientation_ids,
    colors,
    stem,
):
    _set_style()
    images = (
        colors[np.asarray(initial_orientation_ids)],
        colors[np.asarray(target_orientation_ids)],
        colors[np.asarray(designed_orientation_ids)],
    )
    labels = ("Initial", "Target", "Designed")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for axis, image, label in zip(axes, images, labels):
        axis.imshow(image, origin="lower", aspect="auto", interpolation="nearest")
        axis.set_title(label, color="#111111", fontweight="bold")
        axis.set_xlabel("$x$ cell")
        axis.set_ylabel("$z$ cell")
        _frame(axis)
    _save_all(fig, stem)


def plot_shsh_modes(target_mean_shsh, designed_mean_shsh, stem):
    _set_style()
    target = np.asarray(target_mean_shsh)
    designed = np.asarray(designed_mean_shsh)
    fig, axes = plt.subplots(
        3, 6, figsize=(7.2, 5.8), constrained_layout=True
    )
    for mode in range(9):
        row = mode // 3
        column = 2 * (mode % 3)
        amplitude = max(
            float(np.max(np.abs(target[..., mode]))),
            float(np.max(np.abs(designed[..., mode]))),
            1.0e-12,
        )
        for offset, field, label in (
            (0, target[..., mode], "Target"),
            (1, designed[..., mode], "Designed"),
        ):
            axis = axes[row, column + offset]
            axis.imshow(
                field,
                origin="lower",
                aspect="auto",
                cmap="coolwarm",
                vmin=-amplitude,
                vmax=amplitude,
                interpolation="nearest",
            )
            axis.set_title(
                f"{label} $Z_{{{mode + 1}}}$",
                color="#111111",
                fontweight="bold",
            )
            axis.set_xlabel("$x$ cell")
            axis.set_ylabel("$z$ cell")
            _frame(axis)
    _save_all(fig, stem)


def plot_power(time_grid, target_power, designed_power, stem):
    _set_style()
    fig, axis = plt.subplots(figsize=(5.6, 3.5), constrained_layout=True)
    time_ms = np.asarray(time_grid) * 1.0e3
    axis.plot(time_ms, target_power, color="#111111", linewidth=2.0, label="Target")
    axis.plot(
        time_ms,
        designed_power,
        color="#0072B2",
        linewidth=2.0,
        label="Designed",
    )
    axis.set_xlabel("$t$ (ms)")
    axis.set_ylabel("$P$ (W)")
    axis.set_xlim(time_ms[0], time_ms[-1])
    axis.legend(loc="best")
    _frame(axis)
    _save_all(fig, stem)


def _plot_continuation_boundaries(axis, continuation_iterations):
    if continuation_iterations is None:
        return
    if np.isscalar(continuation_iterations):
        continuation_iterations = (continuation_iterations,)
    for index, iteration in enumerate(continuation_iterations):
        axis.axvline(
            iteration,
            color="#666666",
            linestyle="--",
            linewidth=1.3,
            label="Continuation boundary" if index == 0 else None,
        )


def plot_loss_history(history, stem, continuation_iteration=None):
    _set_style()
    iterations = np.asarray([row["iteration"] for row in history])
    fig, axis = plt.subplots(figsize=(5.8, 3.7), constrained_layout=True)
    for key, label, color in (
        ("total", "$L$", "#111111"),
        ("correlations", "$L_S$", "#0072B2"),
        ("variogram", "$L_{\\gamma^3}$", "#D55E00"),
        ("variation", "$L_V$", "#009E73"),
    ):
        values = np.maximum(
            np.asarray([row[key] for row in history]), 1.0e-30
        )
        axis.semilogy(
            iterations,
            values,
            linewidth=1.8,
            marker="o",
            markersize=3.5,
            markevery=max(1, len(iterations) // 10),
            label=label,
            color=color,
        )
    _plot_continuation_boundaries(axis, continuation_iteration)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Normalized descriptor loss")
    axis.legend(loc="best", ncol=2)
    _frame(axis)
    _save_all(fig, stem)


def plot_raw_loss_history(history, stem, continuation_iteration=None):
    _set_style()
    iterations = np.asarray([row["iteration"] for row in history])
    fig, axis = plt.subplots(figsize=(5.8, 3.7), constrained_layout=True)
    for key, label, color in (
        ("legacy_weighted_total", "Legacy weighted total", "#111111"),
        ("raw_correlations", "$L_S$", "#0072B2"),
        ("raw_variogram", "$L_{\\gamma^3}$", "#D55E00"),
        ("raw_variation", "$L_V$", "#009E73"),
    ):
        values = np.maximum(
            np.asarray([row[key] for row in history]), 1.0e-30
        )
        axis.semilogy(
            iterations,
            values,
            linewidth=1.8,
            marker="o",
            markersize=3.5,
            markevery=max(1, len(iterations) // 10),
            label=label,
            color=color,
        )
    _plot_continuation_boundaries(axis, continuation_iteration)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Raw descriptor loss")
    axis.legend(loc="best", ncol=2)
    _frame(axis)
    _save_all(fig, stem)
