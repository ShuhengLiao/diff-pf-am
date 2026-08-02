"""Publication-style diagnostics for the statistical design runners."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


REFERENCE_COLOR = "#303030"
CANDIDATE_COLOR = "#0072B2"
ASPECT_COLOR = "#D55E00"
INITIAL_COLOR = "#999999"
ZERO_COLOR = "#777777"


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
            "font.size": 8.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_figure(figure, path):
    path = Path(path)
    stem = path.with_suffix("")
    figure.savefig(stem.with_suffix(".png"), dpi=600)
    figure.savefig(stem.with_suffix(".svg"))
    figure.savefig(stem.with_suffix(".pdf"))


def plot_diagnostics(
    path,
    history,
    power,
    reference,
    candidate,
    *,
    initial=None,
    initial_power=None,
    comparison_power=None,
    comparison_power_label=None,
    control_indices=None,
    reference_control_values=None,
    candidate_control_values=None,
    initial_control_values=None,
    power_stop_index=None,
    reference_label="Reference",
    candidate_label="Candidate",
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _configure_style()
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(7.20, 5.15),
        constrained_layout=True,
    )
    iterations = np.asarray([row["iteration"] for row in history])
    total_loss = np.asarray([row["loss"] for row in history])
    aspect_loss = np.asarray([row["aspect"] for row in history])
    if np.any(total_loss <= 0.0) or np.any(aspect_loss <= 0.0):
        raise ValueError("log-scale loss curves require strictly positive values")
    axes[0, 0].plot(
        iterations,
        total_loss,
        color=REFERENCE_COLOR,
        linewidth=1.65,
        label="Total",
    )
    axes[0, 0].plot(
        iterations,
        aspect_loss,
        color=ASPECT_COLOR,
        linewidth=1.65,
        label="Aspect",
    )
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend(frameon=False, handlelength=2.0)

    stop = None if power_stop_index is None else int(power_stop_index) + 1
    if comparison_power is not None:
        axes[0, 1].plot(
            np.asarray(comparison_power)[:stop],
            color=REFERENCE_COLOR,
            linewidth=1.65,
            label=comparison_power_label or reference_label,
        )
    if initial_power is not None:
        axes[0, 1].plot(
            np.asarray(initial_power)[:stop],
            color=INITIAL_COLOR,
            linewidth=1.45,
            linestyle="--",
            label="Initial",
        )
    axes[0, 1].plot(
        np.asarray(power)[:stop],
        color=CANDIDATE_COLOR,
        linewidth=1.65,
        label=candidate_label,
    )
    if control_indices is not None:
        control_indices = np.asarray(control_indices)
        if reference_control_values is not None:
            axes[0, 1].plot(
                control_indices,
                np.asarray(reference_control_values),
                linestyle="none",
                marker="o",
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=REFERENCE_COLOR,
                markeredgewidth=1.0,
                label="_nolegend_",
                zorder=4,
            )
        if candidate_control_values is not None:
            axes[0, 1].plot(
                control_indices,
                np.asarray(candidate_control_values),
                linestyle="none",
                marker="o",
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=CANDIDATE_COLOR,
                markeredgewidth=1.0,
                label="_nolegend_",
                zorder=4,
            )
        if initial_control_values is not None:
            axes[0, 1].plot(
                control_indices,
                np.asarray(initial_control_values),
                linestyle="none",
                marker="o",
                markersize=3.6,
                markerfacecolor="white",
                markeredgecolor=INITIAL_COLOR,
                markeredgewidth=1.0,
                label="_nolegend_",
                zorder=4,
            )
    axes[0, 1].set_xlabel("Time step")
    axes[0, 1].set_ylabel("Power (W)")
    axes[0, 1].legend(frameon=False, handlelength=2.0)

    x = np.arange(candidate.aspect_xz_by_x.size)
    if initial is not None:
        axes[1, 0].plot(
            x,
            np.asarray(initial.aspect_xz_by_x),
            color=INITIAL_COLOR,
            linewidth=1.45,
            linestyle="--",
            label="Initial",
        )
    axes[1, 0].plot(
        x,
        np.asarray(reference.aspect_xz_by_x),
        color=REFERENCE_COLOR,
        linewidth=1.65,
        label=reference_label,
    )
    axes[1, 0].plot(
        x,
        np.asarray(candidate.aspect_xz_by_x),
        color=CANDIDATE_COLOR,
        linewidth=1.65,
        label=candidate_label,
    )
    axes[1, 0].axhline(0.0, color=ZERO_COLOR, linewidth=1.0, linestyle="--")
    axes[1, 0].set_xlabel("Scan bin")
    axes[1, 0].set_ylabel(r"XZ  $\log(\ell_z/\ell_x)$")
    axes[1, 0].legend(frameon=False, handlelength=2.0)

    if initial is not None:
        axes[1, 1].plot(
            x,
            np.asarray(initial.aspect_yz_by_x),
            color=INITIAL_COLOR,
            linewidth=1.45,
            linestyle="--",
            label="Initial",
        )
    axes[1, 1].plot(
        x,
        np.asarray(reference.aspect_yz_by_x),
        color=REFERENCE_COLOR,
        linewidth=1.65,
        label=reference_label,
    )
    axes[1, 1].plot(
        x,
        np.asarray(candidate.aspect_yz_by_x),
        color=CANDIDATE_COLOR,
        linewidth=1.65,
        label=candidate_label,
    )
    axes[1, 1].axhline(0.0, color=ZERO_COLOR, linewidth=1.0, linestyle="--")
    axes[1, 1].set_xlabel("Scan bin")
    axes[1, 1].set_ylabel(r"YZ  $\log(\ell_z/\ell_y)$")
    axes[1, 1].legend(frameon=False, handlelength=2.0)

    for panel_label, axis in zip("abcd", axes.flat):
        axis.grid(False)
        axis.tick_params(colors=REFERENCE_COLOR)
        for spine in axis.spines.values():
            spine.set_color(REFERENCE_COLOR)
        axis.text(
            -0.15,
            1.04,
            panel_label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    apply_relative_frame_style(axes.flat)
    _save_figure(figure, path)
    plt.close(figure)
