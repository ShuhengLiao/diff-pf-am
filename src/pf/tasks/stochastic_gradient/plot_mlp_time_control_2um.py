"""Render the common PNG diagnostics for one 2 um MLP control run.

Figure contract:
    Core conclusion: show whether one backward rule descends the fixed pure-VGG
        morphology objective and what smooth power/speed controls it learns.
    Evidence: the full loss trajectory, u0/best/final controls, and retained
        Initial/Best/Final/Target hard morphology.
    Archetype: quantitative grid plus image plate; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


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
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.88,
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
        width=0.88,
        length=3.0,
        top=False,
        right=False,
        color="#202124",
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)


def _read_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render_loss(history_path, output_path, best_update):
    _configure_style()
    rows = _read_rows(history_path)
    updates = np.asarray([int(row["update"]) for row in rows])
    losses = np.asarray([float(row["L_VGG"]) for row in rows])
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, losses, color="#2166AC")
    axis.scatter(
        [best_update],
        [losses[best_update]],
        s=20.0,
        color="#B2182B",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.set_xlim(0, 50)
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def render_controls(control_path, output_path, best_update):
    _configure_style()
    with np.load(Path(control_path), allow_pickle=False) as archive:
        tau = np.asarray(archive["tau_visual"])
        power = np.asarray(archive["P_history"])
        velocity = np.asarray(archive["v_history"])
    if power.shape != (51, 257) or velocity.shape != (51, 257):
        raise RuntimeError("control history must contain 51 x 257 curves")
    figure, axes = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(89.0 / 25.4, 92.0 / 25.4),
        gridspec_kw={"hspace": 0.12},
    )
    selections = (
        (0, "u0", "#7F7F7F", "--"),
        (int(best_update), f"Best u{best_update}", "#2166AC", "-"),
        (50, "Final u50", "#B2182B", "-"),
    )
    for update, label, color, linestyle in selections:
        axes[0].plot(tau, power[update], color=color, linestyle=linestyle, label=label)
        axes[1].plot(
            tau, velocity[update], color=color, linestyle=linestyle, label=label
        )
    axes[1].axhline(700.0, color="#4D4D4D", linewidth=0.9, linestyle=":")
    axes[0].set_ylabel(r"$P$ (W)")
    axes[1].set_ylabel(r"$v$ (mm s$^{-1}$)")
    axes[1].set_xlabel(r"Normalized time $\tau$")
    axes[0].legend(loc="best", frameon=False, ncol=3)
    axes[0].set_ylim(50.0, 500.0)
    axes[1].set_ylim(100.0, 2000.0)
    for axis in axes:
        axis.set_xlim(0.0, 1.0)
        _style_axis(axis)
    figure.subplots_adjust(left=0.17, right=0.98, bottom=0.12, top=0.98)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def render_morphology(forward_states_path, output_path):
    from argparse import Namespace

    from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
        _draw_morphology,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _cross_init_morphology_fields,
    )

    _configure_style()
    with np.load(Path(forward_states_path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported MLP forward-state schema")
        labels = tuple(str(value) for value in archive["labels"])
        roles = tuple(str(value) for value in archive["state_roles"])
        eta = np.asarray(archive["eta"])
        maximum_temperature = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        colors = np.asarray(archive["colors"])
    if roles != ("initial", "best", "final", "target"):
        raise RuntimeError("MLP morphology states must be Initial/Best/Final/Target")
    if eta.shape[0] != 4 or maximum_temperature.shape[0] != 4:
        raise RuntimeError("MLP morphology archive must retain exactly four states")
    config = Namespace(
        spacing=spacing,
        nucleation=Namespace(liquidus_temperature=liquidus),
    )
    problem = {"shape_zyx": shape, "xz_index": xz_index, "config": config}
    fields = [
        _cross_init_morphology_fields(
            problem,
            {"eta": eta[index], "maximum_temperature": maximum_temperature[index]},
            colors,
        )
        for index in range(4)
    ]
    figure, axes = plt.subplots(
        1,
        4,
        squeeze=False,
        figsize=(244.0 / 25.4, 48.0 / 25.4),
        gridspec_kw={"wspace": 0.16},
    )
    axes = axes[0]
    for index, axis in enumerate(axes):
        _draw_morphology(axis, fields[index], show_x=True, show_z=index == 0)
        axis.text(
            0.5,
            1.04,
            labels[index],
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def render_all(output_dir, *, best_update):
    output = Path(output_dir)
    loss_path = output / "figures" / "loss_trajectory.png"
    controls_path = output / "figures" / "control_curves.png"
    morphology_path = output / "figures" / "morphology.png"
    render_loss(output / "reports" / "trajectory.csv", loss_path, best_update)
    render_controls(
        output / "numpy" / "control_curves.npz",
        controls_path,
        best_update,
    )
    render_morphology(
        output / "numpy" / "morphology_forward_states.npz",
        morphology_path,
    )
    return {
        "loss_figure": loss_path,
        "control_figure": controls_path,
        "morphology_figure": morphology_path,
    }
