"""Render the final cosine-target Time-Only versus Joint-ST diagnostics.

Figure contract:
    Core conclusion: show whether morphology-only gradients sustain a
        non-trivial time-varying power optimization for the in-range target.
    Evidence: paired recovery curves, both loss trajectories, and retained hard
        morphology from Initial, each method's Best, and Target.
    Archetype: quantitative grid plus image plate; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


TIME_COLOR = "#2166AC"
JOINT_COLOR = "#B2182B"
INIT_COLOR = "#7F7F7F"
TARGET_COLOR = "#111111"
FINAL_COLOR = "#D07C35"
FRAME_COLOR = "#202124"


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "lines.linewidth": 1.4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False, color=FRAME_COLOR)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _save_figure(figure, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def _read_trajectory(run_root):
    path = Path(run_root) / "reports" / "trajectory.csv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    updates = np.asarray([int(row["update"]) for row in rows], dtype=np.int32)
    losses = np.asarray([float(row["L_VGG"]) for row in rows], dtype=np.float64)
    if not np.array_equal(updates, np.arange(51, dtype=np.int32)):
        raise RuntimeError(f"trajectory must contain u0 through u50: {path}")
    return updates, losses


def _load_controls(run_root):
    path = Path(run_root) / "numpy" / "control_curves.npz"
    with np.load(path, allow_pickle=False) as archive:
        controls = {
            name: np.asarray(archive[name]).copy()
            for name in (
                "tau_visual",
                "P_history",
                "target_P_visual",
                "initial_P_visual",
            )
        }
    if controls["P_history"].shape != (51, 257):
        raise RuntimeError(f"invalid power history: {path}")
    return controls


def render_power_recovery(time_root, joint_root, output_path):
    _configure_style()
    time = _load_controls(time_root)
    joint = _load_controls(joint_root)
    if not np.array_equal(time["tau_visual"], joint["tau_visual"]):
        raise RuntimeError("visualization grids differ")
    if not np.array_equal(time["target_P_visual"], joint["target_P_visual"]):
        raise RuntimeError("target power curves differ")
    if not np.array_equal(time["initial_P_visual"], joint["initial_P_visual"]):
        raise RuntimeError("Xavier initial power curves differ")
    _, time_loss = _read_trajectory(time_root)
    _, joint_loss = _read_trajectory(joint_root)
    best_updates = (int(np.argmin(time_loss)), int(np.argmin(joint_loss)))
    tau = time["tau_visual"]
    figure, axes = plt.subplots(
        1,
        2,
        sharex=True,
        sharey=True,
        figsize=(178.0 / 25.4, 64.0 / 25.4),
        gridspec_kw={"wspace": 0.16},
    )
    for axis, controls, best_update, method_color, method in zip(
        axes,
        (time, joint),
        best_updates,
        (TIME_COLOR, JOINT_COLOR),
        ("Time-Only", "Joint-ST"),
        strict=True,
    ):
        axis.plot(tau, controls["target_P_visual"], color=TARGET_COLOR, label="Target")
        axis.plot(
            tau,
            controls["initial_P_visual"],
            color=INIT_COLOR,
            linestyle="--",
            label="Xavier Init",
        )
        axis.plot(
            tau,
            controls["P_history"][best_update],
            color=method_color,
            label=f"Best u{best_update}",
        )
        axis.plot(
            tau,
            controls["P_history"][50],
            color=FINAL_COLOR,
            label="Final u50",
        )
        axis.text(
            0.5,
            1.04,
            method,
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            color="#111111",
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(50.0, 500.0)
        axis.set_xlabel(r"Normalized time $\tau$")
        _style_axis(axis)
    axes[0].set_ylabel(r"$P$ (W)")
    axes[0].legend(loc="best", frameon=False)
    figure.subplots_adjust(left=0.08, right=0.985, bottom=0.17, top=0.88)
    apply_relative_frame_style(axes)
    _save_figure(figure, output_path)


def render_loss_overlay(time_root, joint_root, output_path):
    _configure_style()
    time_updates, time_loss = _read_trajectory(time_root)
    joint_updates, joint_loss = _read_trajectory(joint_root)
    figure, axis = plt.subplots(figsize=(92.0 / 25.4, 62.0 / 25.4))
    axis.plot(time_updates, time_loss, color=TIME_COLOR, label="Time-Only")
    axis.plot(joint_updates, joint_loss, color=JOINT_COLOR, label="Joint-ST")
    axis.set_xlim(0, 50)
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    _save_figure(figure, output_path)


def _load_morphology_fields(run_root):
    from argparse import Namespace

    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _cross_init_morphology_fields,
    )

    path = Path(run_root) / "numpy" / "morphology_forward_states.npz"
    with np.load(path, allow_pickle=False) as archive:
        roles = tuple(str(value) for value in archive["state_roles"])
        if roles != ("initial", "best", "final", "target"):
            raise RuntimeError("retained states must be Initial/Best/Final/Target")
        eta = np.asarray(archive["eta"])
        maximum_temperature = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        colors = np.asarray(archive["colors"])
    config = Namespace(
        spacing=spacing,
        nucleation=Namespace(liquidus_temperature=liquidus),
    )
    problem = {"shape_zyx": shape, "xz_index": xz_index, "config": config}
    return [
        _cross_init_morphology_fields(
            problem,
            {
                "eta": eta[index],
                "maximum_temperature": maximum_temperature[index],
            },
            colors,
        )
        for index in range(4)
    ]


def render_morphology_comparison(time_root, joint_root, output_path):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
        _draw_morphology,
    )

    _configure_style()
    time = _load_morphology_fields(time_root)
    joint = _load_morphology_fields(joint_root)
    fields = (time[0], time[1], joint[1], time[3])
    labels = ("Initial", "Time-Only Best", "Joint-ST Best", "Target")
    figure, axes = plt.subplots(
        1,
        4,
        squeeze=False,
        figsize=(244.0 / 25.4, 48.0 / 25.4),
        gridspec_kw={"wspace": 0.16},
    )
    for index, (axis, field, label) in enumerate(
        zip(axes[0], fields, labels, strict=True)
    ):
        _draw_morphology(axis, field, show_x=True, show_z=index == 0)
        axis.text(
            0.5,
            1.04,
            label,
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            color="#111111",
        )
    apply_relative_frame_style(axes[0])
    _save_figure(figure, output_path)


def render_all(time_root, joint_root, output_dir):
    output = Path(output_dir)
    paths = {
        "power_recovery": output / "power_recovery_comparison.png",
        "loss": output / "loss_overlay.png",
        "morphology": output / "morphology_comparison.png",
    }
    render_power_recovery(time_root, joint_root, paths["power_recovery"])
    render_loss_overlay(time_root, joint_root, paths["loss"])
    render_morphology_comparison(time_root, joint_root, paths["morphology"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-only-root", required=True, type=Path)
    parser.add_argument("--joint-st-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    for name, path in render_all(
        arguments.time_only_root,
        arguments.joint_st_root,
        arguments.output_dir,
    ).items():
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
