"""Render the bounded 2 um Time-only versus Joint-ST comparison.

Figure contract:
    Core conclusion: test whether local fire ST improves the bounded MLP
        optimization trajectory and target morphology relative to time-only AD.
    Evidence: all 51 losses, retained Initial/Best/Final/Target morphology, and
        the best/final continuous power and velocity controls.
    Archetype: image plate plus quantitative comparison; Python, PNG only.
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
NEUTRAL_COLOR = "#777777"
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
    axis.tick_params(
        direction="in",
        top=False,
        right=False,
        color=FRAME_COLOR,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _read_trajectory(run_root):
    path = Path(run_root) / "reports" / "trajectory.csv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    updates = np.asarray([int(row["update"]) for row in rows], dtype=np.int32)
    loss = np.asarray([float(row["L_VGG"]) for row in rows], dtype=np.float64)
    if not np.array_equal(updates, np.arange(51, dtype=np.int32)):
        raise RuntimeError(f"trajectory must contain exactly u0 through u50: {path}")
    if not np.all(np.isfinite(loss)):
        raise RuntimeError(f"trajectory contains nonfinite loss: {path}")
    return updates, loss


def render_loss_overlay(time_root, joint_root, output_path):
    _configure_style()
    time_updates, time_loss = _read_trajectory(time_root)
    joint_updates, joint_loss = _read_trajectory(joint_root)
    time_best = int(np.argmin(time_loss))
    joint_best = int(np.argmin(joint_loss))
    figure, axis = plt.subplots(figsize=(92.0 / 25.4, 62.0 / 25.4))
    axis.plot(time_updates, time_loss, color=TIME_COLOR, label="Time-only")
    axis.plot(joint_updates, joint_loss, color=JOINT_COLOR, label="Joint-ST")
    axis.scatter(
        time_best,
        time_loss[time_best],
        s=20.0,
        facecolor="white",
        edgecolor=TIME_COLOR,
        linewidth=1.0,
        zorder=3,
    )
    axis.scatter(
        joint_best,
        joint_loss[joint_best],
        s=20.0,
        facecolor="white",
        edgecolor=JOINT_COLOR,
        linewidth=1.0,
        zorder=3,
    )
    axis.set_xlim(0, 50)
    axis.set_ylim(0.4, 3.1)
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="lower right", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def _load_controls(run_root):
    path = Path(run_root) / "numpy" / "control_curves.npz"
    with np.load(path, allow_pickle=False) as archive:
        controls = {
            name: np.asarray(archive[name]).copy()
            for name in (
                "tau_visual",
                "P_history",
                "v_history",
            )
        }
    if controls["P_history"].shape != (51, 257):
        raise RuntimeError(f"invalid power history: {path}")
    if controls["v_history"].shape != (51, 257):
        raise RuntimeError(f"invalid velocity history: {path}")
    return controls


def render_control_comparison(time_root, joint_root, output_path):
    _configure_style()
    time = _load_controls(time_root)
    joint = _load_controls(joint_root)
    if not np.array_equal(time["tau_visual"], joint["tau_visual"]):
        raise RuntimeError("the two visualization grids differ")
    _, time_loss = _read_trajectory(time_root)
    _, joint_loss = _read_trajectory(joint_root)
    time_best = int(np.argmin(time_loss))
    joint_best = int(np.argmin(joint_loss))
    tau = time["tau_visual"]
    figure, axes = plt.subplots(
        2,
        2,
        sharex=True,
        figsize=(178.0 / 25.4, 102.0 / 25.4),
        gridspec_kw={"hspace": 0.14, "wspace": 0.18},
    )
    selections = ((time_best, joint_best), (50, 50))
    for column, (time_update, joint_update) in enumerate(selections):
        axes[0, column].plot(
            tau,
            time["P_history"][time_update],
            color=TIME_COLOR,
            label="Time-only",
        )
        axes[0, column].plot(
            tau,
            joint["P_history"][joint_update],
            color=JOINT_COLOR,
            label="Joint-ST",
        )
        axes[0, column].axhline(
            190.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.0
        )
        axes[1, column].plot(
            tau,
            time["v_history"][time_update],
            color=TIME_COLOR,
        )
        axes[1, column].plot(
            tau,
            joint["v_history"][joint_update],
            color=JOINT_COLOR,
        )
        axes[1, column].axhline(
            700.0, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.0
        )
        axes[0, column].set_ylim(40.0, 510.0)
        axes[1, column].set_ylim(50.0, 2050.0)
        axes[1, column].set_xlim(0.0, 1.0)
        axes[0, column].text(
            0.5,
            1.04,
            "Best" if column == 0 else "Final",
            transform=axes[0, column].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#111111",
        )
    axes[0, 0].set_ylabel(r"$P$ (W)")
    axes[1, 0].set_ylabel(r"$v$ (mm s$^{-1}$)")
    axes[1, 0].set_xlabel(r"Normalized time $\tau$")
    axes[1, 1].set_xlabel(r"Normalized time $\tau$")
    axes[0, 0].legend(loc="best", frameon=False)
    for axis in axes.ravel():
        _style_axis(axis)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.13, top=0.94)
    apply_relative_frame_style(axes.ravel())
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def _load_morphology_fields(forward_states_path):
    from argparse import Namespace

    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _cross_init_morphology_fields,
    )

    with np.load(Path(forward_states_path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported morphology forward-state schema")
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
    time_fields = _load_morphology_fields(
        Path(time_root) / "numpy" / "morphology_forward_states.npz"
    )
    joint_fields = _load_morphology_fields(
        Path(joint_root) / "numpy" / "morphology_forward_states.npz"
    )
    figure, axes = plt.subplots(
        2,
        4,
        squeeze=False,
        figsize=(244.0 / 25.4, 88.0 / 25.4),
        gridspec_kw={"hspace": 0.34, "wspace": 0.13},
    )
    column_labels = ("Initial", "Best", "Final", "Target")
    for row, fields in enumerate((time_fields, joint_fields)):
        for column, field in enumerate(fields):
            axis = axes[row, column]
            _draw_morphology(
                axis,
                field,
                show_x=True,
                show_z=column == 0,
            )
            if row == 0:
                axis.text(
                    0.5,
                    1.05,
                    column_labels[column],
                    transform=axis.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#111111",
                )
    figure.text(
        0.012,
        0.70,
        "Time-only",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.5,
        color="#111111",
    )
    figure.text(
        0.012,
        0.28,
        "Joint-ST",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.5,
        color="#111111",
    )
    figure.subplots_adjust(left=0.055, right=0.995, bottom=0.10, top=0.92)
    apply_relative_frame_style(axes.ravel())
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(figure)


def render_all(time_root, joint_root, output_dir):
    output = Path(output_dir)
    paths = {
        "loss": output / "loss_overlay.png",
        "controls": output / "control_comparison.png",
        "morphology": output / "morphology_comparison.png",
    }
    render_loss_overlay(time_root, joint_root, paths["loss"])
    render_control_comparison(time_root, joint_root, paths["controls"])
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
