"""Render diagnostics offline from one completed 2 um power-MLP run.

Figure contract:
    Core conclusion: show whether one backward rule descends the fixed pure-VGG
        morphology objective and what smooth power control it learns.
    Evidence: the full loss trajectory, u0/best/final controls, and retained
        Initial/Best/Final/Target hard morphology.
    Archetype: quantitative grid plus image plate; Python/matplotlib.
    Export: editable SVG/PDF and 600-dpi PNG.
"""

from __future__ import annotations

import csv
import json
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


def _save_figure(figure, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)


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
        [0],
        [losses[0]],
        s=20.0,
        marker="^",
        color="#7F7F7F",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Initial u0",
    )
    axis.scatter(
        [best_update],
        [losses[best_update]],
        s=20.0,
        color="#2166AC",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.scatter(
        [50],
        [losses[50]],
        s=20.0,
        marker="s",
        color="#B2182B",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label="Final u50",
    )
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.set_xlim(0, 50)
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_figure(figure, output_path)


def render_controls(
    control_path,
    output_path,
    best_update,
    *,
    initial_label="Xavier Init u0",
):
    _configure_style()
    with np.load(Path(control_path), allow_pickle=False) as archive:
        tau = np.asarray(archive["tau_visual"])
        power = np.asarray(archive["P_history"])
        target = (
            np.asarray(archive["target_P_visual"])
            if "target_P_visual" in archive.files
            else None
        )
        initial = (
            np.asarray(archive["initial_P_visual"])
            if "initial_P_visual" in archive.files
            else power[0]
        )
    if power.shape != (51, 257):
        raise RuntimeError("power history must contain 51 x 257 curves")
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    if target is not None:
        axis.plot(tau, target, color="#111111", label="Target")
    axis.plot(
        tau,
        initial,
        color="#7F7F7F",
        linestyle="--",
        label=initial_label,
    )
    axis.plot(
        tau,
        power[int(best_update)],
        color="#2166AC",
        label=f"Best u{best_update}",
    )
    axis.plot(tau, power[50], color="#B2182B", label="Final u50")
    axis.set_ylabel(r"$P$ (W)")
    axis.set_xlabel(r"Normalized active scan time $\tau$")
    axis.legend(loc="best", frameon=False, ncol=3)
    axis.set_ylim(50.0, 500.0)
    axis.set_xlim(0.0, 1.0)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_figure(figure, output_path)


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
    _apply_relative_frame_style(axes)
    _save_figure(figure, output_path)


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


def _completed_best_update(output_dir):
    summary_path = Path(output_dir) / "reports" / "summary.json"
    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError("offline plotting requires a complete software-valid run")
    best_update = int(summary["best_update"])
    if best_update < 0 or best_update > 50:
        raise RuntimeError("best update must lie in u0 through u50")
    return best_update


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    paths = render_all(
        arguments.output_dir,
        best_update=_completed_best_update(arguments.output_dir),
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}))


if __name__ == "__main__":
    main()
