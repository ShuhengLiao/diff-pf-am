"""Render one retained Mozaffar-alpha optimization without simulation.

Figure contract:
    Core conclusion: show whether one initialization strength uses temporal
        freedom and moves morphology toward the retained High-to-Low Target.
    Evidence: complete power and loss trajectories plus Initial/Best/u10/Target.
    Archetype: image plate plus quantitative trajectories; Python, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um import (
    _crop_morphology_fields,
)
from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _configure_style,
    _style_axis,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _cross_init_morphology_fields,
)


N_UPDATES = 10
FIXED_BBOX = (0, 50, 4, 253)
KEY_UPDATES = (0, 2, 4, 6, 8, 10)
COLORS = {
    "target": "#111111",
    "initial": "#7F7F7F",
    "best": "#2166AC",
    "final": "#B2182B",
}


def _save_png(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _load_run(output_dir):
    output = Path(output_dir).expanduser().resolve()
    summary = json.loads(
        (output / "reports" / "summary.json").read_text(encoding="utf-8")
    )
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError("plotting requires a complete software-valid run")
    if int(summary["history_row_count"]) != N_UPDATES + 1:
        raise RuntimeError("run must contain u0 through u10")
    if summary["configuration"]["vgg_preprocessing"] != "native":
        raise RuntimeError("run did not use Native VGG preprocessing")
    with (output / "reports" / "trajectory.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("trajectory must contain ordered u0 through u10")
    for field in (
        "L_VGG",
        "P_min",
        "P_mean",
        "P_max",
        "P_std",
        "P_peak_to_peak",
        "P_front_minus_back",
    ):
        values = np.asarray([float(row[field]) for row in rows])
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"trajectory field {field} is nonfinite")
    with np.load(output / "numpy" / "control_curves.npz", allow_pickle=False) as archive:
        controls = {
            name: np.asarray(archive[name])
            for name in (
                "updates",
                "tau_visual",
                "P_history",
                "target_P_visual",
            )
        }
    if not np.array_equal(controls["updates"], np.arange(N_UPDATES + 1)):
        raise RuntimeError("control archive updates changed")
    if controls["P_history"].shape != (N_UPDATES + 1, 257):
        raise RuntimeError("control archive must contain 11 x 257 curves")
    return output, summary, rows, controls


def render_power(rows, controls, best_update, path):
    _configure_style()
    tau = controls["tau_visual"]
    curves = controls["P_history"]
    target = controls["target_P_visual"]
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    family = plt.get_cmap("Blues")(np.linspace(0.25, 0.75, N_UPDATES + 1))
    for update in range(N_UPDATES + 1):
        if update not in (0, best_update, N_UPDATES):
            linewidth = 0.75 if update in KEY_UPDATES else 0.45
            alpha = 0.85 if update in KEY_UPDATES else 0.45
            axis.plot(tau, curves[update], color=family[update], linewidth=linewidth, alpha=alpha)
    axis.plot(tau, target, color=COLORS["target"], linewidth=1.45, label="Target")
    axis.plot(
        tau,
        curves[0],
        color=COLORS["initial"],
        linewidth=1.25,
        linestyle="--",
        label="u0",
    )
    axis.plot(
        tau,
        curves[best_update],
        color=COLORS["best"],
        linewidth=1.65,
        label=f"Best u{best_update}",
    )
    axis.plot(
        tau,
        curves[N_UPDATES],
        color=COLORS["final"],
        linewidth=1.45,
        label="u10",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 700.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", ncol=2)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_loss(rows, best_update, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    losses = np.asarray([float(row["L_VGG"]) for row in rows])
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(
        updates,
        losses,
        color="#2166AC",
        marker="o",
        linewidth=1.45,
        markersize=2.8,
    )
    axis.scatter(
        [best_update],
        [losses[best_update]],
        color="#B2182B",
        edgecolor="white",
        linewidth=0.5,
        s=24.0,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xticks(np.arange(0, N_UPDATES + 1, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_morphology(forward_states_path, summary, path):
    _configure_style()
    with np.load(Path(forward_states_path), allow_pickle=False) as archive:
        roles = tuple(str(value) for value in archive["state_roles"])
        eta = np.asarray(archive["eta"])
        maximum = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        orientation_colors = np.asarray(archive["colors"])
    if roles != ("initial", "best", "final", "target"):
        raise RuntimeError("morphology roles must be Initial/Best/Final/Target")
    if eta.shape[0] != 4 or maximum.shape[0] != 4:
        raise RuntimeError("morphology archive must retain four states")
    bbox = tuple(summary["configuration"]["fixed_bbox_z0_z1_x0_x1"])
    if bbox != FIXED_BBOX:
        raise RuntimeError("fixed morphology ROI changed")
    z0, z1, x0, x1 = bbox
    dz_um, _, dx_um = (1000.0 * value for value in spacing)
    extent = (x0 * dx_um, x1 * dx_um, z0 * dz_um, z1 * dz_um)
    problem = {
        "shape_zyx": shape,
        "xz_index": xz_index,
        "config": SimpleNamespace(
            spacing=spacing,
            nucleation=SimpleNamespace(liquidus_temperature=liquidus),
        ),
    }
    fields = []
    for index in range(4):
        full = _cross_init_morphology_fields(
            problem,
            {"eta": eta[index], "maximum_temperature": maximum[index]},
            orientation_colors,
        )
        fields.append(_crop_morphology_fields(full, bbox))
    labels = (
        "Initial u0",
        f"Best u{int(summary['best_update'])}",
        "u10",
        "Target",
    )
    figure, axes = plt.subplots(
        1,
        4,
        squeeze=False,
        figsize=(260.0 / 25.4, 48.0 / 25.4),
        gridspec_kw={"wspace": 0.14},
    )
    for panel, (axis, field, label) in enumerate(zip(axes[0], fields, labels)):
        axis.imshow(
            field["orientation_rgb"],
            origin="lower",
            interpolation="nearest",
            extent=extent,
            aspect="equal",
        )
        axis.imshow(
            field["boundary_rgba"],
            origin="lower",
            interpolation="nearest",
            extent=extent,
            aspect="equal",
        )
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_xlabel(r"$x$ (µm)")
        axis.set_ylabel(r"$z$ (µm)" if panel == 0 else "")
        axis.tick_params(labelleft=panel == 0)
        axis.text(
            0.5,
            1.04,
            label,
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
        )
        _style_axis(axis)
    figure.subplots_adjust(left=0.055, right=0.995, bottom=0.23, top=0.84, wspace=0.14)
    _apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def render_all(output_dir):
    output, summary, rows, controls = _load_run(output_dir)
    best_update = int(summary["best_update"])
    figure_dir = output / "figures"
    paths = {
        "power": figure_dir / "power_over_updates.png",
        "loss": figure_dir / "loss_trajectory.png",
        "morphology": figure_dir / "morphology_init_best_u10_target.png",
    }
    render_power(rows, controls, best_update, paths["power"])
    render_loss(rows, best_update, paths["loss"])
    render_morphology(
        output / "numpy" / "morphology_forward_states.npz",
        summary,
        paths["morphology"],
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(arguments.output_dir)


if __name__ == "__main__":
    main()
