"""Render the expanded-range High-to-Low Event-Only diagnostic offline.

Figure contract:
    Core conclusion: determine whether the expanded controller range avoids
        lower-bound collapse and develops a High-to-Low power schedule.
    Evidence: loss, power, front/back means, gradient norm, and retained ROI
        morphology for Best, u10, and Target.
    Archetype: quantitative grid plus image plate; Python/matplotlib.
    Export: PNG only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _configure_style,
    _read_rows,
    _style_axis,
)


N_UPDATES = 10


def _save_png(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _crop_morphology_fields(fields, bbox):
    """Crop cell colors and doubled-grid edge-centered outlines together."""
    z0, z1, x0, x1 = (int(value) for value in bbox)
    return {
        "orientation_rgb": np.asarray(fields["orientation_rgb"])[
            z0:z1, x0:x1
        ],
        "boundary_rgba": np.asarray(fields["boundary_rgba"])[
            2 * z0 : 2 * z1 + 1, 2 * x0 : 2 * x1 + 1
        ],
        "melted_xz": np.asarray(fields["melted_xz"])[z0:z1, x0:x1],
    }


def _load_completed_summary(output_dir):
    path = Path(output_dir) / "reports" / "summary.json"
    with path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError("offline plotting requires a complete software-valid run")
    if int(summary["history_row_count"]) != N_UPDATES + 1:
        raise RuntimeError("expanded-range run must contain u0 through u10")
    best_update = int(summary["best_update"])
    if best_update < 0 or best_update > N_UPDATES:
        raise RuntimeError("best update must lie in u0 through u10")
    return summary


def _trajectory_rows(output_dir):
    rows = _read_rows(Path(output_dir) / "reports" / "trajectory.csv")
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("trajectory must contain ordered u0 through u10")
    return rows


def render_loss(rows, best_update, output_path):
    _configure_style()
    updates = np.asarray([int(row["update"]) for row in rows])
    losses = np.asarray([float(row["L_VGG"]) for row in rows])
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, losses, color="#2166AC", marker="o", markersize=2.8)
    axis.scatter(
        [best_update],
        [losses[best_update]],
        s=24.0,
        color="#B2182B",
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xticks(np.arange(0, N_UPDATES + 1, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, output_path)


def render_power(control_path, best_update, output_path):
    _configure_style()
    with np.load(Path(control_path), allow_pickle=False) as archive:
        tau = np.asarray(archive["tau_visual"], dtype=np.float32)
        power = np.asarray(archive["P_history"], dtype=np.float32)
        target = np.asarray(archive["target_P_visual"], dtype=np.float32)
    if power.shape != (N_UPDATES + 1, 257) or target.shape != (257,):
        raise RuntimeError("control archive must contain 11 x 257 power curves")
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.plot(tau, target, color="#111111", label="Target")
    axis.plot(tau, power[0], color="#7F7F7F", linestyle="--", label="u0")
    axis.plot(tau, power[best_update], color="#2166AC", label=f"Best u{best_update}")
    axis.plot(tau, power[N_UPDATES], color="#B2182B", label="u10")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1000.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", frameon=False, ncol=2)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, output_path)


def render_front_back(rows, output_path):
    _configure_style()
    updates = np.asarray([int(row["update"]) for row in rows])
    front = np.asarray([float(row["P_front_mean"]) for row in rows])
    back = np.asarray([float(row["P_back_mean"]) for row in rows])
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.plot(updates, front, color="#B2182B", marker="o", markersize=2.8, label="Front")
    axis.plot(updates, back, color="#2166AC", marker="o", markersize=2.8, label="Back")
    axis.axhline(500.0, color="#B2182B", linestyle=":", linewidth=0.9)
    axis.axhline(100.0, color="#2166AC", linestyle=":", linewidth=0.9)
    axis.set_xlim(0, N_UPDATES)
    axis.set_ylim(0.0, 1000.0)
    axis.set_xticks(np.arange(0, N_UPDATES + 1, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"Mean $P$ (W)")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, output_path)


def render_gradient(rows, output_path):
    _configure_style()
    updates = []
    norms = []
    for row in rows:
        value = row["controller_gradient_norm"]
        if value != "":
            updates.append(int(row["update"]))
            norms.append(float(value))
    if updates != list(range(N_UPDATES)) or not np.all(np.isfinite(norms)):
        raise RuntimeError("gradient trajectory must contain finite u0 through u9")
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, norms, color="#6A3D9A", marker="o", markersize=2.8)
    axis.set_xlim(0, N_UPDATES - 1)
    axis.set_xticks(np.arange(0, N_UPDATES, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel("Gradient norm")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, output_path)


def render_morphology(forward_states_path, summary, output_path):
    from types import SimpleNamespace

    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _cross_init_morphology_fields,
    )

    _configure_style()
    with np.load(Path(forward_states_path), allow_pickle=False) as archive:
        if int(archive["schema_version"]) != 1:
            raise RuntimeError("unsupported morphology archive schema")
        roles = tuple(str(value) for value in archive["state_roles"])
        labels = tuple(str(value) for value in archive["labels"])
        eta = np.asarray(archive["eta"])
        maximum_temperature = np.asarray(archive["maximum_temperature"])
        shape = tuple(int(value) for value in archive["shape_zyx"])
        spacing = tuple(float(value) for value in archive["spacing_mm"])
        xz_index = int(archive["xz_index"])
        liquidus = float(archive["liquidus_temperature"])
        colors = np.asarray(archive["colors"])
    if roles != ("initial", "best", "final", "target"):
        raise RuntimeError("morphology states must be Initial/Best/Final/Target")
    if eta.shape[0] != 4 or maximum_temperature.shape[0] != 4:
        raise RuntimeError("morphology archive must retain four states")

    bbox = tuple(summary["configuration"]["fixed_bbox_z0_z1_x0_x1"])
    if bbox != (0, 50, 4, 253):
        raise RuntimeError("fixed morphology ROI changed")
    z0, z1, x0, x1 = bbox
    dz_um, _, dx_um = (1000.0 * value for value in spacing)
    extent = (x0 * dx_um, x1 * dx_um, z0 * dz_um, z1 * dz_um)
    config = SimpleNamespace(
        spacing=spacing,
        nucleation=SimpleNamespace(liquidus_temperature=liquidus),
    )
    problem = {"shape_zyx": shape, "xz_index": xz_index, "config": config}
    indices = (roles.index("best"), roles.index("final"), roles.index("target"))
    panel_labels = (
        f"Best u{int(summary['best_update'])}",
        "u10",
        "Target",
    )
    fields = [
        _cross_init_morphology_fields(
            problem,
            {"eta": eta[index], "maximum_temperature": maximum_temperature[index]},
            colors,
        )
        for index in indices
    ]
    fields = [_crop_morphology_fields(field, bbox) for field in fields]
    figure, axes = plt.subplots(
        1,
        3,
        squeeze=False,
        figsize=(244.0 / 25.4, 52.0 / 25.4),
        gridspec_kw={"wspace": 0.16},
    )
    axes = axes[0]
    for index, (axis, field, label) in enumerate(zip(axes, fields, panel_labels)):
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
        axis.set_ylabel(r"$z$ (µm)" if index == 0 else "")
        axis.tick_params(labelleft=index == 0)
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
    _apply_relative_frame_style(axes)
    _save_png(figure, output_path)


def render_all(output_dir):
    output = Path(output_dir)
    summary = _load_completed_summary(output)
    rows = _trajectory_rows(output)
    figures = output / "figures"
    paths = {
        "loss": figures / "loss_trajectory.png",
        "power": figures / "power_trajectory.png",
        "front_back": figures / "front_back_power.png",
        "gradient": figures / "controller_gradient_norm.png",
        "morphology": figures / "morphology_best_u10_target_roi.png",
    }
    render_loss(rows, int(summary["best_update"]), paths["loss"])
    render_power(
        output / "numpy" / "control_curves.npz",
        int(summary["best_update"]),
        paths["power"],
    )
    render_front_back(rows, paths["front_back"])
    render_gradient(rows, paths["gradient"])
    render_morphology(
        output / "numpy" / "morphology_forward_states.npz",
        summary,
        paths["morphology"],
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    paths = render_all(arguments.output_dir)
    print(json.dumps({name: str(path) for name, path in paths.items()}))


if __name__ == "__main__":
    main()
