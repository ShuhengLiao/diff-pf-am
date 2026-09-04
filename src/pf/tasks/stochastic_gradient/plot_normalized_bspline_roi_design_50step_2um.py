"""Render a completed normalized-q B-spline ROI design without simulation.

Figure contract:
    Core conclusion: test whether normalized q-space produces physically
        meaningful multi-watt temporal movement and a High-to-Low schedule.
    Evidence: loss, power, q/control trajectories, signed q gradients,
        physical Adam steps, contrast, and full-domain morphology.
    Archetype/backend/export: quantitative grid plus image plate,
        Python/matplotlib, SVG/PDF and 600 dpi PNG.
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
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.tasks.stochastic_gradient import (
    run_normalized_bspline_roi_design_50step_2um as design,
)


FRAME_COLOR = "#202124"
INITIAL_COLOR = "#737373"
BEST_COLOR = "#2166AC"
FINAL_COLOR = "#B2182B"
TARGET_COLOR = "#111111"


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
            "legend.fontsize": 6.2,
            "lines.linewidth": 1.35,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
        }
    )


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        color=FRAME_COLOR,
        top=False,
        right=False,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _save_figure(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(
        destination.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def _read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_run(output_dir):
    output = Path(output_dir).expanduser().resolve()
    summary = json.loads(
        (output / "reports" / "summary.json").read_text(encoding="utf-8")
    )
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError("plotting requires a complete software-valid run")
    states = _read_csv(output / "reports" / "states.csv")
    transitions = _read_csv(output / "reports" / "updates.csv")
    if [int(row["update"]) for row in states] != list(range(design.N_UPDATES + 1)):
        raise RuntimeError("states.csv must contain ordered u0 through u50")
    if [int(row["from_update"]) for row in transitions] != list(
        range(design.N_UPDATES)
    ):
        raise RuntimeError("updates.csv must contain 50 ordered transitions")
    q = np.asarray(
        [
            [float(row[f"q_{index:02d}"]) for index in range(1, 13)]
            for row in states
        ],
        dtype=np.float64,
    )
    controls_W = np.asarray(
        [
            [
                float(row[f"c_equivalent_{index:02d}_W"])
                for index in range(1, 13)
            ]
            for row in states
        ],
        dtype=np.float64,
    )
    power_W = np.asarray(
        [
            [float(row[f"P_bin_{index:03d}_W"]) for index in range(1, 135)]
            for row in states
        ],
        dtype=np.float64,
    )
    gradients = np.asarray(
        [
            [float(row[f"gradient_q_{index:02d}"]) for index in range(1, 13)]
            for row in transitions
        ],
        dtype=np.float64,
    )
    delta_W = np.asarray(
        [
            [
                float(row[f"delta_c_equivalent_W_{index:02d}"])
                for index in range(1, 13)
            ]
            for row in transitions
        ],
        dtype=np.float64,
    )
    contrast_W = np.asarray(
        [float(row["P_front_minus_back"]) for row in states], dtype=np.float64
    )
    expected_shapes = {
        "q": q.shape == (51, 12),
        "controls": controls_W.shape == (51, 12),
        "power": power_W.shape == (51, 134),
        "gradients": gradients.shape == (50, 12),
        "delta_W": delta_W.shape == (50, 12),
        "contrast": contrast_W.shape == (51,),
    }
    if not all(expected_shapes.values()):
        raise RuntimeError(f"retained history has wrong shapes: {expected_shapes}")
    for name, values in (
        ("q", q),
        ("controls_W", controls_W),
        ("power_W", power_W),
        ("gradients", gradients),
        ("delta_W", delta_W),
        ("contrast_W", contrast_W),
    ):
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"{name} contains non-finite values")
    np.testing.assert_allclose(
        controls_W, design.POWER_SCALE_W * q, rtol=1.0e-6, atol=1.0e-4
    )
    return {
        "output": output,
        "summary": summary,
        "states": states,
        "transitions": transitions,
        "q": q,
        "controls_W": controls_W,
        "power_W": power_W,
        "gradients": gradients,
        "delta_W": delta_W,
        "contrast_W": contrast_W,
    }


def render_loss(run, path):
    _configure_style()
    updates = np.arange(design.N_UPDATES + 1)
    losses = np.asarray([float(row["total_loss"]) for row in run["states"]])
    best_update = int(run["summary"]["best_update"])
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, losses, color=BEST_COLOR, marker="o", markersize=2.4)
    axis.scatter(
        [best_update],
        [losses[best_update]],
        s=24.0,
        color=FINAL_COLOR,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
        label=f"Best u{best_update}",
    )
    axis.set_xlim(0, design.N_UPDATES)
    axis.set_xticks(np.arange(0, design.N_UPDATES + 1, 10))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def render_power(run, path):
    _configure_style()
    tau = np.linspace(0.0, 1.0, 134)
    target = np.concatenate((np.full(67, 600.0), np.full(67, 100.0)))
    best_update = int(run["summary"]["best_update"])
    power = run["power_W"]
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.step(tau, target, where="mid", color=TARGET_COLOR, label="Target")
    axis.plot(tau, power[0], color=INITIAL_COLOR, linestyle="--", label="u0")
    axis.plot(
        tau,
        power[best_update],
        color=BEST_COLOR,
        linewidth=1.65,
        label=f"Best u{best_update}",
    )
    axis.plot(tau, power[-1], color=FINAL_COLOR, label="u50")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, design.POWER_SCALE_W)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", ncol=2, frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def _render_control_lines(values, ylabel, legend_symbol, ylim, path):
    _configure_style()
    updates = np.arange(design.N_UPDATES + 1)
    colors = plt.get_cmap("tab20")(np.arange(12))
    linestyles = ("-", "--", "-.")
    figure, axis = plt.subplots(figsize=(120.0 / 25.4, 68.0 / 25.4))
    for index in range(12):
        axis.plot(
            updates,
            values[:, index],
            color=colors[index],
            linestyle=linestyles[index // 4],
            marker="o",
            markersize=1.8,
            label=rf"${legend_symbol}_{{{index + 1}}}$",
        )
    axis.set_xlim(0, design.N_UPDATES)
    axis.set_ylim(*ylim)
    axis.set_xticks(np.arange(0, design.N_UPDATES + 1, 10))
    axis.set_xlabel("Update")
    axis.set_ylabel(ylabel)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=6, frameon=False)
    _style_axis(axis)
    figure.subplots_adjust(left=0.13, right=0.985, bottom=0.17, top=0.79)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def render_controls(run, path):
    values = run["controls_W"]
    lower = max(0.0, float(np.min(values)) - 10.0)
    upper = min(design.POWER_SCALE_W, float(np.max(values)) + 10.0)
    if upper - lower < 30.0:
        midpoint = 0.5 * (upper + lower)
        lower = max(0.0, midpoint - 15.0)
        upper = min(design.POWER_SCALE_W, midpoint + 15.0)
    _render_control_lines(
        values,
        r"Equivalent control $700q_i$ (W)",
        "c",
        (lower, upper),
        path,
    )


def render_q(run, path):
    _render_control_lines(
        run["q"], r"Normalized control $q_i$", "q", (0.0, 1.0), path
    )


def _render_signed_heatmap(values, colorbar_label, path):
    _configure_style()
    maximum = float(np.max(np.abs(values)))
    if maximum <= 0.0:
        maximum = float(np.nextafter(0.0, 1.0))
    figure, axis = plt.subplots(figsize=(120.0 / 25.4, 72.0 / 25.4))
    image = axis.imshow(
        values,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum),
    )
    axis.set_xticks(np.arange(12), [rf"$q_{{{index}}}$" for index in range(1, 13)])
    tick_indices = np.asarray((0, 9, 19, 29, 39, 49))
    axis.set_yticks(tick_indices, [f"u{i}→u{i + 1}" for i in tick_indices])
    axis.set_xlabel("Control point")
    axis.set_ylabel("Update")
    _style_axis(axis)
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, fraction=0.055)
    colorbar.set_label(colorbar_label)
    colorbar.ax.tick_params(direction="in", color=FRAME_COLOR)
    colorbar.outline.set_edgecolor(FRAME_COLOR)
    figure.subplots_adjust(left=0.16, right=0.91, bottom=0.16, top=0.97)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def render_signed_gradients(run, path):
    _render_signed_heatmap(run["gradients"], r"$\partial L/\partial q_i$", path)


def render_physical_deltas(run, path):
    _render_signed_heatmap(run["delta_W"], r"Actual $\Delta(700q_i)$ (W)", path)


def render_contrast(run, path):
    _configure_style()
    updates = np.arange(design.N_UPDATES + 1)
    contrast = run["contrast_W"]
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 58.0 / 25.4))
    axis.axhline(0.0, color=TARGET_COLOR, linestyle="--", linewidth=0.9)
    axis.plot(updates, contrast, color=BEST_COLOR, marker="o", markersize=2.4)
    axis.set_xlim(0, design.N_UPDATES)
    axis.set_xticks(np.arange(0, design.N_UPDATES + 1, 10))
    axis.set_xlabel("Update")
    axis.set_ylabel("Front − back (W)")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def _morphology_fields(states, index):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        _cross_init_morphology_fields,
    )

    config = SimpleNamespace(
        spacing=states["spacing_mm"],
        nucleation=SimpleNamespace(
            liquidus_temperature=states["liquidus_temperature"]
        ),
    )
    problem = {
        "shape_zyx": states["shape_zyx"],
        "xz_index": states["xz_index"],
        "config": config,
    }
    return _cross_init_morphology_fields(
        problem,
        {
            "eta": states["eta"][index],
            "maximum_temperature": states["maximum_temperature"][index],
        },
        states["colors"],
    )


def render_morphology(run, path):
    _configure_style()
    states = design.load_morphology_archive(
        run["output"] / "numpy" / "morphology_forward_states.npz"
    )
    roles = tuple(str(value) for value in states["state_roles"])
    indices = tuple(roles.index(role) for role in ("initial", "best", "final", "target"))
    labels = (
        "Initial u0",
        f"Best u{int(run['summary']['best_update'])}",
        "u50",
        "Target",
    )
    fields = [_morphology_fields(states, index) for index in indices]
    dz_um, _, dx_um = (1000.0 * value for value in states["spacing_mm"])
    nz, _, nx = states["shape_zyx"]
    extent = (0.0, nx * dx_um, 0.0, nz * dz_um)
    figure, axes = plt.subplots(
        1,
        4,
        squeeze=False,
        figsize=(300.0 / 25.4, 52.0 / 25.4),
        gridspec_kw={"wspace": 0.14},
    )
    for index, (axis, field, label) in enumerate(
        zip(axes[0], fields, labels, strict=True)
    ):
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
            color=FRAME_COLOR,
        )
        _style_axis(axis)
    figure.subplots_adjust(left=0.05, right=0.995, bottom=0.22, top=0.84, wspace=0.14)
    apply_relative_frame_style(axes[0])
    _save_figure(figure, path)


def render_all(output_dir):
    run = load_run(output_dir)
    figure_dir = run["output"] / "figures"
    paths = {
        "loss": figure_dir / "loss_trajectory.png",
        "power": figure_dir / "power_trajectory.png",
        "equivalent_controls": figure_dir / "equivalent_control_trajectories.png",
        "q": figure_dir / "q_trajectories.png",
        "signed_q_gradients": figure_dir / "signed_q_gradients.png",
        "physical_delta_controls": figure_dir / "physical_delta_control_heatmap.png",
        "contrast": figure_dir / "front_back_contrast_trajectory.png",
        "morphology": figure_dir / "morphology_initial_best_u50_target.png",
    }
    render_loss(run, paths["loss"])
    render_power(run, paths["power"])
    render_controls(run, paths["equivalent_controls"])
    render_q(run, paths["q"])
    render_signed_gradients(run, paths["signed_q_gradients"])
    render_physical_deltas(run, paths["physical_delta_controls"])
    render_contrast(run, paths["contrast"])
    render_morphology(run, paths["morphology"])
    print(json.dumps({name: str(path) for name, path in paths.items()}), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(arguments.output_dir)


if __name__ == "__main__":
    main()
