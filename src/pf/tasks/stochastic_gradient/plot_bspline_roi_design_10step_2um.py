"""Render one completed 12-DoF B-spline ROI design without simulation.

Figure contract:
    Core conclusion: show whether morphology gradients turn a constant 190 W
        controller into a stable High-to-Low power schedule in ten updates.
    Evidence: loss, power, coefficients, signed gradients, and full-domain
        Initial/Best/Target morphology.
    Archetype/backend/export: quantitative trajectories plus image plate,
        Python/matplotlib, editable SVG/PDF plus 600 dpi PNG.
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
    run_bspline_roi_design_10step_2um as design,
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
    figure.savefig(destination.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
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
    n_updates = design.N_UPDATES
    if [int(row["update"]) for row in states] != list(range(n_updates + 1)):
        raise RuntimeError(
            f"states.csv must contain ordered u0 through u{n_updates}"
        )
    if [int(row["from_update"]) for row in transitions] != list(range(n_updates)):
        raise RuntimeError(
            f"updates.csv must contain {n_updates} ordered transitions"
        )
    coefficients = np.asarray(
        [
            [float(row[f"c_{index:02d}_W"]) for index in range(1, 13)]
            for row in states
        ],
        dtype=np.float64,
    )
    power = np.asarray(
        [
            [float(row[f"P_bin_{index:03d}_W"]) for index in range(1, 135)]
            for row in states
        ],
        dtype=np.float64,
    )
    gradients = np.asarray(
        [
            [float(row[f"gradient_c_{index:02d}"]) for index in range(1, 13)]
            for row in transitions
        ],
        dtype=np.float64,
    )
    if coefficients.shape != (n_updates + 1, 12) or power.shape != (
        n_updates + 1,
        134,
    ):
        raise RuntimeError("retained controller history has the wrong shape")
    if gradients.shape != (n_updates, 12):
        raise RuntimeError("retained gradient history has the wrong shape")
    if not all(np.all(np.isfinite(values)) for values in (coefficients, power, gradients)):
        raise RuntimeError("plotting input contains non-finite values")
    return {
        "output": output,
        "summary": summary,
        "states": states,
        "transitions": transitions,
        "coefficients": coefficients,
        "power": power,
        "gradients": gradients,
    }


def render_loss(run, path):
    _configure_style()
    n_updates = design.N_UPDATES
    updates = np.arange(n_updates + 1)
    losses = np.asarray([float(row["total_loss"]) for row in run["states"]])
    best_update = int(run["summary"]["best_update"])
    figure, axis = plt.subplots(figsize=(82.0 / 25.4, 58.0 / 25.4))
    axis.plot(updates, losses, color=BEST_COLOR, marker="o", markersize=2.8)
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
    tick_step = max(1, n_updates // 5)
    axis.set_xlim(0, n_updates)
    axis.set_xticks(np.arange(0, n_updates + 1, tick_step))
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
    power = run["power"]
    best_update = int(run["summary"]["best_update"])
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.step(
        tau,
        target,
        where="mid",
        color=TARGET_COLOR,
        linewidth=1.45,
        label="Target",
    )
    axis.plot(tau, power[0], color=INITIAL_COLOR, linestyle="--", label="u0")
    axis.plot(tau, power[best_update], color=BEST_COLOR, linewidth=1.65, label=f"Best u{best_update}")
    axis.plot(
        tau,
        power[design.N_UPDATES],
        color=FINAL_COLOR,
        linewidth=1.45,
        label=f"u{design.N_UPDATES}",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 700.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", ncol=2, frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def render_coefficients(run, path):
    _configure_style()
    n_updates = design.N_UPDATES
    updates = np.arange(n_updates + 1)
    coefficients = run["coefficients"]
    colors = plt.get_cmap("tab20")(np.arange(12))
    linestyles = ("-", "--", "-.")
    figure, axis = plt.subplots(figsize=(120.0 / 25.4, 68.0 / 25.4))
    for index in range(12):
        axis.plot(
            updates,
            coefficients[:, index],
            color=colors[index],
            linestyle=linestyles[index // 4],
            marker="o",
            markersize=2.2,
            label=rf"$c_{{{index + 1}}}$",
        )
    lower = max(0.0, float(np.min(coefficients)) - 0.1)
    upper = min(700.0, float(np.max(coefficients)) + 0.1)
    if upper - lower < 0.5:
        lower = max(0.0, float(np.min(coefficients)) - 0.3)
        upper = min(700.0, float(np.max(coefficients)) + 0.3)
    tick_step = max(1, n_updates // 5)
    axis.set_xlim(0, n_updates)
    axis.set_ylim(lower, upper)
    axis.set_xticks(np.arange(0, n_updates + 1, tick_step))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"Coefficient $c_i$ (W)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=6, frameon=False)
    _style_axis(axis)
    figure.subplots_adjust(left=0.13, right=0.985, bottom=0.17, top=0.79)
    apply_relative_frame_style(axis)
    _save_figure(figure, path)


def render_signed_gradients(run, path):
    _configure_style()
    gradients = run["gradients"]
    maximum = float(np.max(np.abs(gradients)))
    if maximum <= 0.0:
        maximum = float(np.nextafter(0.0, 1.0))
    figure, axis = plt.subplots(figsize=(120.0 / 25.4, 72.0 / 25.4))
    image = axis.imshow(
        gradients,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum),
    )
    axis.set_xticks(np.arange(12), [rf"$c_{{{index}}}$" for index in range(1, 13)])
    n_updates = design.N_UPDATES
    tick_step = max(1, n_updates // 10)
    tick_indices = np.arange(0, n_updates, tick_step)
    if tick_indices[-1] != n_updates - 1:
        tick_indices = np.append(tick_indices, n_updates - 1)
    axis.set_yticks(
        tick_indices,
        [f"u{index}→u{index + 1}" for index in tick_indices],
    )
    axis.set_xlabel("Coefficient")
    axis.set_ylabel("Update")
    _style_axis(axis)
    colorbar = figure.colorbar(image, ax=axis, pad=0.025, fraction=0.055)
    colorbar.set_label(r"$\partial L/\partial c_i$ (W$^{-1}$)")
    colorbar.ax.tick_params(direction="in", color=FRAME_COLOR)
    colorbar.outline.set_edgecolor(FRAME_COLOR)
    figure.subplots_adjust(left=0.16, right=0.91, bottom=0.16, top=0.97)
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
    indices = tuple(roles.index(role) for role in ("initial", "best", "target"))
    labels = (
        "Initial u0",
        f"Best u{int(run['summary']['best_update'])}",
        "Target",
    )
    fields = [_morphology_fields(states, index) for index in indices]
    dz_um, _, dx_um = (1000.0 * value for value in states["spacing_mm"])
    nz, _, nx = states["shape_zyx"]
    extent = (0.0, nx * dx_um, 0.0, nz * dz_um)
    figure, axes = plt.subplots(
        1,
        3,
        squeeze=False,
        figsize=(244.0 / 25.4, 52.0 / 25.4),
        gridspec_kw={"wspace": 0.15},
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
    figure.subplots_adjust(left=0.06, right=0.995, bottom=0.22, top=0.84, wspace=0.15)
    apply_relative_frame_style(axes[0])
    _save_figure(figure, path)


def render_all(output_dir):
    run = load_run(output_dir)
    figure_dir = run["output"] / "figures"
    paths = {
        "loss": figure_dir / "loss_trajectory.png",
        "power": figure_dir / "power_trajectory.png",
        "coefficients": figure_dir / "coefficient_trajectories.png",
        "signed_gradients": figure_dir / "signed_coefficient_gradients.png",
        "morphology": figure_dir / "morphology_initial_best_target.png",
    }
    render_loss(run, paths["loss"])
    render_power(run, paths["power"])
    render_coefficients(run, paths["coefficients"])
    render_signed_gradients(run, paths["signed_gradients"])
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
