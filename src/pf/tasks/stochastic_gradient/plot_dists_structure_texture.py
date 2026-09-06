"""Offline PNGs for the two separate DISTS structure/texture experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "0"

import numpy as np

from src.pf.tasks.stochastic_gradient import dists_structure_texture as shared
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure

TEXTURE_COLOR = "#2166AC"
STRUCTURE_COLOR = "#D95F02"


def numeric_rows(path):
    rows = shared.io.read_csv(path)
    return [{k: float(v) if k not in ("state", "point", "status", "state_path", "schedule_path", "exit_info", "complete", "finite", "touches_x_boundary", "touches_bottom") and v not in ("", "True", "False") else v
             for k, v in row.items()} for row in rows]


def plot_states(output):
    import matplotlib.pyplot as plt

    rows = numeric_rows(output / "reports/state_scores.csv")
    upper = 1.16 * max(row[f"total_{g}"] for row in rows for g in ("A", "B"))
    paths = []
    for group in ("A", "B"):
        fig, ax = plt.subplots(figsize=(4.8, 3.5))
        t = [row[f"texture_{group}"] for row in rows]
        s = [row[f"structure_{group}"] for row in rows]
        x = np.arange(len(rows))
        ax.bar(x, t, width=.6, color=TEXTURE_COLOR, label="Texture")
        ax.bar(x, s, width=.6, bottom=t, color=STRUCTURE_COLOR, label="Structure")
        ax.set(xticks=x, xticklabels=["u0", "u45", "Power fit"], ylim=(0, upper), ylabel="DISTS loss contribution")
        ax.legend(frameon=False, ncol=2, fontsize=8)
        path = output / f"figures/contributions_{group}.png"
        save_figure(fig, [ax], path)
        paths.append(str(path))
    return paths


def sweep_axis(ax):
    ax.set(xlabel="Front power (W)\nBack power = 700 W − front power", xlim=(340, 710), xticks=np.arange(350, 701, 50))
    ax.axvline(600, color="#666666", linestyle=":", linewidth=1., zorder=0)


def plot_sweep(output, summary):
    import matplotlib.pyplot as plt
    from src.pf.tasks.stochastic_gradient.evaluate_bspline_hard_target_reachability_2um import load_hard_target
    from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields

    rows = numeric_rows(output / "reports/point_metrics.csv")
    if len(rows) != 8 or [r["front_W"] for r in rows] != list(range(350, 701, 50)):
        raise ValueError("plotting requires exactly the eight completed fixed points")
    x = [r["front_W"] for r in rows]
    paths = []
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for group, color in (("A", TEXTURE_COLOR), ("B", STRUCTURE_COLOR)):
        ax.plot(x, [r[f"total_{group}"] for r in rows], marker="o", color=color, label=group)
    sweep_axis(ax)
    ax.set_ylabel("DISTS loss")
    ax.legend(frameon=False)
    path = output / "figures/dists_total_vs_power.png"
    save_figure(fig, [ax], path)
    paths.append(str(path))
    upper = 1.16 * max(r[f"total_{g}"] for r in rows for g in ("A", "B"))
    for group in ("A", "B"):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for kind, color in (("texture", TEXTURE_COLOR), ("structure", STRUCTURE_COLOR), ("total", "#202124")):
            ax.plot(x, [r[f"{kind}_{group}"] for r in rows], marker="o", color=color, label=kind.capitalize())
        sweep_axis(ax)
        ax.set(ylabel="DISTS loss contribution", ylim=(0, upper))
        ax.legend(frameon=False, ncol=3, fontsize=8)
        path = output / f"figures/contributions_{group}_vs_power.png"
        save_figure(fig, [ax], path)
        paths.append(str(path))
    fields = (("melt_iou", "Melt IoU"), ("geometry_dice_loss", "Soft Dice loss"),
              ("boundary_mse", "Boundary MSE"), ("melt_x_extent_um", "Melt X extent (µm)"),
              ("melt_depth_um", "Melt depth (µm)"), ("melt_cell_count_xz", "Melted XZ cells"))
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.2))
    for i, (ax, (key, label)) in enumerate(zip(axes.flat, fields)):
        ax.plot(x, [r[key] for r in rows], marker="o", color=TEXTURE_COLOR, label="Target" if i < 3 else "Candidate")
        if i < 3:
            ax.plot(x, [r[f"{key}_to_fit"] for r in rows], marker="s", color="#777777", label="Power fit")
        sweep_axis(ax)
        ax.set_ylabel(label)
        ax.tick_params(labelsize=8)
    axes.flat[0].legend(frameon=False, fontsize=8)
    path = output / "figures/morphology_metrics_vs_power.png"
    save_figure(fig, axes, path)
    paths.append(str(path))
    target = load_hard_target(summary["reference_sources"]["target"],
                              expected_sha256=summary["input_contract"]["target_sha256"])
    for row in rows:
        state = shared.load_point_state(row["state_path"])
        view = {k: state[k] for k in ("shape_zyx", "spacing_mm", "xz_index", "liquidus_temperature", "colors")}
        if not np.array_equal(state["colors"], target["colors"]):
            raise ValueError("Candidate/Target orientation colors differ")
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 2.6))
        for ax, data, label in zip(axes, (state, target),
                                   (f"Candidate {int(row['front_W'])}/{int(row['back_W'])} W", "Target 600/100 W")):
            one = {**view, "eta": data["eta"][None], "maximum_temperature": data["maximum_temperature"][None]}
            fields = _morphology_fields(one, 0)
            for field in ("orientation_rgb", "boundary_rgba"):
                ax.imshow(fields[field], origin="lower", interpolation="nearest", extent=(0, 520, 0, 100), aspect="equal")
            ax.set(xlim=(0, 520), ylim=(0, 100), xlabel=r"$x$ (µm)", ylabel=r"$z$ (µm)")
            ax.text(.5, 1.06, label, transform=ax.transAxes, ha="center", va="bottom")
        path = output / "points" / row["point"] / "figures/morphology.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_figure(fig, axes, path)
        paths.append(str(path))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", choices=("states", "sweep"), required=True)
    args = parser.parse_args()
    summary_path = args.output_dir / "reports/summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary["complete"]:
        raise RuntimeError("scientific run has not completed; no restart or partial completion implied")
    (args.output_dir / "figures").mkdir(exist_ok=True)
    figure_style()
    paths = plot_states(args.output_dir) if args.experiment == "states" else plot_sweep(args.output_dir, summary)
    summary.update(figures=paths, figures_rendered=True)
    shared.io.write_json(summary_path, summary)
    print(f"Rendered {len(paths)} PNG files from retained data", flush=True)


if __name__ == "__main__":
    main()
