"""Compare the completed masked and unmasked single-ST calibrations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PF_RESULTS = ROOT / "data/local_results/pf"
RUNS = {
    "solid mask": PF_RESULTS / "vgg_single_st_solid_beta_schedule_i300",
    "no mask": PF_RESULTS / "vgg_single_st_unmasked_beta_schedule_i300",
}
OUT = PF_RESULTS / "vgg_single_st_mask_comparison_i300"


def load_run(path: Path) -> dict:
    report = json.loads((path / "reports/calibration.json").read_text())
    with np.load(path / "numpy/parameter_history.npz") as data:
        history = {key: data[key].copy() for key in data.files}
    with np.load(path / "numpy/final_state_summary.npz") as data:
        state = {key: data[key].copy() for key in data.files}
    diagnostics = [
        row
        for row in report["history"]
        if row.get("hard_vgg_loss") is not None
    ]
    return {
        "report": report,
        "history": history,
        "state": state,
        "diagnostics": diagnostics,
    }


def stage_summary(history: dict) -> list[dict]:
    rows = []
    for beta in (10.0, 20.0, 50.0, 100.0):
        mask = history["boundary_beta"] == beta
        iterations = history["iteration"][mask]
        losses = history["objective_vgg_loss"][mask]
        m_scale = history["m_g_scale"][mask]
        k_scale = history["kappa_g_scale"][mask]
        best = int(np.argmin(losses))
        rows.append(
            {
                "beta": beta,
                "iteration_start": int(iterations[0]),
                "iteration_end": int(iterations[-1]),
                "loss_start": float(losses[0]),
                "loss_end": float(losses[-1]),
                "loss_best": float(losses[best]),
                "loss_best_iteration": int(iterations[best]),
                "m_scale_end": float(m_scale[-1]),
                "kappa_scale_end": float(k_scale[-1]),
            }
        )
    return rows


def save_trends(runs: dict[str, dict]) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)
    colors = {"solid mask": "C0", "no mask": "C1"}
    for name, run in runs.items():
        h = run["history"]
        axes[0, 0].plot(
            h["iteration"], h["objective_vgg_loss"], color=colors[name], label=name
        )
        axes[0, 1].plot(
            h["iteration"], h["m_g_scale"], color=colors[name], label=name
        )
        axes[1, 0].plot(
            h["iteration"], h["kappa_g_scale"], color=colors[name], label=name
        )
        diagnostic_iterations = np.asarray(
            [row["iteration"] for row in run["diagnostics"]], dtype=float
        )
        hard_vgg = np.asarray(
            [row["hard_vgg_loss"] for row in run["diagnostics"]], dtype=float
        )
        axes[1, 1].plot(
            diagnostic_iterations,
            hard_vgg,
            marker="o",
            markersize=3,
            color=colors[name],
            label=name,
        )
    titles = (
        "Optimized soft VGG objective",
        r"$m_g$ scale",
        r"$\kappa_g$ scale",
        "Hard-map VGG diagnostic",
    )
    ylabels = ("VGG loss", "relative scale", "relative scale", "hard VGG loss")
    for ax, title, ylabel in zip(axes.flat, titles, ylabels, strict=True):
        for iteration in (50, 100, 150):
            ax.axvline(iteration, color="0.5", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)
        ax.legend()
    axes[0, 0].text(25, axes[0, 0].get_ylim()[1], r"$\beta=10$", ha="center", va="top")
    axes[0, 0].text(75, axes[0, 0].get_ylim()[1], r"$\beta=20$", ha="center", va="top")
    axes[0, 0].text(125, axes[0, 0].get_ylim()[1], r"$\beta=50$", ha="center", va="top")
    axes[0, 0].text(225, axes[0, 0].get_ylim()[1], r"$\beta=100$", ha="center", va="top")
    figure.suptitle("Single ST: effect of the solid mask over 300 iterations", fontsize=15)
    path = OUT / "figures/single_st_mask_trends_i300.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def save_maps(runs: dict[str, dict]) -> Path:
    masked = runs["solid mask"]["state"]
    unmasked = runs["no mask"]["state"]
    experimental = masked["experimental_roi"]
    images = (
        experimental,
        masked["soft_roi"],
        unmasked["soft_roi"],
        np.abs(masked["soft_roi"] - unmasked["soft_roi"]),
        experimental,
        masked["hard_roi"],
        unmasked["hard_roi"],
        np.abs(masked["hard_roi"] - unmasked["hard_roi"]),
    )
    titles = (
        "Experiment",
        "Solid mask: soft",
        "No mask: soft",
        "Absolute soft difference",
        "Experiment",
        "Solid mask: hard",
        "No mask: hard",
        "Absolute hard difference",
    )
    figure, axes = plt.subplots(2, 4, figsize=(16, 8.0), constrained_layout=True)
    for index, (ax, image, title) in enumerate(zip(axes.flat, images, titles, strict=True)):
        cmap = "magma" if index in (3, 7) else "gray"
        ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
        ax.set_title(title)
        ax.axis("off")
    figure.suptitle("Final VGG-region boundary maps", fontsize=15)
    path = OUT / "figures/single_st_mask_final_maps_i300.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def main() -> None:
    runs = {name: load_run(path) for name, path in RUNS.items()}
    trend_path = save_trends(runs)
    map_path = save_maps(runs)
    summary = {"runs": {}, "comparison": {}}
    for name, run in runs.items():
        report = run["report"]
        final = report["final"]
        diagnostics = final["diagnostics"]
        initial_diagnostics = run["diagnostics"][0]
        summary["runs"][name] = {
            "initial_soft_vgg_loss": report["initial"]["soft_vgg_loss"],
            "final_soft_vgg_loss": final["soft_vgg_loss"],
            "final_scales": final["scales"],
            "initial_hard_vgg_loss": initial_diagnostics["hard_vgg_loss"],
            "hard_vgg_loss": diagnostics["hard_vgg_loss"],
            "hard_vgg_change": diagnostics["hard_vgg_loss"]
            - initial_diagnostics["hard_vgg_loss"],
            "initial_hard_iou": initial_diagnostics["hard_iou"],
            "hard_iou": diagnostics["hard_iou"],
            "hard_iou_change": diagnostics["hard_iou"]
            - initial_diagnostics["hard_iou"],
            "hard_f1": diagnostics["hard_f1"],
            "hard_precision": diagnostics["hard_precision"],
            "hard_recall": diagnostics["hard_recall"],
            "hard_mse": diagnostics["hard_mse"],
            "soft_experimental_mse": diagnostics["soft_experimental_mse"],
            "initial_soft_hard_mse": initial_diagnostics["soft_hard_mse"],
            "soft_hard_mse": diagnostics["soft_hard_mse"],
            "soft_boundary_density": diagnostics["soft_boundary_density"],
            "hard_boundary_density": diagnostics["hard_boundary_density"],
            "agi_a": diagnostics["agi_a"],
            "agi_b": diagnostics["agi_b"],
            "hard_nucleus_fraction": diagnostics["hard_nucleus_fraction"],
            "nucleus_coverage_of_melted_cells": diagnostics[
                "nucleus_coverage_of_melted_cells"
            ],
            "stages": stage_summary(run["history"]),
        }
    masked = summary["runs"]["solid mask"]
    unmasked = summary["runs"]["no mask"]
    summary["comparison"] = {
        "masked_minus_unmasked_final_soft_vgg": masked["final_soft_vgg_loss"]
        - unmasked["final_soft_vgg_loss"],
        "masked_minus_unmasked_hard_vgg": masked["hard_vgg_loss"]
        - unmasked["hard_vgg_loss"],
        "unmasked_to_masked_soft_hard_mse_ratio": unmasked["soft_hard_mse"]
        / masked["soft_hard_mse"],
        "masked_minus_unmasked_hard_iou": masked["hard_iou"] - unmasked["hard_iou"],
        "masked_minus_unmasked_hard_f1": masked["hard_f1"] - unmasked["hard_f1"],
    }
    summary["figures"] = [
        str(trend_path.relative_to(ROOT)),
        str(map_path.relative_to(ROOT)),
    ]
    report_path = OUT / "reports/single_st_mask_comparison_i300.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"saved {trend_path}")
    print(f"saved {map_path}")
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
