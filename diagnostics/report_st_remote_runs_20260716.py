"""Summarize the completed single-ST run and interrupted double-ST run."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SINGLE_DIR = ROOT / "data/local_results/pf/vgg_single_st_solid_beta_schedule_i300"
DOUBLE_DIR = ROOT / "data/local_results/pf/vgg_double_st_solid_beta100_i300"
OUT_DIR = ROOT / "data/local_results/pf/vgg_st_remote_report_20260716"
DOUBLE_ROW = re.compile(
    r"iteration=(\d+) loss=([0-9.eE+-]+) m=([0-9.eE+-]+) "
    r"k=([0-9.eE+-]+).*grad_norm=([0-9.eE+-]+)"
)


def main() -> None:
    single = json.loads((SINGLE_DIR / "reports/calibration.json").read_text())
    history = single["history"]
    iteration = np.asarray([row["iteration"] for row in history], dtype=float)
    soft_loss = np.asarray([row["objective_vgg_loss"] for row in history], dtype=float)
    m_scale = np.asarray([row["m_g_scale"] for row in history], dtype=float)
    k_scale = np.asarray([row["kappa_g_scale"] for row in history], dtype=float)
    beta = np.asarray([row["boundary_beta"] for row in history], dtype=float)
    diagnostic_rows = [row for row in history if row.get("hard_vgg_loss") is not None]
    diag_iteration = np.asarray([row["iteration"] for row in diagnostic_rows], dtype=float)
    hard_loss = np.asarray([row["hard_vgg_loss"] for row in diagnostic_rows], dtype=float)
    hard_iou = np.asarray([row["hard_iou"] for row in diagnostic_rows], dtype=float)
    hard_f1 = np.asarray([row["hard_f1"] for row in diagnostic_rows], dtype=float)
    soft_mse = np.asarray(
        [row["soft_experimental_mse"] for row in diagnostic_rows], dtype=float
    )

    double_matches = [
        DOUBLE_ROW.search(line)
        for line in (DOUBLE_DIR / "logs/calibration.log").read_text().splitlines()
    ]
    double = np.asarray(
        [[float(value) for value in match.groups()] for match in double_matches if match],
        dtype=float,
    )
    double_iteration, double_loss, double_m, double_k, double_grad = double.T

    figure, axes = plt.subplots(2, 3, figsize=(15.4, 8.4), constrained_layout=True)

    ax = axes[0, 0]
    for beta_value, color in zip((10, 20, 50, 100), ("C0", "C1", "C2", "C3"), strict=True):
        mask = beta == beta_value
        ax.plot(iteration[mask], soft_loss[mask], color=color, label=f"β={beta_value}")
    for stage in (50, 100, 150):
        ax.axvline(stage, color="0.6", linestyle="--", linewidth=0.8)
    ax.set_title("Single ST: soft VGG objective")
    ax.set_xlabel("iteration")
    ax.set_ylabel("VGG loss")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(diag_iteration, hard_loss, marker="o", markersize=3, label="hard VGG loss")
    best_hard = int(np.argmin(hard_loss))
    ax.scatter(
        diag_iteration[best_hard], hard_loss[best_hard], color="C2", zorder=3,
        label=f"best iter {int(diag_iteration[best_hard])}",
    )
    ax.set_title("Single ST: hard-forward validation")
    ax.set_xlabel("iteration")
    ax.set_ylabel("hard VGG loss")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(iteration, m_scale, label=r"$m_g$ scale")
    ax.plot(iteration, k_scale, label=r"$\kappa_g$ scale")
    for stage in (50, 100, 150):
        ax.axvline(stage, color="0.6", linestyle="--", linewidth=0.8)
    ax.set_title("Single ST: parameter reversal after β increase")
    ax.set_xlabel("iteration")
    ax.set_ylabel("relative scale")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(double_iteration, double_loss, color="0.75", linewidth=0.9, label="hard loss")
    window = min(11, len(double_loss))
    moving = np.convolve(double_loss, np.ones(window) / window, mode="valid")
    ax.plot(double_iteration[window - 1 :], moving, color="C3", linewidth=2, label="11-step mean")
    best_double = int(np.argmin(double_loss))
    ax.scatter(
        double_iteration[best_double], double_loss[best_double], color="C2", zorder=3,
        label=f"best iter {int(double_iteration[best_double])}",
    )
    ax.set_title("Double ST: interrupted at iteration 103")
    ax.set_xlabel("iteration")
    ax.set_ylabel("hard VGG loss")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    x = np.asarray([0, 1])
    width = 0.22
    metric_names = ("hard IoU", "hard F1")
    initial_metrics = (diagnostic_rows[0]["hard_iou"], diagnostic_rows[0]["hard_f1"])
    final_metrics = (diagnostic_rows[-1]["hard_iou"], diagnostic_rows[-1]["hard_f1"])
    best_metrics = (float(hard_iou.max()), float(hard_f1.max()))
    ax.bar(x - width, initial_metrics, width, label="initial")
    ax.bar(x, final_metrics, width, label="final")
    ax.bar(x + width, best_metrics, width, label="best diagnostic")
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 0.32)
    ax.set_title("Single ST: geometric overlap improves modestly")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.axis("off")
    final = single["final"]
    final_diag = final["diagnostics"]
    text = (
        "SINGLE ST (complete)\n"
        f"soft VGG: {single['initial']['soft_vgg_loss']:.3f} → {final_diag['soft_vgg_loss']:.3f}\n"
        f"hard VGG: {hard_loss[0]:.3f} → {hard_loss[-1]:.3f}\n"
        f"soft pixel MSE: {soft_mse[0]:.3f} → {soft_mse[-1]:.3f}\n"
        f"m scale: 1 → {final['scales'][0]:.3f}\n"
        f"κ scale: 1 → {final['scales'][1]:.3f}\n"
        f"soft-hard MSE: {diagnostic_rows[0]['soft_hard_mse']:.4f} → "
        f"{final_diag['soft_hard_mse']:.4f}\n\n"
        "DOUBLE ST (interrupted)\n"
        f"rows: {len(double_loss)} / 300\n"
        f"best hard loss: {double_loss[best_double]:.3f} at iter {int(double_iteration[best_double])}\n"
        f"last hard loss: {double_loss[-1]:.3f}\n"
        f"last m, κ: {double_m[-1]:.3f}, {double_k[-1]:.3f}\n"
        f"max gradient norm: {double_grad.max():.1f}\n"
        "no final report/artifacts"
    )
    ax.text(0.02, 0.98, text, va="top", family="monospace", fontsize=10.5)

    for ax in axes.flat[:5]:
        ax.grid(alpha=0.25)
    figure.suptitle("Remote ST calibration report — cuhk100, 2026-07-16", fontsize=15)
    figure_dir = OUT_DIR / "figures"
    report_dir = OUT_DIR / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "single_complete_double_interrupted.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    report = {
        "single_st": {
            "status": "complete",
            "iterations": 300,
            "elapsed_seconds": single["elapsed_seconds"],
            "soft_vgg_initial": single["initial"]["soft_vgg_loss"],
            "soft_vgg_final": final_diag["soft_vgg_loss"],
            "hard_vgg_initial": float(hard_loss[0]),
            "hard_vgg_final": float(hard_loss[-1]),
            "hard_vgg_best_iteration": int(diag_iteration[best_hard]),
            "hard_vgg_best": float(hard_loss[best_hard]),
            "hard_iou_initial": float(hard_iou[0]),
            "hard_iou_final": float(hard_iou[-1]),
            "hard_iou_best": float(hard_iou.max()),
            "hard_iou_best_iteration": int(diag_iteration[np.argmax(hard_iou)]),
            "hard_f1_initial": float(hard_f1[0]),
            "hard_f1_final": float(hard_f1[-1]),
            "hard_f1_best": float(hard_f1.max()),
            "soft_pixel_mse_initial": float(soft_mse[0]),
            "soft_pixel_mse_final": float(soft_mse[-1]),
            "soft_hard_mse_initial": diagnostic_rows[0]["soft_hard_mse"],
            "soft_hard_mse_final": final_diag["soft_hard_mse"],
            "final_m_g": final["m_g"],
            "final_kappa_g": final["kappa_g"],
            "final_m_scale": final["scales"][0],
            "final_kappa_scale": final["scales"][1],
            "seed_validation_count": len(single["seed_validation"]),
        },
        "double_st": {
            "status": "interrupted_without_traceback",
            "logged_iterations": len(double_loss),
            "last_iteration": int(double_iteration[-1]),
            "initial_hard_vgg": float(double_loss[0]),
            "best_hard_vgg": float(double_loss[best_double]),
            "best_iteration": int(double_iteration[best_double]),
            "last_hard_vgg": float(double_loss[-1]),
            "last_m_scale": float(double_m[-1]),
            "last_kappa_scale": float(double_k[-1]),
            "max_gradient_norm": float(double_grad.max()),
            "final_artifacts_exist": False,
            "stop_time_remote": "2026-07-16 00:05:33 HKT",
            "kernel_oom_or_gpu_xid_found": False,
        },
        "figure": str(figure_path.relative_to(ROOT)),
    }
    report_path = report_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(figure_path)
    print(report_path)


if __name__ == "__main__":
    main()
