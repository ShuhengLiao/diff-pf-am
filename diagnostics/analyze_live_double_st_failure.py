"""Diagnose the live double-ST trajectory from logs and existing probes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIVE_LOG = (
    ROOT
    / "data/local_results/pf/vgg_double_st_solid_beta100_i300/logs/calibration_live.log"
)
OLD_REPORT = (
    ROOT
    / "data/local_results/pf/vgg_image_st_comparison_20260715/image_st/reports/calibration.json"
)
PROBE_DIR = ROOT / "data/local_results/pf/vgg_st_hyperparameter_probe/reports"
OUTPUT_DIR = ROOT / "data/local_results/pf/vgg_double_st_solid_beta100_i300"
ROW = re.compile(
    r"iteration=(\d+) loss=([0-9.eE+-]+) m=([0-9.eE+-]+) "
    r"k=([0-9.eE+-]+) rate=([0-9.eE+-]+) beta=([0-9.eE+-]+) "
    r"grad_norm=([0-9.eE+-]+)"
)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def main() -> None:
    matches = [ROW.search(line) for line in LIVE_LOG.read_text().splitlines()]
    live = np.asarray(
        [[float(value) for value in match.groups()] for match in matches if match],
        dtype=float,
    )
    iteration, loss, m_scale, k_scale, _rate, _beta, grad_norm = live.T

    old = json.loads(OLD_REPORT.read_text())
    old_history = old["history"]
    old_iteration = np.asarray([row["iteration"] for row in old_history], dtype=float)
    old_hard_loss = np.asarray(
        [row["objective_vgg_loss"] for row in old_history], dtype=float
    )

    beta100 = json.loads((PROBE_DIR / "beta100.json").read_text())
    summary = json.loads((PROBE_DIR / "probe_summary.json").read_text())
    st_gradient = np.asarray(
        beta100["objectives"]["double_map_masked"]["gradient_q"], dtype=float
    )
    hard_fd_mean = np.asarray(summary["hard"]["masked"]["mean"], dtype=float)
    hard_fd_std = np.asarray(summary["hard"]["masked"]["std"], dtype=float)
    adam_first_direction = np.sign(st_gradient)

    figure, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(iteration, loss, color="0.7", linewidth=1, label="hard-forward loss")
    window = min(11, len(loss))
    rolling = np.convolve(loss, np.ones(window) / window, mode="valid")
    ax.plot(iteration[window - 1 :], rolling, color="C0", linewidth=2, label=f"{window}-step mean")
    best = int(np.argmin(loss))
    ax.scatter(iteration[best], loss[best], color="C2", zorder=3, label=f"best iter {int(iteration[best])}")
    ax.set_title("Live hard-forward objective")
    ax.set_xlabel("iteration")
    ax.set_ylabel("VGG loss")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(iteration, m_scale, label=r"$m_g$ scale")
    ax.plot(iteration, k_scale, label=r"$\kappa_g$ scale")
    ax.axvline(iteration[best], color="C2", linestyle="--", linewidth=1)
    ax.set_title("Adam keeps moving after best hard loss")
    ax.set_xlabel("iteration")
    ax.set_ylabel("relative scale")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.plot(iteration, grad_norm, color="C3")
    ax.axhline(np.median(grad_norm), color="black", linestyle="--", linewidth=1, label="median")
    ax.set_title(r"Surrogate gradient spikes at $\beta=100$")
    ax.set_xlabel("iteration")
    ax.set_ylabel("gradient norm")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(
        old_iteration,
        old_hard_loss - old_hard_loss[0],
        color="C4",
        linewidth=1,
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Earlier double ST without solid mask\nshowed the same failure")
    ax.set_xlabel("iteration")
    ax.set_ylabel("hard loss minus initial")

    ax = axes[1, 1]
    labels = ("hard FD mean", "double-ST AD", "Adam first step")
    directions = (
        hard_fd_mean / np.linalg.norm(hard_fd_mean),
        st_gradient / np.linalg.norm(st_gradient),
        adam_first_direction / np.linalg.norm(adam_first_direction),
    )
    x = np.arange(2)
    width = 0.24
    for index, (label, direction) in enumerate(zip(labels, directions, strict=True)):
        ax.bar(x + (index - 1) * width, direction, width, label=label)
    ax.set_xticks(x, (r"$\log m_g$", r"$\log \kappa_g$"))
    ax.set_ylim(0, 1.1)
    ax.set_title("Cosine looked good, but κ was overdriven")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.axis("off")
    current_change = 100.0 * (loss[-1] / loss[0] - 1.0)
    old_change = 100.0 * (old_hard_loss[-1] / old_hard_loss[0] - 1.0)
    text = (
        f"Live best: iter {int(iteration[best])}, loss {loss[best]:.3f}\n"
        f"Live latest: iter {int(iteration[-1])}, loss {loss[-1]:.3f} "
        f"({current_change:+.1f}% vs initial)\n\n"
        f"Initial double-ST gradient: {st_gradient.tolist()}\n"
        f"5-seed hard-FD mean: {hard_fd_mean.tolist()}\n"
        f"5-seed hard-FD std: {hard_fd_std.tolist()}\n\n"
        f"raw-gradient cosine: {cosine(st_gradient, hard_fd_mean):.3f}\n"
        f"Adam-first-step cosine: {cosine(adam_first_direction, hard_fd_mean):.3f}\n"
        f"κ/m ratio: ST {st_gradient[1] / st_gradient[0]:.3f}, "
        f"hard FD {hard_fd_mean[1] / hard_fd_mean[0]:.3f}\n\n"
        f"Old unmasked double-ST final change: {old_change:+.1f}%"
    )
    ax.text(0.02, 0.98, text, va="top", ha="left", family="monospace", fontsize=10)

    for ax in axes.flat[:5]:
        ax.grid(alpha=0.25)
    figure.suptitle(
        "Double-ST diagnosis: a hard-forward / soft-backward optimization mismatch",
        fontsize=15,
    )
    figure_dir = OUTPUT_DIR / "figures"
    report_dir = OUTPUT_DIR / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "double_st_live_failure_diagnosis.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    report = {
        "live_latest_iteration": int(iteration[-1]),
        "live_initial_loss": float(loss[0]),
        "live_best_iteration": int(iteration[best]),
        "live_best_loss": float(loss[best]),
        "live_latest_loss": float(loss[-1]),
        "live_latest_m_scale": float(m_scale[-1]),
        "live_latest_kappa_scale": float(k_scale[-1]),
        "live_max_gradient_norm": float(grad_norm.max()),
        "double_st_initial_gradient": st_gradient.tolist(),
        "hard_fd_five_seed_mean": hard_fd_mean.tolist(),
        "hard_fd_five_seed_std": hard_fd_std.tolist(),
        "raw_gradient_cosine": cosine(st_gradient, hard_fd_mean),
        "adam_first_step_cosine": cosine(adam_first_direction, hard_fd_mean),
        "old_unmasked_double_st_initial_loss": float(old_hard_loss[0]),
        "old_unmasked_double_st_final_loss": float(old_hard_loss[-1]),
    }
    report_path = report_dir / "double_st_live_failure_diagnosis.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(figure_path)
    print(report_path)


if __name__ == "__main__":
    main()
