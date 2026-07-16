"""Summarize and plot the cuhk100 double-ST failure probes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "data/local_results/pf/double_st_cuhk_diagnosis_20260716"


def cosine(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def main() -> None:
    reports = RESULT / "reports"
    trajectory = json.loads((reports / "trajectory_gradient_vs_adam.json").read_text())
    qbest = json.loads((reports / "qbest.json").read_text())
    qlive = json.loads((reports / "qlive_iter60.json").read_text())
    hard_fd = json.loads((reports / "qbest_hard_fd.json").read_text())

    rows = trajectory["rows"]
    iterations = np.asarray([row["iteration"] for row in rows])
    hard_change = np.asarray([row["actual_hard_loss_change"] for row in rows])
    prediction = np.asarray([row["surrogate_linear_prediction"] for row in rows])
    adam_cosine = np.asarray(
        [row["cosine_adam_step_with_instantaneous_descent"] for row in rows]
    )
    mismatch = (prediction < 0.0) & (hard_change > 0.0)

    def gradient(report, name):
        return np.asarray(report["variants"][name]["gradient_q"], dtype=float)

    qbest_reference = gradient(qbest, "beta100_full_gate")
    qlive_reference = gradient(qlive, "beta100_full_gate")
    ablation_names = (
        "beta50_full_gate",
        "beta100_detached_gate",
        "beta100_no_backward_gate",
    )
    ablation_labels = (r"$\beta=50$", "detach solid gate", "remove backward gate")

    figure, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)
    ax = axes[0, 0]
    width = 0.36
    x = np.arange(len(rows))
    ax.bar(x - width / 2, prediction, width, label=r"ST linear prediction $g^T\Delta q$")
    ax.bar(x + width / 2, hard_change, width, label="actual hard loss change")
    for index in np.flatnonzero(mismatch):
        ax.scatter(index + width / 2, hard_change[index], color="C3", marker="x", s=55)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, iterations)
    ax.set_xlabel("logged iteration")
    ax.set_ylabel("one-step change")
    ax.set_title("The ST tangent often predicts the wrong hard outcome")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    colors = np.where(adam_cosine < 0.0, "C3", "C0")
    ax.bar(x, adam_cosine, color=colors)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x, iterations)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("logged iteration")
    ax.set_ylabel("cos(Adam step, instantaneous ST descent)")
    ax.set_title("Adam momentum later opposes the current gradient")

    ax = axes[1, 0]
    qbest_cos = [cosine(gradient(qbest, name), qbest_reference) for name in ablation_names]
    qlive_cos = [cosine(gradient(qlive, name), qlive_reference) for name in ablation_names]
    xx = np.arange(len(ablation_names))
    ax.bar(xx - width / 2, qbest_cos, width, label="best point (iter 10)")
    ax.bar(xx + width / 2, qlive_cos, width, label="late point (iter 60)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xx, ablation_labels, rotation=12)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel(r"cosine vs current $\beta=100$ full-gate gradient")
    ax.set_title(r"Both $\beta$ and the solid-gate VJP flip direction late")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    deltas = hard_fd["config"]["deltas"]
    for seed_row in hard_fd["seeds"]:
        gradients = np.asarray([row["central_gradient"] for row in seed_row["deltas"]])
        for axis_index, label, linestyle in (
            (0, rf"seed {seed_row['seed']} $m_g$", "-"),
            (1, rf"seed {seed_row['seed']} $\kappa_g$", "--"),
        ):
            ax.plot(deltas, gradients[:, axis_index], marker="o", linestyle=linestyle, label=label)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"finite-difference radius $\Delta q$")
    ax.set_ylabel("central hard-loss slope")
    ax.set_title("True hard slopes change sign with seed and radius")
    ax.legend(fontsize=7, ncol=2)

    for ax in axes.flat:
        ax.grid(alpha=0.22)
    figure.suptitle("Why the solid-only double-ST calibration failed on cuhk100", fontsize=15)
    figure_path = RESULT / "figures" / "double_st_cuhk_failure_diagnosis.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    summary = {
        "trajectory": {
            "probed_steps": len(rows),
            "surrogate_predicted_descent_count": int(np.sum(prediction < 0.0)),
            "surrogate_descent_but_hard_worse_count": int(np.sum(mismatch)),
            "adam_opposes_instantaneous_st_count": int(np.sum(adam_cosine < 0.0)),
            "iterations_with_surrogate_descent_but_hard_worse": iterations[mismatch].tolist(),
        },
        "qbest_ablation_cosines": dict(zip(ablation_names, qbest_cos, strict=True)),
        "qlive_ablation_cosines": dict(zip(ablation_names, qlive_cos, strict=True)),
        "qbest_beta100_stats": qbest["variants"]["beta100_full_gate"]["stats"],
        "qlive_beta100_stats": qlive["variants"]["beta100_full_gate"]["stats"],
        "hard_fd_summary_by_delta": hard_fd["summary_by_delta"],
        "figure": str(figure_path.relative_to(ROOT)),
    }
    summary_path = reports / "diagnosis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"saved {figure_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
