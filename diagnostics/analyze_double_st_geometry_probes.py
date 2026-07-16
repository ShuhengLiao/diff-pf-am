"""Summarize hard-loss geometry probes for the double-ST optimizer plan."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data/local_results/pf/double_st_geometry_probe"
REPORT_DIR = RESULT_DIR / "reports"


def load(name: str) -> dict:
    return json.loads((REPORT_DIR / f"{name}.json").read_text())


def changes(report: dict, prefix: str) -> dict[float, float]:
    result = {}
    for row in report["candidates"]:
        if row["name"].startswith(prefix):
            result[float(row["name"].rsplit("_", 1)[-1])] = row[
                "hard_loss_change_from_base"
            ]
    return result


def merge_changes(*reports: dict, prefix: str) -> dict[float, float]:
    merged = {}
    for report in reports:
        merged.update(changes(report, prefix))
    return dict(sorted(merged.items()))


def plot_change(ax, values: dict[float, float], label: str, marker: str = "o") -> None:
    x = np.asarray(list(values))
    y = np.asarray(list(values.values()))
    ax.plot(x, y, marker=marker, label=label)


def main() -> None:
    q0 = load("q0_beta100_seed0")
    qbest = load("qbest_beta100_seed0")
    qbest_small = load("qbest_beta100_small_seed0")
    qbest_b50 = load("qbest_beta50_small_seed0")
    qlive = load("qlive_beta100_seed0")
    qlive_small = load("qlive_beta100_small_seed0")
    qlive_b50 = load("qlive_beta50_seed0")

    figure, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), constrained_layout=True)

    ax = axes[0, 0]
    plot_change(ax, merge_changes(q0, prefix="st_unit_descent_radius_"), "initial q")
    plot_change(
        ax,
        merge_changes(qbest_small, qbest, prefix="st_unit_descent_radius_"),
        "historical best q",
    )
    plot_change(
        ax,
        merge_changes(qlive_small, qlive, prefix="st_unit_descent_radius_"),
        "drifted live q",
    )
    ax.set_xscale("log")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("True hard-loss change along ST descent")
    ax.set_xlabel(r"Euclidean radius in $q=(\log m,\log\kappa)$")
    ax.set_ylabel(r"$\Delta L_{hard}$ (negative is accepted)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    plot_change(ax, merge_changes(q0, prefix="adam_sign_lr_"), "initial q")
    plot_change(
        ax,
        merge_changes(qbest_small, qbest, prefix="adam_sign_lr_"),
        "historical best q",
    )
    plot_change(
        ax,
        merge_changes(qlive_small, qlive, prefix="adam_sign_lr_"),
        "drifted live q",
    )
    ax.set_xscale("log")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("True hard-loss change from Adam-sign steps")
    ax.set_xlabel("per-coordinate Adam-like learning rate")
    ax.set_ylabel(r"$\Delta L_{hard}$")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    for prefix, label in (
        ("m_minus_", r"$m-$"),
        ("m_plus_", r"$m+$"),
        ("kappa_minus_", r"$\kappa-$"),
        ("kappa_plus_", r"$\kappa+$"),
    ):
        plot_change(ax, merge_changes(qbest_small, qbest, prefix=prefix), label)
    ax.set_xscale("log")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Historical-best point needs coordinate fallback")
    ax.set_xlabel("coordinate step magnitude")
    ax.set_ylabel(r"$\Delta L_{hard}$")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 0]
    for prefix, label in (
        ("m_minus_", r"$m-$"),
        ("m_plus_", r"$m+$"),
        ("kappa_minus_", r"$\kappa-$"),
        ("kappa_plus_", r"$\kappa+$"),
    ):
        plot_change(ax, merge_changes(qlive_small, qlive, prefix=prefix), label)
    ax.set_xscale("log")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Drifted point has a position-dependent safe radius")
    ax.set_xlabel("coordinate step magnitude")
    ax.set_ylabel(r"$\Delta L_{hard}$")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    gradients = {
        "best β100": np.asarray(qbest["double_st_gradient_q"]),
        "best β50": np.asarray(qbest_b50["double_st_gradient_q"]),
        "live β100": np.asarray(qlive["double_st_gradient_q"]),
        "live β50": np.asarray(qlive_b50["double_st_gradient_q"]),
    }
    for (label, gradient), color in zip(
        gradients.items(), ("C0", "C1", "C2", "C3"), strict=True
    ):
        unit = gradient / np.linalg.norm(gradient)
        ax.quiver(
            0,
            0,
            unit[0],
            unit[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.012,
            color=color,
            label=label,
        )
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title("Changing β can reverse the surrogate field")
    ax.set_xlabel(r"gradient component in $\log m$")
    ax.set_ylabel(r"gradient component in $\log\kappa$")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1, 2]
    ax.axis("off")
    text = (
        "Probe-backed optimizer design\n\n"
        "1. AD proposes; hard loss decides.\n"
        "2. Remove persistent Adam momentum.\n"
        "3. Start trust radius at 0.002–0.005.\n"
        "4. Test ST step and its opposite.\n"
        "5. If rejected, test ±m and ±κ.\n"
        "6. Accept only hard-loss decrease > 0.02.\n"
        "7. Halve radius on rejection; cap at 0.02.\n"
        "8. Save best hard state after every acceptance."
    )
    ax.text(0.02, 0.98, text, va="top", family="monospace", fontsize=11)

    for ax in axes.flat[:5]:
        ax.grid(alpha=0.25)
    figure.suptitle(
        "Double-ST geometry probes on cez047: scaling alone cannot repair the optimizer",
        fontsize=15,
    )
    figure_dir = RESULT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figure_dir / "double_st_geometry_probe_summary.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    reports = (q0, qbest, qbest_small, qbest_b50, qlive, qlive_small, qlive_b50)
    summary = {
        "probe_count": len(reports),
        "all_complete": all(report["status"] == "complete" for report in reports),
        "key_findings": {
            "initial_st_radius_0p005_hard_change": changes(
                q0, "st_unit_descent_radius_"
            )[0.005],
            "best_st_radius_0p0005_hard_change": changes(
                qbest_small, "st_unit_descent_radius_"
            )[0.0005],
            "best_st_radius_0p005_hard_change": changes(
                qbest, "st_unit_descent_radius_"
            )[0.005],
            "live_st_radius_0p0005_hard_change": changes(
                qlive_small, "st_unit_descent_radius_"
            )[0.0005],
            "live_st_radius_0p005_hard_change": changes(
                qlive, "st_unit_descent_radius_"
            )[0.005],
            "best_beta100_gradient": qbest["double_st_gradient_q"],
            "best_beta50_gradient": qbest_b50["double_st_gradient_q"],
            "live_beta100_gradient": qlive["double_st_gradient_q"],
            "live_beta50_gradient": qlive_b50["double_st_gradient_q"],
        },
        "recommended_plan": {
            "proposal": "normalized double-ST gradient in log-parameter space",
            "initial_trust_radius": 0.002,
            "candidate_radius_range": [0.0005, 0.02],
            "hard_acceptance_minimum_improvement": 0.02,
            "fallback": "opposite ST direction, then positive/negative coordinate directions",
            "momentum": "none; do not carry Adam moments across accepted/rejected hard steps",
            "beta": 100.0,
            "checkpoint": "save every new best hard-forward state",
        },
        "figure": str(figure_path.relative_to(ROOT)),
    }
    summary_path = REPORT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(figure_path)
    print(summary_path)


if __name__ == "__main__":
    main()
