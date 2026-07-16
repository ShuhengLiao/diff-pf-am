"""Plot the four local m_g/kappa_g perturbation combinations."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPORT_PATH = Path(
    "data/local_results/pf/vgg_st_hyperparameter_probe/"
    "reports/hard_direction_probe.json"
)
FIGURE_PATH = Path(
    "data/local_results/pf/vgg_st_hyperparameter_probe/"
    "figures/mk_four_combinations.png"
)


def main():
    report = json.loads(REPORT_PATH.read_text())
    points = report["points"]
    base = np.asarray(points["base"]["masked_losses"], dtype=np.float64)
    cases = (
        (
            ("adam_soft_lr0p02", -0.02, -0.02),
            ("opposite_edge_lr0p02", -0.02, 0.02),
        ),
        (
            ("adam_edge_lr0p02", 0.02, -0.02),
            ("adam_unmasked_double_lr0p02", 0.02, 0.02),
        ),
    )
    changes = []
    for row in cases:
        for name, _, _ in row:
            losses = np.asarray(points[name]["masked_losses"], dtype=np.float64)
            changes.extend((losses - base).tolist())
    limit = max(abs(min(changes)), abs(max(changes))) * 1.08

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    colors = plt.cm.tab10(np.arange(base.size))
    for axis, (name, q_m, q_k) in zip(axes.flat, sum(cases, ())):
        losses = np.asarray(points[name]["masked_losses"], dtype=np.float64)
        delta = losses - base
        mean = float(delta.mean())
        m_scale = float(np.exp(q_m))
        k_scale = float(np.exp(q_k))
        axis.bar(np.arange(base.size), delta, color=colors, alpha=0.8)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.axhline(mean, color="crimson", linewidth=2.0, label=f"mean {mean:+.3f}")
        axis.set_title(
            f"m={m_scale:.3f}x, k={k_scale:.3f}x\n"
            f"five-seed mean change = {mean:+.3f}"
        )
        axis.set_ylim(-limit, limit)
        axis.set_xticks(np.arange(base.size), [f"seed {seed}" for seed in range(base.size)])
        axis.legend(loc="upper right", fontsize=8)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("masked hard VGG loss change")
    axes[1, 0].set_ylabel("masked hard VGG loss change")
    axes[1, 0].set_xlabel("common-random-number seed")
    axes[1, 1].set_xlabel("common-random-number seed")
    figure.suptitle(
        "Four local m/k combinations around the initial parameters\n"
        "negative loss change is better",
        fontsize=14,
    )
    figure.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
