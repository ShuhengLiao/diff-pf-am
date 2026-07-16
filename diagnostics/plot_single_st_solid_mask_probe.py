"""Plot the existing exact single-ST solid-mask A/B probe."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/local_results/pf/vgg_st_hyperparameter_probe"
BASELINE_REPORT = PROBE_DIR / "reports/baseline_tq0p02.json"
SUMMARY_REPORT = PROBE_DIR / "reports/probe_summary.json"
OUTPUT = PROBE_DIR / "figures/single_st_solid_mask_probe.png"


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def main() -> None:
    baseline = json.loads(BASELINE_REPORT.read_text())
    summary = json.loads(SUMMARY_REPORT.read_text())
    unmasked = baseline["objectives"]["single_unmasked"]
    masked = baseline["objectives"]["single_masked"]

    gradient_unmasked = np.asarray(unmasked["gradient_q"], dtype=float)
    gradient_masked = np.asarray(masked["gradient_q"], dtype=float)
    mutual_cosine = cosine(gradient_unmasked, gradient_masked)

    rows = {
        row["objective"]: row
        for row in summary["rows"]
        if row["report"] == "baseline_tq0p02"
        and row["objective"] in {"single_unmasked", "single_masked"}
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), constrained_layout=True)

    ax = axes[0]
    colors = ("#4C78A8", "#F58518")
    for gradient, label, color in zip(
        (gradient_unmasked, gradient_masked),
        ("No solid mask", "With solid mask"),
        colors,
        strict=True,
    ):
        ax.quiver(
            0,
            0,
            gradient[0],
            gradient[1],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.012,
            color=color,
            label=label,
        )
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 40)
    ax.set_xlabel(r"gradient in $\log m_g$")
    ax.set_ylabel(r"gradient in $\log \kappa_g$")
    ax.set_title(f"AD gradient direction\nmutual cosine = {mutual_cosine:.4f}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")

    ax = axes[1]
    labels = ("VGG loss", "boundary density", "soft-hard MSE")
    no_mask_values = (
        unmasked["loss"],
        unmasked["aux"]["observed_density"],
        unmasked["aux"]["soft_hard_boundary_mse"],
    )
    mask_values = (
        masked["loss"],
        masked["aux"]["observed_density"],
        masked["aux"]["soft_hard_boundary_mse"],
    )
    relative = 100.0 * (np.asarray(mask_values) / np.asarray(no_mask_values) - 1.0)
    bars = ax.bar(labels, relative, color="#54A24B")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("change caused by solid mask (%)")
    ax.set_title("Forward-image statistics")
    ax.tick_params(axis="x", rotation=18)
    for bar, value in zip(bars, relative, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.45 if value >= 0 else -0.45),
            f"{value:+.1f}%",
            ha="center",
            va="bottom" if value >= 0 else "top",
        )

    ax = axes[2]
    categories = (r"$\partial_{\log m}$", r"$\partial_{\log \kappa}$", "gradient norm", "cosine to\n5-seed hard mean")
    unmasked_values = (
        gradient_unmasked[0],
        gradient_unmasked[1],
        unmasked["gradient_norm"],
        rows["single_unmasked"]["cosine_to_five_seed_hard_mean"] * 40,
    )
    masked_values = (
        gradient_masked[0],
        gradient_masked[1],
        masked["gradient_norm"],
        rows["single_masked"]["cosine_to_five_seed_hard_mean"] * 40,
    )
    x = np.arange(len(categories))
    width = 0.37
    ax.bar(x - width / 2, unmasked_values, width, color=colors[0], label="No solid mask")
    ax.bar(x + width / 2, masked_values, width, color=colors[1], label="With solid mask")
    ax.set_xticks(x, categories)
    ax.set_title("Backward quantities\n(last cosine scaled ×40 for visibility)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    fig.suptitle(
        "Existing exact single-ST A/B probe: beta=50, seed=0, q=(0,0), rate_scale=1e-3",
        fontsize=14,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
