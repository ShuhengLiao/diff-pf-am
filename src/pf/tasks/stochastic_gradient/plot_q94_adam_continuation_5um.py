"""Plot the complete q94 Adam continuation loss trajectory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


Q94_LOSS = 1.2941644191741943


def _load(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 51:
        raise RuntimeError(f"expected 51 continuation rows, got {len(rows)}")
    updates = np.asarray(
        [int(row["continuation_update"]) for row in rows], dtype=np.int32
    )
    if not np.array_equal(updates, np.arange(51, dtype=np.int32)):
        raise RuntimeError("continuation updates are not exactly 0...50")
    losses = np.asarray([float(row["total_loss"]) for row in rows])
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("continuation loss contains non-finite values")
    return updates, losses


def run(arguments):
    updates, losses = _load(arguments.trajectory)
    output = Path(arguments.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "adam_continuation_loss"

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
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
        }
    )

    best_index = int(np.argmin(losses))
    fig, ax = plt.subplots(figsize=(89.0 / 25.4, 55.0 / 25.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(
        updates[:26],
        losses[:26],
        color="#356AA0",
        linewidth=1.15,
        marker="o",
        markersize=2.2,
        markeredgewidth=0.0,
        label="0.25× update",
    )
    ax.plot(
        updates[25:],
        losses[25:],
        color="#2A8C82",
        linewidth=1.15,
        marker="o",
        markersize=2.2,
        markeredgewidth=0.0,
        label="0.125× update",
    )
    ax.axhline(
        Q94_LOSS,
        color="#5F6368",
        linewidth=0.85,
        linestyle=(0, (3, 2)),
        label="q94 baseline",
    )
    ax.axvline(25, color="#8A8A8A", linewidth=0.65, linestyle=(0, (2, 2)))
    ax.scatter(
        [updates[best_index]],
        [losses[best_index]],
        s=20,
        color="#B23A48",
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
        label=f"Best ({best_index})",
    )
    ax.set_xlabel("Continuation update")
    ax.set_ylabel("Total loss")
    ax.set_xlim(0, 50)
    margin = max(5.0e-5, 0.06 * float(np.ptp(losses)))
    ax.set_ylim(float(losses.min() - margin), float(losses.max() + margin))
    ax.legend(loc="best", fontsize=6, handlelength=2.0, borderpad=0.2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#222222")
    ax.tick_params(colors="#222222")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.20, top=0.97)
    apply_relative_frame_style(ax)

    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    for suffix in (".svg", ".pdf", ".png"):
        print(stem.with_suffix(suffix))


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--trajectory", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
