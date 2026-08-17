"""Plot raw and best-so-far loss for the 1000-step Adam trajectory."""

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


def _load(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1001:
        raise RuntimeError(f"expected 1001 trajectory rows, got {len(rows)}")
    updates = np.asarray([int(row["update"]) for row in rows], dtype=np.int32)
    if not np.array_equal(updates, np.arange(1001, dtype=np.int32)):
        raise RuntimeError("trajectory updates are not exactly 0...1000")
    raw = np.asarray([float(row["total_loss"]) for row in rows])
    best = np.minimum.accumulate(raw)
    if not np.all(np.isfinite(raw)):
        raise RuntimeError("trajectory contains non-finite loss")
    return updates, raw, best


def run(arguments):
    updates, raw, best = _load(arguments.trajectory)
    output = Path(arguments.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "adam_1000step_loss"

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

    best_update = int(np.argmin(raw))
    fig, ax = plt.subplots(figsize=(89.0 / 25.4, 55.0 / 25.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(
        updates,
        raw,
        color="#7B9EBD",
        linewidth=0.55,
        alpha=0.8,
        label="Raw loss",
    )
    ax.plot(
        updates,
        best,
        color="#B23A48",
        linewidth=1.35,
        label="Best-so-far loss",
    )
    ax.scatter(
        [best_update],
        [raw[best_update]],
        s=17,
        color="#B23A48",
        edgecolor="white",
        linewidth=0.55,
        zorder=4,
    )
    ax.set_xlabel("Adam update")
    ax.set_ylabel("Total loss")
    ax.set_xlim(0, 1000)
    margin = max(5.0e-5, 0.04 * float(np.ptp(raw)))
    ax.set_ylim(float(raw.min() - margin), float(raw.max() + margin))
    ax.legend(loc="best", fontsize=6, handlelength=2.2, borderpad=0.2)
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
