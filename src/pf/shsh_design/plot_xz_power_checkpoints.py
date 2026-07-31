"""Compare locally collected x-z SHSH power-design checkpoints."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


COLORS = ("#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00")


def _set_style():
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_name = next(
        name
        for name in ("Arial", "Helvetica", "DejaVu Sans")
        if name in available_fonts
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_name,
            "mathtext.it": f"{font_name}:italic",
            "mathtext.bf": f"{font_name}:bold",
            "mathtext.fallback": "stix",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.linewidth": 1.2,
            "axes.grid": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _frame(axis):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#111111")
    axis.tick_params(width=1.1, length=4.5, colors="#111111")


def _save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _load_stages(stage_arguments):
    stages = []
    for label, path_text in stage_arguments:
        path = Path(path_text)
        data = np.load(path)
        time_ms = np.asarray(data["time"]) * 1.0e3
        target = np.asarray(data["target"])
        designed = np.asarray(data["designed"])
        stages.append(
            {
                "label": label,
                "path": path,
                "time_ms": time_ms,
                "target": target,
                "designed": designed,
                "nrmse_200w": float(
                    np.sqrt(np.mean((designed - target) ** 2)) / 200.0
                ),
                "pearson": float(np.corrcoef(target, designed)[0, 1]),
            }
        )
    return stages


def _plot_gallery(stages, stem):
    _set_style()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.2, 4.8),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for index, (axis, stage) in enumerate(zip(axes.flat, stages)):
        axis.plot(
            stage["time_ms"],
            stage["target"],
            color="#111111",
            linewidth=1.9,
            label="Target",
        )
        axis.plot(
            stage["time_ms"],
            stage["designed"],
            color=COLORS[index],
            linewidth=1.9,
            label="Designed",
        )
        axis.text(
            0.04,
            0.92,
            stage["label"],
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )
        axis.set_xlim(stage["time_ms"][0], stage["time_ms"][-1])
        _frame(axis)

    axes.flat[0].legend(loc="lower right")
    for axis in axes[:, 0]:
        axis.set_ylabel("$P$ (W)")
    for axis in axes[-1, :]:
        axis.set_xlabel("$t$ (ms)")
    axes.flat[-1].axis("off")
    _save(fig, stem)


def _plot_overlay(stages, stem):
    _set_style()
    fig, axis = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    axis.plot(
        stages[0]["time_ms"],
        stages[0]["target"],
        color="#111111",
        linewidth=2.4,
        label="Target",
        zorder=10,
    )
    for color, stage in zip(COLORS, stages):
        axis.plot(
            stage["time_ms"],
            stage["designed"],
            color=color,
            linewidth=1.7,
            label=stage["label"],
        )
    axis.set_xlabel("$t$ (ms)")
    axis.set_ylabel("$P$ (W)")
    axis.set_xlim(stages[0]["time_ms"][0], stages[0]["time_ms"][-1])
    axis.legend(loc="best", ncol=2)
    _frame(axis)
    _save(fig, stem)


def _write_metrics(stages, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("label", "nrmse_200w", "pearson", "source")
        )
        writer.writeheader()
        for stage in stages:
            writer.writerow(
                {
                    "label": stage["label"],
                    "nrmse_200w": stage["nrmse_200w"],
                    "pearson": stage["pearson"],
                    "source": stage["path"],
                }
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        action="append",
        nargs=2,
        metavar=("LABEL", "POWER_NPZ"),
        required=True,
    )
    parser.add_argument("--output-stem", type=Path, required=True)
    arguments = parser.parse_args()

    stages = _load_stages(arguments.stage)
    if len(stages) != 5:
        raise ValueError("Exactly five x-z checkpoints are required.")
    _plot_gallery(stages, arguments.output_stem.with_name(
        arguments.output_stem.name + "_gallery"
    ))
    _plot_overlay(stages, arguments.output_stem.with_name(
        arguments.output_stem.name + "_overlay"
    ))
    _write_metrics(
        stages,
        arguments.output_stem.parent.parent / "reports"
        / f"{arguments.output_stem.name}_metrics.csv",
    )


if __name__ == "__main__":
    main()
