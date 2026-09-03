"""Compare retained alpha=0.25 and alpha=1 Mozaffar runs offline.

Figure contract:
    Core conclusion: reveal whether initialization strength changes optimization
        progress and whether updates reshape P(t) or mainly shift its mean.
    Evidence: A/B loss overlay and P std, peak-to-peak, and front-back contrast.
    Archetype: quantitative grid; Python/matplotlib; PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _configure_style,
    _style_axis,
)


N_UPDATES = 10
CASE_COLORS = {"alpha025": "#2166AC", "alpha1": "#B2182B"}
CASE_LABELS = {"alpha025": r"$\alpha=0.25$", "alpha1": r"$\alpha=1.0$"}


def _save_png(figure, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _load(output_dir, expected_alpha):
    output = Path(output_dir).expanduser().resolve()
    summary = json.loads(
        (output / "reports" / "summary.json").read_text(encoding="utf-8")
    )
    if not summary.get("complete") or not summary.get("software_valid"):
        raise RuntimeError("A/B plotting requires complete software-valid runs")
    configuration = summary["configuration"]
    alpha = float(
        configuration["controller_initialization"]["global_strength_alpha"]
    )
    if alpha != float(expected_alpha):
        raise RuntimeError(f"expected alpha={expected_alpha}, found {alpha}")
    if configuration["vgg_preprocessing"] != "native":
        raise RuntimeError("A/B run did not use Native VGG")
    with (output / "reports" / "trajectory.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("A/B trajectory must contain ordered u0 through u10")
    values = {
        field: np.asarray([float(row[field]) for row in rows], dtype=np.float64)
        for field in (
            "L_VGG",
            "P_std",
            "P_peak_to_peak",
            "P_front_minus_back",
        )
    }
    if not all(np.all(np.isfinite(value)) for value in values.values()):
        raise RuntimeError("A/B trajectory contains nonfinite plotting values")
    return summary, values


def _validate_matched(alpha025, alpha1):
    left = alpha025["configuration"]
    right = alpha1["configuration"]
    fields = (
        "power_bounds_W",
        "fixed_velocity_mm_per_s",
        "normalizer_reference_process",
        "target_process",
        "target_archive",
        "scalar_reference_archive",
        "fixed_bbox_z0_z1_x0_x1",
        "vgg_preprocessing",
        "style_content_weights",
        "precision",
        "backward_kind",
        "exact_event_time_ad",
        "local_fire_st",
        "remat",
        "active_grid",
        "thermal_time_grid",
    )
    checks = {field: left[field] == right[field] for field in fields}
    checks["Adam"] = left["Adam"] == right["Adam"]
    checks["normalizers"] = left["normalizers"] == right["normalizers"]
    if not all(checks.values()):
        raise RuntimeError(f"A/B configuration mismatch: {checks}")


def render_loss(values, summaries, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    for case in ("alpha025", "alpha1"):
        loss = values[case]["L_VGG"]
        best_update = int(summaries[case]["best_update"])
        axis.plot(
            updates,
            loss,
            color=CASE_COLORS[case],
            marker="o",
            markersize=2.6,
            linewidth=1.45,
            label=CASE_LABELS[case],
        )
        axis.scatter(
            [best_update],
            [loss[best_update]],
            color=CASE_COLORS[case],
            edgecolor="white",
            linewidth=0.5,
            s=27.0,
            zorder=3,
        )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xticks(np.arange(0, N_UPDATES + 1, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel(r"$L_{\mathrm{VGG}}$")
    axis.legend(loc="best")
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_temporal(values, path):
    _configure_style()
    updates = np.arange(N_UPDATES + 1)
    panels = (
        ("P_std", r"Std $P$ (W)"),
        ("P_peak_to_peak", r"Range $P$ (W)"),
        ("P_front_minus_back", r"Front$-$back (W)"),
    )
    figure, axes = plt.subplots(
        1,
        3,
        squeeze=False,
        figsize=(183.0 / 25.4, 58.0 / 25.4),
        gridspec_kw={"wspace": 0.34},
    )
    for panel, (field, ylabel) in enumerate(panels):
        axis = axes[0, panel]
        for case in ("alpha025", "alpha1"):
            axis.plot(
                updates,
                values[case][field],
                color=CASE_COLORS[case],
                marker="o",
                markersize=2.3,
                linewidth=1.35,
                label=CASE_LABELS[case],
            )
        if field == "P_front_minus_back":
            axis.axhline(0.0, color="#4D4D4D", linewidth=0.8, linestyle="--")
        axis.set_xlim(0, N_UPDATES)
        axis.set_xticks(np.arange(0, N_UPDATES + 1, 2))
        axis.set_xlabel("Update")
        axis.set_ylabel(ylabel)
        if panel == 0:
            axis.legend(loc="best")
        _style_axis(axis)
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.98, wspace=0.34)
    _apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def render_all(alpha025_output, alpha1_output, figure_dir):
    summary025, values025 = _load(alpha025_output, 0.25)
    summary1, values1 = _load(alpha1_output, 1.0)
    _validate_matched(summary025, summary1)
    summaries = {"alpha025": summary025, "alpha1": summary1}
    values = {"alpha025": values025, "alpha1": values1}
    output = Path(figure_dir).expanduser().resolve()
    paths = {
        "loss": output / "alpha025_vs_alpha1_loss.png",
        "temporal": output / "alpha025_vs_alpha1_temporal_variation.png",
    }
    render_loss(values, summaries, paths["loss"])
    render_temporal(values, paths["temporal"])
    print(json.dumps({name: str(path) for name, path in paths.items()}), flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha025-output", required=True, type=Path)
    parser.add_argument("--alpha1-output", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(
        arguments.alpha025_output,
        arguments.alpha1_output,
        arguments.figure_dir,
    )


if __name__ == "__main__":
    main()
