"""Render the independent CET probe trajectory summary and image plates."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


VARIANT_ORDER = (
    "a_current_solidus_reference",
    "b_liquidus_mushy_immediate",
    "c_delayed_embryo_1533K",
    "z1_dynamic_1533K",
    "z2_algebraic_1609K",
    "z3_dynamic_1609K",
)
COLORS = (
    "#6E6E6E",
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
)
VARIANT_LABELS = {
    "a_current_solidus_reference": "A",
    "b_liquidus_mushy_immediate": "B / Z0",
    "c_delayed_embryo_1533K": "C",
    "z1_dynamic_1533K": "Z1",
    "z2_algebraic_1609K": "Z2",
    "z3_dynamic_1609K": "Z3",
}
STEPS = (0, 50, 200, 500)
CROP_HALF_WIDTH_CELLS = 30


def _style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.edgecolor": "#202020",
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save(fig, figures_dir, stem):
    figures_dir.mkdir(parents=True, exist_ok=True)
    common = {"bbox_inches": "tight", "facecolor": "white"}
    fig.savefig(figures_dir / f"{stem}.svg", **common)
    fig.savefig(figures_dir / f"{stem}.pdf", **common)
    fig.savefig(figures_dir / f"{stem}.png", dpi=600, **common)


def _variant_rows(report):
    return {
        (row["site_panel_index"], row["variant"]): row
        for row in report["cases"]
    }


def plot_trajectory_summary(report, figures_dir):
    rows = _variant_rows(report)
    sites = sorted(site["panel_index"] for site in report["sites"])
    labels = {
        row["variant"]: row["variant_label"] for row in report["cases"]
    }
    fig, axes = plt.subplots(
        1, len(sites), figsize=(7.20, 2.20), sharex=True, sharey=True
    )
    for axis, site_id in zip(np.atleast_1d(axes), sites):
        for variant, color in zip(VARIANT_ORDER, COLORS):
            row = rows.get((site_id, variant))
            if row is None:
                continue
            counts = row["descendant_visible_cell_count"]
            axis.plot(
                STEPS,
                [counts[str(step)] for step in STEPS],
                color=color,
                marker="o",
                markersize=3.0,
                linewidth=1.25,
                label=labels[variant],
            )
        axis.set_xlabel("Steps after decision")
        if site_id == sites[0]:
            axis.set_ylabel("Connected descendant volume (cells)")
        axis.set_xlim(0, 500)
        axis.set_ylim(bottom=0)
        axis.grid(False)
    handles, legend_labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=6,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.22, top=0.82, wspace=0.14)
    apply_relative_frame_style(np.atleast_1d(axes))
    _save(fig, figures_dir, "descendant_trajectories")
    plt.close(fig)


def _npz_name(site_id, label):
    return f"site{site_id:02d}_{label.replace(' / ', '_').lower()}.npz"


def plot_site_plate(report, numpy_dir, figures_dir, site):
    rows = _variant_rows(report)
    site_id = int(site["panel_index"])
    z_center, _, x_center = site["coordinate_zyx"]
    z0 = max(0, z_center - CROP_HALF_WIDTH_CELLS)
    z1 = min(100, z_center + CROP_HALF_WIDTH_CELLS + 1)
    x0 = max(0, x_center - CROP_HALF_WIDTH_CELLS)
    x1 = min(100, x_center + CROP_HALF_WIDTH_CELLS + 1)
    extent = (2.0 * x0, 2.0 * x1, 2.0 * z0, 2.0 * z1)
    cmap = ListedColormap(["#FFFFFF", "#007C91"])
    fig, axes = plt.subplots(6, 4, figsize=(7.20, 8.25), squeeze=False)
    for row_index, variant in enumerate(VARIANT_ORDER):
        row = rows.get((site_id, variant))
        for column_index, step in enumerate(STEPS):
            axis = axes[row_index, column_index]
            if row is not None:
                archive = np.load(
                    numpy_dir / _npz_name(site_id, row["variant_label"])
                )
                image = archive["descendant_xz"][column_index, z0:z1, x0:x1]
            else:
                image = np.zeros((z1 - z0, x1 - x0), dtype=bool)
            axis.imshow(
                image,
                origin="lower",
                interpolation="nearest",
                extent=extent,
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="equal",
            )
            axis.grid(False)
            if row_index == 0:
                axis.xaxis.set_label_position("top")
                axis.set_xlabel(f"+{step} steps")
            if column_index == 0:
                label = (
                    row["variant_label"]
                    if row is not None
                    else VARIANT_LABELS[variant]
                )
                axis.set_ylabel(f"{label}\n$z$ (µm)")
            else:
                axis.set_yticklabels([])
            if row_index == len(VARIANT_ORDER) - 1:
                axis.set_xlabel("$x$ (µm)")
            else:
                axis.set_xticklabels([])
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.06, top=0.96, hspace=0.08, wspace=0.08)
    apply_relative_frame_style(axes.reshape(-1))
    _save(fig, figures_dir, f"site{site_id:02d}_descendant_plate")
    plt.close(fig)


def render(out_dir):
    out_dir = Path(out_dir)
    report = json.loads((out_dir / "reports" / "report.json").read_text())
    _style()
    figures_dir = out_dir / "figures"
    plot_trajectory_summary(report, figures_dir)
    for site in report["sites"]:
        plot_site_plate(report, out_dir / "numpy", figures_dir, site)
    return sorted(str(path) for path in figures_dir.iterdir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps({"figures": render(arguments.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
