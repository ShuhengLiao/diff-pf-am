"""Plot the fixed-time-step pure-AC l_g--sigma_g trial summary.

Core conclusion: the 200-iteration B run remains finite and improves the VGG
fit, but its selected solutions remain below the l_g / dx acceptance threshold.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.icces_figs.plot_style import apply_relative_frame_style


DOUBLE_COLUMN_WIDTH_IN = 7.2047
FIGURE_HEIGHT_IN = 6.60
TEXT_COLOR = "#202020"
VGG_COLOR = "#2F6FB0"
TOTAL_COLOR = "#D17A3A"
ACCEPT_COLOR = "#4E8B57"
LIMIT_COLOR = "#A6473D"


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _masked_image(state, key):
    image = np.asarray(state[key], dtype=np.float32).copy()
    image[~np.asarray(state["roi_mask"], dtype=bool)] = np.nan
    return image


def _panel_label(axis, label, *, x=-0.13, y=1.08):
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=TEXT_COLOR,
    )


def _save(fig, stem):
    svg_path = stem.with_suffix(".svg")
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def plot(run_dir):
    run_dir = Path(run_dir)
    history = _load_npz(run_dir / "numpy" / "optimization_history.npz")
    states = {
        "Best total": _load_npz(run_dir / "numpy" / "best_state_summary.npz"),
        "Best VGG": _load_npz(run_dir / "numpy" / "best_vgg_state_summary.npz"),
        "Final": _load_npz(run_dir / "numpy" / "final_state_summary.npz"),
    }
    target = np.asarray(states["Best total"]["experimental_roi"], dtype=np.float32)
    roi_mask = np.asarray(states["Best total"]["roi_mask"], dtype=bool)
    target = target.copy()
    target[~roi_mask] = np.nan

    for state in states.values():
        if str(np.asarray(state["boundary_renderer"]).item()) != "edge_centered":
            raise ValueError("all states must use edge-centered rendering")
        if tuple(np.asarray(state["boundary_native_shape"], dtype=int)) != (201, 201):
            raise ValueError("all states must have native boundary shape (201, 201)")
        for key in ("soft_roi", "hard_roi"):
            if not np.all(np.isfinite(state[key])):
                raise ValueError(f"nonfinite values found in {key}")

    iteration = history["iteration"]
    normalized_vgg = history["normalized_vgg_loss"]
    total_loss = history["total_loss"]
    lg_over_dx = history["lg_over_dx"]
    sigma_scale = history["sigma_scale"]
    best_total_index = int(np.argmin(total_loss))
    best_vgg_index = int(np.argmin(normalized_vgg))

    _configure_style()
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE_HEIGHT_IN))
    grid = fig.add_gridspec(
        4,
        4,
        height_ratios=(1.0, 1.0, 1.22, 1.22),
        width_ratios=(1.0, 1.0, 1.0, 1.0),
        hspace=0.68,
        wspace=0.35,
    )
    loss_axis = fig.add_subplot(grid[:2, :3])
    lg_axis = fig.add_subplot(grid[0, 3])
    sigma_axis = fig.add_subplot(grid[1, 3])

    loss_axis.plot(
        iteration,
        normalized_vgg,
        color=VGG_COLOR,
        linewidth=1.35,
        label="Normalized VGG",
    )
    loss_axis.plot(
        iteration,
        total_loss,
        color=TOTAL_COLOR,
        linewidth=1.15,
        label="Total objective",
    )
    loss_axis.scatter(
        iteration[best_total_index],
        total_loss[best_total_index],
        s=20,
        marker="s",
        facecolor="white",
        edgecolor=TOTAL_COLOR,
        linewidth=1.0,
        zorder=4,
        label="Best total",
    )
    loss_axis.scatter(
        iteration[best_vgg_index],
        normalized_vgg[best_vgg_index],
        s=24,
        marker="o",
        facecolor="white",
        edgecolor=VGG_COLOR,
        linewidth=1.0,
        zorder=4,
        label="Best VGG",
    )
    loss_axis.set_xlim(0, 200)
    loss_axis.set_ylim(0.68, 1.02)
    loss_axis.set_xlabel("Iteration")
    loss_axis.set_ylabel("Normalized loss")
    loss_axis.legend(loc="upper right", ncol=2, handlelength=2.1, columnspacing=1.0)
    _panel_label(loss_axis, "a", x=-0.075, y=1.02)

    lg_axis.axhspan(3.82, 4.0, color=LIMIT_COLOR, alpha=0.10, linewidth=0)
    lg_axis.plot(iteration, lg_over_dx, color=VGG_COLOR, linewidth=1.2)
    lg_axis.axhline(4.0, color=LIMIT_COLOR, linewidth=0.9, linestyle=":")
    lg_axis.axhline(4.5, color=ACCEPT_COLOR, linewidth=0.9, linestyle="--")
    lg_axis.set_xlim(0, 200)
    lg_axis.set_ylim(3.82, 4.92)
    lg_axis.set_xticks((0, 100, 200))
    lg_axis.set_ylabel(r"$l_g/\Delta x$")
    _panel_label(lg_axis, "b", x=-0.28, y=1.02)

    sigma_axis.axhspan(1.5, 1.57, color=LIMIT_COLOR, alpha=0.10, linewidth=0)
    sigma_axis.plot(iteration, sigma_scale, color=TOTAL_COLOR, linewidth=1.2)
    sigma_axis.axhline(1.5, color=LIMIT_COLOR, linewidth=0.9, linestyle=":")
    sigma_axis.set_xlim(0, 200)
    sigma_axis.set_ylim(0.84, 1.57)
    sigma_axis.set_xticks((0, 100, 200))
    sigma_axis.set_xlabel("Iteration")
    sigma_axis.set_ylabel(r"$\sigma_g/\sigma_{g,\mathrm{ref}}$")
    _panel_label(sigma_axis, "c", x=-0.28, y=1.02)

    image_axes = []
    labels = ("Experiment", "Best total\n(iter. 87)", "Best VGG\n(iter. 102)", "Final\n(iter. 200)")
    soft_images = (target,) + tuple(_masked_image(state, "soft_roi") for state in states.values())
    hard_images = (target,) + tuple(_masked_image(state, "hard_roi") for state in states.values())
    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad("white")
    for row, (row_label, images) in enumerate((('Soft / target', soft_images), ('Hard / target', hard_images)), start=2):
        for column, (label, image) in enumerate(zip(labels, images)):
            axis = fig.add_subplot(grid[row, column])
            image_axes.append(axis)
            axis.imshow(
                image,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                origin="lower",
                interpolation="nearest",
                aspect="equal",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 2:
                axis.text(
                    0.5,
                    1.03,
                    label,
                    transform=axis.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=TEXT_COLOR,
                )
            if column == 0:
                axis.text(
                    -0.08,
                    0.5,
                    row_label,
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=7,
                    color=TEXT_COLOR,
                )
    _panel_label(image_axes[0], "d", x=-0.22, y=1.03)
    _panel_label(image_axes[4], "e", x=-0.22, y=1.03)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.055, top=0.965)
    apply_relative_frame_style([loss_axis, lg_axis, sigma_axis, *image_axes])
    output_stem = run_dir / "figures" / "lg_sigma_b_fixed_n10000_i200_summary"
    paths = _save(fig, output_stem)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    for label, path in plot(args.run_dir).items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
