"""Plot the image-only VGG grain-boundary collapse probe."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


DARK = "#202124"
ACCENT = "#267282"
SIGNAL = "#C95D3A"
NEUTRAL = "#9AA0A6"
SCORE_VARIANTS = (
    "current_raw",
    "current_relative",
    "current_raw_plus_dice_0p3",
    "shallow_combined_relative",
    "multiscale_shallow_combined_relative",
    "multiscale_shallow_plus_dice_0p3",
    "soft_dice",
)
VARIANT_LABELS = {
    "current_raw": "Current",
    "current_relative": "Current\nrelative",
    "current_raw_plus_dice_0p3": "Current\n+ Dice",
    "shallow_combined_relative": "Shallow",
    "multiscale_shallow_combined_relative": "Multiscale\nshallow",
    "multiscale_shallow_plus_dice_0p3": "Multiscale\n+ Dice",
    "soft_dice": "Dice",
}
STATE_LABELS = {
    "actual_final_soft": "Actual final",
    "amplitude_0p25": "25% amplitude",
    "blank": "Blank",
    "delete_0p50": "50% deleted",
    "blur_2p0": "Blur σ=2",
    "shift_4": "Shift 4 px",
    "dilate_2": "Dilate 2 px",
    "slice_reverse": "Reverse slices",
    "same_density_noise": "Random topology",
}
IMAGE_STATES = (
    ("identity", "Target"),
    ("actual_initial_soft", "Initial soft"),
    ("actual_final_soft", "Final soft"),
    ("amplitude_0p25", "25% amplitude"),
    ("delete_0p50", "50% deleted"),
    ("blur_2p0", "Blur σ=2"),
    ("shift_4", "Shift 4 px"),
    ("dilate_2", "Dilate 2 px"),
    ("same_density_noise", "Random topology"),
    ("blank", "Blank"),
)


def _configure_style():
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
            "font.size": 8.0,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "axes.edgecolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.grid": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _read_csv(path):
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _save(fig, stem):
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=600)
    plt.close(fig)


def _frame_image_axis(axis):
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("white")


def _panel_label(axis, label, x=-0.10, y=1.16):
    axis.text(
        x,
        y,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=DARK,
    )


def _score_lookup(rows):
    return {
        (row["state"], row["variant"]): float(row["loss"])
        for row in rows
    }


def _gradient_lookup(rows):
    return {
        (row["state"], row["variant"]): {
            key: (
                None
                if value == ""
                else float(value)
            )
            for key, value in row.items()
            if key not in ("state", "variant")
        }
        for row in rows
    }


def _plot_overview(result, output):
    score_rows = _read_csv(result / "reports/loss_scores.csv")
    scores = _score_lookup(score_rows)
    with np.load(result / "numpy/probe_data.npz") as values:
        images = {
            state: values[f"{state}_xz"]
            for state, _ in IMAGE_STATES
        }

    figure = plt.figure(figsize=(12.0, 8.0), facecolor="white")
    image_axes = []
    left = 0.055
    width = 0.172
    horizontal_gap = 0.018
    image_height = 0.088
    for index, (state, label) in enumerate(IMAGE_STATES):
        row = index // 5
        column = index % 5
        bottom = 0.825 - row * 0.135
        axis = figure.add_axes(
            [
                left + column * (width + horizontal_gap),
                bottom,
                width,
                image_height,
            ]
        )
        axis.imshow(
            images[state],
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        _frame_image_axis(axis)
        axis.text(
            0.5,
            -0.20,
            label,
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            color=DARK,
        )
        image_axes.append(axis)
    _panel_label(image_axes[0], "a", x=-0.17, y=1.52)
    image_axes[0].text(
        0.0,
        1.52,
        "Controlled boundary-image degradations",
        transform=image_axes[0].transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )

    heatmap_axis = figure.add_axes([0.14, 0.105, 0.78, 0.49])
    heatmap_states = tuple(STATE_LABELS)
    normalized = np.asarray(
        [
            [
                scores[(state, variant)]
                / max(scores[("delete_0p50", variant)], 1.0e-12)
                for variant in SCORE_VARIANTS
            ]
            for state in heatmap_states
        ]
    )
    image = heatmap_axis.imshow(
        np.clip(normalized, 0.0, 3.5),
        cmap="YlGnBu",
        vmin=0.0,
        vmax=3.5,
        aspect="auto",
        interpolation="nearest",
    )
    heatmap_axis.set_xticks(np.arange(len(SCORE_VARIANTS)))
    heatmap_axis.set_xticklabels(
        [VARIANT_LABELS[name] for name in SCORE_VARIANTS],
        fontsize=7.5,
    )
    heatmap_axis.set_yticks(np.arange(len(heatmap_states)))
    heatmap_axis.set_yticklabels(
        [STATE_LABELS[name] for name in heatmap_states],
        fontsize=8,
    )
    heatmap_axis.tick_params(
        direction="in",
        top=False,
        right=False,
        length=3,
    )
    for row in range(normalized.shape[0]):
        for column in range(normalized.shape[1]):
            value = normalized[row, column]
            heatmap_axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.8,
                color="white" if value > 2.0 else DARK,
            )
    _panel_label(heatmap_axis, "b", x=-0.11, y=1.07)
    heatmap_axis.text(
        0.0,
        1.07,
        "Loss sensitivity relative to 50% boundary deletion",
        transform=heatmap_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )
    color_axis = figure.add_axes([0.935, 0.18, 0.014, 0.32])
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_label("Relative loss", fontsize=8)
    colorbar.ax.tick_params(direction="in", labelsize=7)

    apply_relative_frame_style([*image_axes, heatmap_axis])
    _save(figure, output / "boundary_vgg_probe_overview")


def _normalize_map(values):
    amplitude = np.percentile(np.abs(values), 99.0)
    return np.clip(values / max(amplitude, 1.0e-12), -1.0, 1.0)


def _plot_gradient_and_ranking(result, output):
    gradient_rows = _read_csv(result / "reports/gradient_recovery.csv")
    gradients = _gradient_lookup(gradient_rows)
    ranking_rows = _read_csv(result / "reports/ranking.csv")
    ranking = {
        row["variant"]: float(row["composite_rank_score"])
        for row in ranking_rows
    }
    with np.load(result / "numpy/probe_data.npz") as values:
        target = values["identity_xz"]
        blank = values["blank_xz"]
        descent_maps = {
            variant: values[f"blank_{variant}_xz_descent"]
            for variant in (
                "current_raw",
                "multiscale_shallow_combined_relative",
                "multiscale_shallow_plus_dice_0p3",
                "soft_dice",
            )
        }

    figure = plt.figure(figsize=(12.0, 8.0), facecolor="white")
    image_axes = []
    image_specs = (
        ("Target", target, "gray", 0.0, 1.0),
        ("Blank candidate", blank, "gray", 0.0, 1.0),
        (
            "Current descent",
            _normalize_map(descent_maps["current_raw"]),
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            "Multiscale shallow",
            _normalize_map(
                descent_maps[
                    "multiscale_shallow_combined_relative"
                ]
            ),
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            "Multiscale + Dice",
            _normalize_map(
                descent_maps["multiscale_shallow_plus_dice_0p3"]
            ),
            "coolwarm",
            -1.0,
            1.0,
        ),
        (
            "Dice",
            _normalize_map(descent_maps["soft_dice"]),
            "coolwarm",
            -1.0,
            1.0,
        ),
    )
    for index, (label, values, cmap, minimum, maximum) in enumerate(
        image_specs
    ):
        row = index // 3
        column = index % 3
        axis = figure.add_axes(
            [
                0.065 + column * 0.315,
                0.825 - row * 0.145,
                0.275,
                0.085,
            ]
        )
        axis.imshow(
            values,
            cmap=cmap,
            vmin=minimum,
            vmax=maximum,
            interpolation="nearest",
        )
        _frame_image_axis(axis)
        axis.text(
            0.5,
            -0.20,
            label,
            transform=axis.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            color=DARK,
        )
        image_axes.append(axis)
    _panel_label(image_axes[0], "a", x=-0.15, y=1.56)
    image_axes[0].text(
        0.0,
        1.56,
        "Descent direction from a blank boundary image",
        transform=image_axes[0].transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )

    gradient_axis = figure.add_axes([0.075, 0.115, 0.52, 0.43])
    gradient_states = (
        "amplitude_0p25",
        "delete_0p50",
        "blank",
        "actual_final_soft",
    )
    matrix = np.asarray(
        [
            [
                gradients[(state, variant)][
                    "descent_recovery_cosine"
                ]
                for variant in SCORE_VARIANTS
            ]
            for state in gradient_states
        ]
    )
    gradient_image = gradient_axis.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    gradient_axis.set_xticks(np.arange(len(SCORE_VARIANTS)))
    gradient_axis.set_xticklabels(
        [VARIANT_LABELS[name] for name in SCORE_VARIANTS],
        fontsize=7,
    )
    gradient_axis.set_yticks(np.arange(len(gradient_states)))
    gradient_axis.set_yticklabels(
        [STATE_LABELS[name] for name in gradient_states],
        fontsize=8,
    )
    gradient_axis.tick_params(
        direction="in",
        top=False,
        right=False,
        length=3,
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            gradient_axis.text(
                column,
                row,
                f"{matrix[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=(
                    "white"
                    if abs(matrix[row, column]) > 0.55
                    else DARK
                ),
            )
    _panel_label(gradient_axis, "b", x=-0.13, y=1.09)
    gradient_axis.text(
        0.0,
        1.09,
        "Gradient alignment with target recovery",
        transform=gradient_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )
    ranking_axis = figure.add_axes([0.72, 0.115, 0.23, 0.43])
    ranking_variants = list(SCORE_VARIANTS)
    ranking_values = np.asarray(
        [ranking[name] for name in ranking_variants]
    )
    order = np.argsort(ranking_values)
    colors = [
        (
            SIGNAL
            if ranking_variants[index]
            == "multiscale_shallow_plus_dice_0p3"
            else ACCENT
            if ranking_variants[index]
            == "multiscale_shallow_combined_relative"
            else NEUTRAL
        )
        for index in order
    ]
    positions = np.arange(len(order))
    ranking_axis.barh(
        positions,
        ranking_values[order],
        color=colors,
        edgecolor=DARK,
        linewidth=0.6,
    )
    ranking_axis.set_yticks(positions)
    ranking_axis.set_yticklabels(
        [
            VARIANT_LABELS[ranking_variants[index]].replace("\n", " ")
            for index in order
        ],
        fontsize=7.5,
    )
    ranking_axis.set_xlabel("Composite score")
    ranking_axis.set_xlim(0.40, 0.88)
    ranking_axis.tick_params(direction="in", top=False, right=False)
    for position, value in zip(positions, ranking_values[order]):
        ranking_axis.text(
            value + 0.007,
            position,
            f"{value:.3f}",
            ha="left",
            va="center",
            fontsize=7,
            color=DARK,
        )
    _panel_label(ranking_axis, "c", x=-0.18, y=1.09)
    ranking_axis.text(
        0.0,
        1.09,
        "Collapse-discrimination ranking",
        transform=ranking_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=DARK,
    )

    apply_relative_frame_style(
        [*image_axes, gradient_axis, ranking_axis]
    )
    _save(figure, output / "boundary_vgg_probe_gradient_ranking")


def run(result_directory):
    result = Path(result_directory)
    required = (
        result / "numpy/probe_data.npz",
        result / "reports/loss_scores.csv",
        result / "reports/gradient_recovery.csv",
        result / "reports/ranking.csv",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing probe artifacts: {missing}")
    output = result / "figures"
    output.mkdir(exist_ok=True)
    _configure_style()
    _plot_overview(result, output)
    _plot_gradient_and_ranking(result, output)

    report = json.loads(
        (result / "reports/probe.json").read_text(encoding="utf-8")
    )
    figure_report = {
        "core_conclusion": (
            "The current VGG objective ranks some degradations weakly and "
            "can point away from recovery at the blank image, whereas "
            "multiscale shallow features plus a Dice anchor restore "
            "collapse discrimination and recovery-aligned gradients."
        ),
        "archetype": "image plate + quant",
        "backend": "python",
        "source_experiment": report["experiment"],
        "outputs": [
            "figures/boundary_vgg_probe_overview.svg",
            "figures/boundary_vgg_probe_overview.pdf",
            "figures/boundary_vgg_probe_overview.png",
            "figures/boundary_vgg_probe_gradient_ranking.svg",
            "figures/boundary_vgg_probe_gradient_ranking.pdf",
            "figures/boundary_vgg_probe_gradient_ranking.png",
        ],
        "image_integrity": {
            "boundary_images": "fixed [0, 1] grayscale display",
            "descent_maps": (
                "each map independently normalized by its absolute p99; "
                "color shows direction, not cross-variant magnitude"
            ),
            "sampling": "all 32 XZ, 16 YZ, and 12 XY slices scored",
        },
    }
    (result / "reports/figure_report.json").write_text(
        json.dumps(figure_report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(figure_report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    options = parser.parse_args()
    run(options.result_directory)


if __name__ == "__main__":
    main()
