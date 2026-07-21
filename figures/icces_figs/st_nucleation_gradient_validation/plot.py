"""Plot the ICCES single-ST nucleation gradient validation figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE.parent / "rendered"
POINTS = ("baseline", "vgg_final", "agi_best_i287")
POINT_LABELS = {
    "baseline": "Baseline",
    "vgg_final": "VGG final",
    "agi_best_i287": "AGI best",
}
PARAMETERS = ("m_g", "kappa_g", "rate_scale")
PARAMETER_LABELS = {
    "m_g": r"$m_g$",
    "kappa_g": r"$\kappa_g$",
    "rate_scale": "rate scale",
}
PARAMETER_COLORS = {
    "m_g": "#0072B2",
    "kappa_g": "#D55E00",
    "rate_scale": "#009E73",
}
POINT_MARKERS = {
    "baseline": "o",
    "vgg_final": "s",
    "agi_best_i287": "^",
}
DELTA_COLORS = {
    0.01: "#0072B2",
    0.02: "#E69F00",
    0.05: "#CC79A7",
}


def _load_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    numeric = (
        "seed",
        "delta_log",
        "parameter_index",
        "m_g",
        "kappa_g",
        "rate_scale",
        "base_loss",
        "minus_loss",
        "plus_loss",
        "ad_gradient",
        "fd_gradient",
        "ad_sign",
        "fd_sign",
        "sign_agree",
        "ad_vector_norm",
        "fd_vector_norm",
        "soft_boundary_density",
        "hard_nucleus_fraction",
        "soft_nucleus_fraction",
        "melted_fraction",
    )
    for row in rows:
        for name in numeric:
            row[name] = float(row[name])
        row["cosine_similarity"] = (
            np.nan if row["cosine_similarity"] == "" else float(row["cosine_similarity"])
        )
    return rows


def _validate(rows, metadata):
    expected = int(metadata["sampling"]["expected_rows"])
    if len(rows) != expected:
        raise ValueError(f"expected {expected} source-data rows, found {len(rows)}")
    if set(row["point"] for row in rows) != set(POINTS):
        raise ValueError("source data do not contain the three required parameter points")
    if set(row["parameter"] for row in rows) != set(PARAMETERS):
        raise ValueError("source data do not contain the three required parameters")
    for row in rows:
        required = (
            row["ad_gradient"],
            row["fd_gradient"],
            row["base_loss"],
            row["minus_loss"],
            row["plus_loss"],
        )
        if not np.all(np.isfinite(required)):
            raise ValueError("source data contain non-finite required values")


def _matching(rows, **criteria):
    return [
        row for row in rows
        if all(row[name] == value for name, value in criteria.items())
    ]


def _panel_a(ax, rows):
    deltas = sorted(set(row["delta_log"] for row in rows))
    alpha = {delta: value for delta, value in zip(deltas, (0.45, 0.68, 0.9))}
    for row in rows:
        ax.scatter(
            row["fd_gradient"],
            row["ad_gradient"],
            s=17,
            marker=POINT_MARKERS[row["point"]],
            facecolor=PARAMETER_COLORS[row["parameter"]],
            edgecolor="white",
            linewidth=0.35,
            alpha=alpha[row["delta_log"]],
            rasterized=False,
        )
    values = np.asarray(
        [
            value
            for row in rows
            for value in (abs(row["fd_gradient"]), abs(row["ad_gradient"]))
            if value > 0.0
        ]
    )
    limit = float(values.max() * 1.18)
    linthresh = max(float(np.quantile(values, 0.1) * 0.5), limit * 1e-5)
    ax.plot([-limit, limit], [-limit, limit], color="0.2", linewidth=0.8, zorder=0)
    ax.axhline(0.0, color="0.65", linewidth=0.55, zorder=0)
    ax.axvline(0.0, color="0.65", linewidth=0.55, zorder=0)
    ax.set_xscale("symlog", linthresh=linthresh)
    ax.set_yscale("symlog", linthresh=linthresh)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Hard-forward finite difference")
    ax.set_ylabel("Soft-backward AD")
    parameter_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=4.5,
            markerfacecolor=PARAMETER_COLORS[name], markeredgecolor="none",
            label=PARAMETER_LABELS[name],
        )
        for name in PARAMETERS
    ]
    point_handles = [
        Line2D(
            [0], [0], marker=POINT_MARKERS[name], linestyle="", markersize=4.5,
            markerfacecolor="0.35", markeredgecolor="none", label=POINT_LABELS[name],
        )
        for name in POINTS
    ]
    first = ax.legend(
        handles=parameter_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        ncol=1,
        handletextpad=0.35,
        borderaxespad=0.0,
    )
    ax.add_artist(first)
    ax.legend(
        handles=point_handles,
        loc="lower right",
        frameon=False,
        handletextpad=0.35,
        borderaxespad=0.15,
    )


def _panel_b(ax, rows):
    deltas = sorted(set(row["delta_log"] for row in rows))
    columns = [(point, delta) for point in POINTS for delta in deltas]
    matrix = np.empty((len(PARAMETERS), len(columns)), dtype=float)
    for parameter_index, parameter in enumerate(PARAMETERS):
        for column_index, (point, delta) in enumerate(columns):
            matches = _matching(
                rows, point=point, delta_log=delta, parameter=parameter
            )
            matrix[parameter_index, column_index] = np.mean(
                [row["sign_agree"] for row in matches]
            )
    image = ax.imshow(matrix, cmap="cividis", vmin=0.0, vmax=1.0, aspect="auto")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            color = "white" if value < 0.48 else "black"
            ax.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                color=color,
                fontsize=6.8,
                fontweight="medium",
            )
    ax.set_yticks(np.arange(len(PARAMETERS)), [PARAMETER_LABELS[p] for p in PARAMETERS])
    ax.set_xticks(
        np.arange(len(columns)),
        [f"{d:.2f}" for _, d in columns],
    )
    ax.set_xlabel(r"$\delta_{\log}$")
    group_axis = ax.secondary_xaxis("top")
    group_axis.set_xticks(
        [1, 4, 7],
        [POINT_LABELS[point] for point in POINTS],
    )
    group_axis.tick_params(length=0, pad=2)
    ax.axvline(2.5, color="white", linewidth=1.2)
    ax.axvline(5.5, color="white", linewidth=1.2)
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    colorbar.set_label("Fraction")
    colorbar.set_ticks((0.0, 0.5, 1.0))


def _panel_c(ax, rows):
    deltas = sorted(set(row["delta_log"] for row in rows))
    offsets = np.linspace(-0.22, 0.22, len(deltas))
    for point_index, point in enumerate(POINTS):
        for delta, offset in zip(deltas, offsets):
            matches = _matching(
                rows, point=point, delta_log=delta, parameter="m_g"
            )
            matches = sorted(matches, key=lambda row: row["seed"])
            values = np.asarray(
                [row["cosine_similarity"] for row in matches], dtype=float
            )
            finite = np.isfinite(values)
            x = point_index + offset
            seed_offsets = np.linspace(-0.035, 0.035, len(values))
            ax.scatter(
                np.full(finite.sum(), x) + seed_offsets[finite],
                values[finite],
                s=16,
                color=DELTA_COLORS[delta],
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            if finite.any():
                q1, median, q3 = np.quantile(values[finite], (0.25, 0.5, 0.75))
                ax.vlines(x, q1, q3, color="0.15", linewidth=2.2, zorder=4)
                ax.hlines(median, x - 0.055, x + 0.055, color="0.05", linewidth=1.15, zorder=5)
    ax.axhline(0.0, color="0.55", linewidth=0.65)
    ax.set_xlim(-0.48, len(POINTS) - 0.52)
    ax.set_ylim(-1.04, 1.04)
    ax.set_xticks(np.arange(len(POINTS)), [POINT_LABELS[p] for p in POINTS])
    ax.set_yticks((-1.0, -0.5, 0.0, 0.5, 1.0))
    ax.set_xlabel("Parameter point")
    ax.set_ylabel("Cosine similarity")
    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=4.5,
            markerfacecolor=DELTA_COLORS[delta], markeredgecolor="none",
            label=rf"$\delta_{{\log}}={delta:.2f}$",
        )
        for delta in deltas
    ]
    ax.legend(handles=handles, loc="lower left", frameon=False, handletextpad=0.35)


def plot(data_dir, output_dir):
    metadata = json.loads((data_dir / "metadata.json").read_text())
    rows = _load_rows(data_dir / "source_data.csv")
    _validate(rows, metadata)

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(180.0 / 25.4, 79.0 / 25.4),
        gridspec_kw={"width_ratios": (1.0, 1.22, 1.0)},
    )
    _panel_a(axes[0], rows)
    _panel_b(axes[1], rows)
    _panel_c(axes[2], rows)
    for label, ax in zip(("a", "b", "c"), axes):
        ax.text(
            -0.16,
            1.07,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )
        for spine in ax.spines.values():
            spine.set_color("0.15")
        ax.tick_params(colors="0.1")
        ax.xaxis.label.set_color("0.05")
        ax.yaxis.label.set_color("0.05")
    figure.subplots_adjust(left=0.085, right=0.992, bottom=0.205, top=0.88, wspace=0.62)

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "st_nucleation_gradient_validation.pdf"
    png_path = output_dir / "st_nucleation_gradient_validation.png"
    figure.savefig(pdf_path, facecolor="white")
    figure.savefig(png_path, dpi=600, facecolor="white")
    plt.close(figure)
    print(pdf_path)
    print(png_path)
    return pdf_path, png_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main():
    namespace = parse_args()
    plot(namespace.data_dir.resolve(), namespace.output_dir.resolve())


if __name__ == "__main__":
    main()
