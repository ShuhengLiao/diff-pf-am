"""Visualize the fixed 12-DoF cubic B-spline power-controller space."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.interpolate import BSpline

from figures.icces_figs.plot_style import apply_relative_frame_style


NUM_TIME_BINS = 134
NUM_COEFFICIENTS = 12
DEGREE = 3
BASELINE_POWER_W = 350.0
PERTURBED_POWER_W = 500.0
BOUND_TOLERANCE_W = 1.0e-10

PRIMARY_COLOR = "#2166AC"
ACCENT_COLOR = "#B2182B"
NEUTRAL_COLOR = "#737373"
FRAME_COLOR = "#202124"


def _configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "lines.linewidth": 1.35,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _build_basis(num_coefficients=NUM_COEFFICIENTS):
    tau = np.linspace(0.0, 1.0, NUM_TIME_BINS, dtype=np.float64)
    interior_knots = np.arange(1, num_coefficients - DEGREE, dtype=np.float64)
    interior_knots /= num_coefficients - DEGREE
    knots = np.concatenate(
        (
            np.zeros(DEGREE + 1, dtype=np.float64),
            interior_knots,
            np.ones(DEGREE + 1, dtype=np.float64),
        )
    )
    basis = BSpline.design_matrix(
        tau,
        knots,
        DEGREE,
        extrapolate=False,
    ).toarray()
    greville = np.array(
        [
            np.mean(knots[index + 1 : index + DEGREE + 1])
            for index in range(num_coefficients)
        ],
        dtype=np.float64,
    )
    return tau, knots, basis, greville


def _representative_coefficients():
    return {
        "Constant": np.full(NUM_COEFFICIENTS, 350.0, dtype=np.float64),
        "High to low": np.linspace(600.0, 100.0, NUM_COEFFICIENTS),
        "Low to high": np.linspace(100.0, 600.0, NUM_COEFFICIENTS),
        "Early-high": np.array(
            [600, 600, 550, 450, 350, 300, 300, 300, 300, 300, 300, 300],
            dtype=np.float64,
        ),
        "Middle-high": np.array(
            [250, 250, 300, 400, 550, 600, 600, 550, 400, 300, 250, 250],
            dtype=np.float64,
        ),
        "High-low-high": np.array(
            [600, 600, 550, 450, 300, 150, 150, 300, 450, 550, 600, 600],
            dtype=np.float64,
        ),
    }


def _validate_power_curve(name, coefficients, power):
    coefficient_min = float(np.min(coefficients))
    coefficient_max = float(np.max(coefficients))
    power_min = float(np.min(power))
    power_max = float(np.max(power))
    overshoot = (
        power_min < coefficient_min - BOUND_TOLERANCE_W
        or power_max > coefficient_max + BOUND_TOLERANCE_W
    )
    if overshoot:
        raise RuntimeError(f"{name} exceeds its coefficient range")
    print(
        f"{name}: coefficient range=[{coefficient_min:.6f}, "
        f"{coefficient_max:.6f}] W, curve range=[{power_min:.6f}, "
        f"{power_max:.6f}] W, overshoot={overshoot}"
    )


def _analyze_basis(tau, knots, basis):
    if basis.shape != (NUM_TIME_BINS, NUM_COEFFICIENTS):
        raise RuntimeError(f"unexpected B shape: {basis.shape}")
    if not np.all(np.isfinite(basis)):
        raise RuntimeError("B contains non-finite values")
    if float(np.min(basis)) < -1.0e-14:
        raise RuntimeError("B contains a negative basis weight")

    row_sums = np.sum(basis, axis=1)
    np.testing.assert_allclose(row_sums, 1.0, rtol=0.0, atol=1.0e-12)
    baseline_coefficients = np.full(
        NUM_COEFFICIENTS,
        BASELINE_POWER_W,
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        basis @ baseline_coefficients,
        BASELINE_POWER_W,
        rtol=0.0,
        atol=1.0e-12,
    )

    rank = int(np.linalg.matrix_rank(basis))
    if rank != NUM_COEFFICIENTS:
        raise RuntimeError(f"B is rank deficient: rank={rank}")
    singular_values = np.linalg.svd(basis, compute_uv=False)
    condition_number = float(singular_values[0] / singular_values[-1])
    active_counts = np.count_nonzero(basis > 0.0, axis=1)

    print(f"B matrix shape: {basis.shape}")
    print(f"Numerical rank: {rank}")
    print(
        "Singular values: "
        + np.array2string(
            singular_values,
            precision=9,
            separator=", ",
            max_line_width=120,
        )
    )
    print(f"Condition number: {condition_number:.9f}")
    print("Basis supports:")
    for index in range(NUM_COEFFICIENTS):
        left = float(knots[index])
        right = float(knots[index + DEGREE + 1])
        positive_indices = np.flatnonzero(basis[:, index] > 0.0)
        first = int(positive_indices[0])
        last = int(positive_indices[-1])
        print(
            f"  B{index + 1}: theoretical tau=[{left:.6f}, {right:.6f}], "
            f"positive bins={first + 1}-{last + 1}, sampled "
            f"tau=[{tau[first]:.6f}, {tau[last]:.6f}]"
        )
    print(
        "Active basis count by temporal bin: "
        + np.array2string(
            active_counts,
            separator=", ",
            max_line_width=120,
        )
    )
    print(
        f"Active basis count range: {int(np.min(active_counts))}-"
        f"{int(np.max(active_counts))}"
    )
    print(
        f"B row sums: min={float(np.min(row_sums)):.17g}, "
        f"max={float(np.max(row_sums)):.17g}, "
        f"max_abs_error={float(np.max(np.abs(row_sums - 1.0))):.3e}"
    )
    print(
        f"B value range: min={float(np.min(basis)):.17g}, "
        f"max={float(np.max(basis)):.17g}"
    )
    return singular_values


def _style_axis(axis):
    axis.grid(False)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        color=FRAME_COLOR,
        top=False,
        right=False,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME_COLOR)


def _save(figure, path):
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _plot_basis_functions(tau, basis, output_path):
    figure, axis = plt.subplots(figsize=(178.0 / 25.4, 84.0 / 25.4))
    colors = plt.get_cmap("tab20")(np.arange(NUM_COEFFICIENTS))
    lines = []
    for index in range(NUM_COEFFICIENTS):
        (line,) = axis.plot(
            tau,
            basis[:, index],
            color=colors[index],
            label=rf"$B_{{{index + 1}}}$",
        )
        lines.append(line)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.05)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel("Basis weight")
    legend_order = [item for pair in zip(range(6), range(6, 12)) for item in pair]
    axis.legend(
        handles=[lines[index] for index in legend_order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.27),
        ncol=6,
        columnspacing=1.3,
        handlelength=1.8,
        frameon=False,
    )
    _style_axis(axis)
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.76)
    apply_relative_frame_style(axis)
    _save(figure, output_path)


def _plot_basis_matrix(basis, output_path):
    figure, axis = plt.subplots(figsize=(96.0 / 25.4, 106.0 / 25.4))
    image = axis.imshow(
        basis,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.5, NUM_COEFFICIENTS + 0.5, 0.0, 1.0),
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
    )
    axis.set_xticks(np.arange(1, NUM_COEFFICIENTS + 1))
    axis.set_xlabel("Coefficient index")
    axis.set_ylabel(r"Normalized time $\tau$")
    colorbar = figure.colorbar(image, ax=axis, pad=0.035, fraction=0.055)
    colorbar.set_label(r"$B_{ji}=\partial P_j/\partial c_i$")
    colorbar.ax.tick_params(direction="in", color=FRAME_COLOR)
    colorbar.outline.set_edgecolor(FRAME_COLOR)
    _style_axis(axis)
    figure.subplots_adjust(left=0.18, right=0.84, bottom=0.14, top=0.98)
    apply_relative_frame_style(axis)
    _save(figure, output_path)


def _coefficient_legend_handles():
    return [
        Line2D(
            [0],
            [0],
            color=NEUTRAL_COLOR,
            linestyle="--",
            linewidth=1.1,
            label="Baseline",
        ),
        Line2D(
            [0],
            [0],
            color=PRIMARY_COLOR,
            linewidth=1.6,
            label="Perturbed spline",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=NEUTRAL_COLOR,
            linestyle="none",
            markersize=4.0,
            label="B-spline coefficients",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=ACCENT_COLOR,
            markeredgecolor=ACCENT_COLOR,
            linestyle="none",
            markersize=4.0,
            label="Selected coefficient",
        ),
    ]


def _plot_single_coefficient_perturbations(tau, basis, greville, output_path):
    baseline_coefficients = np.full(
        NUM_COEFFICIENTS,
        BASELINE_POWER_W,
        dtype=np.float64,
    )
    baseline_power = basis @ baseline_coefficients
    figure, axes = plt.subplots(
        3,
        4,
        sharex=True,
        sharey=True,
        figsize=(183.0 / 25.4, 140.0 / 25.4),
    )
    for index, axis in enumerate(axes.ravel()):
        coefficients = baseline_coefficients.copy()
        coefficients[index] = PERTURBED_POWER_W
        power = basis @ coefficients
        _validate_power_curve(f"Perturb c{index + 1}", coefficients, power)
        axis.plot(
            tau,
            baseline_power,
            color=NEUTRAL_COLOR,
            linestyle="--",
            linewidth=1.0,
        )
        axis.plot(tau, power, color=PRIMARY_COLOR, linewidth=1.55)
        axis.scatter(
            greville,
            coefficients,
            s=10.0,
            facecolors="white",
            edgecolors=NEUTRAL_COLOR,
            linewidths=0.55,
            clip_on=False,
            zorder=3,
        )
        axis.scatter(
            [greville[index]],
            [coefficients[index]],
            s=15.0,
            facecolors=ACCENT_COLOR,
            edgecolors=ACCENT_COLOR,
            linewidths=0.55,
            clip_on=False,
            zorder=4,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(330.0, 515.0)
        axis.set_title(rf"$c_{{{index + 1}}}=500$ W", pad=3.0)
        _style_axis(axis)
    for axis in axes[-1, :]:
        axis.set_xlabel(r"Normalized time $\tau$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$P$ (W)")
    figure.legend(
        handles=_coefficient_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.11,
        top=0.87,
        wspace=0.24,
        hspace=0.38,
    )
    apply_relative_frame_style(axes.ravel())
    _save(figure, output_path)


def _plot_representative_curves(tau, basis, greville, examples, output_path):
    figure, axes = plt.subplots(
        2,
        3,
        sharex=True,
        sharey=True,
        figsize=(183.0 / 25.4, 108.0 / 25.4),
    )
    for axis, (name, coefficients) in zip(
        axes.ravel(),
        examples.items(),
        strict=True,
    ):
        power = basis @ coefficients
        _validate_power_curve(name, coefficients, power)
        axis.plot(tau, power, color=PRIMARY_COLOR, linewidth=1.6)
        axis.scatter(
            greville,
            coefficients,
            s=13.0,
            facecolors="white",
            edgecolors=ACCENT_COLOR,
            linewidths=0.75,
            clip_on=False,
            zorder=3,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 700.0)
        axis.set_title(name, pad=3.0)
        _style_axis(axis)
    for axis in axes[-1, :]:
        axis.set_xlabel(r"Normalized time $\tau$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$P$ (W)")
    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=PRIMARY_COLOR,
                linewidth=1.6,
                label="B-spline power",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=ACCENT_COLOR,
                linestyle="none",
                markersize=4.2,
                label="B-spline coefficients",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.085,
        right=0.99,
        bottom=0.14,
        top=0.84,
        wspace=0.24,
        hspace=0.42,
    )
    apply_relative_frame_style(axes.ravel())
    _save(figure, output_path)


def _plot_singular_values(singular_values, output_path):
    indices = np.arange(1, singular_values.size + 1)
    figure, axis = plt.subplots(figsize=(92.0 / 25.4, 65.0 / 25.4))
    axis.plot(
        indices,
        singular_values,
        color=PRIMARY_COLOR,
        marker="o",
        markersize=3.0,
    )
    axis.set_xlim(1, singular_values.size)
    axis.set_ylim(0.0, 4.0)
    axis.set_xticks(indices)
    axis.set_xlabel("Singular-value index")
    axis.set_ylabel("Singular value")
    _style_axis(axis)
    figure.subplots_adjust(left=0.18, right=0.98, bottom=0.22, top=0.97)
    apply_relative_frame_style(axis)
    _save(figure, output_path)


def _parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Result root; figures are written to its figures/ subdirectory.",
    )
    return parser.parse_args()


def main():
    options = _parse_arguments()
    _configure_style()
    tau, knots, basis, greville = _build_basis()
    singular_values = _analyze_basis(tau, knots, basis)

    baseline_coefficients = np.full(
        NUM_COEFFICIENTS,
        BASELINE_POWER_W,
        dtype=np.float64,
    )
    _validate_power_curve(
        "Baseline",
        baseline_coefficients,
        basis @ baseline_coefficients,
    )
    examples = _representative_coefficients()

    figure_directory = options.output_dir / "figures"
    figure_directory.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "basis functions": figure_directory / "bspline_basis_functions.png",
        "basis matrix": figure_directory / "bspline_basis_matrix.png",
        "single-coefficient perturbations": (
            figure_directory / "bspline_single_coefficient_perturbations.png"
        ),
        "representative curves": (
            figure_directory / "bspline_representative_curves.png"
        ),
        "singular values": figure_directory / "bspline_singular_values.png",
    }

    _plot_basis_functions(tau, basis, output_paths["basis functions"])
    _plot_basis_matrix(basis, output_paths["basis matrix"])
    print(
        "Coefficient markers use Greville display positions and are not "
        "interpolation nodes."
    )
    _plot_single_coefficient_perturbations(
        tau,
        basis,
        greville,
        output_paths["single-coefficient perturbations"],
    )
    _plot_representative_curves(
        tau,
        basis,
        greville,
        examples,
        output_paths["representative curves"],
    )
    _plot_singular_values(singular_values, output_paths["singular values"])

    print("Generated figures:")
    for label, path in output_paths.items():
        print(f"  {label}: {path.resolve()}")


if __name__ == "__main__":
    main()
