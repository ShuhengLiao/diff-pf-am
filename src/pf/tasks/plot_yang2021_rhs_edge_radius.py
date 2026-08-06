"""Plot the Yang2021 nucleus-edge RHS and critical-radius diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


MAP_SIZE = (7.2, 4.6)
QUANT_SIZE = (7.2, 3.6)
TEXT_COLOR = "#202124"
COLORS = {
    "double_well": "#2a9d8f",
    "curvature": "#c43c70",
    "liquid_penalty": "#d18b1f",
    "grain_competition": "#526d8c",
    "total": "#202124",
    "current_d3_r8": "#777777",
    "yang2021_r8": "#c43c70",
    "yang2021_r10": "#d18b1f",
    "yang2021_r12": "#087e8b",
}
LABELS = {
    "double_well": "Bulk ordering",
    "curvature": "Curvature",
    "liquid_penalty": "Liquid penalty",
    "grain_competition": "Grain competition",
    "current_d3_r8": "Current, 8 μm",
    "yang2021_r8": "Yang, 8 μm",
    "yang2021_r10": "Yang, 10 μm",
    "yang2021_r12": "Yang, 12 μm",
}
COMPONENTS = (
    "double_well",
    "curvature",
    "liquid_penalty",
    "grain_competition",
)
Q_CMAP = LinearSegmentedColormap.from_list(
    "white_magenta", ("#ffffff", "#f2c4d5", "#c43c70")
)
RHS_CMAP = LinearSegmentedColormap.from_list(
    "rhs_diverging", ("#3b5b92", "#f7f7f7", "#b23a48")
)


def _configure_plotting():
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
            "font.size": 8,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _crop_bounds(site):
    z, _, x = (int(value) for value in site)
    return max(0, x - 20), min(100, x + 21), max(0, z - 20), min(100, z + 15)


def _crop(values, bounds):
    x0, x1, z0, z1 = bounds
    return values[z0:z1, x0:x1]


def _extent(bounds):
    x0, x1, z0, z1 = bounds
    return 2.0 * x0, 2.0 * x1, 2.0 * z0, 2.0 * z1


def _panel_label(axis, label):
    axis.text(
        -0.12,
        1.04,
        label,
        transform=axis.transAxes,
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="bottom",
    )


def _save_figure(figure, stem):
    figure.savefig(stem.with_suffix(".svg"), facecolor="white")
    figure.savefig(stem.with_suffix(".pdf"), facecolor="white")
    figure.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")


def _plot_maps(result_dir, figure_dir):
    data = np.load(result_dir / "numpy/yang2021_r8.npz")
    names = [str(value) for value in data["component_names"]]
    maps = {
        name: data["component_eta2_delta_xz"][index]
        for index, name in enumerate(names)
    }
    maps["total"] = sum(maps[name] for name in COMPONENTS)
    site = data["site_coordinate_zyx"]
    support = data["written_support"].reshape((100, 100, 100))[:, int(site[1]), :]
    excess = data["target_eta2_excess_xz"]
    q = data["q_xz_at_implant"]
    bounds = _crop_bounds(site)
    extent = _extent(bounds)
    titles = (
        "Target-order excess",
        "Bulk ordering",
        "Curvature",
        "Liquid penalty",
        "Grain competition",
        "Total RHS",
    )
    keys = ("excess", *COMPONENTS, "total")
    figure, axes = plt.subplots(2, 3, figsize=MAP_SIZE, sharex=True, sharey=True)
    rhs_norm = SymLogNorm(linthresh=1.0e-4, vmin=-3.0e-2, vmax=3.0e-2, base=10)
    rhs_image = None
    for index, (axis, key, title) in enumerate(zip(axes.ravel(), keys, titles)):
        if key == "excess":
            axis.imshow(
                _crop(excess, bounds),
                origin="lower",
                interpolation="nearest",
                extent=extent,
                cmap=Q_CMAP,
                vmin=0.0,
                vmax=1.0,
            )
        else:
            rhs_image = axis.imshow(
                _crop(maps[key], bounds),
                origin="lower",
                interpolation="nearest",
                extent=extent,
                cmap=RHS_CMAP,
                norm=rhs_norm,
            )
        axis.contour(
            _crop(support.astype(float), bounds),
            levels=(0.5,),
            colors=("#d18b1f",),
            linewidths=(1.0,),
            linestyles=("dashed",),
            origin="lower",
            extent=extent,
        )
        if np.min(_crop(q, bounds)) < 0.5 < np.max(_crop(q, bounds)):
            axis.contour(
                _crop(q, bounds),
                levels=(0.5,),
                colors=("#087e8b",),
                linewidths=(1.0,),
                origin="lower",
                extent=extent,
            )
        axis.set_title(title, fontsize=9, pad=5)
        axis.set_xlabel(r"$x$ (μm)" if index >= 3 else "")
        axis.set_ylabel(r"$z$ (μm)" if index % 3 == 0 else "")
        _panel_label(axis, chr(ord("a") + index))
    colorbar_axis = figure.add_axes((0.865, 0.19, 0.016, 0.62))
    colorbar = figure.colorbar(rhs_image, cax=colorbar_axis)
    colorbar.set_label(r"Instantaneous $\Delta\eta^2$ per step", fontsize=9)
    colorbar.ax.tick_params(labelsize=7)
    figure.text(
        0.49,
        0.025,
        "Dashed: written support    Teal: q = 0.5 interface",
        ha="center",
        va="bottom",
        fontsize=8,
        color=TEXT_COLOR,
    )
    figure.subplots_adjust(left=0.085, right=0.84, bottom=0.13, top=0.93, wspace=0.16, hspace=0.24)
    apply_relative_frame_style(axes.ravel())
    stem = figure_dir / "yang2021_rhs_edge_maps"
    _save_figure(figure, stem)
    plt.close(figure)
    return stem


def _plot_quant(result_dir, figure_dir):
    rhs_rows = _read_csv(result_dir / "reports/rhs_edge_timeseries.csv")
    descendant_rows = _read_csv(result_dir / "reports/descendant_counts.csv")
    figure, axes = plt.subplots(1, 2, figsize=QUANT_SIZE)

    yang_rows = [row for row in rhs_rows if row["case"] == "yang2021_r8"]
    steps = np.asarray([int(row["relative_step"]) for row in yang_rows])
    for component in COMPONENTS:
        values = np.asarray(
            [float(row[f"{component}_edge_eta2_delta_per_step"]) for row in yang_rows]
        )
        axes[0].plot(
            steps,
            values,
            color=COLORS[component],
            linewidth=1.8,
            marker="o",
            markersize=3.3,
            label=LABELS[component],
        )
    total = np.asarray(
        [float(row["total_edge_eta2_delta_per_step"]) for row in yang_rows]
    )
    axes[0].plot(
        steps,
        total,
        color=COLORS["total"],
        linewidth=2.1,
        marker="o",
        markersize=3.5,
        label="Total",
    )
    axes[0].axhline(0.0, color="#777777", linewidth=0.9)
    axes[0].set_xscale("symlog", linthresh=1.0)
    axes[0].set_yscale("symlog", linthresh=1.0e-4)
    axes[0].set_xticks((0, 1, 10, 100, 500))
    axes[0].get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    axes[0].set_xlabel("Steps after implantation")
    axes[0].set_ylabel(r"Edge $\Delta\eta^2$ per step")
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=TEXT_COLOR,
    )
    _panel_label(axes[0], "a")

    case_order = (
        "current_d3_r8",
        "yang2021_r8",
        "yang2021_r10",
        "yang2021_r12",
    )
    for case in case_order:
        rows = [row for row in descendant_rows if row["case"] == case]
        times = np.asarray([float(row["time_after_implant_us"]) for row in rows])
        counts = np.asarray([int(row["descendant_cell_count"]) for row in rows])
        normalized = counts / counts[0]
        axes[1].plot(
            times,
            normalized,
            color=COLORS[case],
            linewidth=2.0,
            linestyle="--" if case == "current_d3_r8" else "-",
            marker="o",
            markersize=4.0,
            label=LABELS[case],
        )
        axes[1].text(
            times[-1] + 2.0,
            normalized[-1],
            f"{LABELS[case]}: {counts[-1]}",
            color=COLORS[case],
            fontsize=7.5,
            va="center",
        )
    axes[1].axhline(1.0, color="#777777", linewidth=0.9, linestyle=":")
    axes[1].set_xlim(-3.0, 147.0)
    axes[1].set_ylim(-0.05, 1.18)
    axes[1].set_xlabel("Time after implantation (μs)")
    axes[1].set_ylabel(r"Descendant volume $V/V_0$")
    _panel_label(axes[1], "b")

    figure.subplots_adjust(left=0.09, right=0.975, bottom=0.31, top=0.94, wspace=0.32)
    apply_relative_frame_style(axes)
    stem = figure_dir / "yang2021_rhs_edge_and_radius_quant"
    _save_figure(figure, stem)
    plt.close(figure)
    return stem


def run(result_dir):
    result_dir = Path(result_dir)
    figure_dir = result_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    _configure_plotting()
    map_stem = _plot_maps(result_dir, figure_dir)
    quant_stem = _plot_quant(result_dir, figure_dir)
    manifest = {
        "source_result": str(result_dir.resolve()),
        "figures": {
            "rhs_edge_maps": {
                suffix: str(map_stem.with_suffix(f".{suffix}").resolve())
                for suffix in ("png", "svg", "pdf")
            },
            "rhs_edge_and_radius_quant": {
                suffix: str(quant_stem.with_suffix(f".{suffix}").resolve())
                for suffix in ("png", "svg", "pdf")
            },
        },
        "language": "English",
        "data_transformations": {
            "maps": "fixed x-z crop; RHS uses a shared symmetric-log color scale",
            "radius_plot": "descendant counts normalized by each case's implanted value",
        },
        "inference": {
            "dominant_early_shrink_term": "curvature",
            "finite_window_nonshrinking_radius_bracket_um": "greater than 10 and at most 12",
            "scope": "single high-clearance site through 500 post-implantation steps; not an equilibrium critical radius",
        },
    }
    (result_dir / "reports/figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.result_dir)


if __name__ == "__main__":
    main()
