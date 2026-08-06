"""Project current SS316L hard events onto the Hunt/Gaeumann G-R map."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.tasks.run_compact_sphere_gr_diagnostic import (
    FULLY_COLUMNAR_EQUIAXED_FRACTION,
    FULLY_EQUIAXED_EQUIAXED_FRACTION,
    hunt_gaumann_boundary,
    hunt_gaumann_metrics,
)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _read_gr(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty event table: {path}")
    return (
        np.asarray([float(row["R_m_s"]) for row in rows]),
        np.asarray([float(row["G_K_m"]) for row in rows]),
    )


def _draw_map(axis, rate_line, gradient_limits, density, previous, current):
    equiaxed_line = hunt_gaumann_boundary(
        rate_line, FULLY_EQUIAXED_EQUIAXED_FRACTION, density
    )
    columnar_line = hunt_gaumann_boundary(
        rate_line, FULLY_COLUMNAR_EQUIAXED_FRACTION, density
    )
    axis.fill_between(
        rate_line,
        gradient_limits[0],
        equiaxed_line,
        color="#DCEAD8",
        linewidth=0.0,
    )
    axis.fill_between(
        rate_line,
        equiaxed_line,
        columnar_line,
        color="#F6E9BC",
        linewidth=0.0,
    )
    axis.fill_between(
        rate_line,
        columnar_line,
        gradient_limits[1],
        color="#DCE4F0",
        linewidth=0.0,
    )
    axis.plot(
        rate_line,
        columnar_line,
        color="#26364C",
        linewidth=1.0,
        linestyle="--",
    )
    axis.plot(
        rate_line,
        equiaxed_line,
        color="#26364C",
        linewidth=1.0,
        linestyle=":",
    )
    axis.scatter(
        previous[0],
        previous[1],
        s=8,
        facecolor="#8A929C",
        edgecolor="none",
        alpha=0.30,
        rasterized=True,
        label="Previous diagnostic",
        zorder=3,
    )
    axis.scatter(
        current[0],
        current[1],
        s=13,
        facecolor="#C8473C",
        edgecolor="white",
        linewidth=0.25,
        alpha=0.85,
        label="Current SS316L",
        zorder=4,
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(rate_line[0], rate_line[-1])
    axis.set_ylim(*gradient_limits)
    axis.set_xlabel(r"$R$ (m s$^{-1}$)")
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False)


def render(
    previous_event_csv,
    previous_report_json,
    current_event_csv,
    current_summary_json,
    output_dir,
):
    previous = _read_gr(previous_event_csv)
    current = _read_gr(current_event_csv)
    previous_report = json.loads(Path(previous_report_json).read_text(encoding="utf-8"))
    current_summary = json.loads(Path(current_summary_json).read_text(encoding="utf-8"))
    previous_density = float(previous_report["hunt_gaumann_reference"]["n0_m3"])
    current_density = float(current_summary["bank_summary"]["effective_density_m3"])

    all_rate = np.concatenate((previous[0], current[0]))
    all_gradient = np.concatenate((previous[1], current[1]))
    if np.any(all_rate <= 0.0) or np.any(all_gradient <= 0.0):
        raise ValueError("the logarithmic Hunt map requires positive G and R")
    rate_limits = (
        10.0 ** np.floor(np.log10(np.min(all_rate)) - 0.1),
        10.0 ** np.ceil(np.log10(np.max(all_rate)) + 0.1),
    )
    gradient_limits = (
        10.0 ** np.floor(np.log10(np.min(all_gradient)) - 0.75),
        10.0 ** np.ceil(np.log10(np.max(all_gradient)) + 0.1),
    )
    rate_line = np.logspace(np.log10(rate_limits[0]), np.log10(rate_limits[1]), 400)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(183.0 / 25.4, 76.0 / 25.4),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    densities = (previous_density, current_density)
    for label, axis, density in zip("ab", axes, densities):
        _draw_map(axis, rate_line, gradient_limits, density, previous, current)
        axis.text(
            0.025,
            0.965,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#202020",
        )
        axis.text(
            0.975,
            0.035,
            rf"$N_{{eff}}={density:.3g}$ m$^{{-3}}$",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#202020",
        )
    axes[0].set_ylabel(r"$G$ (K m$^{-1}$)")
    axes[0].text(
        0.055,
        0.88,
        "Columnar",
        transform=axes[0].transAxes,
        fontsize=6.5,
        color="#26364C",
    )
    axes[0].text(
        0.055,
        0.37,
        "Mixed",
        transform=axes[0].transAxes,
        fontsize=6.5,
        color="#69551A",
    )
    axes[0].text(
        0.055,
        0.08,
        "Equiaxed",
        transform=axes[0].transAxes,
        fontsize=6.5,
        color="#315B2B",
    )
    axes[1].legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#808080",
        framealpha=0.96,
    )
    apply_relative_frame_style(axes)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "current_ss316l_hunt_projection"
    figure.savefig(stem.with_suffix(".svg"))
    figure.savefig(stem.with_suffix(".pdf"))
    figure.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(figure)

    regime_counts = {}
    for name, density in zip(("previous_density", "current_density"), densities):
        _, _, _, regime = hunt_gaumann_metrics(
            current[1], current[0], density
        )
        regime_counts[name] = {
            key: int(np.count_nonzero(regime == key))
            for key in ("fully_columnar", "mixed", "fully_equiaxed")
        }
    print(json.dumps(regime_counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-event-csv", type=Path, required=True)
    parser.add_argument("--previous-report-json", type=Path, required=True)
    parser.add_argument("--current-event-csv", type=Path, required=True)
    parser.add_argument("--current-summary-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
