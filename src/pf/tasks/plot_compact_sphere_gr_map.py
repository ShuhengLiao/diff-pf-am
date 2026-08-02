"""Plot the event-resolved Hunt/Gaeumann G-R map."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.run_compact_sphere_gr_diagnostic import (
    FULLY_COLUMNAR_EQUIAXED_FRACTION,
    FULLY_EQUIAXED_EQUIAXED_FRACTION,
    HUNT_KINETIC_EXPONENT,
    hunt_gaumann_boundary,
)


CASE_ORDER = (
    "mu12_sigma6",
    "mu8_sigma4",
    "mu6_sigma3",
    "mu4_sigma2",
)
CASE_LABELS = {
    "mu12_sigma6": r"$12/6$ K",
    "mu8_sigma4": r"$8/4$ K",
    "mu6_sigma3": r"$6/3$ K",
    "mu4_sigma2": r"$4/2$ K",
}
CASE_COLORS = {
    "mu12_sigma6": "#0072B2",
    "mu8_sigma4": "#D55E00",
    "mu6_sigma3": "#009E73",
    "mu4_sigma2": "#CC79A7",
}
CASE_MARKERS = {
    "mu12_sigma6": "o",
    "mu8_sigma4": "s",
    "mu6_sigma3": "^",
    "mu4_sigma2": "D",
}


def _read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _style_axes(axis):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(0.9)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=False,
        right=False,
        width=0.9,
        colors="#202020",
        labelsize=9,
    )
    axis.grid(False)


def plot(event_csv, report_json, out_dir):
    rows = _read_rows(event_csv)
    if not rows:
        raise ValueError("event CSV is empty")
    report = json.loads(Path(report_json).read_text(encoding="utf-8"))
    if not report.get("forward_exact", False):
        raise ValueError("refusing to plot a diagnostic that failed forward exactness")

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    figures_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)

    case_id = np.asarray([row["case_id"] for row in rows])
    gradient = np.asarray([float(row["G_K_m"]) for row in rows])
    rate = np.asarray([float(row["R_m_s"]) for row in rows])
    normalized = np.asarray(
        [float(row["normalized_columnar_criterion"]) for row in rows]
    )
    regime = np.asarray([row["reference_regime"] for row in rows])
    density = float(report["hunt_gaumann_reference"]["n0_m3"])

    if np.any(gradient <= 0.0) or np.any(rate <= 0.0):
        raise ValueError("logarithmic G-R map requires positive G and R")

    rate_low = 10.0 ** np.floor(np.log10(np.min(rate)) - 0.2)
    rate_high = 10.0 ** np.ceil(np.log10(np.max(rate)) + 0.2)
    rate_line = np.logspace(
        np.log10(rate_low), np.log10(rate_high), 400
    )
    columnar_line = hunt_gaumann_boundary(
        rate_line, FULLY_COLUMNAR_EQUIAXED_FRACTION, density
    )
    equiaxed_line = hunt_gaumann_boundary(
        rate_line, FULLY_EQUIAXED_EQUIAXED_FRACTION, density
    )
    gradient_low = 10.0 ** np.floor(
        np.log10(min(np.min(gradient), np.min(equiaxed_line))) - 0.15
    )
    gradient_high = 10.0 ** np.ceil(
        np.log10(max(np.max(gradient), np.max(columnar_line))) + 0.15
    )

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.linewidth": 0.9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.35),
        gridspec_kw={"width_ratios": (1.45, 1.0), "wspace": 0.34},
    )
    map_axis, score_axis = axes

    map_axis.fill_between(
        rate_line,
        gradient_low,
        equiaxed_line,
        color="#D9EAD3",
        alpha=0.72,
        linewidth=0.0,
    )
    map_axis.fill_between(
        rate_line,
        equiaxed_line,
        columnar_line,
        color="#FFF2CC",
        alpha=0.72,
        linewidth=0.0,
    )
    map_axis.fill_between(
        rate_line,
        columnar_line,
        gradient_high,
        color="#D9E2F3",
        alpha=0.72,
        linewidth=0.0,
    )
    map_axis.plot(
        rate_line,
        columnar_line,
        color="#27364D",
        linewidth=1.25,
        linestyle="--",
        label=r"$φ_E=0.0066$",
    )
    map_axis.plot(
        rate_line,
        equiaxed_line,
        color="#27364D",
        linewidth=1.25,
        linestyle=":",
        label=r"$φ_E=0.66$",
    )
    for name in CASE_ORDER:
        selected = case_id == name
        map_axis.scatter(
            rate[selected],
            gradient[selected],
            s=18,
            marker=CASE_MARKERS[name],
            facecolor=CASE_COLORS[name],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.78,
            label=CASE_LABELS[name],
            zorder=4,
        )
    map_axis.set_xscale("log")
    map_axis.set_yscale("log")
    map_axis.set_xlim(rate_low, rate_high)
    map_axis.set_ylim(gradient_low, gradient_high)
    map_axis.set_xlabel(r"$R$ (m s$^{-1}$)")
    map_axis.set_ylabel(r"$G$ (K m$^{-1}$)")
    label_rate = rate_low * 1.15
    label_columnar = gradient_high / 2.5
    label_mixed = np.sqrt(
        hunt_gaumann_boundary(
            label_rate,
            FULLY_COLUMNAR_EQUIAXED_FRACTION,
            density,
        )
        * hunt_gaumann_boundary(
            label_rate,
            FULLY_EQUIAXED_EQUIAXED_FRACTION,
            density,
        )
    )
    label_equiaxed = gradient_low * 1.25
    map_axis.text(
        label_rate,
        label_columnar,
        "Columnar",
        color="#27364D",
        fontsize=9,
        va="top",
    )
    map_axis.text(
        label_rate,
        label_mixed,
        "Mixed",
        color="#5B4A16",
        fontsize=9,
        va="center",
    )
    map_axis.text(
        label_rate,
        label_equiaxed,
        "Equiaxed",
        color="#315B2B",
        fontsize=9,
        va="bottom",
    )
    handles, labels = map_axis.get_legend_handles_labels()
    map_axis.legend(
        handles,
        labels,
        loc="upper right",
        frameon=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A0A0A0",
        borderpad=0.45,
        handlelength=1.5,
        labelspacing=0.35,
    )
    _style_axes(map_axis)

    equiaxed_ratio = (
        FULLY_COLUMNAR_EQUIAXED_FRACTION
        / FULLY_EQUIAXED_EQUIAXED_FRACTION
    ) ** (HUNT_KINETIC_EXPONENT / 3.0)
    score_low = min(
        float(np.min(normalized)) / 1.55, equiaxed_ratio / 1.55
    )
    score_high = max(float(np.max(normalized)) * 1.55, 1.55)
    score_axis.axhspan(
        equiaxed_ratio,
        1.0,
        color="#FFF2CC",
        alpha=0.72,
        linewidth=0.0,
    )
    score_axis.axhspan(
        1.0,
        score_high,
        color="#D9E2F3",
        alpha=0.72,
        linewidth=0.0,
    )
    score_axis.axhspan(
        score_low,
        equiaxed_ratio,
        color="#D9EAD3",
        alpha=0.72,
        linewidth=0.0,
    )
    score_axis.axhline(1.0, color="#27364D", linewidth=1.25, linestyle="--")
    score_axis.axhline(
        equiaxed_ratio,
        color="#27364D",
        linewidth=1.25,
        linestyle=":",
    )
    x_positions = np.arange(len(CASE_ORDER), dtype=np.float64)
    summary_rows = []
    for x_position, name in zip(x_positions, CASE_ORDER):
        values = normalized[case_id == name]
        jitter = np.linspace(-0.16, 0.16, values.size)
        score_axis.scatter(
            x_position + jitter,
            values,
            s=15,
            marker=CASE_MARKERS[name],
            facecolor=CASE_COLORS[name],
            edgecolor="white",
            linewidth=0.3,
            alpha=0.72,
            zorder=3,
        )
        quartiles = np.percentile(values, (25.0, 50.0, 75.0))
        score_axis.vlines(
            x_position,
            quartiles[0],
            quartiles[2],
            color="#202020",
            linewidth=2.2,
            zorder=5,
        )
        score_axis.plot(
            (x_position - 0.12, x_position + 0.12),
            (quartiles[1], quartiles[1]),
            color="#202020",
            linewidth=1.5,
            zorder=6,
        )
        summary_rows.append(
            {
                "case_id": name,
                "event_count": int(values.size),
                "fully_columnar_count": int(
                    np.count_nonzero(
                        regime[case_id == name] == "fully_columnar"
                    )
                ),
                "mixed_count": int(
                    np.count_nonzero(regime[case_id == name] == "mixed")
                ),
                "fully_equiaxed_count": int(
                    np.count_nonzero(
                        regime[case_id == name] == "fully_equiaxed"
                    )
                ),
                "normalized_minimum": float(np.min(values)),
                "normalized_q25": float(quartiles[0]),
                "normalized_median": float(quartiles[1]),
                "normalized_q75": float(quartiles[2]),
                "normalized_maximum": float(np.max(values)),
            }
        )
    score_axis.set_yscale("log")
    score_axis.set_xlim(-0.55, len(CASE_ORDER) - 0.45)
    score_axis.set_ylim(score_low, score_high)
    score_axis.set_xticks(x_positions)
    score_axis.set_xticklabels(
        [CASE_LABELS[name] for name in CASE_ORDER], rotation=0
    )
    score_axis.set_xlabel(r"Undercooling $μ/σ$")
    score_axis.set_ylabel(r"$(G^n/R)/(G^n/R)_{φ_E=0.0066}$")
    _style_axes(score_axis)

    map_axis.text(
        -0.14,
        1.04,
        "a",
        transform=map_axis.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#111111",
    )
    score_axis.text(
        -0.20,
        1.04,
        "b",
        transform=score_axis.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#111111",
    )

    figure.subplots_adjust(left=0.095, right=0.985, bottom=0.18, top=0.94)
    stem = figures_dir / "compact_sphere_gr_hunt_gaumann"
    figure.savefig(stem.with_suffix(".png"), dpi=600)
    figure.savefig(stem.with_suffix(".svg"))
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)

    with (source_dir / "gr_plot_data.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (source_dir / "criterion_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    overall_counts = {
        name: int(np.count_nonzero(regime == name))
        for name in ("fully_columnar", "mixed", "fully_equiaxed")
    }
    figure_summary = {
        "conclusion": (
            f"The reference Hunt/Gaeumann map classifies "
            f"{overall_counts['fully_columnar']} of {len(rows)} hard events "
            f"as fully columnar, {overall_counts['mixed']} as mixed, and "
            f"{overall_counts['fully_equiaxed']} as fully equiaxed. Lower "
            f"undercooling thresholds add events and reduce the median "
            f"normalized columnar criterion, but do not reach the fully "
            f"equiaxed region. The overlay uses reference IN625 kinetics "
            f"and is not a present-model calibration."
        ),
        "source_event_csv": str(Path(event_csv).resolve()),
        "source_report_json": str(Path(report_json).resolve()),
        "effective_density_m3": density,
        "reference": report["hunt_gaumann_reference"],
        "overall_reference_regime_counts": overall_counts,
        "case_summaries": summary_rows,
        "outputs": {
            suffix: str(stem.with_suffix(f".{suffix}").resolve())
            for suffix in ("png", "svg", "pdf")
        },
    }
    (out_dir / "figure_summary.json").write_text(
        json.dumps(figure_summary, indent=2), encoding="utf-8"
    )
    return figure_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-csv", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    summary = plot(**vars(arguments))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
