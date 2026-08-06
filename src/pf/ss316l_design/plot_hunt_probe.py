"""Plot the SS316L front-arrival versus implanted-nucleus fate evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "sans-serif",
]
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
plt.rcParams["font.size"] = 7.0
plt.rcParams["axes.labelsize"] = 8.0
plt.rcParams["xtick.labelsize"] = 7.0
plt.rcParams["ytick.labelsize"] = 7.0
plt.rcParams["legend.fontsize"] = 6.5
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"
plt.rcParams["mathtext.fallback"] = "stix"


DT_US = 0.2
GROUP_COLORS = {
    "short": "#B64342",
    "middle": "#B8843B",
    "long": "#0F4D92",
}
GROUP_LABELS = {
    "short": "Front arrives first",
    "middle": "Intermediate",
    "long": "Nucleus grows first",
}
FATE_COLORS = {
    "shrunk": "#B64342",
    "intermediate": "#8A8A8A",
    "grew": "#0F4D92",
}


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _panel_label(axis, label):
    axis.text(
        -0.16,
        1.04,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#202020",
    )


def _style_axis(axis):
    axis.set_facecolor("white")
    axis.grid(False)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=False,
        right=False,
        colors="#202020",
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")


def plot(probe_dir):
    probe_dir = Path(probe_dir)
    reports = probe_dir / "reports"
    arrays = probe_dir / "numpy"
    figures = probe_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    selected = _read_csv(reports / "selected_fates.csv")
    confirmations = _read_csv(reports / "single_confirmations.csv")
    population = _read_csv(reports / "population_sites.csv")
    trajectory = np.load(arrays / "sparse12_trajectories.npz")
    steps = trajectory["sample_steps"].astype(np.int32)
    counts = trajectory["owner_counts"].astype(np.int32)
    event_steps = trajectory["event_step"].astype(np.int32)

    fig, axes = plt.subplots(2, 2, figsize=(7.2047, 5.1181))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    for probe_id, row in enumerate(selected):
        group = row["competition_group"]
        relative_time = (steps - event_steps[probe_id]) * DT_US
        valid = relative_time >= 0.0
        ax_a.plot(
            relative_time[valid],
            np.maximum(counts[valid, probe_id], 0.5),
            color=GROUP_COLORS[group],
            linewidth=1.15,
            alpha=0.82,
        )
    for group in ("short", "middle", "long"):
        ax_a.plot([], [], color=GROUP_COLORS[group], linewidth=1.7, label=GROUP_LABELS[group])
    ax_a.set_yscale("log")
    ax_a.set_xlabel("Time after implantation (µs)")
    ax_a.set_ylabel("Nucleus cells")
    ax_a.legend(loc="upper left", handlelength=2.2)

    for group in ("short", "middle", "long"):
        group_rows = [row for row in selected if row["competition_group"] == group]
        ax_b.scatter(
            [float(row["free_steps_q01"]) * DT_US for row in group_rows],
            [max(float(row["final_owner_cells"]), 0.5) for row in group_rows],
            s=28,
            color=GROUP_COLORS[group],
            edgecolor="#202020",
            linewidth=0.45,
            zorder=3,
        )
    selected_by_id = {int(row["probe_id"]): row for row in selected}
    for row in confirmations:
        selected_row = selected_by_id[int(row["probe_id"])]
        group = selected_row["competition_group"]
        ax_b.scatter(
            float(selected_row["free_steps_q01"]) * DT_US,
            max(float(row["final_owner_cells"]), 0.5),
            s=60,
            marker="*",
            facecolor=GROUP_COLORS[group],
            edgecolor="#202020",
            linewidth=0.55,
            zorder=4,
        )
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Time before front arrival (µs)")
    ax_b.set_ylabel("Final nucleus cells")

    population_rows = [row for row in population if row["implanted"] == "True"]
    censored_count = 0
    for fate in ("shrunk", "intermediate", "grew"):
        x_values = []
        y_values = []
        censored = []
        for row in population_rows:
            row_fate = (
                "shrunk"
                if row["shrunk"] == "True"
                else "grew"
                if row["grew"] == "True"
                else "intermediate"
            )
            if row_fate != fate:
                continue
            free_steps = int(float(row["free_steps_q01"]))
            is_censored = free_steps < 0
            if is_censored:
                free_steps = 10000 - int(float(row["event_step"]))
                censored_count += 1
            x_values.append(free_steps * DT_US)
            y_values.append(max(float(row["final_to_written"]), 0.025))
            censored.append(is_censored)
        x_values = np.asarray(x_values)
        y_values = np.asarray(y_values)
        censored = np.asarray(censored)
        ax_c.scatter(
            x_values[~censored],
            y_values[~censored],
            s=15,
            color=FATE_COLORS[fate],
            edgecolor="none",
            alpha=0.72,
            label=fate.capitalize(),
        )
        if np.any(censored):
            ax_c.scatter(
                x_values[censored],
                y_values[censored],
                s=23,
                marker=">",
                facecolor="none",
                edgecolor=FATE_COLORS[fate],
                linewidth=0.8,
            )
    ax_c.axhline(1.0, color="#606060", linewidth=0.8, linestyle="--", zorder=1)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("Time before front arrival (µs)")
    ax_c.set_ylabel("Final / implanted size")
    ax_c.legend(loc="lower right", handletextpad=0.3)

    stable_population = [
        row
        for row in population_rows
        if 0.10 <= float(row["x_mm"]) <= 0.40
    ]
    edges_um = np.arange(30.0, 101.0, 10.0)
    centers_um = 0.5 * (edges_um[:-1] + edges_um[1:])
    bottom = np.zeros(centers_um.size, dtype=float)
    for fate in ("shrunk", "intermediate", "grew"):
        values = np.zeros(centers_um.size, dtype=float)
        for row in stable_population:
            row_fate = (
                "shrunk"
                if row["shrunk"] == "True"
                else "grew"
                if row["grew"] == "True"
                else "intermediate"
            )
            if row_fate != fate:
                continue
            z_um = 1000.0 * float(row["z_mm"])
            index = int(np.searchsorted(edges_um, z_um, side="right") - 1)
            if 0 <= index < values.size:
                values[index] += 1.0
        ax_d.bar(
            centers_um,
            values,
            width=8.0,
            bottom=bottom,
            color=FATE_COLORS[fate],
            edgecolor="#202020",
            linewidth=0.45,
            label=fate.capitalize(),
        )
        bottom += values
    ax_d.set_xlim(30.0, 100.0)
    ax_d.set_xticks(np.arange(30.0, 101.0, 10.0))
    ax_d.set_xlabel("Height, $z$ (µm)")
    ax_d.set_ylabel("Implanted nuclei")

    for label, axis in zip("abcd", axes.flat):
        _style_axis(axis)
        _panel_label(axis, label)
    fig.tight_layout(pad=1.35, w_pad=1.5, h_pad=1.5)
    fig.canvas.draw()
    apply_relative_frame_style(axes.flat)
    output = figures / "ss316l_hunt_competition_probe"
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    contract = {
        "core_conclusion": (
            "Identical implanted nuclei shrink when the columnar front is already "
            "adjacent and grow when the front arrives later; the natural population "
            "contains both fates but does not form a strict columnar-only height bin."
        ),
        "archetype": "quantitative grid",
        "backend": "Python matplotlib",
        "final_size_mm": [183.0, 130.0],
        "panel_map": {
            "a": "selected nucleus-volume trajectories",
            "b": "fixed-attribute endpoint and single-site confirmation",
            "c": "all natural implanted nuclei",
            "d": "natural fate counts by height",
        },
        "source_rows": {
            "selected_sites": len(selected),
            "single_site_confirmations": len(confirmations),
            "natural_implanted_sites": len(population_rows),
            "right_censored_front_arrivals": censored_count,
        },
        "image_integrity": "No rows removed; unresolved front arrivals are plotted as right-censored lower bounds.",
        "exports": [
            str(output.with_suffix(".svg")),
            str(output.with_suffix(".pdf")),
            str(output.with_suffix(".png")),
        ],
    }
    (figures / "figure_contract.json").write_text(
        json.dumps(contract, indent=2) + "\n", encoding="utf-8"
    )
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_dir", type=Path)
    args = parser.parse_args()
    contract = plot(args.probe_dir)
    print(json.dumps(contract, indent=2))


if __name__ == "__main__":
    main()
