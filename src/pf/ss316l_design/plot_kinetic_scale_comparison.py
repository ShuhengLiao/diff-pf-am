"""Compare fixed-time code-effective closure for kinetic scales one and four."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.ss316l_design.parameters import DOMAIN_MM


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
        "legend.frameon": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


ORIENTATION_CMAP = ListedColormap(
    [
        "#355C9A", "#527CB8", "#7699C8", "#9CB3D3", "#BFD0DF",
        "#B33A3A", "#CB5245", "#DB735A", "#E39478", "#EAB39B",
        "#8E5A9E", "#A979B3", "#C19AC7", "#6E8C62", "#8EAA78",
        "#B2BE91", "#B78046", "#CE9A63", "#DDB684", "#E8CDA8",
    ]
)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _density_label(density_m3):
    if float(density_m3) == 0.0:
        return "no_nucleation"
    return f"density_{float(density_m3):.3e}".replace("+", "")


def _load_case(result_root, density_m3):
    base = Path(result_root) / "cases" / _density_label(density_m3)
    report = _read_json(base / "reports" / "report.json")
    arrays = np.load(base / "numpy" / "final_lineage.npz")
    shape = tuple(report["grid_shape_zyx"])
    orientation = arrays["dominant_orientation"].reshape(shape).astype(float)
    orientation[~arrays["final_solid"].reshape(shape).astype(bool)] = np.nan
    return orientation, report


def _panel_label(axis, label):
    axis.text(
        0.02,
        0.94,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#272727",
    )


def _condition_label(axis, text):
    axis.text(
        0.98,
        0.05,
        text,
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#272727",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
    )


def _orientation_xz(axis, orientation, y_index, label, condition):
    axis.imshow(
        orientation[:, y_index, :],
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap=ORIENTATION_CMAP,
        vmin=-0.5,
        vmax=19.5,
        extent=(0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    axis.set_ylabel("$z$ (µm)")
    _panel_label(axis, label)
    _condition_label(axis, condition)


def render(baseline_root, scale4_root, output_dir):
    baseline_root = Path(baseline_root)
    scale4_root = Path(scale4_root)
    output_dir = Path(output_dir)
    rows1 = sorted(
        _read_csv(baseline_root / "reports" / "fixed_time_rows.csv"),
        key=lambda row: float(row["density_m3"]),
    )
    rows4 = sorted(
        _read_csv(scale4_root / "reports" / "fixed_time_rows.csv"),
        key=lambda row: float(row["density_m3"]),
    )
    if len(rows1) != 7 or len(rows4) != 7:
        raise RuntimeError("both comparison roots must contain all seven cases")
    high_density = max(float(row["density_m3"]) for row in rows1)
    orientation1, report1 = _load_case(baseline_root, high_density)
    orientation4, report4 = _load_case(scale4_root, high_density)
    if report1["resolidification"]["actual_steps"] != report4["resolidification"][
        "actual_steps"
    ]:
        raise RuntimeError("comparison cases do not share the same final step")
    y_index = orientation1.shape[1] // 2

    width_mm = 183.0
    height_mm = 112.0
    figure = plt.figure(
        figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=True
    )
    grid = figure.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 1.25))
    axes = [
        figure.add_subplot(grid[0, :]),
        figure.add_subplot(grid[1, :]),
        figure.add_subplot(grid[2, 0]),
        figure.add_subplot(grid[2, 1]),
    ]
    _orientation_xz(
        axes[0], orientation1, y_index, "a", "kinetic scale = 1, 1.5 × 10$^{14}$ m$^{-3}$",
    )
    _orientation_xz(
        axes[1], orientation4, y_index, "b", "kinetic scale = 4, 1.5 × 10$^{14}$ m$^{-3}$",
    )
    axes[1].set_xlabel("$x$ (µm)")
    axes[0].tick_params(labelbottom=False)

    density1 = np.asarray([float(row["density_m3"]) for row in rows1]) / 1.0e13
    density4 = np.asarray([float(row["density_m3"]) for row in rows4]) / 1.0e13
    unresolved1 = 100.0 * np.asarray(
        [float(row["unresolved_fraction_in_remelt"]) for row in rows1]
    )
    unresolved4 = 100.0 * np.asarray(
        [float(row["unresolved_fraction_in_remelt"]) for row in rows4]
    )
    center1 = 100.0 * np.asarray(
        [float(row["center_section_unresolved_fraction"]) for row in rows1]
    )
    center4 = 100.0 * np.asarray(
        [float(row["center_section_unresolved_fraction"]) for row in rows4]
    )
    axes[2].plot(density1, unresolved1, color="#3775BA", marker="o", linewidth=1.4, markersize=3.5, label="scale 1")
    axes[2].plot(density4, unresolved4, color="#D95F59", marker="s", linewidth=1.4, markersize=3.5, label="scale 4")
    axes[2].set_xlabel("Site density ($10^{13}$ m$^{-3}$)")
    axes[2].set_ylabel("3D unresolved remelt (%)")
    axes[2].legend(loc="upper right")
    _panel_label(axes[2], "c")
    axes[3].plot(density1, center1, color="#3775BA", marker="o", linewidth=1.4, markersize=3.5, label="scale 1")
    axes[3].plot(density4, center4, color="#D95F59", marker="s", linewidth=1.4, markersize=3.5, label="scale 4")
    axes[3].set_xlabel("Site density ($10^{13}$ m$^{-3}$)")
    axes[3].set_ylabel("Center $x$–$z$ unresolved (%)")
    axes[3].legend(loc="upper right")
    _panel_label(axes[3], "d")
    for axis in axes:
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style(axes)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / "ss316l_kinetic_scale_comparison"
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    contract = {
        "core_conclusion": (
            "Multiplying the Allen-Cahn kinetic rate by four is tested as a "
            "separate sensitivity and compared at the same 2.0 ms horizon."
        ),
        "archetype": "image plate + quant",
        "backend": "Python",
        "exports": ["SVG", "PDF", "PNG 600 dpi"],
        "source_rows_per_case": 7,
        "density_order": [float(row["density_m3"]) for row in rows1],
        "common_final_time_ms": 1000.0
        * float(report1["resolidification"]["actual_time_s"]),
        "image_integrity": "centerline categorical fields; nearest-neighbor rendering",
    }
    contract_path = output_dir / "ss316l_kinetic_scale_comparison_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return {
        "svg": str(base.with_suffix(".svg")),
        "pdf": str(base.with_suffix(".pdf")),
        "png": str(base.with_suffix(".png")),
        "contract": str(contract_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--scale4-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            render(arguments.baseline_root, arguments.scale4_root, arguments.output_dir),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
