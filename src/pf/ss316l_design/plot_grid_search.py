"""Publication-style figures for the SS316L phase-two P-v atlas."""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.ss316l_design.grid_config import MAIN_BANK_SEED, MAIN_DENSITY_M3, case_key
from src.pf.ss316l_design.grid_selection import robustness_tasks
from src.pf.ss316l_design.grid_workflow import read_json, write_json
from src.pf.ss316l_design.parameters import DOMAIN_MM


FIGURE_WIDTH_MM = 183.0
COLORS = {"columnar": "#355C9A", "equiaxed": "#CB5245", "neutral": "#3A3A3A"}
DISPLAY_LABELS = {"columnar": "More columnar", "equiaxed": "Less columnar"}
ORIENTATION_CMAP = ListedColormap(
    [
        "#355C9A", "#527CB8", "#7699C8", "#9CB3D3", "#BFD0DF",
        "#B33A3A", "#CB5245", "#DB735A", "#E39478", "#EAB39B",
        "#8E5A9E", "#A979B3", "#C19AC7", "#6E8C62", "#8EAA78",
        "#B2BE91", "#B78046", "#CE9A63", "#DDB684", "#E8CDA8",
    ]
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
        "legend.frameon": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _panel_label(axis, label, inside=False):
    axis.text(
        0.025 if inside else -0.12,
        0.965 if inside else 1.04,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top" if inside else "bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#202020",
        zorder=10,
    )


def _save(fig, output_dir, stem):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _matrix(rows, powers, velocities, key):
    lookup = {
        (float(row["power_W"]), float(row["velocity_mm_per_s"])): row.get(key)
        for row in rows
    }
    return np.asarray(
        [[lookup.get((power, velocity), np.nan) for velocity in velocities] for power in powers],
        dtype=np.float64,
    )


def plot_atlas_heatmaps(rows, selection, output_dir):
    powers = sorted({float(row["power_W"]) for row in rows})
    velocities = sorted({float(row["velocity_mm_per_s"]) for row in rows})
    fields = (
        ("common_columnarity_chord_ratio", "Columnarity ratio", "magma"),
        ("melt_depth_um", "Melt depth (µm)", "cividis"),
        ("melt_width_um", "Melt width (µm)", "viridis"),
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(FIGURE_WIDTH_MM / 25.4, 67.0 / 25.4),
        constrained_layout=True,
    )
    for label, axis, (key, colorbar_label, cmap) in zip("abc", axes, fields):
        values = _matrix(rows, powers, velocities, key)
        image = axis.imshow(values, origin="lower", aspect="auto", cmap=cmap)
        axis.set_xticks(range(len(velocities)), [f"{value:g}" for value in velocities])
        axis.set_yticks(range(len(powers)), [f"{value:g}" for value in powers])
        axis.set_xlabel("Scan velocity, $v$ (mm s$^{-1}$)")
        if axis is axes[0]:
            axis.set_ylabel("Laser power, $P$ (W)")
        else:
            axis.set_yticklabels([])
        colorbar = fig.colorbar(image, ax=axis, fraction=0.048, pad=0.025)
        colorbar.set_label(colorbar_label)
        _panel_label(axis, label)
        for pair in selection.get("top_three", []):
            xs = [
                velocities.index(float(pair["columnar_velocity_mm_per_s"])),
                velocities.index(float(pair["equiaxed_velocity_mm_per_s"])),
            ]
            ys = [
                powers.index(float(pair["columnar_power_W"])),
                powers.index(float(pair["equiaxed_power_W"])),
            ]
            axis.plot(xs, ys, color="white", linewidth=1.7, solid_capstyle="round", zorder=5)
            axis.plot(xs, ys, color="#202020", linewidth=0.7, solid_capstyle="round", zorder=6)
            axis.scatter(xs, ys, s=18, facecolor="white", edgecolor="#202020", linewidth=0.8, zorder=7)
    apply_relative_frame_style(axes)
    _save(fig, output_dir, "ss316l_phase2_grid_atlas")


def _bin_centers(edges):
    edges = np.asarray(edges, dtype=np.float64)
    finite = np.isfinite(edges)
    finite_edges = edges[finite]
    return 0.5 * (finite_edges[:-1] + finite_edges[1:])


def _load_endpoint_data(root, selection):
    pair = selection["top_three"][0]
    data = {}
    for role in ("columnar", "equiaxed"):
        key = pair[f"{role}_case"]
        with np.load(root / f"numpy/cases/{key}.npz") as arrays:
            data[role] = {name: np.asarray(arrays[name]) for name in arrays.files}
    return pair, data


def _plot_pmf(axis, arrays, prefix, color, label, *, log_x=False, linestyle="-"):
    if prefix.startswith("common_chord_"):
        axis_name = prefix.split("_")[2]
        weighting = prefix.rsplit("_", 1)[1]
        edges = arrays[f"common_chord_{axis_name}_edges_um"]
        pmf = arrays[f"common_chord_{axis_name}_{weighting}_pmf"]
    else:
        edges = arrays[f"{prefix}_edges"]
        pmf = arrays[f"{prefix}_pmf"]
    centers = _bin_centers(edges)
    if log_x and np.any(centers <= 0.0):
        raise ValueError("logarithmic histogram support must be strictly positive")
    axis.plot(centers, pmf[: centers.size], color=color, linewidth=1.25, linestyle=linestyle, label=label)
    if log_x:
        axis.set_xscale("log")


def plot_endpoint_statistics(root, selection, output_dir):
    _, data = _load_endpoint_data(root, selection)
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(FIGURE_WIDTH_MM / 25.4, 112.0 / 25.4),
        constrained_layout=True,
    )
    axes = axes.reshape(-1)
    for role in ("columnar", "equiaxed"):
        color = COLORS[role]
        for axis_name, linestyle in zip("xyz", ("-", "--", ":")):
            _plot_pmf(
                axes[0],
                data[role],
                f"common_chord_{axis_name}_count",
                color,
                f"{DISPLAY_LABELS[role]}, {axis_name}",
                linestyle=linestyle,
            )
        _plot_pmf(
            axes[1], data[role], "common_domain_cell", color, DISPLAY_LABELS[role], log_x=True
        )
        _plot_pmf(
            axes[2], data[role], "common_domain_vertical_elongation", color, DISPLAY_LABELS[role]
        )
        _plot_pmf(
            axes[3], data[role], "common_domain_aspect", color, DISPLAY_LABELS[role]
        )
        _plot_pmf(
            axes[4], data[role], "common_G_over_R_K_s_per_m2", color, DISPLAY_LABELS[role], log_x=True
        )
        centers = data[role]["common_x_profile_centers_um"]
        axes[5].plot(
            centers,
            data[role]["common_boundary_z_profile"],
            color=color,
            linewidth=1.25,
            label=DISPLAY_LABELS[role],
        )
    axes[0].set_xlabel("Hard-argmax chord length (µm)")
    axes[0].set_ylabel("Probability mass")
    axes[1].set_xlabel("26-connected domain size (cells)")
    axes[1].set_ylabel("Probability mass")
    axes[2].set_xlabel("Domain vertical elongation")
    axes[2].set_ylabel("Probability mass")
    axes[3].set_xlabel("Domain principal-axis aspect ratio")
    axes[3].set_ylabel("Probability mass")
    axes[4].set_xlabel("$G/R$ (K s m$^{-2}$)")
    axes[4].set_ylabel("Probability mass")
    axes[5].set_xlabel("$x$ (µm)")
    axes[5].set_ylabel("$z$-edge boundary density")
    for label, axis in zip("abcdef", axes):
        _panel_label(axis, label)
    axes[0].legend(ncol=2, handlelength=2.2, columnspacing=0.9)
    for axis in axes[1:]:
        axis.legend()
    apply_relative_frame_style(axes)
    _save(fig, output_dir, "ss316l_phase2_endpoint_statistics")


def _plot_slice(axis, image, mask, plane, condition, label):
    if plane == "xz":
        extent = (0.0, DOMAIN_MM[0] * 1000.0, 0.0, DOMAIN_MM[2] * 1000.0)
        xlabel = "$x$ (µm)"
    else:
        extent = (0.0, DOMAIN_MM[1] * 1000.0, 0.0, DOMAIN_MM[2] * 1000.0)
        xlabel = "$y$ (µm)"
    axis.imshow(
        image,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap=ORIENTATION_CMAP,
        vmin=-0.5,
        vmax=19.5,
        extent=extent,
    )
    if np.any(mask):
        axis.contour(
            mask.astype(float),
            levels=[0.5],
            colors=["#151515"],
            linewidths=0.75,
            origin="lower",
            extent=extent,
        )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("$z$ (µm)")
    axis.text(
        0.98,
        0.05,
        condition,
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#202020",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.0},
    )
    _panel_label(axis, label, inside=True)


def plot_endpoint_slices(root, selection, output_dir):
    pair = selection["top_three"][0]
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(FIGURE_WIDTH_MM / 25.4, 82.0 / 25.4),
        constrained_layout=True,
    )
    for row_index, role in enumerate(("columnar", "equiaxed")):
        key = pair[f"{role}_case"]
        report = read_json(root / f"reports/cases/{key}.json")
        with np.load(root / f"numpy/slices/{key}.npz") as slices:
            middle = slices["xz_argmax"].shape[0] // 2
            condition = f"{DISPLAY_LABELS[role]}: {report['power_W']:g} W, {report['velocity_mm_per_s']:g} mm s$^{{-1}}$"
            _plot_slice(
                axes[row_index, 0],
                slices["xz_argmax"][middle],
                slices["xz_ever_liquid"][middle],
                "xz",
                condition,
                "ac"[row_index],
            )
            _plot_slice(
                axes[row_index, 1],
                slices["yz_argmax"][middle],
                slices["yz_ever_liquid"][middle],
                "yz",
                condition,
                "bd"[row_index],
            )
    apply_relative_frame_style(axes.reshape(-1))
    _save(fig, output_dir, "ss316l_phase2_endpoint_argmax")


def plot_seed_slices(root, selection, output_dir, plane):
    tasks = robustness_tasks(selection)
    if not tasks:
        return False
    pair = selection["top_three"][0]
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(FIGURE_WIDTH_MM / 25.4, 75.0 / 25.4),
        constrained_layout=True,
    )
    for row_index, role in enumerate(("columnar", "equiaxed")):
        power = pair[f"{role}_power_W"]
        velocity = pair[f"{role}_velocity_mm_per_s"]
        for column, seed in enumerate((0, 1, 2)):
            key = case_key(power, velocity, seed, MAIN_DENSITY_M3)
            path = root / f"numpy/slices/{key}.npz"
            if not path.exists():
                plt.close(fig)
                return False
            with np.load(path) as slices:
                images = slices[f"{plane}_argmax"]
                masks = slices[f"{plane}_ever_liquid"]
                middle = images.shape[0] // 2
                condition = f"{DISPLAY_LABELS[role]}, bank seed {seed}"
                _plot_slice(
                    axes[row_index, column],
                    images[middle],
                    masks[middle],
                    plane,
                    condition,
                    chr(ord("a") + row_index * 3 + column),
                )
    apply_relative_frame_style(axes.reshape(-1))
    _save(fig, output_dir, f"ss316l_phase2_endpoint_seed_{plane}")
    return True


def plot_all(output_dir):
    root = Path(output_dir)
    atlas = read_json(root / "reports/atlas_summary.json")
    selection = read_json(root / "reports/candidate_pairs.json")
    figures = []
    plot_atlas_heatmaps(atlas["cases"], selection, root / "figures")
    figures.append("ss316l_phase2_grid_atlas")
    if selection.get("top_three"):
        plot_endpoint_statistics(root, selection, root / "figures")
        plot_endpoint_slices(root, selection, root / "figures")
        figures.extend(("ss316l_phase2_endpoint_statistics", "ss316l_phase2_endpoint_argmax"))
        for plane in ("xz", "yz"):
            if plot_seed_slices(root, selection, root / "figures", plane):
                figures.append(f"ss316l_phase2_endpoint_seed_{plane}")
    write_json(
        root / "reports/figure_contract.json",
        {
            "core_conclusion": (
                "At nearly matched melt-pool geometry, one process variable shifts hard-argmax morphology toward a less columnar CET-like state."
                if selection.get("top_three")
                else "No single-variable, near-matched-melt CET-like control was found in the scanned P-v grid."
            ),
            "claim_boundary": "CET-like hard-argmax morphology; not strict lineage CET",
            "archetype": "quantitative grid with endpoint distribution and morphology evidence",
            "backend": "Python/matplotlib",
            "source_data": [
                "reports/atlas_summary.csv",
                "reports/candidate_pairs.csv",
                "reports/endpoint_robustness.csv",
                "numpy/atlas_distributions.npz",
                "numpy/slices/*.npz",
            ],
            "figures": figures,
            "final_width_mm": FIGURE_WIDTH_MM,
            "exports": ["editable SVG", "PDF", "600-dpi PNG"],
            "raster_note": "Repository contract uses 600-dpi PNG and explicitly omits TIFF unless requested.",
        },
    )
    return figures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    figures = plot_all(args.output_dir)
    print(f"figure_count={len(figures)}")
    for figure in figures:
        print(figure)


if __name__ == "__main__":
    main()
