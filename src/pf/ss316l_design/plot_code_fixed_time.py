"""Plot code-effective phase-field closure after a common fixed final time."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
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
CLOSURE_CMAP = ListedColormap(("#FFFFFF", "#C8DBEA", "#D95F59"))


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
    owner = arrays["owner"].reshape(shape)
    ambiguous = arrays["ambiguous"].reshape(shape).astype(bool)
    ever_liquid = arrays["ever_liquid"].reshape(shape).astype(bool)
    final_solid = arrays["final_solid"].reshape(shape).astype(bool)
    orientation = arrays["dominant_orientation"].reshape(shape).astype(float)
    orientation[~final_solid] = np.nan
    equiaxed = (
        final_solid
        & ever_liquid
        & ~ambiguous
        & (owner > int(report["maximum_initial_owner"]))
    )
    return {
        "orientation": orientation,
        "equiaxed": equiaxed,
        "ever_liquid": ever_liquid,
        "final_solid": final_solid,
    }, report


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


def _orientation_xz(axis, fields, y_index, label, condition):
    axis.imshow(
        fields["orientation"][:, y_index, :],
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap=ORIENTATION_CMAP,
        vmin=-0.5,
        vmax=19.5,
        extent=(0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    equiaxed = fields["equiaxed"][:, y_index, :]
    if np.any(equiaxed):
        axis.contour(
            equiaxed.astype(float),
            levels=[0.5],
            colors=["#171717"],
            linewidths=0.8,
            origin="lower",
            extent=(0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2]),
        )
    axis.set_ylabel("$z$ (µm)")
    _panel_label(axis, label)
    _condition_label(axis, condition)


def render(result_root):
    result_root = Path(result_root)
    rows = sorted(
        _read_csv(result_root / "reports" / "fixed_time_rows.csv"),
        key=lambda row: float(row["density_m3"]),
    )
    if len(rows) != 7:
        raise RuntimeError("the fixed-time figure requires all seven code cases")
    maximum_density = max(float(row["density_m3"]) for row in rows)
    control, control_report = _load_case(result_root, 0.0)
    high, high_report = _load_case(result_root, maximum_density)
    if control_report["resolidification"]["actual_steps"] != high_report[
        "resolidification"
    ]["actual_steps"]:
        raise RuntimeError("figure cases do not share the same final step")
    y_index = high["orientation"].shape[1] // 2
    y_um = (y_index + 0.5) * high_report["spacing_zyx_um"][1]

    width_mm = 183.0
    height_mm = 126.0
    figure = plt.figure(
        figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=True
    )
    grid = figure.add_gridspec(4, 1, height_ratios=(1.0, 1.0, 1.0, 1.35))
    axes = [figure.add_subplot(grid[index, 0]) for index in range(4)]
    _orientation_xz(axes[0], control, y_index, "a", "No nucleation, 2.0 ms")
    _orientation_xz(
        axes[1],
        high,
        y_index,
        "b",
        "Code-effective, 1.5 × 10$^{14}$ m$^{-3}$, 2.0 ms",
    )
    closure = np.zeros_like(high["final_solid"][:, y_index, :], dtype=np.uint8)
    center_ever = high["ever_liquid"][:, y_index, :]
    closure[center_ever] = 1
    closure[center_ever & ~high["final_solid"][:, y_index, :]] = 2
    axes[2].imshow(
        closure,
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap=CLOSURE_CMAP,
        vmin=0,
        vmax=2,
        extent=(0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    axes[2].set_ylabel("$z$ (µm)")
    _panel_label(axes[2], "c")
    _condition_label(axes[2], "Phase-field closure")
    axes[2].legend(
        handles=(
            Patch(facecolor="#C8DBEA", label="Resolved remelt"),
            Patch(facecolor="#D95F59", label="$q<0.5$"),
        ),
        loc="lower left",
        ncol=2,
    )

    density = np.asarray([float(row["density_m3"]) for row in rows]) / 1.0e13
    volume_fraction = 100.0 * np.asarray(
        [float(row["unresolved_fraction_in_remelt"]) for row in rows]
    )
    center_fraction = 100.0 * np.asarray(
        [float(row["center_section_unresolved_fraction"]) for row in rows]
    )
    axes[3].plot(
        density,
        volume_fraction,
        color="#0F4D92",
        marker="o",
        linewidth=1.5,
        markersize=3.8,
        label="3D remelt region",
    )
    axes[3].plot(
        density,
        center_fraction,
        color="#D95F59",
        marker="s",
        linewidth=1.3,
        markersize=3.5,
        label="Center $x$–$z$ section",
    )
    axes[3].axhline(0.0, color="#767676", linewidth=0.8, linestyle=":")
    axes[3].set_xlabel("Site density ($10^{13}$ m$^{-3}$)")
    axes[3].set_ylabel("Unresolved remelt (%)")
    axes[3].legend(loc="upper right")
    _panel_label(axes[3], "d")
    for axis in axes[:3]:
        axis.tick_params(labelbottom=False)
    axes[2].set_xlabel("$x$ (µm)")
    for axis in axes:
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style(axes)

    figures = result_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    base = figures / "ss316l_code_fixed_2ms_closure"
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    contract = {
        "core_conclusion": (
            "A common 2.0 ms horizon tests whether code-effective Gaussian "
            "density eliminates residual low-q cells in the remelt region."
        ),
        "archetype": "image plate + quant",
        "backend": "Python",
        "exports": ["SVG", "PDF", "PNG 600 dpi"],
        "source_rows": len(rows),
        "selected_y_index": y_index,
        "selected_y_um": y_um,
        "common_final_steps": int(high_report["resolidification"]["actual_steps"]),
        "common_final_time_ms": 1000.0
        * float(high_report["resolidification"]["actual_time_s"]),
        "image_integrity": (
            "centerline categorical fields; nearest-neighbor rendering; "
            "no interpolation or selective contrast"
        ),
    }
    contract_path = figures / "ss316l_code_fixed_2ms_closure_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return {
        "svg": str(base.with_suffix(".svg")),
        "pdf": str(base.with_suffix(".pdf")),
        "png": str(base.with_suffix(".png")),
        "contract": str(contract_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(render(arguments.result_root), indent=2))


if __name__ == "__main__":
    main()
