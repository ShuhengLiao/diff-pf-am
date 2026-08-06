"""Render the SS316L Gaussian-CET phase-one evidence figure."""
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
from src.pf.ss316l_design.parameters import (
    DOMAIN_MM,
    PAPER_RECONSTRUCTED_AK075,
    SIM_TO_REAL_CODE_EFFECTIVE,
)


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "sans-serif",
]
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['pdf.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
mpl.rcParams.update({
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"
plt.rcParams["mathtext.fallback"] = "stix"
plt.rcParams["font.size"] = 7.0
plt.rcParams["axes.labelsize"] = 8.0
plt.rcParams["xtick.labelsize"] = 6.5
plt.rcParams["ytick.labelsize"] = 6.5
plt.rcParams["legend.fontsize"] = 6.5
plt.rcParams["legend.frameon"] = False
plt.rcParams["axes.grid"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


COLORS = {
    "columnar": "#3775BA",
    "equiaxed": "#D95F59",
    "ambiguous": "#E6B64C",
    "outside": "#F2F2F2",
    "code": "#0F4D92",
    "paper": "#9A4D8E",
    "neutral": "#767676",
}
LINEAGE_CMAP = ListedColormap(
    (COLORS["outside"], COLORS["columnar"], COLORS["equiaxed"], COLORS["ambiguous"])
)
ORIENTATION_CMAP = ListedColormap(
    [
        "#355C9A", "#527CB8", "#7699C8", "#9CB3D3", "#BFD0DF",
        "#B33A3A", "#CB5245", "#DB735A", "#E39478", "#EAB39B",
        "#8E5A9E", "#A979B3", "#C19AC7", "#6E8C62", "#8EAA78",
        "#B2BE91", "#B78046", "#CE9A63", "#DDB684", "#E8CDA8",
    ]
)
FIGURE_SECTION_X_MM = 0.30


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _case_fields(npz_path, report_path):
    arrays = np.load(npz_path)
    report = _read_json(report_path)
    shape = tuple(report["grid_shape_zyx"])
    owner = arrays["owner"].reshape(shape)
    ambiguous = arrays["ambiguous"].reshape(shape).astype(bool)
    ever = arrays["ever_liquid"].reshape(shape).astype(bool)
    solid = arrays["final_solid"].reshape(shape).astype(bool)
    maximum = int(report["maximum_initial_owner"])
    lineage = np.zeros(shape, dtype=np.uint8)
    track = solid & ever
    lineage[track & (owner > 0) & (owner <= maximum)] = 1
    lineage[track & (owner > maximum)] = 2
    lineage[track & (ambiguous | (owner == 0))] = 3
    equiaxed = track & ~ambiguous & (owner > maximum)
    orientation = arrays["dominant_orientation"].reshape(shape).astype(float)
    orientation[~solid] = np.nan
    return {
        "lineage": lineage,
        "orientation": orientation,
        "equiaxed": equiaxed,
    }, report


def _panel_label(axis, label, *, inside=False):
    axis.text(
        0.02 if inside else -0.13,
        0.96 if inside else 1.04,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top" if inside else "bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#272727",
    )


def _image_xz(axis, lineage, label):
    y_index = lineage.shape[1] // 2
    axis.imshow(
        lineage[:, y_index, :],
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap=LINEAGE_CMAP,
        vmin=0,
        vmax=3,
        extent=(0.0, DOMAIN_MM[0], 0.0, DOMAIN_MM[2]),
    )
    axis.set_xlabel("$x$ (mm)")
    axis.set_ylabel("$z$ (mm)")
    _panel_label(axis, label, inside=True)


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
    _panel_label(axis, label, inside=True)
    _condition_label(axis, condition)


def _lineage_xz(axis, fields, y_index, label, condition):
    axis.imshow(
        fields["lineage"][:, y_index, :],
        origin="lower",
        interpolation="nearest",
        aspect="equal",
        cmap=LINEAGE_CMAP,
        vmin=0,
        vmax=3,
        extent=(0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    axis.set_xlabel("$x$ (µm)")
    axis.set_ylabel("$z$ (µm)")
    _panel_label(axis, label, inside=True)
    _condition_label(axis, condition)


def _image_yz(axis, lineage, x_index, label):
    axis.imshow(
        lineage[:, :, x_index],
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap=LINEAGE_CMAP,
        vmin=0,
        vmax=3,
        extent=(0.0, 1000.0 * DOMAIN_MM[1], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    axis.set_xlabel("$y$ (µm)")
    axis.set_ylabel("$z$ (µm)")
    _panel_label(axis, label, inside=True)


def _condition_label(axis, text):
    axis.text(
        0.97,
        0.04,
        text,
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color="#272727",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
    )


def _orientation_yz(axis, fields, x_index, label, condition):
    axis.imshow(
        fields["orientation"][:, :, x_index],
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap=ORIENTATION_CMAP,
        vmin=-0.5,
        vmax=19.5,
        extent=(0.0, 1000.0 * DOMAIN_MM[1], 0.0, 1000.0 * DOMAIN_MM[2]),
    )
    equiaxed = fields["equiaxed"][:, :, x_index]
    if np.any(equiaxed):
        axis.contour(
            equiaxed.astype(float),
            levels=[0.5],
            colors=["#171717"],
            linewidths=0.9,
            origin="lower",
            extent=(0.0, 1000.0 * DOMAIN_MM[1], 0.0, 1000.0 * DOMAIN_MM[2]),
        )
    axis.set_xlabel("$y$ (µm)")
    axis.set_ylabel("$z$ (µm)")
    _panel_label(axis, label, inside=True)
    _condition_label(axis, condition)


def _lineage_yz(axis, fields, x_index, label, condition):
    _image_yz(axis, fields["lineage"], x_index, label)
    axis.text(
        0.97,
        0.96,
        condition,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color="#272727",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
    )


def _density_rows(result_root):
    path = result_root / "03_density_scans" / "reports" / "density_rows.csv"
    return _read_csv(path) if path.exists() else []


def _float_rows(rows):
    converted = []
    for row in rows:
        converted.append(
            {
                **row,
                "density_m3": float(row["density_m3"]),
                "maximum_passing_band_um": float(row["maximum_passing_band_um"]),
                "raw_event_count": int(row["raw_event_count"]),
                "implanted_count": int(row["implanted_count"]),
                "survived_count": int(row["survived_count"]),
                "resolidified_fraction": float(row["resolidified_fraction"]),
                "resolidification_converged": str(
                    row["resolidification_converged"]
                ).lower()
                == "true",
                "cet_pass": str(row["cet_pass"]).lower() == "true",
            }
        )
    return converted


def _add_case_metrics(result_root, rows):
    for row in rows:
        case = (
            result_root
            / "03_density_scans"
            / row["parameter_name"]
            / f"density_{row['density_m3']:.3e}".replace("+", "")
            / "reports"
            / "report.json"
        )
        report = _read_json(case)
        cet = report["cet"]
        track_cells = max(int(cet["track_solid_cell_count"]), 1)
        row["equiaxed_fraction"] = cet["equiaxed_cell_count"] / track_cells
        row["ambiguous_fraction"] = (
            cet["ambiguous_unowned_cell_count"] / track_cells
        )
    return rows


def _selected_paths(result_root, parameter_name):
    base = result_root / "04_selected_series" / parameter_name
    return base / "numpy" / "final_lineage.npz", base / "reports" / "report.json"


def _control_paths(result_root):
    base = result_root / "01_controls" / SIM_TO_REAL_CODE_EFFECTIVE
    return base / "numpy" / "final_lineage.npz", base / "reports" / "report.json"


def _selected_section_rows(result_root, parameter_name):
    return _read_csv(
        result_root
        / "04_selected_series"
        / parameter_name
        / "reports"
        / "cet_sections.csv"
    )


def _render_density_figure(result_root, figure_base):
    control, _ = _case_fields(*_control_paths(result_root))
    code, code_report = _case_fields(
        *_selected_paths(result_root, SIM_TO_REAL_CODE_EFFECTIVE)
    )
    paper, _ = _case_fields(
        *_selected_paths(result_root, PAPER_RECONSTRUCTED_AK075)
    )
    rows = _add_case_metrics(
        result_root, _float_rows(_density_rows(result_root))
    )
    section_rows = _selected_section_rows(
        result_root, SIM_TO_REAL_CODE_EFFECTIVE
    )
    x_index = int(FIGURE_SECTION_X_MM / DOMAIN_MM[0] * code["lineage"].shape[2])
    x_index = min(max(x_index, 0), code["lineage"].shape[2] - 1)

    width_mm = 183.0
    width_in = width_mm / 25.4
    height_in = 112.0 / 25.4
    figure = plt.figure(figsize=(width_in, height_in), constrained_layout=True)
    grid = figure.add_gridspec(2, 4, height_ratios=(1.0, 1.15))
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[0, 2]),
        figure.add_subplot(grid[0, 3]),
        figure.add_subplot(grid[1, 0:2]),
        figure.add_subplot(grid[1, 2]),
        figure.add_subplot(grid[1, 3]),
    ]
    _orientation_yz(axes[0], control, x_index, "a", "No nucleation")
    _orientation_yz(axes[1], code, x_index, "b", "Code-effective")
    _lineage_yz(axes[2], code, x_index, "c", "Code-effective lineage")
    _orientation_yz(axes[3], paper, x_index, "d", "Paper comparator")

    labels = {
        SIM_TO_REAL_CODE_EFFECTIVE: "Code-effective",
        PAPER_RECONSTRUCTED_AK075: "Paper-reconstructed",
    }
    colors = {
        SIM_TO_REAL_CODE_EFFECTIVE: COLORS["code"],
        PAPER_RECONSTRUCTED_AK075: COLORS["paper"],
    }
    for name in (SIM_TO_REAL_CODE_EFFECTIVE, PAPER_RECONSTRUCTED_AK075):
        selected = sorted(
            (row for row in rows if row["parameter_name"] == name),
            key=lambda row: row["density_m3"],
        )
        density = np.asarray([row["density_m3"] for row in selected]) / 1.0e13
        equiaxed = np.asarray([row["equiaxed_fraction"] for row in selected])
        axes[4].plot(
            density,
            equiaxed,
            color=colors[name],
            marker="o",
            markersize=3.8,
            linewidth=1.5,
            label=labels[name],
        )
        for x_value, y_value, row in zip(density, equiaxed, selected):
            if not row["resolidification_converged"]:
                axes[4].plot(
                    x_value,
                    y_value,
                    marker="o",
                    markersize=3.8,
                    markerfacecolor="white",
                    markeredgecolor=colors[name],
                    linestyle="none",
                )
        axes[5].plot(
            density,
            [row["implanted_count"] for row in selected],
            color=colors[name],
            marker="o",
            markersize=3.3,
            linewidth=1.3,
        )
        axes[5].plot(
            density,
            [row["survived_count"] for row in selected],
            color=colors[name],
            marker="s",
            markersize=3.1,
            linewidth=1.1,
            linestyle="--",
        )
    axes[4].axhline(0.50, color=COLORS["neutral"], linewidth=1.0, linestyle=":")
    axes[4].set_xlabel("Site density ($10^{13}$ m$^{-3}$)")
    axes[4].set_ylabel("Equiaxed fraction")
    axes[4].set_ylim(0.0, 0.55)
    axes[4].legend(loc="upper left")
    _panel_label(axes[4], "e")
    axes[5].set_xlabel("Site density ($10^{13}$ m$^{-3}$)")
    axes[5].set_ylabel("Site count")
    axes[5].legend(
        handles=(
            mpl.lines.Line2D([], [], color="#272727", marker="o", label="Implanted"),
            mpl.lines.Line2D([], [], color="#272727", marker="s", linestyle="--", label="Survived"),
        ),
        loc="upper left",
    )
    _panel_label(axes[5], "f")

    x_um = np.asarray([float(row["x_um"]) for row in section_rows])
    axes[6].plot(
        x_um,
        [float(row["equiaxed_share"]) for row in section_rows],
        color=COLORS["equiaxed"],
        linewidth=1.3,
        label="Equiaxed",
    )
    axes[6].plot(
        x_um,
        [float(row["source_connected_columnar_share"]) for row in section_rows],
        color=COLORS["columnar"],
        linewidth=1.3,
        label="Columnar",
    )
    axes[6].plot(
        x_um,
        [float(row["ambiguous_unowned_share"]) for row in section_rows],
        color=COLORS["ambiguous"],
        linewidth=1.1,
        label="Ambiguous",
    )
    axes[6].axhline(0.50, color=COLORS["equiaxed"], linewidth=0.8, linestyle=":")
    axes[6].axhline(0.10, color=COLORS["columnar"], linewidth=0.8, linestyle=":")
    axes[6].axhline(0.05, color=COLORS["ambiguous"], linewidth=0.8, linestyle=":")
    axes[6].set_xlabel("$x$ (µm)")
    axes[6].set_ylabel("Track fraction")
    axes[6].set_ylim(0.0, 1.02)
    axes[6].legend(loc="upper right")
    _panel_label(axes[6], "g")

    lineage_legend = (
        Patch(facecolor=COLORS["columnar"], label="Columnar"),
        Patch(facecolor=COLORS["equiaxed"], label="Equiaxed"),
        Patch(facecolor=COLORS["ambiguous"], label="Ambiguous"),
        mpl.lines.Line2D(
            [], [], color="#171717", linewidth=1.0, label="Gaussian descendant"
        ),
    )
    axes[2].legend(
        handles=lineage_legend,
        loc="lower left",
        ncol=1,
        fontsize=5.0,
        handlelength=1.2,
        labelspacing=0.25,
        borderaxespad=0.4,
    )
    for axis in axes:
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style(axes)
    figure.savefig(figure_base.with_suffix(".svg"))
    figure.savefig(figure_base.with_suffix(".pdf"))
    figure.savefig(figure_base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    return {
        "archetype": "image plate + quant",
        "final_size_mm": [183.0, 112.0],
        "panels": 7,
        "source_density_rows": len(rows),
        "selected_x_index": x_index,
    }


def _render_code_effective_xz(result_root, figure_base):
    control, _ = _case_fields(*_control_paths(result_root))
    code, code_report = _case_fields(
        *_selected_paths(result_root, SIM_TO_REAL_CODE_EFFECTIVE)
    )
    y_index = code["lineage"].shape[1] // 2
    y_um = (y_index + 0.5) * 1000.0 * DOMAIN_MM[1] / code["lineage"].shape[1]
    density = float(code_report["density_m3"])

    figure = plt.figure(
        figsize=(183.0 / 25.4, 92.0 / 25.4), constrained_layout=True
    )
    grid = figure.add_gridspec(4, 1, height_ratios=(1.0, 1.0, 1.0, 0.22))
    axes = [figure.add_subplot(grid[index, 0]) for index in range(3)]
    legend_axis = figure.add_subplot(grid[3, 0])
    _orientation_xz(axes[0], control, y_index, "a", "No nucleation")
    _orientation_xz(
        axes[1],
        code,
        y_index,
        "b",
        f"Code-effective, {density / 1.0e14:.1f} × 10$^{{14}}$ m$^{{-3}}$",
    )
    _lineage_xz(axes[2], code, y_index, "c", "Code-effective lineage")
    for axis in axes[:2]:
        axis.tick_params(labelbottom=False)
    lineage_legend = (
        Patch(facecolor=COLORS["columnar"], label="Columnar"),
        Patch(facecolor=COLORS["equiaxed"], label="Equiaxed"),
        Patch(facecolor=COLORS["ambiguous"], label="Ambiguous"),
        mpl.lines.Line2D(
            [], [], color="#171717", linewidth=1.0, label="Gaussian descendant"
        ),
    )
    legend_axis.axis("off")
    legend_axis.legend(
        handles=lineage_legend,
        loc="center",
        ncol=4,
        fontsize=6.0,
        handlelength=1.5,
        columnspacing=1.5,
    )
    for axis in axes:
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style(axes)
    figure.savefig(figure_base.with_suffix(".svg"))
    figure.savefig(figure_base.with_suffix(".pdf"))
    figure.savefig(figure_base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    return {
        "archetype": "image plate",
        "final_size_mm": [183.0, 92.0],
        "panels": 3,
        "selected_y_index": y_index,
        "selected_y_um": y_um,
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "density_m3": density,
    }


def _render_radius_failure(result_root, figure_base):
    rows = _read_csv(
        result_root / "02_radius_gate" / "reports" / "radius_rows.csv"
    )
    width_mm = 89.0
    figure, axis = plt.subplots(
        figsize=(width_mm / 25.4, 62.0 / 25.4), constrained_layout=True
    )
    for name, color, label in (
        (SIM_TO_REAL_CODE_EFFECTIVE, COLORS["code"], "Code-effective"),
        (PAPER_RECONSTRUCTED_AK075, COLORS["paper"], "Paper-reconstructed"),
    ):
        radii = sorted({float(row["radius_um"]) for row in rows if row["parameter_name"] == name})
        survivors = [
            sum(
                str(row["site_pass"]).lower() == "true"
                for row in rows
                if row["parameter_name"] == name and float(row["radius_um"]) == radius
            )
            for radius in radii
        ]
        axis.plot(radii, survivors, color=color, marker="o", linewidth=1.5, label=label)
    axis.axhline(2.0, color=COLORS["neutral"], linewidth=1.0, linestyle=":")
    axis.set_xlabel("Nucleus radius (µm)")
    axis.set_ylabel("Passing sites")
    axis.set_ylim(-0.1, 3.1)
    axis.set_yticks((0, 1, 2, 3))
    axis.legend(loc="upper left")
    axis.grid(False)
    apply_relative_frame_style(axis)
    figure.savefig(figure_base.with_suffix(".svg"))
    figure.savefig(figure_base.with_suffix(".pdf"))
    figure.savefig(figure_base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    return {
        "archetype": "quantitative grid",
        "final_size_mm": [89.0, 62.0],
        "panels": 1,
        "source_radius_rows": len(rows),
    }


def render(result_root):
    result_root = Path(result_root)
    report = _read_json(result_root / "reports" / "report.json")
    figures = result_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure_base = figures / "ss316l_gaussian_cet_phase1"
    if _density_rows(result_root):
        qa = _render_density_figure(result_root, figure_base)
        xz_base = figures / "ss316l_code_effective_xz"
        xz_qa = _render_code_effective_xz(result_root, xz_base)
        xz_contract = {
            "core_conclusion": (
                "At the centerline x-z section, the frozen code-effective "
                "Gaussian population produces surviving local descendants "
                "without a continuous transverse equiaxed band."
            ),
            "archetype": xz_qa["archetype"],
            "backend": "Python",
            "exports": ["SVG", "PDF", "PNG 600 dpi"],
            "single_seed_contract": {"neper_seed": 1, "gaussian_bank_seed": 0},
            "image_integrity": (
                "centerline categorical fields; nearest-neighbor rendering; "
                "no interpolation or selective contrast"
            ),
            "qa": xz_qa,
        }
        xz_contract_path = figures / "ss316l_code_effective_xz_contract.json"
        xz_contract_path.write_text(
            json.dumps(xz_contract, indent=2), encoding="utf-8"
        )
        conclusion = (
            "The frozen code-effective SS316L contract "
            + ("reaches" if report["code_effective_lowest_passing_density_m3"] else "does not reach")
            + " strict lineage CET across the prescribed density scan."
        )
    else:
        qa = _render_radius_failure(result_root, figure_base)
        conclusion = "The frozen compact-sphere radius gate determines whether population CET tests are admissible."
    contract = {
        "core_conclusion": conclusion,
        "archetype": qa["archetype"],
        "backend": "Python",
        "exports": ["SVG", "PDF", "PNG 600 dpi"],
        "single_seed_contract": {"neper_seed": 1, "gaussian_bank_seed": 0},
        "image_integrity": "categorical lineage fields; nearest-neighbor rendering; no interpolation or selective contrast",
        "qa": qa,
    }
    _write = figures / "figure_contract.json"
    _write.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return {
        "svg": str(figure_base.with_suffix(".svg")),
        "pdf": str(figure_base.with_suffix(".pdf")),
        "png": str(figure_base.with_suffix(".png")),
        "contract": str(_write),
        **(
            {
                "code_effective_xz_svg": str(xz_base.with_suffix(".svg")),
                "code_effective_xz_pdf": str(xz_base.with_suffix(".pdf")),
                "code_effective_xz_png": str(xz_base.with_suffix(".png")),
                "code_effective_xz_contract": str(xz_contract_path),
            }
            if _density_rows(result_root)
            else {}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(render(arguments.result_root), indent=2))


if __name__ == "__main__":
    main()
