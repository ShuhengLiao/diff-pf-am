"""Publication-style figures for the SS316L low-q diagnostic probe."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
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


TEMPERATURE_COLORS = {
    800.0: "#355C9A",
    1000.0: "#527CB8",
    1200.0: "#8EAA78",
    1400.0: "#CE9A63",
    1600.0: "#CB5245",
}
CLASS_CMAP = ListedColormap(("#FFFFFF", "#6B83A6", "#E1B56A", "#C94949"))


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _panel_label(axis, label):
    axis.text(
        0.02,
        0.96,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#272727",
    )


def _style(axes):
    for axis in axes:
        axis.grid(False)
        axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style(axes)


def _save(figure, base):
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".png"), dpi=600)
    plt.close(figure)


def render_zero_dimensional_gate(result_root):
    """Render the decisive analytic gate when later stages are stopped."""
    result_root = Path(result_root)
    histories = _read_csv(
        result_root / "00_zero_d" / "reports" / "zero_d_history.csv"
    )
    cases = _read_csv(
        result_root / "00_zero_d" / "reports" / "zero_d_cases.csv"
    )
    width_mm, height_mm = 89.0, 62.0
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(width_mm / 25.4, height_mm / 25.4),
        constrained_layout=True,
    )
    eta_labels = {1.0e-12: "10^{-12}", 1.0e-6: "10^{-6}", 1.0e-2: "10^{-2}"}
    for eta0, color in ((1.0e-12, "#527CB8"), (1.0e-6, "#D95F59")):
        rows = [
            row
            for row in histories
            if float(row["temperature_K"]) == 1600.0
            and float(row["eta0"]) == eta0
            and float(row["time_s"]) <= 4.0e-4
        ]
        time_us = 1.0e6 * np.asarray([float(row["time_s"]) for row in rows])
        axes[0].plot(
            time_us,
            [float(row["q_numerical"]) for row in rows],
            color=color,
            linewidth=1.3,
            label=f"$\\eta_0={eta_labels[eta0]}$ numerical",
        )
        axes[0].plot(
            time_us,
            [float(row["q_analytic"]) for row in rows],
            color=color,
            linewidth=1.0,
            linestyle="--",
            label=f"$\\eta_0={eta_labels[eta0]}$ analytic",
        )
    axes[0].set_xlabel("Time (µs)")
    axes[0].set_ylabel("$q$")
    axes[0].legend(loc="center right", fontsize=5.5)
    _panel_label(axes[0], "a")

    for eta0, color, marker in (
        (1.0e-12, "#527CB8", "o"),
        (1.0e-6, "#D95F59", "s"),
        (1.0e-2, "#8EAA78", "^"),
    ):
        rows = sorted(
            [row for row in cases if float(row["eta0"]) == eta0],
            key=lambda row: float(row["temperature_K"]),
        )
        temperatures = np.asarray(
            [float(row["temperature_K"]) for row in rows], dtype=float
        )
        errors_percent = 100.0 * np.asarray(
            [float(row["maximum_relative_error_observable"]) for row in rows],
            dtype=float,
        )
        observable = errors_percent > 0.0
        axes[1].plot(
            temperatures[observable],
            errors_percent[observable],
            color=color,
            marker=marker,
            markersize=3.0,
            linewidth=1.1,
            label=f"$\\eta_0={eta_labels[eta0]}$",
        )
    axes[1].axhline(2.0, color="#333333", linewidth=0.9, linestyle="--")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Temperature (K)")
    axes[1].set_ylabel("Relative error (%)")
    axes[1].legend(loc="lower right", fontsize=5.5)
    _panel_label(axes[1], "b")
    _style(axes)
    output = result_root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    base = output / "ss316l_zero_d_stop_gate"
    _save(figure, base)
    contract = {
        "core_conclusion": (
            "The production four-substep discretization exceeds the prescribed "
            "two-percent continuous-recovery error gate at high temperature."
        ),
        "archetype": "quantitative grid",
        "backend": "Python",
        "exports": ["SVG", "PDF", "PNG 600 dpi"],
        "data_exclusions": [],
        "stopped_before_formal_1d_and_3d_attribution": True,
    }
    (output / "zero_d_stop_gate_contract.json").write_text(
        json.dumps(contract, indent=2) + "\n", encoding="utf-8"
    )
    return base


def render_recovery_resolution(result_root):
    """Render the 0D/1D quantitative evidence grid."""
    result_root = Path(result_root)
    histories = _read_csv(
        result_root / "00_zero_d" / "reports" / "zero_d_history.csv"
    )
    cases = _read_csv(result_root / "00_zero_d" / "reports" / "zero_d_cases.csv")
    one_d = _read_csv(result_root / "01_one_d" / "reports" / "one_d_cases.csv")
    width_mm, height_mm = 183.0, 118.0
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(width_mm / 25.4, height_mm / 25.4),
        constrained_layout=True,
    )
    axes = axes.ravel()
    for temperature, color in TEMPERATURE_COLORS.items():
        rows = [
            row
            for row in histories
            if float(row["temperature_K"]) == temperature
            and float(row["eta0"]) == 1.0e-6
        ]
        time_ms = 1000.0 * np.asarray([float(row["time_s"]) for row in rows])
        numerical = np.asarray([float(row["q_numerical"]) for row in rows])
        analytic = np.asarray([float(row["q_analytic"]) for row in rows])
        axes[0].plot(time_ms, numerical, color=color, linewidth=1.2, label=f"{temperature:g} K")
        axes[0].plot(time_ms, analytic, color=color, linewidth=0.8, linestyle="--")
    axes[0].set_xlim(0.0, 2.0)
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("$q$")
    axes[0].legend(ncol=2, loc="center right")
    _panel_label(axes[0], "a")

    for eta0, marker in ((1.0e-12, "o"), (1.0e-6, "s"), (1.0e-2, "^")):
        rows = sorted(
            [row for row in cases if float(row["eta0"]) == eta0],
            key=lambda row: float(row["temperature_K"]),
        )
        axes[1].plot(
            [float(row["temperature_K"]) for row in rows],
            [1000.0 * float(row["analytic_crossing_time_s"]) for row in rows],
            marker=marker,
            linewidth=1.2,
            markersize=3.2,
            label=f"$\\eta_0={eta0:g}$",
        )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Temperature (K)")
    axes[1].set_ylabel("Recovery time (ms)")
    axes[1].legend(loc="upper right")
    _panel_label(axes[1], "b")

    for variant, color, marker, label in (
        ("code_effective", "#3775BA", "o", "code $\\kappa_g$"),
        ("kappa_x10_diagnostic", "#D95F59", "s", "$10\\times\\kappa_g$"),
    ):
        rows = sorted(
            [
                row
                for row in one_d
                if row["variant"] == variant
                and float(row["temperature_K"]) == 1600.0
            ],
            key=lambda row: float(row["spacing_um"]),
        )
        spacing = [float(row["spacing_um"]) for row in rows]
        speed = [
            np.nan if not row["front_speed_um_per_s"] else float(row["front_speed_um_per_s"]) / 1000.0
            for row in rows
        ]
        cells = [float(row["interface_cells"]) for row in rows]
        axes[2].plot(spacing, speed, color=color, marker=marker, linewidth=1.2, markersize=3.2, label=label)
        axes[3].plot(spacing, cells, color=color, marker=marker, linewidth=1.2, markersize=3.2, label=label)
    axes[2].set_xscale("log", base=2)
    axes[2].invert_xaxis()
    axes[2].set_xlabel("Grid spacing (µm)")
    axes[2].set_ylabel("Front speed (mm s$^{-1}$)")
    axes[2].legend(loc="best")
    _panel_label(axes[2], "c")
    axes[3].set_xscale("log", base=2)
    axes[3].invert_xaxis()
    axes[3].axhspan(6.0, 8.0, color="#D7D7D7", alpha=0.55, linewidth=0.0)
    axes[3].set_xlabel("Grid spacing (µm)")
    axes[3].set_ylabel("Interface width (cells)")
    axes[3].legend(loc="best")
    _panel_label(axes[3], "d")
    _style(axes)
    output = result_root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    base = output / "ss316l_recovery_resolution"
    _save(figure, base)
    return base


def render_spatial_classification(result_root):
    """Render endpoint XZ maps and low-q composition."""
    result_root = Path(result_root)
    case_dirs = (
        result_root / "02_3d_no_nucleation",
        result_root / "03_3d_high_density",
    )
    reports = [_read_json(path / "reports" / "report.json") for path in case_dirs]
    arrays = [np.load(path / "numpy" / "final_fields.npz") for path in case_dirs]
    shape = tuple(reports[0]["grid_shape_zyx"])
    y_index = shape[1] // 2
    width_mm, height_mm = 183.0, 125.0
    figure = plt.figure(
        figsize=(width_mm / 25.4, height_mm / 25.4), constrained_layout=True
    )
    grid = figure.add_gridspec(3, 2, height_ratios=(1.0, 1.0, 1.25))
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
        figure.add_subplot(grid[2, 0]),
        figure.add_subplot(grid[2, 1]),
    ]
    extent = (0.0, 1000.0 * DOMAIN_MM[0], 0.0, 1000.0 * DOMAIN_MM[2])
    conditions = ("No nucleation", "1.5 × 10$^{14}$ m$^{-3}$")
    for index, (archive, condition) in enumerate(zip(arrays, conditions)):
        q = archive["q"][:, y_index, :]
        g_eta = archive["gradient_energy_per_mm2"][:, y_index, :]
        classes = archive["low_q_class"][:, y_index, :]
        axes[index].imshow(q, origin="lower", interpolation="nearest", aspect="equal", extent=extent, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[index].text(0.98, 0.05, condition, transform=axes[index].transAxes, ha="right", va="bottom", fontsize=6.5, fontweight="bold", color="#272727", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0})
        positive = g_eta[g_eta > 0.0]
        vmin = max(float(np.percentile(positive, 1.0)) if positive.size else 1.0e-8, 1.0e-8)
        vmax = max(float(np.percentile(positive, 99.0)) if positive.size else 1.0, vmin * 10.0)
        axes[2 + index].imshow(np.maximum(g_eta, vmin), origin="lower", interpolation="nearest", aspect="equal", extent=extent, cmap="magma", norm=LogNorm(vmin=vmin, vmax=vmax))
        axes[2 + index].contour(classes == 3, levels=[0.5], colors=["#2A78B8"], linewidths=0.7, origin="lower", extent=extent)
    for index, label in enumerate(("a", "b", "c", "d")):
        _panel_label(axes[index], label)
        axes[index].set_ylabel("$z$ (µm)" if index % 2 == 0 else "")
        if index >= 2:
            axes[index].set_xlabel("$x$ (µm)")
        else:
            axes[index].tick_params(labelbottom=False)

    categories = ("Thermal", "Interface", "Bulk")
    colors = ("#6B83A6", "#E1B56A", "#C94949")
    bottoms = np.zeros(2)
    for key, color, label in zip(
        ("thermal_liquid_cell_count", "interface_scale_low_q_cell_count", "bulk_low_q_cell_count"),
        colors,
        categories,
    ):
        values = []
        for report in reports:
            classification = report["classification"]
            values.append(100.0 * float(classification[key]) / max(float(classification["ever_liquid_cell_count"]), 1.0))
        axes[4].bar(np.arange(2), values, bottom=bottoms, width=0.62, color=color, label=label)
        bottoms += np.asarray(values)
    axes[4].set_xticks((0, 1), ("None", "High"))
    axes[4].set_xlabel("Nucleation density")
    axes[4].set_ylabel("Remelt volume (%)")
    axes[4].legend(loc="upper right")
    _panel_label(axes[4], "e")

    no_source = [report["classification"]["bulk_no_source_cell_count"] for report in reports]
    insufficient = [report["classification"]["bulk_insufficient_exposure_cell_count"] for report in reports]
    bulk = [report["classification"]["bulk_low_q_cell_count"] for report in reports]
    source_fraction = [100.0 * float(value) / max(float(total), 1.0) for value, total in zip(no_source, bulk)]
    insufficient_fraction = [100.0 * float(value) / max(float(total), 1.0) for value, total in zip(insufficient, bulk)]
    axes[5].bar(np.arange(2), source_fraction, width=0.62, color="#7C6AA6", label="No source")
    axes[5].bar(np.arange(2), insufficient_fraction, width=0.62, bottom=source_fraction, color="#D95F59", label="Insufficient exposure")
    axes[5].axhline(80.0, color="#333333", linewidth=0.9, linestyle="--")
    axes[5].set_xticks((0, 1), ("None", "High"))
    axes[5].set_xlabel("Nucleation density")
    axes[5].set_ylabel("Bulk attribution (%)")
    axes[5].legend(loc="lower right")
    _panel_label(axes[5], "f")
    _style(axes)
    output = result_root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    base = output / "ss316l_low_q_spatial_classification"
    _save(figure, base)
    for archive in arrays:
        archive.close()
    return base


def render_all(result_root):
    """Render both contracted figures and their machine-readable contract."""
    result_root = Path(result_root)
    first = render_recovery_resolution(result_root)
    second = render_spatial_classification(result_root)
    contract = {
        "core_conclusion": (
            "At kinetic scale one, separate low-temperature recovery loss and "
            "interface under-resolution from interface-scale low-q volume."
        ),
        "backend": "Python",
        "figure_1_archetype": "quantitative grid",
        "figure_2_archetype": "image plate + quant",
        "exports": ["SVG", "PDF", "PNG 600 dpi"],
        "data_exclusions": [],
        "image_integrity": "nearest-neighbor categorical and scalar XZ sections",
        "files": [str(first), str(second)],
    }
    path = result_root / "figures" / "figure_contract.json"
    path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return contract
