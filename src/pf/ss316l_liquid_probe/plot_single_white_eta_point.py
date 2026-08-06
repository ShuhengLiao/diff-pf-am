"""Extract one interior low-q point and plot its raw orientation channels."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.ss316l_design.parameters import LIQUIDUS_TEMPERATURE_K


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
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _deepest_point(mask, spacing_zx_um):
    labels, count = ndimage.label(
        np.asarray(mask, dtype=bool),
        structure=ndimage.generate_binary_structure(2, 1),
    )
    if count == 0:
        raise RuntimeError("the center section contains no final low-q cells")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    component_id = int(np.argmax(sizes))
    component = labels == component_id
    depth = ndimage.distance_transform_edt(
        component, sampling=tuple(float(value) for value in spacing_zx_um)
    )
    maximum_depth = float(np.max(depth))
    candidates = np.argwhere(np.isclose(depth, maximum_depth))
    centroid = np.argwhere(component).mean(axis=0)
    point = candidates[
        np.argmin(np.sum((candidates - centroid[None, :]) ** 2, axis=1))
    ]
    return point.astype(np.int32), int(sizes[component_id]), maximum_depth


def extract_and_render(final_fields_path, case_report_path, output_dir):
    """Select the deepest point of the largest center-section white component."""
    final_fields_path = Path(final_fields_path)
    case_report_path = Path(case_report_path)
    output_dir = Path(output_dir)
    arrays = np.load(final_fields_path)
    case_report = json.loads(case_report_path.read_text(encoding="utf-8"))
    shape = tuple(int(value) for value in case_report["grid_shape_zyx"])
    spacing_zyx_um = tuple(float(value) for value in case_report["spacing_zyx_um"])
    eta = np.asarray(arrays["eta"], dtype=np.float32).reshape(shape + (-1,))
    q = np.asarray(arrays["q"], dtype=np.float32).reshape(shape)
    temperature = np.asarray(arrays["temperature_K"], dtype=np.float32).reshape(shape)
    ever_liquid = np.asarray(arrays["ever_liquid"], dtype=bool).reshape(shape)
    y_index = shape[1] // 2
    white_xz = (
        ever_liquid[:, y_index, :]
        & (q[:, y_index, :] < 0.5)
        & (temperature[:, y_index, :] < LIQUIDUS_TEMPERATURE_K)
    )
    (z_index, x_index), component_cells, depth_um = _deepest_point(
        white_xz,
        (spacing_zyx_um[0], spacing_zyx_um[2]),
    )
    z_index = int(z_index)
    x_index = int(x_index)
    eta_point = eta[z_index, y_index, x_index].astype(float)
    eta_squared = eta_point**2
    q_point = float(np.sum(eta_squared))
    shares = eta_squared / q_point if q_point > 0.0 else np.zeros_like(eta_point)
    order = np.argsort(shares)[::-1]
    ranks = np.empty(order.size, dtype=np.int32)
    ranks[order] = np.arange(1, order.size + 1)
    top_channel = int(order[0])

    x_um = (x_index + 0.5) * spacing_zyx_um[2]
    y_um = (y_index + 0.5) * spacing_zyx_um[1]
    z_um = (z_index + 0.5) * spacing_zyx_um[0]
    rows = [
        {
            "channel": int(channel),
            "eta": float(eta_point[channel]),
            "eta_squared": float(eta_squared[channel]),
            "eta_squared_share": float(shares[channel]),
            "rank_by_eta_squared": int(ranks[channel]),
        }
        for channel in range(eta_point.size)
    ]
    report = {
        "task": "single representative SS316L low-q orientation-channel probe",
        "formal_attribution": False,
        "selection": (
            "deepest cell in the largest four-connected final low-q component "
            "of the center x-z section"
        ),
        "z_index": z_index,
        "y_index": y_index,
        "x_index": x_index,
        "x_um": float(x_um),
        "y_um": float(y_um),
        "z_um": float(z_um),
        "temperature_K": float(temperature[z_index, y_index, x_index]),
        "q": q_point,
        "white_component_cell_count": component_cells,
        "depth_inside_component_um": depth_um,
        "top_channel": top_channel,
        "top_share": float(shares[top_channel]),
        "second_channel": int(order[1]),
        "second_share": float(shares[order[1]]),
        "effective_channel_count": (
            float(1.0 / np.sum(shares**2)) if q_point > 0.0 else 0.0
        ),
        "strict_zero": bool(q_point == 0.0),
        "eta": [float(value) for value in eta_point],
    }

    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "single_white_eta_channels.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (reports_dir / "single_white_eta_point.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    positive = eta_point > 0.0
    if not np.any(positive):
        raise RuntimeError("selected point has no positive eta channel")
    lower = max(float(np.min(eta_point[positive])) * 0.5, 1.0e-20)
    channels = np.arange(eta_point.size)
    colors = np.full(eta_point.size, "#9AA9BA", dtype=object)
    colors[top_channel] = "#D95F59"
    figure, axis = plt.subplots(
        figsize=(89.0 / 25.4, 62.0 / 25.4), constrained_layout=True
    )
    axis.vlines(channels, lower, np.maximum(eta_point, lower), colors=colors, linewidth=1.4)
    axis.scatter(channels, np.maximum(eta_point, lower), color=colors, s=18, zorder=3)
    axis.set_yscale("log")
    axis.set_xlim(-0.8, eta_point.size - 0.2)
    axis.set_ylim(lower, float(np.max(eta_point)) * 2.2)
    axis.set_xticks((0, 4, 9, 14, 19))
    axis.set_xlabel("Orientation channel")
    axis.set_ylabel(r"Raw $\eta_i$")
    axis.text(
        0.97,
        0.94,
        f"$q={q_point:.3e}$\n$(x,y,z)=({x_um:.0f},{y_um:.0f},{z_um:.0f})$ µm",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color="#272727",
    )
    axis.text(
        0.02,
        0.96,
        "a",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#272727",
    )
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False)
    apply_relative_frame_style((axis,))
    base = figures_dir / "ss316l_single_white_eta_point"
    figure.savefig(base.with_suffix(".svg"))
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".png"), dpi=600)
    plt.close(figure)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-fields", type=Path, required=True)
    parser.add_argument("--case-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    extract_and_render(
        arguments.final_fields,
        arguments.case_report,
        arguments.output_dir,
    )


if __name__ == "__main__":
    main()
