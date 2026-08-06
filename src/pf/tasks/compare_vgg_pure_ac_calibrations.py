"""Render the paired pure-AC calibration as an image plate plus trends.

Core conclusion: test whether the l_g--sigma_g coordinates preserve the masked
soft-VGG fit while avoiding width-coordinate collapse and producing visibly
thicker, more connected orientation domains than the raw control.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.icces_figs.plot_style import apply_relative_frame_style


METHOD_COLORS = {"raw": "#6B7280", "lg_sigma": "#2F6FB0"}
POSITION_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
DOUBLE_COLUMN_WIDTH_IN = 7.2047
EXPECTED_RENDERER = "edge_centered"
EXPECTED_NATIVE_SHAPE = (201, 201)
EXPECTED_SOFT_DEFINITION = "softmax_beta100_dynamic_solid_only_edge_centered"
EXPECTED_HARD_DEFINITION = "argmax_unmasked_edge_centered"
EXPECTED_ITERATIONS = 200


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#202020",
            "xtick.color": "#202020",
            "ytick.color": "#202020",
            "text.color": "#202020",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _save_figure(fig, stem):
    svg_path = stem.with_suffix(".svg")
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    return {
        "svg": str(svg_path),
        "pdf": str(pdf_path),
        "png": str(png_path),
    }


def _load_report(run_dir):
    path = Path(run_dir) / "reports" / "calibration.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _state_scalar(state, key):
    if key not in state:
        raise ValueError(f"state summary is missing {key!r}")
    return np.asarray(state[key]).item()


def _validate_boundary_contract(raw_report, new_report, states):
    for label, report in (("raw", raw_report), ("lg_sigma", new_report)):
        config = report.get("config", {})
        if config.get("n_iters") != EXPECTED_ITERATIONS:
            raise ValueError(
                f"{label} iteration budget is not {EXPECTED_ITERATIONS}"
            )
        if config.get("boundary_renderer") != EXPECTED_RENDERER:
            raise ValueError(f"{label} did not use edge-centered rendering")
        if tuple(config.get("boundary_native_shape", ())) != EXPECTED_NATIVE_SHAPE:
            raise ValueError(f"{label} boundary native shape is not (201, 201)")
        if config.get("soft_boundary_definition") != EXPECTED_SOFT_DEFINITION:
            raise ValueError(f"{label} soft-boundary definition does not match")
        if config.get("hard_boundary_definition") != EXPECTED_HARD_DEFINITION:
            raise ValueError(f"{label} hard-boundary definition does not match")
        if config.get("image_st") is not False or report.get("straight_through") is not False:
            raise ValueError(f"{label} image-ST contract does not match")

    for label, state in states.items():
        if _state_scalar(state, "boundary_renderer") != EXPECTED_RENDERER:
            raise ValueError(f"{label} state did not use edge-centered rendering")
        native_shape = tuple(
            np.asarray(state.get("boundary_native_shape", ()), dtype=np.int64)
        )
        if native_shape != EXPECTED_NATIVE_SHAPE:
            raise ValueError(f"{label} state native shape is not (201, 201)")
        if tuple(state["soft_boundary"].shape) != EXPECTED_NATIVE_SHAPE:
            raise ValueError(f"{label} soft boundary array is not (201, 201)")
        if tuple(state["hard_boundary"].shape) != EXPECTED_NATIVE_SHAPE:
            raise ValueError(f"{label} hard boundary array is not (201, 201)")
        if _state_scalar(state, "soft_boundary_definition") != EXPECTED_SOFT_DEFINITION:
            raise ValueError(f"{label} state soft-boundary definition does not match")
        if _state_scalar(state, "hard_boundary_definition") != EXPECTED_HARD_DEFINITION:
            raise ValueError(f"{label} state hard-boundary definition does not match")
        if bool(_state_scalar(state, "image_st")):
            raise ValueError(f"{label} state unexpectedly used image ST")


def _hard_boundary_metrics(state):
    valid = np.asarray(state["roi_mask"], dtype=bool)
    predicted = np.asarray(state["hard_roi"]) > 0.5
    target = np.asarray(state["experimental_roi"]) > 0.5
    true_positive = int(np.count_nonzero(predicted & target & valid))
    false_positive = int(np.count_nonzero(predicted & ~target & valid))
    false_negative = int(np.count_nonzero(~predicted & target & valid))
    predicted_positive = true_positive + false_positive
    target_positive = true_positive + false_negative
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / target_positive if target_positive else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    valid_count = int(np.count_nonzero(valid))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "boundary_density": predicted_positive / valid_count if valid_count else 0.0,
        "true_positive_pixels": true_positive,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "valid_roi_pixels": valid_count,
        "gate": False,
    }


def _support_indices(mask):
    indices = {}
    for axis, name in enumerate(("z", "y", "x")):
        reduce_axes = tuple(index for index in range(3) if index != axis)
        occupied = np.flatnonzero(np.any(mask, axis=reduce_axes))
        if occupied.size == 0:
            lower, upper = 0, mask.shape[axis] - 1
        else:
            lower, upper = int(occupied[0]), int(occupied[-1])
        selected = [
            int(round(lower + fraction * (upper - lower)))
            for fraction in POSITION_FRACTIONS
        ]
        indices[name] = selected
    return indices


def _orientation_rgb(state, plane, index):
    orientation = state["orientation_ids_zyx"]
    q = state["q_zyx"]
    colors = state["ipf_z_colors"]
    if plane == "YZ":
        ids = orientation[:, :, index]
        solid = q[:, :, index] >= 0.5
    elif plane == "XZ":
        ids = orientation[:, index, :]
        solid = q[:, index, :] >= 0.5
    elif plane == "XY":
        ids = orientation[index, :, :]
        solid = q[index, :, :] >= 0.5
    else:
        raise ValueError(f"unknown plane {plane!r}")
    rgb = np.asarray(colors[ids], dtype=np.float32)
    rgb[~solid] = 1.0
    return rgb


def _plot_trends(raw_dir, new_dir, figures_dir, *, new_complete):
    with np.load(Path(raw_dir) / "numpy" / "optimization_history.npz") as data:
        raw = {key: data[key] for key in data.files}
    with np.load(Path(new_dir) / "numpy" / "optimization_history.npz") as data:
        new = {key: data[key] for key in data.files}
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, 4.4094))
    series = (
        ("normalized_vgg_loss", "Normalized VGG loss"),
        ("lg_over_dx", "$l_g/\\Delta x$"),
        ("sigma_scale", "$\\sigma_g/\\sigma_{g,\\mathrm{ref}}$"),
        ("m_g", "$m_g$"),
    )
    for axis, (key, label) in zip(axes.flat, series):
        axis.plot(
            raw["iteration"], raw[key], color=METHOD_COLORS["raw"],
            linewidth=1.2, label="Raw",
        )
        axis.plot(
            new["iteration"], new[key], color=METHOD_COLORS["lg_sigma"],
            linewidth=1.2,
            label=(
                "$l_g$–$\\sigma_g$"
                if new_complete
                else "$l_g$–$\\sigma_g$ (aborted)"
            ),
        )
        axis.set_xlabel("Iteration")
        axis.set_ylabel(label)
        axis.grid(False)
    axes[0, 0].legend(loc="best", frameon=False)
    fig.tight_layout(pad=0.9, w_pad=1.2, h_pad=1.0)
    apply_relative_frame_style(axes.flat)
    paths = _save_figure(fig, figures_dir / "optimization_trends")
    plt.close(fig)
    return paths


def _plot_boundary_plate(states, figures_dir, *, new_complete):
    conditions = ("baseline", "raw", "lg_sigma")
    labels = (
        "Reference",
        "Raw-parameter best",
        (
            "$l_g$–$\\sigma_g$ best"
            if new_complete
            else "$l_g$–$\\sigma_g$ finite best"
        ),
    )
    target = states["baseline"]["experimental_roi"]
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE_COLUMN_WIDTH_IN, 3.7796))
    for row, boundary_kind in enumerate(("soft_roi", "hard_roi")):
        images = (target,) + tuple(
            states[condition][boundary_kind] for condition in conditions
        )
        for column, (axis, image) in enumerate(zip(axes[row], images)):
            axis.imshow(
                image,
                cmap="gray_r",
                vmin=0.0,
                vmax=1.0,
                origin="lower",
                interpolation="nearest",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                label = ("Experiment",) + labels
                axis.text(
                    0.5, 1.04, label[column], transform=axis.transAxes,
                    ha="center", va="bottom", fontsize=7, color="#202020",
                )
            if column == 0:
                axis.text(
                    -0.06, 0.5, ("Soft sim.", "Hard argmax")[row],
                    transform=axis.transAxes, ha="right", va="center",
                    rotation=90, fontsize=7, color="#202020",
                )
    fig.tight_layout(pad=0.4, w_pad=0.5)
    apply_relative_frame_style(axes.flat)
    paths = _save_figure(fig, figures_dir / "center_vgg_boundary")
    plt.close(fig)
    return paths


def _plot_slice_plate(states, plane, positions, figures_dir, *, new_complete):
    condition_order = ("baseline", "raw", "lg_sigma")
    condition_labels = (
        "Reference",
        "Raw-parameter best",
        (
            "$l_g$–$\\sigma_g$ best"
            if new_complete
            else "$l_g$–$\\sigma_g$ finite best"
        ),
    )
    fig, axes = plt.subplots(
        len(positions),
        len(condition_order),
        figsize=(5.1181, 6.6929),
        squeeze=False,
    )
    for row, position in enumerate(positions):
        for column, condition in enumerate(condition_order):
            axis = axes[row, column]
            axis.imshow(
                _orientation_rgb(states[condition], plane, position),
                origin="lower",
                interpolation="nearest",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.text(
                    0.5, 1.04, condition_labels[column],
                    transform=axis.transAxes, ha="center", va="bottom", fontsize=7,
                )
            if column == 0:
                axis.text(
                    -0.06, 0.5, f"{position}", transform=axis.transAxes,
                    ha="right", va="center", fontsize=6,
                )
    fig.tight_layout(pad=0.5, w_pad=0.45, h_pad=0.45)
    apply_relative_frame_style(axes.flat)
    paths = _save_figure(fig, figures_dir / f"orientation_slices_{plane.lower()}")
    plt.close(fig)
    return paths


def run(raw_dir, new_dir, out_dir):
    raw_dir = Path(raw_dir)
    new_dir = Path(new_dir)
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw_report = _load_report(raw_dir)
    new_report = _load_report(new_dir)
    if not raw_report["complete"]:
        raise RuntimeError("raw calibration must be computationally complete")

    states = {
        "baseline": _load_npz(raw_dir / "numpy" / "baseline_state_summary.npz"),
        "raw": _load_npz(raw_dir / "numpy" / "best_state_summary.npz"),
        "lg_sigma": _load_npz(new_dir / "numpy" / "best_state_summary.npz"),
    }
    _validate_boundary_contract(raw_report, new_report, states)
    for label, state in states.items():
        for key in ("q_zyx", "soft_boundary", "hard_boundary", "soft_roi", "hard_roi"):
            if not np.all(np.isfinite(state[key])):
                raise ValueError(f"{label} finite-best state contains nonfinite {key}")
    support = _support_indices(states["baseline"]["ever_melted_zyx"])
    _configure_style()
    outputs = {
        "optimization_trends": _plot_trends(
            raw_dir, new_dir, figures_dir, new_complete=new_report["complete"]
        ),
        "center_vgg_boundary": _plot_boundary_plate(
            states, figures_dir, new_complete=new_report["complete"]
        ),
        "orientation_slices_yz": _plot_slice_plate(
            states, "YZ", support["x"], figures_dir,
            new_complete=new_report["complete"],
        ),
        "orientation_slices_xz": _plot_slice_plate(
            states, "XZ", support["y"], figures_dir,
            new_complete=new_report["complete"],
        ),
        "orientation_slices_xy": _plot_slice_plate(
            states, "XY", support["z"], figures_dir,
            new_complete=new_report["complete"],
        ),
    }
    calibrations_complete = bool(raw_report["complete"] and new_report["complete"])
    comparison = {
        "complete": calibrations_complete,
        "postprocessing_complete": True,
        "raw_calibration_complete": bool(raw_report["complete"]),
        "lg_sigma_calibration_complete": bool(new_report["complete"]),
        "lg_sigma_aborted_reason": new_report["aborted_reason"],
        "lg_sigma_stopped_iteration": new_report["final"]["row"]["iteration"],
        "core_conclusion_tested": (
            "whether l_g-sigma_g preserves masked soft-VGG fit while avoiding "
            "width-coordinate collapse and visibly thickening connected domains"
        ),
        "figure_archetype": "image plate plus quantitative trends",
        "backend": "Python matplotlib",
        "iteration_budget": EXPECTED_ITERATIONS,
        "boundary_renderer": EXPECTED_RENDERER,
        "boundary_native_shape": list(EXPECTED_NATIVE_SHAPE),
        "soft_boundary_definition": EXPECTED_SOFT_DEFINITION,
        "hard_boundary_definition": EXPECTED_HARD_DEFINITION,
        "image_st": False,
        "center_boundary_plate": (
            "experimental target with solid-only soft ROI and unmasked argmax hard ROI"
        ),
        "hard_boundary_metrics": {
            condition: _hard_boundary_metrics(state)
            for condition, state in states.items()
        },
        "visual_morphology_gate": None,
        "slice_positions_from_ever_melted_support": support,
        "position_fractions": list(POSITION_FRACTIONS),
        "raw": {
            "initial_normalized_vgg_loss": raw_report["initial"]["normalized_vgg_loss"],
            "best_normalized_vgg_loss": raw_report["best_vgg"]["normalized_vgg_loss"],
            "best_total_iteration": raw_report["best_total"]["iteration"],
            "best_parameters": raw_report["best_total"]["parameters"],
        },
        "lg_sigma": {
            "initial_normalized_vgg_loss": new_report["initial"]["normalized_vgg_loss"],
            "best_normalized_vgg_loss": new_report["best_vgg"]["normalized_vgg_loss"],
            "best_total_iteration": new_report["best_total"]["iteration"],
            "best_parameters": new_report["best_total"]["parameters"],
            "width_coordinate_pass_lg_over_dx_ge_4p5": new_report[
                "width_coordinate_pass_lg_over_dx_ge_4p5"
            ],
            "width_claim_is_physical_measurement": new_report[
                "width_claim_is_physical_measurement"
            ],
        },
        "outputs": outputs,
    }
    report_path = reports_dir / "comparison.json"
    report_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, indent=2), flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--new-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.raw_dir, arguments.new_dir, arguments.out_dir)


if __name__ == "__main__":
    main()
