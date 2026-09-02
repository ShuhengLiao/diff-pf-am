"""Render the symmetric High-to-Low Target, reference, and tanh run offline.

Figure contract:
    Core conclusion: determine whether the centered 750-to-250 W Target and
        lr=0.05 reduce bounded-tanh overshoot while preserving High-to-Low.
    Evidence: Target/reference/optimized morphology, loss against the
        cross-seed true-control reference, and raw/mapped controller histories.
    Archetype: image plate plus quantitative control trajectories.
    Backend/export: Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    plot_high_low_tanh_visualization_2um as base,
)
from src.pf.tasks.stochastic_gradient.plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um import (
    _crop_morphology_fields,
    _save_png,
)
from src.pf.tasks.stochastic_gradient.plot_mlp_time_control_2um import (
    _apply_relative_frame_style,
    _configure_style,
    _style_axis,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    _cross_init_morphology_fields,
)


FIXED_BBOX = (0, 50, 4, 253)


def _load_true_control(output_dir):
    output = Path(output_dir)
    summary_path = output / "reports" / "true_control_summary.json"
    state_path = output / "numpy" / "true_control_forward_state.npz"
    with summary_path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if not summary.get("complete") or not np.isfinite(
        float(summary["L_true_control"])
    ):
        raise RuntimeError("true-control summary is incomplete")
    with np.load(state_path, allow_pickle=False) as archive:
        required = (
            "eta",
            "maximum_temperature",
            "shape_zyx",
            "spacing_mm",
            "xz_index",
            "liquidus_temperature",
            "fixed_observation_bbox",
            "candidate_seed",
            "target_seed",
        )
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"true-control state is missing {missing}")
        state = {name: np.asarray(archive[name]) for name in required}
    shape = tuple(int(value) for value in state["shape_zyx"])
    if (
        state["eta"].shape[0] != int(np.prod(shape))
        or state["maximum_temperature"].shape != (int(np.prod(shape)),)
        or tuple(int(value) for value in state["fixed_observation_bbox"])
        != FIXED_BBOX
        or int(state["candidate_seed"]) != 2
        or int(state["target_seed"]) != 1
        or not np.all(np.isfinite(state["eta"]))
        or not np.all(np.isfinite(state["maximum_temperature"]))
    ):
        raise RuntimeError("true-control state contract changed")
    state["shape_zyx"] = shape
    state["spacing_mm"] = tuple(float(value) for value in state["spacing_mm"])
    state["xz_index"] = int(state["xz_index"])
    state["liquidus_temperature"] = float(state["liquidus_temperature"])
    return summary, state


def _true_control_fields(state, colors):
    problem = {
        "shape_zyx": state["shape_zyx"],
        "xz_index": state["xz_index"],
        "config": SimpleNamespace(
            spacing=state["spacing_mm"],
            nucleation=SimpleNamespace(
                liquidus_temperature=state["liquidus_temperature"]
            ),
        ),
    }
    return _cross_init_morphology_fields(
        problem,
        {
            "eta": state["eta"],
            "maximum_temperature": state["maximum_temperature"],
        },
        colors,
    )


def _render_morphology_plate(fields, labels, spacing_mm, path):
    _configure_style()
    extent = base._physical_extent(FIXED_BBOX, spacing_mm)
    width_mm = 146.0 if len(fields) == 1 else 183.0
    figure, axes = plt.subplots(
        1,
        len(fields),
        squeeze=False,
        figsize=(width_mm / 25.4, 47.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for index, (axis, current, label) in enumerate(
        zip(axes[0], fields, labels, strict=True)
    ):
        base._draw_morphology(
            axis,
            _crop_morphology_fields(current, FIXED_BBOX),
            extent,
            label,
            show_z=index == 0,
        )
    figure.subplots_adjust(
        left=0.08 if len(fields) == 1 else 0.07,
        right=0.995,
        bottom=0.24,
        top=0.84,
        wspace=0.12,
    )
    _apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def _load_trajectory(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["update"]) for row in rows] != list(range(11)):
        raise RuntimeError("trajectory must contain u0 through u10")
    losses = np.asarray([float(row["L_VGG"]) for row in rows])
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("trajectory contains non-finite losses")
    return np.arange(11, dtype=np.int32), losses


def render_loss(trajectory_path, true_control_loss, best_update, path):
    updates, losses = _load_trajectory(trajectory_path)
    _configure_style()
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.plot(
        updates,
        losses,
        color="#2166AC",
        marker="o",
        markersize=3.2,
        linewidth=1.35,
        label="Optimization",
    )
    axis.axhline(
        float(true_control_loss),
        color="#111111",
        linestyle="--",
        linewidth=1.2,
        label="True control",
    )
    axis.scatter(
        [best_update],
        [losses[best_update]],
        color="#B2182B",
        s=18.0,
        zorder=4,
        label=f"Best u{best_update}",
    )
    axis.set_xlim(0, 10)
    axis.set_xticks(np.arange(0, 11, 2))
    axis.set_xlabel("Update")
    axis.set_ylabel("VGG loss")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def _validate_symmetric_target(target_archive):
    with np.load(Path(target_archive), allow_pickle=False) as archive:
        power = np.asarray(archive["target_P_active"], dtype=np.float32)
        checks = {
            "seed": int(archive["target_seed"]) == 1,
            "high": float(archive["high_power_W"]) == 750.0,
            "low": float(archive["low_power_W"]) == 250.0,
            "front": np.array_equal(
                power[:67], np.full(67, 750.0, dtype=np.float32)
            ),
            "back": np.array_equal(
                power[67:], np.full(67, 250.0, dtype=np.float32)
            ),
            "bbox": tuple(
                int(value) for value in archive["fixed_observation_bbox"]
            )
            == FIXED_BBOX,
        }
    if power.shape != (134,) or not all(checks.values()):
        raise RuntimeError(f"symmetric Target check failed: {checks}")


def render_all(run_output, target_archive, true_control_output, figure_dir):
    output = Path(run_output)
    figures = Path(figure_dir)
    figures.mkdir(parents=True, exist_ok=True)
    _validate_symmetric_target(target_archive)
    summary = base._load_completed_summary(output)
    if float(summary["configuration"]["Adam"]["learning_rate"]) != 0.05:
        raise RuntimeError("plotter requires the lr=0.05 run")
    controls = base._load_controls(output / "numpy" / "control_curves.npz")
    states = base._load_forward_states(
        output / "numpy" / "morphology_forward_states.npz"
    )
    base._validate_target_alignment(target_archive, states, controls)
    raw_history = base._load_raw_history(
        output / "numpy" / "controller_params_history.npz",
        controls["tau_visual"],
        controls["P_history"],
    )
    true_summary, true_state = _load_true_control(true_control_output)
    if true_state["shape_zyx"] != states["shape_zyx"]:
        raise RuntimeError("true-control and optimization domains differ")

    best_update = int(summary["best_update"])
    initial_fields = base._morphology_fields(states, "initial")
    best_fields = base._morphology_fields(states, "best")
    final_fields = base._morphology_fields(states, "final")
    target_fields = base._morphology_fields(states, "target")
    true_fields = _true_control_fields(true_state, states["colors"])
    paths = {
        "target_roi": figures
        / "target_morphology_roi_high_to_low_750_250.png",
        "init_target_full": figures / "init_target_full_with_roi_box.png",
        "init_target_roi": figures / "init_target_roi_morphology.png",
        "loss": figures / "loss_trajectory.png",
        "power": figures / "power_over_updates.png",
        "power_heatmap": figures / "power_over_updates_heatmap.png",
        "raw": figures / "mlp_raw_over_updates.png",
        "best_final_target": figures
        / "morphology_best_u10_target_roi.png",
        "true_target": figures / "true_control_candidate_vs_target_roi.png",
    }
    _render_morphology_plate(
        [target_fields], ["Target"], states["spacing_mm"], paths["target_roi"]
    )
    base.render_morphology_pairs(
        states, paths["init_target_full"], paths["init_target_roi"]
    )
    render_loss(
        output / "reports" / "trajectory.csv",
        float(true_summary["L_true_control"]),
        best_update,
        paths["loss"],
    )
    base.render_power(
        controls["tau_visual"],
        controls["P_history"],
        controls["target_P_visual"],
        best_update,
        paths["power"],
    )
    base.render_power_heatmap(
        controls["tau_visual"],
        controls["P_history"],
        paths["power_heatmap"],
    )
    base.render_raw(
        controls["tau_visual"], raw_history, best_update, paths["raw"]
    )
    _render_morphology_plate(
        [best_fields, final_fields, target_fields],
        [f"Best u{best_update}", "u10", "Target"],
        states["spacing_mm"],
        paths["best_final_target"],
    )
    _render_morphology_plate(
        [true_fields, target_fields],
        ["True control, seed 2", "Target, seed 1"],
        states["spacing_mm"],
        paths["true_target"],
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-output", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--true-control-output", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    paths = render_all(
        arguments.run_output,
        arguments.target_archive,
        arguments.true_control_output,
        arguments.figure_dir,
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}))


if __name__ == "__main__":
    main()
