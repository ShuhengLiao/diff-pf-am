"""Render the retained High-to-Low tanh run without rerunning simulation.

Figure contract:
    Core conclusion: show how the retained controller leaves its nearly
        constant initialization, develops a bounded High-to-Low schedule, and
        changes the retained Initial morphology relative to Target.
    Evidence: Initial/Target full and ROI morphology, raw controller history,
        mapped power history, and a mapped-power heatmap.
    Archetype: image plate plus quantitative control trajectories.
    Backend/export: Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    swiglu_time_control_0_1000_2um as controller,
)
from src.pf.tasks.stochastic_gradient.plot_high_low_kaiming_swiglu_event_only_0_1000_lr01_2um import (
    N_UPDATES,
    _crop_morphology_fields,
    _load_completed_summary,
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
EXPECTED_ROLES = ("initial", "best", "final", "target")
KEY_COLORS = {
    "initial": "#7F7F7F",
    "best": "#2166AC",
    "final": "#B2182B",
    "target": "#111111",
    "roi": "#D55E00",
}


def _load_controls(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        required = (
            "updates",
            "tau_visual",
            "P_history",
            "target_P_visual",
        )
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"control archive is missing {missing}")
        controls = {name: np.asarray(archive[name]) for name in required}
    if not np.array_equal(
        controls["updates"], np.arange(N_UPDATES + 1, dtype=np.int32)
    ):
        raise RuntimeError("control archive must contain ordered u0 through u10")
    if controls["tau_visual"].shape != (257,):
        raise RuntimeError("visual time grid must contain 257 points")
    if controls["P_history"].shape != (N_UPDATES + 1, 257):
        raise RuntimeError("power history must contain 11 x 257 values")
    if controls["target_P_visual"].shape != (257,):
        raise RuntimeError("Target power must contain 257 values")
    if not all(np.all(np.isfinite(value)) for value in controls.values()):
        raise RuntimeError("control archive contains nonfinite values")
    return controls


def _load_forward_states(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        required = (
            "schema_version",
            "state_roles",
            "eta",
            "maximum_temperature",
            "shape_zyx",
            "spacing_mm",
            "xz_index",
            "liquidus_temperature",
            "colors",
        )
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"forward-state archive is missing {missing}")
        states = {name: np.asarray(archive[name]) for name in required}
    if int(states["schema_version"]) != 1:
        raise RuntimeError("unsupported forward-state schema")
    roles = tuple(str(value) for value in states["state_roles"])
    if roles != EXPECTED_ROLES:
        raise RuntimeError("forward states must be Initial/Best/Final/Target")
    shape = tuple(int(value) for value in states["shape_zyx"])
    cells = int(np.prod(shape))
    if states["eta"].shape[:2] != (4, cells):
        raise RuntimeError("retained eta does not match shape_zyx")
    if states["maximum_temperature"].shape != (4, cells):
        raise RuntimeError("retained maximum temperature does not match shape_zyx")
    if not np.all(np.isfinite(states["eta"])) or not np.all(
        np.isfinite(states["maximum_temperature"])
    ):
        raise RuntimeError("retained morphology fields must be finite")
    states["state_roles"] = roles
    states["shape_zyx"] = shape
    states["spacing_mm"] = tuple(
        float(value) for value in states["spacing_mm"]
    )
    states["xz_index"] = int(states["xz_index"])
    states["liquidus_temperature"] = float(
        states["liquidus_temperature"]
    )
    return states


def _validate_target_alignment(target_path, states, controls):
    required = (
        "target_eta",
        "target_maximum_temperature",
        "target_P_visual",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "fixed_observation_bbox",
        "target_seed",
    )
    with np.load(Path(target_path), allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"Target archive is missing {missing}")
        target = {name: np.asarray(archive[name]) for name in required}
    target_index = states["state_roles"].index("target")
    checks = {
        "eta": np.array_equal(states["eta"][target_index], target["target_eta"]),
        "maximum_temperature": np.array_equal(
            states["maximum_temperature"][target_index],
            target["target_maximum_temperature"],
        ),
        "shape": np.array_equal(states["shape_zyx"], target["shape_zyx"]),
        "spacing": np.array_equal(states["spacing_mm"], target["spacing_mm"]),
        "xz_index": states["xz_index"] == int(target["xz_index"]),
        "liquidus": states["liquidus_temperature"]
        == float(target["liquidus_temperature"]),
        "bbox": tuple(int(value) for value in target["fixed_observation_bbox"])
        == FIXED_BBOX,
        "seed": int(target["target_seed"]) == 1,
        "power": np.array_equal(
            controls["target_P_visual"], target["target_P_visual"]
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"retained Target alignment failed for {failed}")


def _load_raw_history(path, tau, expected_power):
    with np.load(Path(path), allow_pickle=False) as archive:
        if not np.array_equal(
            archive["updates"], np.arange(N_UPDATES + 1, dtype=np.int32)
        ):
            raise RuntimeError("parameter history must contain ordered u0 through u10")
        parameter_arrays = {
            name: np.asarray(archive[f"CONTROLLER_P_{name}"], dtype=np.float32)
            for name in controller.PARAMETER_NAMES
        }
    raw_history = []
    mapped_history = []
    for update in range(N_UPDATES + 1):
        parameters = controller.parameters_from_host(
            {
                "P": {
                    name: values[update]
                    for name, values in parameter_arrays.items()
                }
            }
        )
        raw = np.asarray(
            controller.apply_mlp(parameters["P"], tau), dtype=np.float32
        )
        mapped = np.asarray(
            controller.bounded_control(
                raw, controller.POWER_MIN_W, controller.POWER_MAX_W
            ),
            dtype=np.float32,
        )
        raw_history.append(raw)
        mapped_history.append(mapped)
    raw_history = np.stack(raw_history)
    mapped_history = np.stack(mapped_history)
    if not np.all(np.isfinite(raw_history)):
        raise RuntimeError("raw controller history contains nonfinite values")
    np.testing.assert_allclose(
        mapped_history,
        expected_power,
        rtol=2.0e-6,
        atol=2.0e-4,
        err_msg="saved parameters do not close through the tanh power mapping",
    )
    return raw_history


def _morphology_fields(states, role):
    index = states["state_roles"].index(role)
    config = SimpleNamespace(
        spacing=states["spacing_mm"],
        nucleation=SimpleNamespace(
            liquidus_temperature=states["liquidus_temperature"]
        ),
    )
    problem = {
        "shape_zyx": states["shape_zyx"],
        "xz_index": states["xz_index"],
        "config": config,
    }
    return _cross_init_morphology_fields(
        problem,
        {
            "eta": states["eta"][index],
            "maximum_temperature": states["maximum_temperature"][index],
        },
        states["colors"],
    )


def _physical_extent(bbox, spacing_mm):
    z0, z1, x0, x1 = bbox
    dz_um, _, dx_um = (1000.0 * value for value in spacing_mm)
    return (x0 * dx_um, x1 * dx_um, z0 * dz_um, z1 * dz_um)


def _draw_morphology(axis, fields, extent, label, *, show_z, roi_box=None):
    axis.imshow(
        fields["orientation_rgb"],
        origin="lower",
        interpolation="nearest",
        extent=extent,
        aspect="equal",
    )
    axis.imshow(
        fields["boundary_rgba"],
        origin="lower",
        interpolation="nearest",
        extent=extent,
        aspect="equal",
    )
    if roi_box is not None:
        x0, x1, z0, z1 = roi_box
        axis.add_patch(
            Rectangle(
                (x0, z0),
                x1 - x0,
                z1 - z0,
                fill=False,
                edgecolor=KEY_COLORS["roi"],
                linewidth=0.9,
                linestyle="--",
                clip_on=False,
                zorder=5,
            )
        )
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])
    axis.set_xlabel(r"$x$ (µm)")
    axis.set_ylabel(r"$z$ (µm)" if show_z else "")
    axis.tick_params(labelleft=show_z)
    axis.text(
        0.5,
        1.04,
        label,
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.0,
        color="#111111",
    )
    _style_axis(axis)


def render_morphology_pairs(states, full_path, roi_path):
    _configure_style()
    full_bbox = (0, states["shape_zyx"][0], 0, states["shape_zyx"][2])
    full_extent = _physical_extent(full_bbox, states["spacing_mm"])
    roi_extent = _physical_extent(FIXED_BBOX, states["spacing_mm"])
    roi_box = (roi_extent[0], roi_extent[1], roi_extent[2], roi_extent[3])
    full_fields = [
        _morphology_fields(states, role) for role in ("initial", "target")
    ]

    figure, axes = plt.subplots(
        1,
        2,
        squeeze=False,
        figsize=(183.0 / 25.4, 47.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for index, (axis, fields, label) in enumerate(
        zip(axes[0], full_fields, ("Initial", "Target"))
    ):
        _draw_morphology(
            axis,
            fields,
            full_extent,
            label,
            show_z=index == 0,
            roi_box=roi_box,
        )
    figure.subplots_adjust(left=0.07, right=0.995, bottom=0.24, top=0.84, wspace=0.12)
    _apply_relative_frame_style(axes[0])
    _save_png(figure, full_path)

    figure, axes = plt.subplots(
        1,
        2,
        squeeze=False,
        figsize=(183.0 / 25.4, 47.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for index, (axis, fields, label) in enumerate(
        zip(axes[0], full_fields, ("Initial", "Target"))
    ):
        _draw_morphology(
            axis,
            _crop_morphology_fields(fields, FIXED_BBOX),
            roi_extent,
            label,
            show_z=index == 0,
        )
    figure.subplots_adjust(left=0.07, right=0.995, bottom=0.24, top=0.84, wspace=0.12)
    _apply_relative_frame_style(axes[0])
    _save_png(figure, roi_path)


def _plot_update_family(axis, tau, values, best_update):
    colors = plt.get_cmap("Blues")(np.linspace(0.25, 0.85, N_UPDATES + 1))
    for update in range(N_UPDATES + 1):
        axis.plot(tau, values[update], color=colors[update], linewidth=0.65)
    axis.plot(
        tau,
        values[0],
        color=KEY_COLORS["initial"],
        linestyle="--",
        linewidth=1.35,
        label="u0",
    )
    axis.plot(
        tau,
        values[best_update],
        color=KEY_COLORS["best"],
        linewidth=1.55,
        label=f"Best u{best_update}",
    )
    axis.plot(
        tau,
        values[N_UPDATES],
        color=KEY_COLORS["final"],
        linewidth=1.55,
        label="u10",
    )


def render_raw(tau, raw_history, best_update, path):
    _configure_style()
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    _plot_update_family(axis, tau, raw_history, best_update)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"Raw output $z$")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_power(tau, power_history, target, best_update, path):
    _configure_style()
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    _plot_update_family(axis, tau, power_history, best_update)
    axis.step(
        tau,
        target,
        where="post",
        color=KEY_COLORS["target"],
        linewidth=1.35,
        label="Target",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1000.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    handles, labels = axis.get_legend_handles_labels()
    order = [labels.index(name) for name in ("Target", "u0", f"Best u{best_update}", "u10")]
    axis.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="best",
        frameon=False,
        ncol=2,
    )
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_power_heatmap(tau, power_history, path):
    _configure_style()
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    image = axis.imshow(
        power_history,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=(float(tau[0]), float(tau[-1]), -0.5, N_UPDATES + 0.5),
        cmap="cividis",
        vmin=0.0,
        vmax=1000.0,
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(-0.5, N_UPDATES + 0.5)
    axis.set_yticks(np.arange(N_UPDATES + 1))
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel("Update")
    _style_axis(axis)
    colorbar = figure.colorbar(image, ax=axis, pad=0.03)
    colorbar.set_label(r"$P$ (W)")
    colorbar.ax.tick_params(direction="in", top=False, right=False)
    colorbar.outline.set_edgecolor("#202124")
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def render_all(run_output, target_archive, figure_dir):
    output = Path(run_output)
    figures = Path(figure_dir)
    summary = _load_completed_summary(output)
    if tuple(summary["configuration"]["fixed_bbox_z0_z1_x0_x1"]) != FIXED_BBOX:
        raise RuntimeError("fixed morphology ROI changed")
    if tuple(summary["configuration"]["power_bounds_W"]) != (0.0, 1000.0):
        raise RuntimeError("plotter requires the tanh 0--1000 W run")
    controls = _load_controls(output / "numpy" / "control_curves.npz")
    states = _load_forward_states(
        output / "numpy" / "morphology_forward_states.npz"
    )
    _validate_target_alignment(target_archive, states, controls)
    raw_history = _load_raw_history(
        output / "numpy" / "controller_params_history.npz",
        controls["tau_visual"],
        controls["P_history"],
    )
    paths = {
        "full_morphology": figures / "init_target_full_with_roi_box.png",
        "roi_morphology": figures / "init_target_roi_morphology.png",
        "raw": figures / "mlp_raw_over_updates.png",
        "power": figures / "power_over_updates.png",
        "power_heatmap": figures / "power_over_updates_heatmap.png",
    }
    render_morphology_pairs(
        states, paths["full_morphology"], paths["roi_morphology"]
    )
    best_update = int(summary["best_update"])
    render_raw(
        controls["tau_visual"], raw_history, best_update, paths["raw"]
    )
    render_power(
        controls["tau_visual"],
        controls["P_history"],
        controls["target_P_visual"],
        best_update,
        paths["power"],
    )
    render_power_heatmap(
        controls["tau_visual"], controls["P_history"], paths["power_heatmap"]
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-output", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    paths = render_all(
        arguments.run_output, arguments.target_archive, arguments.figure_dir
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}))


if __name__ == "__main__":
    main()
