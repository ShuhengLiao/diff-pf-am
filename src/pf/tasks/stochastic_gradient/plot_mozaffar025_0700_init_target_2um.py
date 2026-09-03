"""Render the retained Mozaffar alpha-0.25 Init and 500-to-100 W Target.

Figure contract:
    Core conclusion: compare the natural high-dimensional initialization with
        the fixed High-to-Low Target in physical morphology space.
    Evidence: matched power profiles plus full and fixed-ROI center-XZ plates.
    Archetype/backend/export: line plot and image plates, matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from src.pf.tasks.stochastic_gradient import (
    plot_high_low_tanh_visualization_2um as morphology_plot,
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
from src.pf.tasks.stochastic_gradient.run_mozaffar025_0700_init_forward_2um import (
    ALPHA,
    CANDIDATE_SEED,
    CONTROLLER_SEED,
    POWER_SCALE_W,
    load_target_contract,
)


FIXED_BBOX = (0, 50, 4, 253)


def _load_init(path):
    required = (
        "eta",
        "maximum_temperature",
        "colors",
        "tau_visual",
        "raw_active",
        "P_active",
        "P_visual",
        "controller_alpha",
        "controller_seed",
        "power_scale_W",
        "fixed_velocity_mm_per_s",
        "candidate_seed",
        "target_seed",
        "shape_zyx",
        "spacing_mm",
        "xz_index",
        "liquidus_temperature",
        "fixed_observation_bbox",
    )
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise RuntimeError(f"Init archive is missing {missing}")
        state = {name: np.asarray(archive[name]) for name in required}
    shape = tuple(int(value) for value in state["shape_zyx"])
    checks = {
        "candidate_seed_2": int(state["candidate_seed"]) == CANDIDATE_SEED,
        "target_seed_1": int(state["target_seed"]) == 1,
        "controller_seed_1": int(state["controller_seed"]) == CONTROLLER_SEED,
        "alpha_025": float(state["controller_alpha"]) == ALPHA,
        "mapping_0700": float(state["power_scale_W"]) == POWER_SCALE_W,
        "velocity_700": float(state["fixed_velocity_mm_per_s"]) == 700.0,
        "bbox": tuple(int(value) for value in state["fixed_observation_bbox"])
        == FIXED_BBOX,
        "shape": shape == (50, 100, 260),
        "spacing": np.allclose(
            state["spacing_mm"], (0.002, 0.002, 0.002), rtol=0.0, atol=1.0e-12
        ),
        "power_shape": state["P_active"].shape == (134,),
        "visual_shape": state["P_visual"].shape
        == state["tau_visual"].shape
        == (257,),
        "bounded": bool(
            np.min(state["P_active"]) > 0.0
            and np.max(state["P_active"]) < 700.0
        ),
        "eta": state["eta"].shape[0] == int(np.prod(shape)),
        "maximum_temperature": state["maximum_temperature"].shape
        == (int(np.prod(shape)),),
        "finite": bool(
            np.all(np.isfinite(state["eta"]))
            and np.all(np.isfinite(state["maximum_temperature"]))
            and np.all(np.isfinite(state["P_visual"]))
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"invalid Mozaffar Init archive: {checks}")
    state["shape_zyx"] = shape
    state["spacing_mm"] = tuple(float(value) for value in state["spacing_mm"])
    state["xz_index"] = int(state["xz_index"])
    state["liquidus_temperature"] = float(state["liquidus_temperature"])
    return state


def _fields(eta, maximum_temperature, metadata, colors):
    problem = {
        "shape_zyx": metadata["shape_zyx"],
        "xz_index": metadata["xz_index"],
        "config": SimpleNamespace(
            spacing=metadata["spacing_mm"],
            nucleation=SimpleNamespace(
                liquidus_temperature=metadata["liquidus_temperature"]
            ),
        ),
    }
    return _cross_init_morphology_fields(
        problem,
        {"eta": eta, "maximum_temperature": maximum_temperature},
        colors,
    )


def render_power(init, target, path):
    _configure_style()
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 62.0 / 25.4))
    axis.plot(
        init["tau_visual"],
        init["P_visual"],
        color="#2166AC",
        label=r"Init $\alpha=0.25$",
    )
    axis.step(
        target["tau_visual"],
        target["target_P_visual"],
        where="post",
        color="#111111",
        label="Target",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 700.0)
    axis.set_xlabel(r"Normalized time $\tau$")
    axis.set_ylabel(r"$P$ (W)")
    axis.legend(loc="best", frameon=False)
    _style_axis(axis)
    figure.tight_layout(pad=0.6)
    _apply_relative_frame_style(axis)
    _save_png(figure, path)


def _render_pair(fields, init, path, *, roi):
    _configure_style()
    bbox = FIXED_BBOX if roi else (0, init["shape_zyx"][0], 0, init["shape_zyx"][2])
    extent = morphology_plot._physical_extent(bbox, init["spacing_mm"])
    roi_extent = morphology_plot._physical_extent(FIXED_BBOX, init["spacing_mm"])
    roi_box = (roi_extent[0], roi_extent[1], roi_extent[2], roi_extent[3])
    figure, axes = plt.subplots(
        1,
        2,
        squeeze=False,
        figsize=(183.0 / 25.4, 47.0 / 25.4),
        gridspec_kw={"wspace": 0.12},
    )
    for index, (axis, current, label) in enumerate(
        zip(axes[0], fields, ("Init", "Target"), strict=True)
    ):
        morphology_plot._draw_morphology(
            axis,
            _crop_morphology_fields(current, FIXED_BBOX) if roi else current,
            extent,
            label,
            show_z=index == 0,
            roi_box=None if roi else roi_box,
        )
    figure.subplots_adjust(
        left=0.07, right=0.995, bottom=0.24, top=0.84, wspace=0.12
    )
    _apply_relative_frame_style(axes[0])
    _save_png(figure, path)


def render_all(init_archive, target_archive, figure_dir):
    init = _load_init(init_archive)
    target = load_target_contract(target_archive)
    checks = {
        "shape": init["shape_zyx"] == target["shape_zyx"],
        "spacing": init["spacing_mm"] == target["spacing_mm"],
        "xz_index": init["xz_index"] == target["xz_index"],
        "liquidus": init["liquidus_temperature"]
        == target["liquidus_temperature"],
    }
    if not all(checks.values()):
        raise RuntimeError(f"Init and Target plotting metadata differ: {checks}")
    fields = (
        _fields(init["eta"], init["maximum_temperature"], init, init["colors"]),
        _fields(
            target["target_eta"],
            target["target_maximum_temperature"],
            init,
            init["colors"],
        ),
    )
    figures = Path(figure_dir).expanduser().resolve()
    paths = {
        "power": figures / "init_target_power_profiles.png",
        "full": figures / "init_target_full_with_roi_box.png",
        "roi": figures / "init_target_roi_morphology.png",
    }
    render_power(init, target, paths["power"])
    _render_pair(fields, init, paths["full"], roi=False)
    _render_pair(fields, init, paths["roi"], roi=True)
    for output in paths.values():
        print(output, flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-archive", required=True, type=Path)
    parser.add_argument("--target-archive", required=True, type=Path)
    parser.add_argument("--figure-dir", required=True, type=Path)
    arguments = parser.parse_args()
    render_all(arguments.init_archive, arguments.target_archive, arguments.figure_dir)


if __name__ == "__main__":
    main()
