"""Diagnose native 5 um and 2 um hard morphology observation endpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.roi_vgg_design import (
    configure_vgg_target,
    roi_bounding_box,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    _morphology_fields,
    _morphology_observation_masks_from_xz,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
    build_2um_problem,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
    _draw_morphology,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    common_fixed_roi,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CAPACITY,
    INITIAL_PROCESS,
    TARGET_PROCESS,
    _boundary_image,
)
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


ENDPOINTS = (("Initial", INITIAL_PROCESS), ("Target", TARGET_PROCESS))


def _center_xz(values, shape):
    return np.asarray(values).reshape(shape)[:, shape[1] // 2, :]


def _run_endpoints(problem):
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=POC_N_STEPS,
        capacity=CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )

    def fixed_forward(process):
        return hard_forward(process, parameters)

    compiled = jax.jit(fixed_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    results = {}
    for label, process in ENDPOINTS:
        device_result, seconds = _run_compiled(
            compiled, jnp.asarray(process, dtype=jnp.float32)
        )
        result = jax.device_get(device_result)
        if not _hard_result_valid(result):
            raise RuntimeError(f"{label} hard forward failed software gates")
        results[label] = result
        print(f"forward {label}: {seconds:.3f} s", flush=True)
    return results


def _endpoint_arrays(problem, result):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta_xz = np.asarray(_eta_xz(result["eta"], shape), dtype=np.float32)
    final_temperature_xz = _center_xz(result["temperature"], shape)
    maximum_temperature_xz = _center_xz(result["maximum_temperature"], shape)
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    melted_xz, morphology_xz = _morphology_observation_masks_from_xz(
        eta_xz,
        final_temperature_xz,
        maximum_temperature_xz,
        liquidus,
    )
    return {
        "eta_xz": eta_xz,
        "phi_xz": np.sum(eta_xz, axis=-1),
        "final_temperature_xz": final_temperature_xz,
        "maximum_temperature_xz": maximum_temperature_xz,
        "melted_xz": np.asarray(melted_xz, dtype=bool),
        "morphology_xz": np.asarray(morphology_xz, dtype=bool),
        "final_nonliquid_xz": final_temperature_xz < liquidus,
    }


def _phi_statistics(arrays):
    phi = arrays["phi_xz"]
    melted = arrays["melted_xz"]
    low = phi < 0.99
    dominant = np.argmax(arrays["eta_xz"], axis=-1)
    interface = np.zeros_like(low)
    interface[:, 1:] |= dominant[:, 1:] != dominant[:, :-1]
    interface[:, :-1] |= dominant[:, 1:] != dominant[:, :-1]
    interface[1:, :] |= dominant[1:, :] != dominant[:-1, :]
    interface[:-1, :] |= dominant[1:, :] != dominant[:-1, :]
    quantiles = np.quantile(phi, (0.0, 0.01, 0.05, 0.5, 0.95, 1.0))
    return {
        "phi_min_p01_p05_p50_p95_max": [float(value) for value in quantiles],
        "phi_lt_0.99_global_fraction": float(np.mean(low)),
        "phi_lt_0.99_melted_fraction": float(np.mean(low[melted])),
        "phi_lt_0.99_interface_fraction": (
            float(np.mean(interface[low])) if np.any(low) else 0.0
        ),
        "melted_cells": int(np.count_nonzero(melted)),
        "morphology_cells": int(np.count_nonzero(arrays["morphology_xz"])),
        "final_liquid_cells": int(
            np.count_nonzero(~arrays["final_nonliquid_xz"])
        ),
    }


def _vgg_input(boundary):
    import torch

    values = torch.as_tensor(
        np.array(boundary, dtype=np.float32, copy=True)
    )[None, ...]
    prepared = vgg_bridge._prepare_images(
        torch, values, vgg_config.VGG_INPUT_SHAPE, "cpu"
    )
    return prepared[0, 0].detach().cpu().numpy()


def _analyze_resolution(label, problem, results):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    arrays = {
        endpoint: _endpoint_arrays(problem, result)
        for endpoint, result in results.items()
    }
    fixed_roi = common_fixed_roi(
        arrays["Initial"]["melted_xz"],
        arrays["Initial"]["morphology_xz"],
        arrays["Target"]["melted_xz"],
        arrays["Target"]["morphology_xz"],
    )
    thermal_roi = common_fixed_roi(
        arrays["Initial"]["melted_xz"],
        arrays["Initial"]["final_nonliquid_xz"],
        arrays["Target"]["melted_xz"],
        arrays["Target"]["final_nonliquid_xz"],
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    boundaries = {
        endpoint: _boundary_image(
            results[endpoint]["eta"],
            shape,
            fixed_roi,
            bounding_box,
            boundary_beta=10.0,
        )
        for endpoint, _ in ENDPOINTS
    }
    configure_vgg_target(boundaries["Target"], device="cpu")
    initial_components = vgg_bridge.components_np(boundaries["Initial"][None, ...])
    target_components = vgg_bridge.components_np(boundaries["Target"][None, ...])
    s0 = float(initial_components["style"])
    c0 = float(initial_components["content"])
    for endpoint, _ in ENDPOINTS:
        stats = _phi_statistics(arrays[endpoint])
        style = float(
            initial_components["style"]
            if endpoint == "Initial"
            else target_components["style"]
        )
        content = float(
            initial_components["content"]
            if endpoint == "Initial"
            else target_components["content"]
        )
        stats.update(
            {
                "resolution": label,
                "endpoint": endpoint,
                "style_hat": style / s0,
                "content_hat": content / c0,
                "L_VGG": 0.5 * style / s0 + 1.5 * content / c0,
            }
        )
        print(json.dumps(stats, sort_keys=True), flush=True)
    print(
        json.dumps(
            {
                "resolution": label,
                "roi_cells": int(np.count_nonzero(fixed_roi)),
                "thermal_roi_cells": int(np.count_nonzero(thermal_roi)),
                "roi_holes_from_phi_threshold": int(
                    np.count_nonzero(thermal_roi & ~fixed_roi)
                ),
                "bounding_box_z0_z1_x0_x1": list(bounding_box),
                "S0": s0,
                "C0": c0,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    fields = {
        endpoint: _morphology_fields(problem, results[endpoint], colors)
        for endpoint, _ in ENDPOINTS
    }
    vgg_inputs = {
        endpoint: _vgg_input(boundaries[endpoint]) for endpoint, _ in ENDPOINTS
    }
    return {
        "arrays": arrays,
        "fixed_roi": fixed_roi,
        "fields": fields,
        "vgg_inputs": vgg_inputs,
    }


def _save_figure(path, analyses):
    _configure_style()
    figure, axes = plt.subplots(
        4,
        3,
        figsize=(180.0 / 25.4, 116.0 / 25.4),
        gridspec_kw={"hspace": 0.45, "wspace": 0.20},
    )
    rows = []
    for resolution in ("5 um", "2 um"):
        for endpoint, _ in ENDPOINTS:
            rows.append((resolution, endpoint, analyses[resolution]))
    for row, (resolution, endpoint, analysis) in enumerate(rows):
        _draw_morphology(
            axes[row, 0],
            analysis["fields"][endpoint],
            show_x=row == 3,
            show_z=True,
        )
        axes[row, 1].imshow(
            analysis["fixed_roi"],
            origin="lower",
            interpolation="nearest",
            cmap="gray_r",
            extent=(0.0, 520.0, 0.0, 100.0),
            aspect="equal",
            vmin=0.0,
            vmax=1.0,
        )
        axes[row, 2].imshow(
            analysis["vgg_inputs"][endpoint],
            origin="lower",
            interpolation="nearest",
            cmap="gray",
            aspect="auto",
        )
        axes[row, 0].text(
            -0.25,
            0.5,
            f"{resolution}\n{endpoint}",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7.0,
            color="#111111",
        )
        for column in (1, 2):
            axis = axes[row, column]
            axis.set_xticks(())
            axis.set_yticks(())
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#202124")
                spine.set_linewidth(0.88)
    for column, name in enumerate(("Hard morphology", "Fixed ROI", "VGG tensor, channel 1")):
        axes[0, column].text(
            0.5,
            1.14,
            name,
            transform=axes[0, column].transAxes,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#111111",
        )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(output_dir, tesr_path):
    output = Path(output_dir).resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    problems = {
        "5 um": build_poc_problem(tesr_path),
        "2 um": build_2um_problem(),
    }
    analyses = {}
    for label, problem in problems.items():
        print(f"=== {label} ===", flush=True)
        analyses[label] = _analyze_resolution(
            label, problem, _run_endpoints(problem)
        )
    figure_path = figures / "morphology_observation_endpoints.png"
    _save_figure(figure_path, analyses)
    print(f"diagnostic_png={figure_path}", flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tesr", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr)
