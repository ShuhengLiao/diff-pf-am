"""Compare the production 2 um u0 VGG gradient under three frozen ROIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np


ROI_MODES = (
    "current_intersection",
    "target_melt",
    "target_bbox",
)


def build_roi_spec(
    roi_mode,
    initial_melted,
    initial_final_below_liquidus,
    target_melted,
    target_final_below_liquidus,
    *,
    padding=1,
):
    """Return one frozen native-XZ support and its exclusive padded bbox."""
    from src.pf.ss316l_design.roi_vgg_design import roi_bounding_box

    arrays = tuple(
        np.asarray(value, dtype=bool)
        for value in (
            initial_melted,
            initial_final_below_liquidus,
            target_melted,
            target_final_below_liquidus,
        )
    )
    if arrays[0].ndim != 2 or any(value.shape != arrays[0].shape for value in arrays):
        raise ValueError("ROI inputs must share one nonempty two-dimensional shape")
    target_support = arrays[2] & arrays[3]
    if roi_mode == "current_intersection":
        support = arrays[0] & arrays[1] & target_support
        bounding_box = roi_bounding_box(support, padding=padding)
    elif roi_mode == "target_melt":
        support = target_support
        bounding_box = roi_bounding_box(support, padding=padding)
    elif roi_mode == "target_bbox":
        bounding_box = roi_bounding_box(target_support, padding=padding)
        z0, z1, x0, x1 = bounding_box
        support = np.zeros_like(target_support)
        support[z0:z1, x0:x1] = True
    else:
        raise ValueError(f"unknown roi_mode {roi_mode!r}")
    if not np.any(support):
        raise ValueError(f"{roi_mode} support is empty")
    return {
        "roi_mode": roi_mode,
        "support": support,
        "bounding_box": tuple(int(value) for value in bounding_box),
    }


def bbox_physical_range_um(bounding_box, spacing_um):
    """Map exclusive cell indices to physical cell-edge ranges."""
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    spacing = float(spacing_um)
    return {
        "x_um": (spacing * x0, spacing * x1),
        "z_um": (spacing * z0, spacing * z1),
    }


def physical_gradient(gradient_q, process):
    """Convert log-control derivatives to dL/dP and dL/dv."""
    gradient = np.asarray(gradient_q, dtype=np.float64)
    values = np.asarray(process, dtype=np.float64)
    if gradient.shape != (2,) or values.shape != (2,) or np.any(values <= 0.0):
        raise ValueError("gradient_q and process must be positive-control pairs")
    return gradient / values


def descent_direction(derivative):
    value = float(derivative)
    if value > 0.0:
        return "down"
    if value < 0.0:
        return "up"
    return "unchanged"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _vgg_input_before_normalization(vgg_bridge, boundary):
    """Return the configured flip/resize output before ImageNet normalization."""
    settings = vgg_bridge._require_settings()
    cache = vgg_bridge._ensure_cache()
    torch = cache["torch"]
    values = torch.as_tensor(
        np.asarray(boundary, dtype=np.float32)[None, ...],
        dtype=torch.float32,
        device=cache["device"],
    )
    normalized = vgg_bridge._prepare_images(
        torch,
        values,
        settings["input_shape"],
        cache["device"],
        settings["vertical_flip"],
    )
    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        dtype=torch.float32,
        device=cache["device"],
    )[None, :, None, None]
    std = torch.tensor(
        [0.229, 0.224, 0.225],
        dtype=torch.float32,
        device=cache["device"],
    )[None, :, None, None]
    image = normalized * std + mean
    return image[0, 0].detach().cpu().numpy().astype(np.float32)


def _style_axis(axis):
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    axis.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=False,
        right=False,
        width=0.8,
        colors="#202124",
        labelsize=6.5,
    )
    axis.grid(False)
    axis.set_facecolor("white")


def _save_comparison_figure(path, roi_specs, target_boundaries, vgg_inputs, spacing_um):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.linewidth": 0.8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(
        len(ROI_MODES),
        3,
        figsize=(183.0 / 25.4, 145.0 / 25.4),
        constrained_layout=True,
    )
    column_labels = (
        "Observation support",
        "Target before resize",
        "Target VGG input",
    )
    for column, label in enumerate(column_labels):
        axes[0, column].set_title(label, fontsize=8.0, color="#202124", pad=4.0)

    full_shape = roi_specs[ROI_MODES[0]]["support"].shape
    full_extent = (
        0.0,
        full_shape[1] * float(spacing_um),
        0.0,
        full_shape[0] * float(spacing_um),
    )
    for row, roi_mode in enumerate(ROI_MODES):
        spec = roi_specs[roi_mode]
        boundary = target_boundaries[roi_mode]
        vgg_input = vgg_inputs[roi_mode]
        physical = bbox_physical_range_um(spec["bounding_box"], spacing_um)
        x0, x1 = physical["x_um"]
        z0, z1 = physical["z_um"]

        axes[row, 0].imshow(
            spec["support"],
            origin="lower",
            extent=full_extent,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="auto",
        )
        axes[row, 1].imshow(
            boundary,
            origin="lower",
            extent=(x0, x1, z0, z1),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="auto",
        )
        axes[row, 2].imshow(
            vgg_input,
            origin="upper",
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="auto",
        )
        metadata = (
            f"{roi_mode}\n"
            f"crop {boundary.shape[0]}×{boundary.shape[1]}\n"
            f"x {x0:.0f}–{x1:.0f} µm\n"
            f"z {z0:.0f}–{z1:.0f} µm"
        )
        axes[row, 0].text(
            -0.34,
            0.5,
            metadata,
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=7.0,
            color="#202124",
            linespacing=1.35,
        )
        for column in (0, 1):
            axes[row, column].set_xlabel("x (µm)", fontsize=7.0)
            axes[row, column].set_ylabel("z (µm)", fontsize=7.0)
        axes[row, 2].set_xlabel("x pixel", fontsize=7.0)
        axes[row, 2].set_ylabel("image row", fontsize=7.0)
        for axis in axes[row]:
            _style_axis(axis)

    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(output_dir):
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_morphology_observation_lr003_30step_2um as production,
    )

    production._configure_global_fp32()

    import jax
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
        make_hard_v2_backward_forward,
    )
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_vgg_spatial_induction_50step_5um as common,
    )
    from src.pf.vgg_design import vgg_bridge

    if jax.config.jax_enable_x64:
        raise RuntimeError("ROI direction diagnostic requires global FP32")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = output / "reports"
    numpy_dir = output / "numpy"
    figures = output / "figures"
    for directory in (reports, numpy_dir, figures):
        directory.mkdir()
    report_path = reports / "roi_direction_summary.json"
    figure_path = figures / "roi_vgg_input_comparison.png"
    arrays_path = numpy_dir / "roi_vgg_inputs.npz"

    problem = production._build_problem()
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if shape != production.SHAPE_ZYX:
        raise RuntimeError(f"2 um shape changed: {shape}")
    spacing_um = float(production.SPACING_UM)
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=common.MEAN_UNDERCOOLING_K,
        std_undercooling_K=common.STD_UNDERCOOLING_K,
    )
    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=production.N_STEPS,
        capacity=common.CAPACITY,
        q_occ_max=common.Q_OCC_MAX,
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(common.INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    initial_device, initial_forward_seconds = common._run_compiled(
        hard_compiled,
        jnp.asarray(common.INITIAL_PROCESS, dtype=jnp.float32),
    )
    target_device, target_forward_seconds = common._run_compiled(
        hard_compiled,
        jnp.asarray(common.TARGET_PROCESS, dtype=jnp.float32),
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not common._hard_result_valid(initial) or not common._hard_result_valid(target):
        raise RuntimeError("u0 or target hard forward failed software gates")

    initial_melted, initial_final_below = common._morphology_observation_masks(
        problem, initial
    )
    target_melted, target_final_below = common._morphology_observation_masks(
        problem, target
    )
    roi_specs = {
        mode: build_roi_spec(
            mode,
            initial_melted,
            initial_final_below,
            target_melted,
            target_final_below,
            padding=1,
        )
        for mode in ROI_MODES
    }
    initial_boundaries = {}
    target_boundaries = {}
    for mode, spec in roi_specs.items():
        initial_boundaries[mode] = common._boundary_image(
            initial["eta"],
            shape,
            spec["support"],
            spec["bounding_box"],
            boundary_beta=production.BOUNDARY_BETA,
        )
        target_boundaries[mode] = common._boundary_image(
            target["eta"],
            shape,
            spec["support"],
            spec["bounding_box"],
            boundary_beta=production.BOUNDARY_BETA,
        )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=production.N_STEPS,
        capacity=common.CAPACITY,
        backward_kind="time_only",
        q_occ_max=common.Q_OCC_MAX,
        remat_chunk_steps=production.PRODUCTION_REMAT_CHUNK_STEPS,
        remat_mode=production.PRODUCTION_REMAT_MODE,
        remat_inner_steps=production.REMAT_INNER_STEPS,
        remat_chunks_per_block=production.REMAT_CHUNKS_PER_BLOCK,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    morphology_weights = common.CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS
    q0 = jnp.zeros((2,), dtype=jnp.float32)
    expected_process = np.asarray(common.INITIAL_PROCESS, dtype=np.float64)
    mode_results = []
    vgg_inputs = {}
    partial_report = {
        "complete": False,
        "task": "2 um FP32 iter0 ROI direction diagnostic",
        "precision": "global_fp32",
        "remat": "two_level/320",
        "vgg_vertical_flip": True,
        "u0": {"q": [0.0, 0.0], "power_W": 190.0, "velocity_mm_per_s": 700.0},
        "hard_forward": {
            "initial_seconds": initial_forward_seconds,
            "target_seconds": target_forward_seconds,
            "initial_counts": common._hard_counts(initial),
            "target_counts": common._hard_counts(target),
        },
        "modes": mode_results,
    }
    _write_json(report_path, partial_report)

    for mode in ROI_MODES:
        spec = roi_specs[mode]
        initial_boundary = initial_boundaries[mode]
        target_boundary = target_boundaries[mode]
        configure_vgg_target(
            target_boundary,
            device="cpu",
            vertical_flip=True,
        )
        initial_components = vgg_bridge.components_np(initial_boundary[None, ...])
        target_components = vgg_bridge.components_np(target_boundary[None, ...])
        boundary0 = common._boundary_mse(initial_boundary, target_boundary)
        normalizers = np.asarray(
            (initial_components["style"], initial_components["content"], boundary0),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0.0):
            raise RuntimeError(f"{mode} startup normalizers are invalid: {normalizers}")
        fixed_roi_device = jax.lax.stop_gradient(
            jnp.asarray(spec["support"], dtype=jnp.float32)
        )
        target_boundary_device = jax.lax.stop_gradient(
            jnp.asarray(target_boundary, dtype=jnp.float32)
        )
        weights_device = jax.lax.stop_gradient(
            jnp.asarray(
                (
                    morphology_weights[0] / normalizers[0],
                    morphology_weights[1] / normalizers[1],
                ),
                dtype=jnp.float32,
            )
        )
        boundary_scale_device = jax.lax.stop_gradient(
            jnp.asarray(normalizers[2], dtype=jnp.float32)
        )

        def image_objective(q):
            process = common.process_from_q(q)
            result = time_forward(process, parameters)
            rendered = roi_soft_boundary(
                common._eta_xz(result["eta"], shape),
                fixed_roi_device,
                spec["bounding_box"],
                beta=production.BOUNDARY_BETA,
            )
            weighted_vgg, (style_loss, content_loss) = (
                vgg_bridge.weighted_vgg_loss_with_aux(
                    rendered[None, ...], weights_device
                )
            )
            boundary_mse = jnp.mean((rendered - target_boundary_device) ** 2)
            image_loss = common.compose_morphology_loss(
                weighted_vgg,
                boundary_mse,
                boundary_scale_device,
                morphology_weights[2],
            )
            return image_loss, {
                "process": process,
                "style_loss": style_loss,
                "content_loss": content_loss,
                "boundary_mse": boundary_mse,
                "fired": result["state"].fired,
                "blocked": result["blocked"],
                "finite": result["finite"],
                "overflow_count": result["overflow_count"],
                "invalid_time_count": result["invalid_time_count"],
                "ordering_error_count": result["ordering_error_count"],
            }

        compile_started = time.perf_counter()
        gradient_compiled = jax.jit(
            jax.value_and_grad(image_objective, has_aux=True)
        ).lower(q0).compile()
        compile_seconds = time.perf_counter() - compile_started
        ((loss, auxiliary), gradient_q), gradient_seconds = common._run_compiled(
            gradient_compiled, q0
        )
        loss_host = float(np.asarray(jax.device_get(loss)))
        auxiliary_host = jax.device_get(auxiliary)
        gradient_q_host = np.asarray(jax.device_get(gradient_q), dtype=np.float64)
        process_host = np.asarray(auxiliary_host["process"], dtype=np.float64)
        if not np.array_equal(process_host, expected_process):
            raise RuntimeError(f"{mode} changed u0 process: {process_host}")
        if not common._backward_result_valid(auxiliary_host):
            raise RuntimeError(f"{mode} backward failed software gates")
        gradient_process = physical_gradient(gradient_q_host, process_host)
        physical = bbox_physical_range_um(spec["bounding_box"], spacing_um)
        vgg_inputs[mode] = _vgg_input_before_normalization(
            vgg_bridge, target_boundary
        )
        record = {
            "roi_mode": mode,
            "roi_native_cell_count": int(np.count_nonzero(spec["support"])),
            "bbox_z0_z1_x0_x1": spec["bounding_box"],
            "physical_range_um": physical,
            "native_boundary_crop_shape": list(target_boundary.shape),
            "normalizers": {
                "S0": normalizers[0],
                "C0": normalizers[1],
                "B0": normalizers[2],
            },
            "u0_total_vgg_loss": loss_host,
            "u0_style_loss_raw": float(np.asarray(auxiliary_host["style_loss"])),
            "u0_content_loss_raw": float(np.asarray(auxiliary_host["content_loss"])),
            "target_style_loss_raw": float(target_components["style"]),
            "target_content_loss_raw": float(target_components["content"]),
            "gradient_q": {
                "dL_dqP": gradient_q_host[0],
                "dL_dqv": gradient_q_host[1],
            },
            "gradient_physical": {
                "dL_dP": gradient_process[0],
                "dL_dv": gradient_process[1],
            },
            "negative_gradient_direction": {
                "power": descent_direction(gradient_process[0]),
                "velocity": descent_direction(gradient_process[1]),
            },
            "compile_seconds": compile_seconds,
            "gradient_seconds": gradient_seconds,
            "hard_forward_counts": {
                "fired": int(np.count_nonzero(auxiliary_host["fired"])),
                "blocked": int(np.count_nonzero(auxiliary_host["blocked"])),
            },
        }
        mode_results.append(record)
        _write_json(report_path, partial_report)
        print(json.dumps({"event": "mode_complete", **_jsonable(record)}), flush=True)

    hard_counts = [record["hard_forward_counts"] for record in mode_results]
    if any(value != hard_counts[0] for value in hard_counts[1:]):
        raise RuntimeError(f"hard-forward counts differ across ROI modes: {hard_counts}")
    arrays = {}
    for mode in ROI_MODES:
        arrays[f"support_{mode}"] = roi_specs[mode]["support"].astype(np.uint8)
        arrays[f"initial_boundary_{mode}"] = initial_boundaries[mode].astype(np.float32)
        arrays[f"target_boundary_{mode}"] = target_boundaries[mode].astype(np.float32)
        arrays[f"target_vgg_input_{mode}"] = vgg_inputs[mode].astype(np.float32)
        arrays[f"bbox_{mode}"] = np.asarray(
            roi_specs[mode]["bounding_box"], dtype=np.int32
        )
    np.savez_compressed(arrays_path, **arrays)
    _save_comparison_figure(
        figure_path,
        roi_specs,
        target_boundaries,
        vgg_inputs,
        spacing_um,
    )
    partial_report.update(
        {
            "complete": True,
            "hard_forward_counts_match": True,
            "outputs": {
                "report": report_path,
                "arrays": arrays_path,
                "figure": figure_path,
            },
        }
    )
    _write_json(report_path, partial_report)
    print(
        json.dumps(
            {"event": "diagnostic_complete", "report": str(report_path)},
            sort_keys=True,
        ),
        flush=True,
    )
    return partial_report


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir)


if __name__ == "__main__":
    main()
