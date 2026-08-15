"""Screen shorter X domains for the frozen SS316L ROI-VGG design problem."""

from __future__ import annotations

import argparse
import csv
import json
import time
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import cell_volume_m3
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank,
    summarize_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    compact_sphere_offsets,
)
from src.pf.ss316l_design.parameters import LIQUIDUS_TEMPERATURE_K
from src.pf.ss316l_design.roi_vgg_design import (
    N_STEPS,
    TARGET_POWER_W,
    TARGET_VELOCITY_MM_PER_S,
    artificial_boundary_indices,
    bank_sha256,
    build_roi_vgg_problem,
    configure_vgg_target,
    log_parameters_from_process,
    make_differentiable_temperature,
    make_multiobjective,
    process_from_log_parameters,
)


SPACING_UM = 2.0
FULL_SHAPE_ZYX = (50, 100, 300)
ALLOWED_X_UM = (520, 540, 560, 600)
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.array(archive[name], copy=True) for name in archive.files}


def _load_scales(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"vgg": float(report["vgg"]), "mask": float(report["mask"])}


def _crop_flat(values, full_shape, cropped_shape):
    array = np.asarray(values)
    trailing = array.shape[1:]
    reshaped = array.reshape(tuple(full_shape) + trailing)
    nz, ny, nx = cropped_shape
    return reshaped[:nz, :ny, :nx, ...].reshape((-1,) + trailing)


def _crop_bank(full_bank, full_config, cropped_config, sphere_config):
    full_shape = tuple(int(value) for value in full_config.grid_shape)
    cropped_shape = tuple(int(value) for value in cropped_config.grid_shape)
    indices = np.asarray(full_bank.site_linear_indices, dtype=np.int32)
    coordinates = np.stack(np.unravel_index(indices, full_shape), axis=1)
    offsets = np.asarray(
        [(dz, dy, dx) for dz, dy, dx, _ in compact_sphere_offsets(cropped_config, sphere_config)],
        dtype=np.int32,
    )
    lower = -np.min(offsets, axis=0)
    upper = np.asarray(cropped_shape, dtype=np.int32) - 1 - np.max(offsets, axis=0)
    keep = np.all((coordinates >= lower) & (coordinates <= upper), axis=1)
    retained = coordinates[keep]
    remapped = np.ravel_multi_index(retained.T, cropped_shape).astype(np.int32)
    count = int(remapped.size)
    volume = int(prod(cropped_shape)) * cell_volume_m3(cropped_config)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(remapped),
        threshold_uniform=jnp.asarray(np.asarray(full_bank.threshold_uniform)[keep]),
        orientations=jnp.asarray(np.asarray(full_bank.orientations)[keep]),
        priority=jnp.asarray(np.asarray(full_bank.priority)[keep]),
        proposal_count=count,
        accepted_count=count,
        proposal_density_m3=float(full_bank.proposal_density_m3),
        reference_proposal_density_m3=float(
            full_bank.reference_proposal_density_m3
        ),
        effective_density_m3=float(count / volume),
        minimum_center_spacing_um=float(full_bank.minimum_center_spacing_um),
    )


def build_x_problem(x_um):
    x_um = int(x_um)
    if x_um not in ALLOWED_X_UM:
        raise ValueError(f"x_um must be one of {ALLOWED_X_UM}")
    nx = x_um // int(SPACING_UM)
    full = build_roi_vgg_problem(grid="full", thermal_kernel="separable")
    if tuple(full["shape_zyx"]) != FULL_SHAPE_ZYX:
        raise RuntimeError(f"unexpected Full shape {full['shape_zyx']}")
    if nx == FULL_SHAPE_ZYX[2]:
        return full

    shape = (FULL_SHAPE_ZYX[0], FULL_SHAPE_ZYX[1], nx)
    problem = dict(full)
    problem["shape_zyx"] = shape
    problem["config"] = full["config"]._replace(grid_shape=shape)
    problem["initial_eta"] = _crop_flat(full["initial_eta"], FULL_SHAPE_ZYX, shape)
    problem["grain_ids"] = _crop_flat(full["grain_ids"], FULL_SHAPE_ZYX, shape)
    problem["initial_orientation_indices"] = _crop_flat(
        full["initial_orientation_indices"], FULL_SHAPE_ZYX, shape
    )
    problem["centroids"] = _crop_flat(full["centroids"], FULL_SHAPE_ZYX, shape)
    problem["bank"] = _crop_bank(
        full["bank"], full["config"], problem["config"], full["sphere_config"]
    )
    problem["bank_summary"] = summarize_compact_sphere_bank(problem["bank"])
    problem["bank_sha256"] = bank_sha256(problem["bank"])
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"],
        problem["thermal_integral_steps"],
        kernel="separable",
        shape_zyx=shape,
    )
    problem["artificial_boundary_indices"] = jnp.asarray(
        artificial_boundary_indices(shape)
    )
    problem["grid"] = f"x_{x_um}_um"
    problem.pop("stencil", None)
    return problem


def crop_target(target, shape_zyx):
    nz, _, nx = (int(value) for value in shape_zyx)
    result = dict(target)
    for name in (
        "eta_xz",
        "q_xz",
        "orientation_ids_xz",
        "maximum_temperature_xz",
        "melt_mask_soft_xz",
        "melt_mask_hard_xz",
        "roi_mask_xz",
    ):
        result[name] = np.asarray(target[name])[:nz, :nx, ...]
    z0, z1, x0, x1 = (int(value) for value in target["roi_bounding_box"])
    if z1 > nz or x1 > nx:
        raise ValueError("the fixed Full-domain ROI does not fit in the X domain")
    result["roi_bounding_box"] = np.asarray((z0, z1, x0, x1), dtype=np.int32)
    return result


def _peak_memory_mib():
    statistics = jax.devices()[0].memory_stats() or {}
    value = statistics.get("peak_bytes_in_use")
    return None if value is None else float(value) / (1024.0**2)


def _thermal_mask(problem, log_parameters, n_steps):
    temperature = problem["temperature_for_process"]

    def evaluate(parameters):
        process = process_from_log_parameters(parameters)
        initial = jnp.reshape(temperature(0, process), (-1,))

        def one(index, maximum):
            current = jnp.reshape(temperature(index + 1, process), (-1,))
            return jnp.maximum(maximum, current)

        maximum = jax.lax.fori_loop(0, int(n_steps), one, initial)
        return maximum >= LIQUIDUS_TEMPERATURE_K

    compiled = jax.jit(evaluate).lower(log_parameters).compile()
    mask = compiled(log_parameters)
    jax.block_until_ready(mask)
    return np.asarray(jax.device_get(mask), dtype=bool)


def _melt_metrics(mask, shape_zyx):
    values = np.asarray(mask, dtype=bool).reshape(shape_zyx)
    occupied_z = np.any(values, axis=(1, 2))
    occupied_y = np.any(values, axis=(0, 2))
    occupied_x = np.any(values, axis=(0, 1))

    def bounds(occupied):
        indices = np.flatnonzero(occupied)
        if indices.size == 0:
            return None
        return [
            float(indices.min() * SPACING_UM),
            float((indices.max() + 1) * SPACING_UM),
        ]

    return {
        "length_um": float(np.count_nonzero(occupied_x) * SPACING_UM),
        "width_um": float(np.count_nonzero(occupied_y) * SPACING_UM),
        "depth_um": float(np.count_nonzero(occupied_z) * SPACING_UM),
        "cell_count": int(np.count_nonzero(values)),
        "x_range_um": bounds(occupied_x),
        "y_range_um": bounds(occupied_y),
        "z_range_um": bounds(occupied_z),
        "touches_x_max": bool(occupied_x[-1]),
        "touches_x_min": bool(occupied_x[0]),
        "touches_y_max": bool(occupied_y[-1]),
        "touches_y_min": bool(occupied_y[0]),
        "touches_bottom": bool(occupied_z[0]),
    }


def check_problem(x_um, target_path):
    problem = build_x_problem(x_um)
    target = crop_target(_load_npz(target_path), problem["shape_zyx"])
    report = {
        "x_um": int(x_um),
        "shape_zyx": problem["shape_zyx"],
        "cells": int(prod(problem["shape_zyx"])),
        "spacing_mm": problem["config"].spacing,
        "centroid_x_range_mm": [
            float(np.min(problem["centroids"][:, 0])),
            float(np.max(problem["centroids"][:, 0])),
        ],
        "bank_sites": int(problem["bank"].accepted_count),
        "roi_bounding_box": target["roi_bounding_box"],
    }
    print(json.dumps(_json_safe(report), indent=2), flush=True)


def run_forward(x_um, target_path, normalization_path, output_dir, n_steps):
    output_dir = Path(output_dir).resolve()
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "numpy").mkdir(parents=True, exist_ok=True)
    problem = build_x_problem(x_um)
    full_target = _load_npz(target_path)
    target = crop_target(full_target, problem["shape_zyx"])
    scales = _load_scales(normalization_path)
    configure_vgg_target(full_target["boundary_soft_roi"], device="cpu")
    objective = make_multiobjective(
        problem,
        target,
        scales,
        use_remat=False,
        n_steps=int(n_steps),
        auxiliary="full",
    )
    parameters = log_parameters_from_process(TARGET_POWER_W, TARGET_VELOCITY_MM_PER_S)

    compile_started = time.perf_counter()
    compiled = jax.jit(objective).lower(parameters).compile()
    compile_seconds = time.perf_counter() - compile_started
    forward_started = time.perf_counter()
    (total, auxiliary) = compiled(parameters)
    jax.block_until_ready(auxiliary["orientation_ids_xz"])
    forward_seconds = time.perf_counter() - forward_started
    peak_memory_mib = _peak_memory_mib()
    host = jax.tree_util.tree_map(lambda value: np.asarray(jax.device_get(value)), auxiliary)

    ever_liquid = _thermal_mask(problem, parameters, int(n_steps))
    melt = _melt_metrics(ever_liquid, problem["shape_zyx"])
    snapshot_path = output_dir / "numpy" / "forward.npz"
    np.savez_compressed(
        snapshot_path,
        process=np.asarray(host["process"], dtype=np.float32),
        orientation_ids_xz=np.asarray(host["orientation_ids_xz"], dtype=np.int16),
        q_xz=np.asarray(host["q_xz"], dtype=np.float32),
        maximum_temperature_xz=np.asarray(
            host["maximum_temperature_xz"], dtype=np.float32
        ),
        melt_mask_soft_xz=np.asarray(host["melt_mask_soft_xz"], dtype=np.float32),
        melt_mask_hard_xz=np.asarray(host["melt_mask_hard_xz"], dtype=bool),
        boundary_soft_roi=np.asarray(host["boundary_soft_roi"], dtype=np.float32),
        roi_mask_xz=np.asarray(target["roi_mask_xz"], dtype=bool),
        ever_liquid_zyx=ever_liquid.reshape(problem["shape_zyx"]),
    )
    report = {
        "complete": True,
        "host": "cuhk100",
        "physical_gpu": 1,
        "x_um": int(x_um),
        "domain_um": [int(x_um), 200, 100],
        "grid_shape_zyx": problem["shape_zyx"],
        "cells": int(prod(problem["shape_zyx"])),
        "n_steps": int(n_steps),
        "full_steps": bool(int(n_steps) == N_STEPS),
        "process": {"P_W": TARGET_POWER_W, "v_mm_per_s": TARGET_VELOCITY_MM_PER_S},
        "melt_pool": melt,
        "loss": {
            "total": float(np.asarray(jax.device_get(total))),
            "roi_vgg_raw": float(host["vgg_roi_loss_raw"]),
            "roi_vgg_normalized": float(host["vgg_roi_loss_normalized"]),
            "mask_raw": float(host["mask_loss_raw"]),
            "mask_normalized": float(host["mask_loss_normalized"]),
            "overflow": float(host["overflow_loss"]),
        },
        "timing": {
            "compile_seconds": compile_seconds,
            "forward_seconds": forward_seconds,
        },
        "peak_gpu_memory_mib": peak_memory_mib,
        "bank": {
            "sites": int(problem["bank"].accepted_count),
            "sha256": problem["bank_sha256"],
            "source": "Full-domain accepted bank cropped in X",
        },
        "snapshot_npz": snapshot_path,
    }
    _write_json(output_dir / "reports" / "forward.json", report)
    print(json.dumps(_json_safe(report), indent=2), flush=True)


def run_gradient(x_um, target_path, normalization_path, output_dir, n_steps):
    output_dir = Path(output_dir).resolve()
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    problem = build_x_problem(x_um)
    full_target = _load_npz(target_path)
    target = crop_target(full_target, problem["shape_zyx"])
    scales = _load_scales(normalization_path)
    configure_vgg_target(full_target["boundary_soft_roi"], device="cpu")
    objective = make_multiobjective(
        problem,
        target,
        scales,
        use_remat=True,
        n_steps=int(n_steps),
        auxiliary="lean",
        remat_levels=3,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
    )
    parameters = log_parameters_from_process(190.0, 400.0)
    value_and_gradient = jax.jit(jax.value_and_grad(objective, has_aux=True))
    compile_started = time.perf_counter()
    compiled = value_and_gradient.lower(parameters).compile()
    compile_seconds = time.perf_counter() - compile_started
    run_started = time.perf_counter()
    ((total, auxiliary), gradient) = compiled(parameters)
    jax.block_until_ready(gradient)
    gradient_seconds = time.perf_counter() - run_started
    process = np.asarray(jax.device_get(auxiliary["process"]), dtype=np.float64)
    gradient = np.asarray(jax.device_get(gradient), dtype=np.float64)
    report = {
        "complete": True,
        "host": "cuhk100",
        "physical_gpu": 1,
        "x_um": int(x_um),
        "domain_um": [int(x_um), 200, 100],
        "grid_shape_zyx": problem["shape_zyx"],
        "cells": int(prod(problem["shape_zyx"])),
        "n_steps": int(n_steps),
        "full_steps": bool(int(n_steps) == N_STEPS),
        "process": {"P_W": float(process[0]), "v_mm_per_s": float(process[1])},
        "total_loss": float(np.asarray(jax.device_get(total))),
        "dL_du": gradient,
        "dL_dP": float(gradient[0] / process[0]),
        "dL_dv": float(gradient[1] / process[1]),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "timing": {
            "compile_seconds": compile_seconds,
            "gradient_seconds": gradient_seconds,
        },
        "peak_gpu_memory_mib": _peak_memory_mib(),
        "rematerialization": {
            "inner_steps": REMAT_INNER_STEPS,
            "chunks_per_block": REMAT_CHUNKS_PER_BLOCK,
            "block_steps": REMAT_INNER_STEPS * REMAT_CHUNKS_PER_BLOCK,
        },
    }
    _write_json(output_dir / "reports" / "gradient.json", report)
    print(json.dumps(_json_safe(report), indent=2), flush=True)


def _forward_reports(root):
    reports = []
    for path in Path(root).glob("*/reports/forward.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("full_steps"):
            reports.append((path, report))
    return sorted(reports, key=lambda item: int(item[1]["x_um"]), reverse=True)


def summarize(root):
    root = Path(root).resolve()
    reports = _forward_reports(root)
    if not reports:
        raise FileNotFoundError(f"no completed full-step forward reports under {root}")
    reference = next((report for _, report in reports if report["x_um"] == 600), None)
    if reference is None:
        raise FileNotFoundError("missing Full-domain forward report")
    rows = []
    for _, report in reports:
        memory = report["peak_gpu_memory_mib"]
        reference_memory = reference["peak_gpu_memory_mib"]
        runtime = report["timing"]["forward_seconds"]
        reference_runtime = reference["timing"]["forward_seconds"]
        rows.append(
            {
                "x_um": report["x_um"],
                "cells": report["cells"],
                "melt_length_um": report["melt_pool"]["length_um"],
                "melt_width_um": report["melt_pool"]["width_um"],
                "melt_depth_um": report["melt_pool"]["depth_um"],
                "touches_x_max": report["melt_pool"]["touches_x_max"],
                "roi_vgg_loss_raw": report["loss"]["roi_vgg_raw"],
                "design_loss": report["loss"]["total"],
                "peak_gpu_memory_mib": memory,
                "memory_reduction_percent": (
                    None
                    if memory is None or reference_memory is None
                    else 100.0 * (1.0 - memory / reference_memory)
                ),
                "forward_seconds": runtime,
                "runtime_reduction_percent": 100.0 * (
                    1.0 - runtime / reference_runtime
                ),
            }
        )
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "domain_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(reports_dir / "domain_summary.json", rows)

    gradient_paths = sorted(root.glob("*/reports/gradient.json"))
    gradients = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in gradient_paths
        if json.loads(path.read_text(encoding="utf-8")).get("full_steps")
    ]
    if len(gradients) == 2:
        full = next(report for report in gradients if report["x_um"] == 600)
        reduced = next(report for report in gradients if report["x_um"] != 600)
        left = np.asarray(full["dL_du"], dtype=np.float64)
        right = np.asarray(reduced["dL_du"], dtype=np.float64)
        cosine = float(
            np.vdot(left, right)
            / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1.0e-12)
        )
        comparison = {
            "full": full,
            "reduced": reduced,
            "cosine_similarity_log_parameters": cosine,
            "dL_dP_same_direction": bool(np.sign(full["dL_dP"]) == np.sign(reduced["dL_dP"])),
            "dL_dv_same_direction": bool(np.sign(full["dL_dv"]) == np.sign(reduced["dL_dv"])),
        }
        _write_json(reports_dir / "gradient_comparison.json", comparison)
    print(json.dumps(_json_safe(rows), indent=2), flush=True)


def _style_axes(axis):
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False, width=0.8)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")
        spine.set_linewidth(0.88)


def plot(root, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    from figures.icces_figs.plot_style import apply_relative_frame_style

    root = Path(root).resolve()
    reports = _forward_reports(root)
    if len(reports) < 2:
        raise RuntimeError("plotting requires Full and at least one reduced domain")
    matplotlib.rcParams.update(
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
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "savefig.facecolor": "white",
        }
    )
    columns = len(reports)
    figure, axes = plt.subplots(
        2, columns, figsize=(183.0 / 25.4, 82.0 / 25.4), squeeze=False
    )
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm(np.arange(-0.5, 20.5, 1.0), 20)
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for column, (report_path, report) in enumerate(reports):
        with np.load(report_path.parents[1] / "numpy" / "forward.npz") as archive:
            orientation = np.asarray(archive["orientation_ids_xz"])
            q = np.asarray(archive["q_xz"])
            roi = np.asarray(archive["roi_mask_xz"], dtype=bool)
            melt = np.asarray(archive["melt_mask_hard_xz"], dtype=bool)
        x_um = int(report["x_um"])
        extent = (0.0, float(x_um), 0.0, 100.0)
        label = "Full" if x_um == 600 else f"X = {x_um} µm"

        top = axes[0, column]
        displayed = np.ma.masked_where(q < 0.5, orientation)
        top.imshow(
            displayed,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            aspect="auto",
            rasterized=True,
        )
        x = (np.arange(roi.shape[1]) + 0.5) * SPACING_UM
        z = (np.arange(roi.shape[0]) + 0.5) * SPACING_UM
        top.contour(x, z, roi.astype(float), levels=(0.5,), colors="#00a6a6", linewidths=0.8)
        top.text(
            0.02,
            0.94,
            label,
            transform=top.transAxes,
            ha="left",
            va="top",
            color="#111111",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.8},
        )

        bottom = axes[1, column]
        bottom.imshow(
            melt,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            rasterized=True,
        )
        for axis in (top, bottom):
            axis.set_xlim(0.0, float(x_um))
            axis.set_ylim(0.0, 100.0)
            axis.set_xlabel(r"$x$ (µm)")
            axis.set_ylabel(r"$z$ (µm)")
            axis.text(
                -0.10,
                1.03,
                next(letters),
                transform=axis.transAxes,
                ha="left",
                va="bottom",
                color="#111111",
                fontsize=9.0,
                fontweight="bold",
            )
            _style_axes(axis)
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.13, top=0.96, wspace=0.30, hspace=0.42)
    apply_relative_frame_style(axes.ravel())
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, facecolor="white")
    plt.close(figure)
    print(output_path, flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check")
    check.add_argument("--x-um", type=int, required=True, choices=ALLOWED_X_UM)
    check.add_argument("--target", type=Path, required=True)

    for name in ("forward", "gradient"):
        command = subparsers.add_parser(name)
        command.add_argument("--x-um", type=int, required=True, choices=ALLOWED_X_UM)
        command.add_argument("--target", type=Path, required=True)
        command.add_argument("--normalization", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--n-steps", type=int, default=N_STEPS)

    summary = subparsers.add_parser("summarize")
    summary.add_argument("--output-root", type=Path, required=True)
    plot_parser = subparsers.add_parser("plot")
    plot_parser.add_argument("--output-root", type=Path, required=True)
    plot_parser.add_argument("--output", type=Path, required=True)
    return parser


def main():
    arguments = build_parser().parse_args()
    if arguments.command == "check":
        check_problem(arguments.x_um, arguments.target)
    elif arguments.command == "forward":
        run_forward(
            arguments.x_um,
            arguments.target,
            arguments.normalization,
            arguments.output_dir,
            arguments.n_steps,
        )
    elif arguments.command == "gradient":
        run_gradient(
            arguments.x_um,
            arguments.target,
            arguments.normalization,
            arguments.output_dir,
            arguments.n_steps,
        )
    elif arguments.command == "summarize":
        summarize(arguments.output_root)
    elif arguments.command == "plot":
        plot(arguments.output_root, arguments.output)
    else:
        raise RuntimeError(f"unsupported command {arguments.command}")


if __name__ == "__main__":
    main()
