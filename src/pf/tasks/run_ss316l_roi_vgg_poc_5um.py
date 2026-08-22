"""Run the 5 um SS316L ROI-VGG differentiable-design proof of concept."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import time
from math import prod, sqrt
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.neper_mesh import parse_tesr
from src.pf.allen_cahn import initialization
from src.pf.gaussian_nucleation.bank import cell_volume_m3
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank,
    summarize_compact_sphere_bank,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    compact_sphere_offsets,
)
from src.pf.ss316l_design.parameters import DT_S, NUM_ORIENTATIONS
from src.pf.ss316l_design.roi_vgg_design import (
    N_STEPS,
    OVERFLOW_WEIGHT,
    artificial_boundary_indices,
    bank_sha256,
    configure_vgg_target,
    log_parameters_from_process,
    make_differentiable_temperature,
    make_process_forward,
    roi_soft_boundary,
    soft_dice_loss,
)
from src.pf.tasks.screen_ss316l_design_x_domain import build_x_problem
from src.pf.vgg_design import vgg_bridge
from src.pf.vgg_design.experiment import make_optimizer


DOMAIN_UM = (520, 200, 100)
SPACING_UM = 5.0
FULL_NEPER_SHAPE_ZYX = (20, 40, 120)
SHAPE_ZYX = (20, 40, 104)
POC_REFERENCE_2UM_TESR = Path("data/neper/ex2_full/raster.tesr")
CANONICAL_5UM_TESR = Path("data/neper/ex2_full_5um/raster.tesr")
INITIAL_POWER_W = 190.0
INITIAL_VELOCITY_MM_PER_S = 400.0
TARGET_POWER_W = 250.0
TARGET_VELOCITY_MM_PER_S = 300.0
ITERATIONS = 20
EXPECTED_PRODUCTION_N_STEPS = 31667
POC_N_STEPS = 14167
POC_REMAT_LEVELS = 2
POC_REMAT_INNER_STEPS = 32
POC_REMAT_CHUNKS_PER_BLOCK = 64
POC_REMAT_CHUNK_STEPS = 236
HISTORY_FIELDS = (
    "iteration",
    "P",
    "v",
    "total_loss",
    "vgg_roi_loss_raw",
    "dL_dP",
    "dL_dv",
)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(name): _json_safe(item) for name, item in value.items()}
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
    path = Path(path)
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


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _direct_neper_fields(tesr_path):
    grid_xyz, grain_ids = parse_tesr(tesr_path)
    expected_xyz = tuple(reversed(FULL_NEPER_SHAPE_ZYX))
    if tuple(grid_xyz) != expected_xyz:
        raise RuntimeError(
            f"5 um --tesr {Path(tesr_path)} has grid {grid_xyz}, expected "
            f"{expected_xyz}. Use {CANONICAL_5UM_TESR}; "
            f"{POC_REFERENCE_2UM_TESR} is the separate 2 um reference and "
            "must not be passed as --tesr."
        )
    full_grains = grain_ids.reshape(FULL_NEPER_SHAPE_ZYX)
    grains = full_grains[:, :, : SHAPE_ZYX[2]]
    rng = np.random.RandomState(0)
    grain_orientations = rng.randint(
        NUM_ORIENTATIONS, size=int(full_grains.max())
    )
    orientations = grain_orientations[grains - 1]
    return (
        grains.reshape(-1).astype(np.int32),
        orientations.reshape(-1).astype(np.int32),
    )


def _validate_poc_launch_contract(tesr_path):
    """Fail before JAX setup when the 5 um POC is launched from wrong inputs."""
    if not POC_REFERENCE_2UM_TESR.is_file():
        raise FileNotFoundError(
            "5 um POC must run from the deployed code repository root; "
            f"missing internal reference {POC_REFERENCE_2UM_TESR} from "
            f"working directory {Path.cwd()}."
        )
    requested = Path(tesr_path).expanduser()
    if not requested.is_file():
        raise FileNotFoundError(
            f"5 um --tesr does not exist: {requested}. "
            f"Use {CANONICAL_5UM_TESR}."
        )
    return requested.resolve()


def _map_gaussian_bank(fine, coarse_config, coarse_orientations):
    fine_shape = tuple(int(value) for value in fine["shape_zyx"])
    fine_indices = np.asarray(
        fine["bank"].site_linear_indices, dtype=np.int32
    )
    fine_coordinates = np.stack(
        np.unravel_index(fine_indices, fine_shape), axis=1
    )
    fine_spacing_zyx_um = np.asarray(
        tuple(reversed(fine["config"].spacing)), dtype=np.float64
    ) * 1000.0
    physical_zyx_um = fine_coordinates * fine_spacing_zyx_um
    mapped_coordinates = np.rint(physical_zyx_um / SPACING_UM).astype(np.int32)
    if not np.all(
        (mapped_coordinates >= 0)
        & (mapped_coordinates < np.asarray(SHAPE_ZYX, dtype=np.int32))
    ):
        raise RuntimeError("mapped Gaussian site lies outside the 5 um domain")
    mapped_indices = np.ravel_multi_index(
        mapped_coordinates.T, SHAPE_ZYX
    ).astype(np.int32)
    if np.unique(mapped_indices).size != mapped_indices.size:
        raise RuntimeError("two physical Gaussian sites mapped to one 5 um voxel")

    fine_initial = np.asarray(fine["initial_orientation_indices"])[fine_indices]
    fine_output = np.asarray(fine["bank"].orientations, dtype=np.int32)
    raw_orientation = fine_output - (fine_output > fine_initial).astype(np.int32)
    coarse_initial = np.asarray(coarse_orientations)[mapped_indices]
    mapped_orientation = raw_orientation + (
        raw_orientation >= coarse_initial
    ).astype(np.int32)
    count = int(mapped_indices.size)
    volume_m3 = int(prod(SHAPE_ZYX)) * cell_volume_m3(coarse_config)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(mapped_indices),
        threshold_uniform=jnp.asarray(fine["bank"].threshold_uniform),
        orientations=jnp.asarray(mapped_orientation),
        priority=jnp.asarray(fine["bank"].priority),
        proposal_count=int(fine["bank"].proposal_count),
        accepted_count=count,
        proposal_density_m3=float(fine["bank"].proposal_density_m3),
        reference_proposal_density_m3=float(
            fine["bank"].reference_proposal_density_m3
        ),
        effective_density_m3=float(count / volume_m3),
        minimum_center_spacing_um=float(
            fine["bank"].minimum_center_spacing_um
        ),
    )


def _cell_centers():
    nz, ny, nx = SHAPE_ZYX
    z, y, x = np.indices(SHAPE_ZYX)
    spacing_mm = SPACING_UM / 1000.0
    return np.stack(
        (
            (x.reshape(-1) + 0.5) * spacing_mm,
            (y.reshape(-1) + 0.5) * spacing_mm,
            (z.reshape(-1) + 0.5) * spacing_mm,
        ),
        axis=1,
    )


def build_poc_problem(tesr_path):
    """Construct the 520 x 200 x 100 um problem on a direct 5 um raster."""
    tesr_path = _validate_poc_launch_contract(tesr_path)
    grains, orientations = _direct_neper_fields(tesr_path)
    return build_poc_problem_from_fields(grains, orientations)


def build_poc_problem_from_fields(grains, orientations):
    """Construct the frozen 5 um problem from validated raster fields."""
    grains = np.asarray(grains)
    orientations = np.asarray(orientations)
    if grains.size != int(np.prod(SHAPE_ZYX)) or orientations.size != int(
        np.prod(SHAPE_ZYX)
    ):
        raise ValueError(
            f"expected grain/orientation fields with size {np.prod(SHAPE_ZYX)}, got "
            f"{grains.shape} and {orientations.shape}"
        )
    grains = grains.reshape(-1).astype(np.int32)
    orientations = orientations.reshape(-1).astype(np.int32)
    fine = build_x_problem(520)
    fine_shape = tuple(int(value) for value in fine["shape_zyx"])
    if fine_shape != (50, 100, 260):
        raise RuntimeError(f"unexpected 2 um reference shape {fine_shape}")

    spacing_mm = (SPACING_UM / 1000.0,) * 3
    problem = dict(fine)
    problem["shape_zyx"] = SHAPE_ZYX
    problem["config"] = fine["config"]._replace(
        grid_shape=SHAPE_ZYX,
        spacing=spacing_mm,
    )
    problem["grain_ids"] = grains
    problem["initial_orientation_indices"] = orientations
    problem["initial_eta"] = initialization(orientations, NUM_ORIENTATIONS)
    problem["centroids"] = _cell_centers()
    problem["bank"] = _map_gaussian_bank(
        fine, problem["config"], orientations
    )
    problem["bank_summary"] = summarize_compact_sphere_bank(problem["bank"])
    problem["bank_sha256"] = bank_sha256(problem["bank"])
    problem["temperature_for_process"] = make_differentiable_temperature(
        problem["centroids"],
        problem["thermal_integral_steps"],
        kernel="separable",
        shape_zyx=SHAPE_ZYX,
    )
    problem["artificial_boundary_indices"] = jnp.asarray(
        artificial_boundary_indices(SHAPE_ZYX)
    )
    problem["xz_index"] = SHAPE_ZYX[1] // 2
    problem["grid"] = "x520_5um_poc"
    problem.pop("stencil", None)
    return problem


def scale_audit(problem):
    """Return the minimal physical-length audit required by this POC."""
    sphere = problem["sphere_config"]
    offsets = compact_sphere_offsets(problem["config"], sphere)
    support_um = float(sphere.radius_um + 0.5 * sphere.interface_width_um)
    spacing_xyz_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    domain_xyz_um = (
        SHAPE_ZYX[2] * spacing_xyz_um[0],
        SHAPE_ZYX[1] * spacing_xyz_um[1],
        SHAPE_ZYX[0] * spacing_xyz_um[2],
    )
    parameters = problem["parameters"]
    report = {
        "grid_shape_zyx": SHAPE_ZYX,
        "cells": int(prod(SHAPE_ZYX)),
        "spacing_xyz_um": spacing_xyz_um,
        "domain_xyz_um": domain_xyz_um,
        "nucleus_radius_um": float(sphere.radius_um),
        "nucleus_interface_width_um": float(sphere.interface_width_um),
        "nucleus_support_radius_um": support_um,
        "nucleus_support_diameter_um": 2.0 * support_um,
        "nucleus_stencil_offsets": len(offsets),
        "nucleus_stencil_is_single_voxel": len(offsets) == 1,
        "phase_field_intrinsic_length_um": 1000.0
        * sqrt(float(parameters.kappa_g) / float(parameters.m_g)),
        "laplacian_spacing_mm": tuple(
            float(value) for value in problem["config"].spacing
        ),
        "dt_s": float(problem["config"].dt),
        "physical_lengths_rescaled_by_voxel_count": False,
    }
    if not np.allclose(domain_xyz_um, DOMAIN_UM, rtol=0.0, atol=1.0e-12):
        raise RuntimeError(f"5 um grid changed the physical domain: {domain_xyz_um}")
    if not np.allclose(spacing_xyz_um, (5.0, 5.0, 5.0)):
        raise RuntimeError(f"unexpected spacing {spacing_xyz_um}")
    if support_um != 4.0 or len(offsets) != 1:
        raise RuntimeError(
            "5 um nucleus contract changed: expected 4 um support and one offset"
        )
    if float(problem["config"].dt) != DT_S:
        raise RuntimeError("5 um POC changed the time step")
    if N_STEPS != EXPECTED_PRODUCTION_N_STEPS:
        raise RuntimeError(f"expected 31,667 steps, got {N_STEPS}")
    return report


def prepare_target(target_path):
    """Load one frozen target generated on the same 5 um grid."""
    frozen = _load_npz(target_path)
    expected_xz = (SHAPE_ZYX[0], SHAPE_ZYX[2])
    for name in (
        "q_xz",
        "orientation_ids_xz",
        "melt_mask_soft_xz",
        "melt_mask_hard_xz",
        "roi_mask_xz",
    ):
        if tuple(frozen[name].shape) != expected_xz:
            raise RuntimeError(
                f"5 um target {name} has shape {frozen[name].shape}, "
                f"expected {expected_xz}"
            )
    roi = np.asarray(frozen["roi_mask_xz"], dtype=bool)
    if not np.any(roi):
        raise RuntimeError("5 um target ROI is empty")
    bounding_box = tuple(int(value) for value in frozen["roi_bounding_box"])
    expected_boundary = (
        2 * (bounding_box[1] - bounding_box[0]) + 1,
        2 * (bounding_box[3] - bounding_box[2]) + 1,
    )
    if tuple(frozen["boundary_soft_roi"].shape) != expected_boundary:
        raise RuntimeError(
            "5 um target boundary shape does not match its ROI bounding box"
        )
    return {
        "frozen": frozen,
        "roi_mask_xz": roi,
        "roi_bounding_box": bounding_box,
    }


def make_poc_objective(
    problem,
    target,
    scales,
    n_steps,
    *,
    remat_levels=POC_REMAT_LEVELS,
    remat_inner_steps=POC_REMAT_INNER_STEPS,
    remat_chunks_per_block=POC_REMAT_CHUNKS_PER_BLOCK,
    remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
):
    """Evaluate the frozen loss directly on one shared 5 um grid."""
    forward = make_process_forward(
        problem,
        use_remat=True,
        n_steps=int(n_steps),
        remat_levels=int(remat_levels),
        remat_inner_steps=int(remat_inner_steps),
        remat_chunks_per_block=int(remat_chunks_per_block),
        remat_chunk_steps=int(remat_chunk_steps),
    )
    frozen = target["frozen"]
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_melt = jnp.asarray(frozen["melt_mask_soft_xz"], dtype=jnp.float32)
    vgg_scale = jax.lax.stop_gradient(jnp.asarray(scales["vgg"], jnp.float32))
    mask_scale = jax.lax.stop_gradient(jnp.asarray(scales["mask"], jnp.float32))

    def objective(log_parameters):
        result = forward(log_parameters)
        boundary = roi_soft_boundary(
            result["eta_xz"], fixed_roi, bounding_box
        )
        vgg_raw, (vgg_style, vgg_content) = vgg_bridge.vgg_loss_with_aux(
            boundary[None, ...]
        )
        mask_raw = soft_dice_loss(result["melt_mask_soft_xz"], target_melt)
        vgg_normalized = vgg_raw / vgg_scale
        mask_normalized = mask_raw / mask_scale
        total = (
            vgg_normalized
            + mask_normalized
            + OVERFLOW_WEIGHT * result["overflow_loss"]
        )
        auxiliary = {
            "process": result["process"],
            "vgg_roi_loss_raw": vgg_raw,
            "vgg_roi_loss_normalized": vgg_normalized,
            "vgg_style_loss": vgg_style,
            "vgg_content_loss": vgg_content,
            "mask_loss_raw": mask_raw,
            "mask_loss_normalized": mask_normalized,
            "overflow_loss": result["overflow_loss"],
            "boundary_soft_roi": boundary,
            "orientation_ids_xz": result["orientation_ids_xz"],
            "q_xz": result["q_xz"],
            "melt_mask_hard_xz": result["melt_mask_hard_xz"],
        }
        return total, auxiliary

    return objective


def _peak_memory_mib():
    statistics = jax.devices()[0].memory_stats() or {}
    value = statistics.get("peak_bytes_in_use")
    return None if value is None else float(value) / (1024.0**2)


def _host_snapshot(auxiliary):
    host = jax.device_get(auxiliary)
    return {
        "process": np.asarray(host["process"], dtype=np.float64),
        "boundary_soft_roi": np.asarray(
            host["boundary_soft_roi"], dtype=np.float32
        ),
        "orientation_ids_xz": np.asarray(
            host["orientation_ids_xz"], dtype=np.int16
        ),
        "q_xz": np.asarray(host["q_xz"], dtype=np.float32),
    }


def _history_row(iteration, total, auxiliary, gradient):
    process = np.asarray(jax.device_get(auxiliary["process"]), dtype=np.float64)
    gradient = np.asarray(jax.device_get(gradient), dtype=np.float64)
    return {
        "iteration": int(iteration),
        "P": float(process[0]),
        "v": float(process[1]),
        "total_loss": float(np.asarray(jax.device_get(total))),
        "vgg_roi_loss_raw": float(
            np.asarray(jax.device_get(auxiliary["vgg_roi_loss_raw"]))
        ),
        "dL_dP": float(gradient[0] / process[0]),
        "dL_dv": float(gradient[1] / process[1]),
    }


def _style_axes(axis):
    axis.grid(False)
    axis.tick_params(direction="in", top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202020")


def _configure_matplotlib():
    import matplotlib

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


def plot_history(rows, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figures.icces_figs.plot_style import apply_relative_frame_style

    _configure_matplotlib()
    iteration = np.asarray([row["iteration"] for row in rows])
    values = (
        ("total_loss", "Total loss", "#2a6fbb"),
        ("P", "$P$ (W)", "#d97904"),
        ("v", "$v$ (mm s$^{-1}$)", "#7a5195"),
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(183.0 / 25.4, 55.0 / 25.4), squeeze=False
    )
    letters = iter("abc")
    for axis, (name, label, color) in zip(axes.ravel(), values):
        data = np.asarray([row[name] for row in rows], dtype=float)
        axis.plot(iteration, data, color=color, linewidth=1.5, marker="o", markersize=2.6)
        if name == "total_loss":
            best = int(np.argmin(data))
            axis.scatter(
                iteration[best], data[best], s=18, color="#b13c3c", zorder=3
            )
        axis.set_xlabel("Iteration")
        axis.set_ylabel(label)
        axis.set_xlim(iteration.min(), iteration.max())
        axis.text(
            -0.15,
            1.04,
            next(letters),
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#111111",
        )
        _style_axes(axis)
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.23, top=0.92, wspace=0.42)
    apply_relative_frame_style(axes.ravel())
    figure.savefig(output_path, dpi=600, facecolor="white")
    plt.close(figure)


def plot_roi_comparison(target, snapshots, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    from figures.icces_figs.plot_style import apply_relative_frame_style

    _configure_matplotlib()
    frozen = target["frozen"]
    bounding_box = tuple(int(value) for value in frozen["roi_bounding_box"])
    boundary_extent = (
        SPACING_UM * bounding_box[2],
        SPACING_UM * bounding_box[3],
        SPACING_UM * bounding_box[0],
        SPACING_UM * bounding_box[1],
    )
    labels = ("Target", "Initial", "Best", "Final")
    boundary_values = (
        np.asarray(frozen["boundary_soft_roi"]),
        snapshots["initial"]["boundary_soft_roi"],
        snapshots["best"]["boundary_soft_roi"],
        snapshots["final"]["boundary_soft_roi"],
    )
    orientation_values = (
        np.asarray(frozen["orientation_ids_xz"]),
        snapshots["initial"]["orientation_ids_xz"],
        snapshots["best"]["orientation_ids_xz"],
        snapshots["final"]["orientation_ids_xz"],
    )
    q_values = (
        np.asarray(frozen["q_xz"]),
        snapshots["initial"]["q_xz"],
        snapshots["best"]["q_xz"],
        snapshots["final"]["q_xz"],
    )
    figure, axes = plt.subplots(
        2, 4, figsize=(183.0 / 25.4, 78.0 / 25.4), squeeze=False
    )
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm(np.arange(-0.5, 20.5, 1.0), 20)
    letters = iter("abcdefgh")
    for column, label in enumerate(labels):
        boundary_axis = axes[0, column]
        boundary_axis.imshow(
            boundary_values[column],
            origin="lower",
            extent=boundary_extent,
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
            rasterized=True,
        )
        orientation_axis = axes[1, column]
        orientation = np.ma.masked_where(
            q_values[column] < 0.5, orientation_values[column]
        )
        orientation_axis.imshow(
            orientation,
            origin="lower",
            extent=(0.0, 520.0, 0.0, 100.0),
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            aspect="auto",
            rasterized=True,
        )
        for axis in (boundary_axis, orientation_axis):
            axis.text(
                0.03,
                0.94,
                label,
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontweight="bold",
                color="#111111",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.7},
            )
            axis.set_xlabel("$x$ (µm)")
            axis.set_ylabel("$z$ (µm)")
            axis.text(
                -0.17,
                1.04,
                next(letters),
                transform=axis.transAxes,
                ha="left",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#111111",
            )
            _style_axes(axis)
    figure.subplots_adjust(left=0.065, right=0.995, bottom=0.14, top=0.96, wspace=0.35, hspace=0.48)
    apply_relative_frame_style(axes.ravel())
    figure.savefig(output_path, dpi=600, facecolor="white")
    plt.close(figure)


def run(arguments):
    output_dir = Path(arguments.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    problem = build_poc_problem(arguments.tesr)
    audit = scale_audit(problem)
    target = prepare_target(arguments.target)
    scales = _load_scales(arguments.normalization)
    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device=arguments.vgg_device
    )
    n_steps = 2 if arguments.short_smoke else POC_N_STEPS
    iterations = 0 if arguments.short_smoke else int(arguments.iterations)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    objective = make_poc_objective(
        problem,
        target,
        scales,
        n_steps,
        remat_levels=POC_REMAT_LEVELS,
        remat_inner_steps=POC_REMAT_INNER_STEPS,
        remat_chunks_per_block=POC_REMAT_CHUNKS_PER_BLOCK,
        remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
    )
    value_and_gradient = jax.jit(jax.value_and_grad(objective, has_aux=True))
    log_parameters = log_parameters_from_process(
        INITIAL_POWER_W, INITIAL_VELOCITY_MM_PER_S
    )
    compile_started = time.perf_counter()
    compiled = value_and_gradient.lower(log_parameters).compile()
    compile_seconds = time.perf_counter() - compile_started
    optimizer = None if iterations == 0 else make_optimizer(iterations)
    optimizer_state = None if optimizer is None else optimizer.init(log_parameters)

    history_path = output_dir / "history.csv"
    rows = []
    snapshots = {}
    best_total = np.inf
    best_iteration = -1
    smoke_runtime = None
    smoke_peak_memory = None
    iteration_seconds = []
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for iteration in range(iterations + 1):
            started = time.perf_counter()
            ((total, auxiliary), gradient) = compiled(log_parameters)
            jax.block_until_ready(gradient)
            elapsed = time.perf_counter() - started
            iteration_seconds.append(elapsed)
            row = _history_row(iteration, total, auxiliary, gradient)
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            print(json.dumps(row), flush=True)
            values = np.asarray(
                [
                    row["total_loss"],
                    row["vgg_roi_loss_raw"],
                    row["dL_dP"],
                    row["dL_dv"],
                    row["P"],
                    row["v"],
                ]
            )
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(f"non-finite iteration {iteration}: {row}")
            if iteration == 0:
                smoke_runtime = elapsed
                smoke_peak_memory = _peak_memory_mib()
                snapshots["initial"] = _host_snapshot(auxiliary)
                if not arguments.short_smoke and (
                    row["dL_dP"] == 0.0 or row["dL_dv"] == 0.0
                ):
                    raise RuntimeError(f"full gradient is zero at the initial point: {row}")
            if row["total_loss"] < best_total:
                best_total = row["total_loss"]
                best_iteration = iteration
                snapshots["best"] = _host_snapshot(auxiliary)
            if iteration == iterations:
                snapshots["final"] = _host_snapshot(auxiliary)
                break
            if optimizer is None:
                raise RuntimeError("optimizer is unavailable for a requested update")
            updates, optimizer_state = optimizer.update(
                gradient, optimizer_state, log_parameters
            )
            log_parameters = optax.apply_updates(log_parameters, updates)

    initial = rows[0]
    best = rows[best_iteration]
    final = rows[-1]
    checkpoint_path = output_dir / "final_optimizer.pkl"
    if not arguments.short_smoke:
        payload = {
            "schema_version": 1,
            "iteration": iterations,
            "log_parameters": jax.device_get(log_parameters),
            "optimizer_state": jax.device_get(optimizer_state),
        }
        with checkpoint_path.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        plot_history(rows, output_dir / "optimization_curves.png")
        plot_roi_comparison(
            target, snapshots, output_dir / "roi_initial_best_final.png"
        )

    report = {
        "complete": True,
        "proof_of_concept": not arguments.short_smoke,
        "domain_um": DOMAIN_UM,
        "grid_shape_zyx": SHAPE_ZYX,
        "cells": int(prod(SHAPE_ZYX)),
        "spacing_um": SPACING_UM,
        "n_steps": n_steps,
        "iterations": iterations,
        "process_points": {
            "initial": [INITIAL_POWER_W, INITIAL_VELOCITY_MM_PER_S],
            "ground_truth": [TARGET_POWER_W, TARGET_VELOCITY_MM_PER_S],
        },
        "initial_structure": {
            "source": "direct Neper rasterization at 5 um",
            "full_tesr": Path(arguments.tesr).resolve(),
            "full_tesr_sha256": _sha256_file(arguments.tesr),
            "full_grid_shape_zyx": FULL_NEPER_SHAPE_ZYX,
            "cropping": "retain x indices [0, 104)",
            "neper_grains": 12000,
            "neper_seed": 1,
            "orientation_seed": 0,
        },
        "target_sha256": _sha256_file(arguments.target),
        "normalization": scales,
        "scale_audit": audit,
        "gaussian_bank": {
            **problem["bank_summary"],
            "sha256": problem["bank_sha256"],
        },
        "observation_alignment": {
            "candidate_xz_shape": (SHAPE_ZYX[0], SHAPE_ZYX[2]),
            "target_xz_shape": target["frozen"]["melt_mask_soft_xz"].shape,
            "roi_bounding_box": target["roi_bounding_box"],
            "target_boundary_shape": target["frozen"]["boundary_soft_roi"].shape,
            "method": "same-grid direct comparison without cross-grid resize",
        },
        "smoke": {
            **initial,
            "compile_seconds": compile_seconds,
            "value_and_gradient_seconds": smoke_runtime,
            "peak_gpu_memory_mib": smoke_peak_memory,
            "finite_nonzero_gradient": bool(
                np.isfinite(initial["dL_dP"])
                and np.isfinite(initial["dL_dv"])
                and initial["dL_dP"] != 0.0
                and initial["dL_dv"] != 0.0
            ),
        },
        "runtime": {
            "value_and_gradient_seconds": iteration_seconds,
            "median_seconds": float(np.median(iteration_seconds)),
        },
        "initial": initial,
        "best": best,
        "final": final,
        "loss": {
            "best_iteration": best_iteration,
            "best_reduction_fraction": float(
                (initial["total_loss"] - best["total_loss"])
                / max(abs(initial["total_loss"]), 1.0e-12)
            ),
            "final_reduction_fraction": float(
                (initial["total_loss"] - final["total_loss"])
                / max(abs(initial["total_loss"]), 1.0e-12)
            ),
            "best_below_initial": bool(
                best["total_loss"] < initial["total_loss"]
            ),
            "final_below_initial": bool(
                final["total_loss"] < initial["total_loss"]
            ),
        },
        "parameters_moved": bool(
            final["P"] != initial["P"] or final["v"] != initial["v"]
        ),
        "outputs": {
            "history_csv": history_path,
            "roi_png": None
            if arguments.short_smoke
            else output_dir / "roi_initial_best_final.png",
            "curves_png": None
            if arguments.short_smoke
            else output_dir / "optimization_curves.png",
            "final_checkpoint": None
            if arguments.short_smoke
            else checkpoint_path,
        },
    }
    _write_json(output_dir / "final.json", report)
    print(json.dumps(_json_safe(report), indent=2), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vgg-device", default="cpu")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--short-smoke", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
