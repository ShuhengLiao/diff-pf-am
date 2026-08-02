"""Collect stages B-D for Gaussian diffuse-sphere nucleation."""
import argparse
import csv
import json
import logging
from math import prod
from pathlib import Path
import resource
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.ambbench_case0 import (
    DT,
    gaussian_case0_config,
)
from src.pf.gaussian_nucleation.bank import (
    GaussianNucleationBank,
    build_gaussian_bank,
    critical_undercooling,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianModelParameters,
)
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    DEFAULT_INTERFACE_WIDTH_UM,
    GaussianDiffuseSphereConfig,
)
from src.pf.gaussian_nucleation.diffuse_sphere.implantation import (
    apply_diffuse_sphere,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.solver import (
    make_gaussian_simulator,
    make_gaussian_stepper,
)


SOURCE_PROBE = Path(
    "data/local_results/20260731_131957_gaussian_survival_probe/"
    "numpy/probe_data.npz"
)
INITIAL_RADII_UM = (5.0, 6.0, 8.0, 10.0)
INITIAL_CLOSURES_K = (60.0, 67.0, 72.0, 77.0)
EXTENDED_RADII_UM = INITIAL_RADII_UM + (12.0, 14.0)
EXTENDED_CLOSURES_K = INITIAL_CLOSURES_K + (82.0, 87.0)
SURVIVAL_REQUIRED = 17
VISIBLE_Q = 0.5
TIME_OFFSETS_US = (10.0, 25.0, 50.0)
PARAMETERS = GaussianModelParameters()


def _json_value(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=_json_value)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _prepare_output(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for stage in ("02_stage_b", "03_stage_c", "04_stage_d"):
        stage_dir = out_dir / stage
        if stage_dir.exists() and any(stage_dir.iterdir()):
            raise FileExistsError(
                f"refusing to overwrite nonempty {stage_dir}"
            )
        for child in ("logs", "figures", "reports", "numpy"):
            (stage_dir / child).mkdir(parents=True, exist_ok=True)


def _configure_logging(path):
    logger = logging.getLogger("gaussian_diffuse_sphere_validation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _configure_plotting():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.fallback": "stix",
            "font.size": 8.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.88,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.top": False,
            "ytick.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.88,
            "ytick.major.width": 0.88,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _save_figure(fig, base):
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _panel_label(axis, label):
    axis.text(
        -0.13,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
    )


def _load_thermal_source():
    with np.load(SOURCE_PROBE) as data:
        seed_rows = np.asarray(data["selected_seed_rows"], dtype=np.int32)
        traces = np.asarray(data["temperature_traces_K"], dtype=np.float32)
    full_config = gaussian_case0_config()
    bank = build_gaussian_bank(full_config, seed=0)
    linear_indices = seed_rows[:, 6]
    thresholds = np.asarray(
        critical_undercooling(bank, full_config)
    )[linear_indices]
    return seed_rows, traces, thresholds


def _probe_shape(spacing_um):
    if float(spacing_um) == 2.0:
        return (21, 21, 21)
    if float(spacing_um) == 1.0:
        return (41, 41, 41)
    raise ValueError("supported calibration spacings are 1 and 2 um")


def _probe_config(spacing_um, orientations):
    shape = _probe_shape(spacing_um)
    spacing_mm = float(spacing_um) / 1000.0
    return GaussianModelConfig(
        grid_shape=shape,
        spacing=(spacing_mm, spacing_mm, spacing_mm),
        dt=DT,
        num_orientations=orientations,
        material=GaussianMaterialConfig(),
    )


def _radial_kernel(shape, spacing_um, radius_um, width_um):
    axes = [
        (np.arange(size) - (size - 1) / 2.0) * spacing_um
        for size in shape
    ]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    distance = np.sqrt(z**2 + y**2 + x**2)
    core = radius_um - 0.5 * width_um
    support = radius_um + 0.5 * width_um
    scaled = np.clip((distance - core) / width_um, 0.0, 1.0)
    kernel = 1.0 - 3.0 * scaled**2 + 2.0 * scaled**3
    return np.where(
        distance <= core,
        1.0,
        np.where(distance < support, kernel, 0.0),
    ).astype(np.float32)


def _single_sphere_fields(shape, spacing_um, radii):
    capped_mass = []
    capped_field = []
    tau = 0.01
    epsilon = 1e-6
    for radius in radii:
        kernel = _radial_kernel(
            shape, spacing_um, radius, DEFAULT_INTERFACE_WIDTH_UM
        ).reshape(-1)
        norm = np.sqrt(kernel**2 + epsilon**2)
        denominator_mass = 1.0 + tau * np.logaddexp(
            0.0, (kernel - 1.0) / tau
        )
        denominator_norm = 1.0 + tau * np.logaddexp(
            0.0, (norm - 1.0) / tau
        )
        capped_mass.append(kernel / denominator_mass)
        capped_field.append(kernel / denominator_norm)
    return np.asarray(capped_mass), np.asarray(capped_field)


def _first_reached_steps(traces, thresholds, closures, raw_steps):
    rows = []
    for trace_index, threshold in enumerate(thresholds):
        undercooling = 1609.0 - traces[:, trace_index]
        for closure in closures:
            candidates = np.flatnonzero(
                (np.arange(traces.shape[0]) >= raw_steps[trace_index])
                & (undercooling >= threshold + closure)
            )
            rows.append(int(candidates[0]) if candidates.size else -1)
    return np.asarray(rows, dtype=np.int32).reshape(
        len(thresholds), len(closures)
    )


def _run_calibration_batch(
    traces,
    thresholds,
    raw_steps,
    radii,
    closures,
    spacing_um,
):
    config = _probe_config(spacing_um, orientations=2)
    shape = config.grid_shape
    cells = int(prod(shape))
    radius_values, closure_values, trace_values = np.meshgrid(
        np.asarray(radii),
        np.asarray(closures),
        np.arange(traces.shape[1]),
        indexing="ij",
    )
    radius_flat = radius_values.reshape(-1)
    closure_flat = closure_values.reshape(-1)
    trace_flat = trace_values.reshape(-1)
    batch = radius_flat.size
    insertion_by_trace = _first_reached_steps(
        traces, thresholds, closures, raw_steps
    )
    insertion_steps = np.asarray(
        [
            insertion_by_trace[trace_id, list(closures).index(closure)]
            for trace_id, closure in zip(trace_flat, closure_flat)
        ],
        dtype=np.int32,
    )
    raw_batch = raw_steps[trace_flat]
    mass_by_radius, field_by_radius = _single_sphere_fields(
        shape, spacing_um, radii
    )
    radius_lookup = {value: index for index, value in enumerate(radii)}
    profile_index = np.asarray(
        [radius_lookup[value] for value in radius_flat], dtype=np.int32
    )
    capped_mass = jnp.asarray(mass_by_radius[profile_index])
    capped_field = jnp.asarray(field_by_radius[profile_index])
    traces_jax = jnp.asarray(traces[:, trace_flat].T)
    insertion_jax = jnp.asarray(insertion_steps)
    raw_jax = jnp.asarray(raw_batch)
    rhs = make_allen_cahn_rhs(config)
    center = cells // 2
    eta0 = jnp.zeros((batch, cells, 2), dtype=jnp.float32)
    eta0 = eta0.at[:, :, 0].set(1.0)
    initial_captured = jnp.zeros((batch,), dtype=bool)
    initial_implanted = jnp.zeros((batch,), dtype=bool)
    cell_volume_um3 = float(spacing_um) ** 3

    def one_step(carry, step):
        eta, captured, implanted = carry
        temperature_scalar = traces_jax[:, step - 1]
        temperature = jnp.broadcast_to(
            temperature_scalar[:, None], (batch, cells)
        )
        rate = jax.vmap(rhs, in_axes=(0, 0, None))(
            eta, temperature, PARAMETERS
        )
        eta_ac = eta + config.dt * rate
        q_before = jnp.sum(eta_ac**2, axis=2)
        center_q = q_before[:, center]
        captured_now = (
            (~captured)
            & (~implanted)
            & (step >= raw_jax)
            & (center_q >= 0.5)
        )
        captured = captured | captured_now
        insert = (
            (~captured)
            & (~implanted)
            & (insertion_jax >= 0)
            & (step == insertion_jax)
            & (center_q < 0.1)
        )
        occupancy = (q_before < 0.1).astype(eta.dtype)
        inserted_eta = (
            (1.0 - occupancy * capped_mass)[:, :, None] * eta_ac
        )
        inserted_eta = inserted_eta.at[:, :, 1].add(
            occupancy * capped_field
        )
        eta_next = jnp.where(insert[:, None, None], inserted_eta, eta_ac)
        implanted = implanted | insert
        nucleus_q = eta_next[:, :, 1] ** 2
        metrics = jnp.stack(
            (
                jnp.sum(nucleus_q, axis=1) * cell_volume_um3,
                jnp.sum(nucleus_q >= VISIBLE_Q, axis=1)
                * cell_volume_um3,
                nucleus_q[:, center],
                insert.astype(eta.dtype),
                captured_now.astype(eta.dtype),
                jnp.max(jnp.sum(eta_next**2, axis=2), axis=1),
            ),
            axis=1,
        )
        return (eta_next, captured, implanted), metrics

    run = jax.jit(
        lambda: jax.lax.scan(
            one_step,
            (eta0, initial_captured, initial_implanted),
            jnp.arange(1, traces.shape[0], dtype=jnp.int32),
        )
    )
    start = time.perf_counter()
    (final_eta, captured, implanted), history = run()
    final_eta.block_until_ready()
    elapsed = time.perf_counter() - start
    return {
        "history": np.asarray(history),
        "captured": np.asarray(captured),
        "implanted": np.asarray(implanted),
        "insertion_steps": insertion_steps,
        "raw_steps": raw_batch,
        "radius_um": radius_flat,
        "closure_K": closure_flat,
        "trace_id": trace_flat,
        "elapsed_seconds": elapsed,
        "spacing_um": float(spacing_um),
        "final_all_finite": bool(
            np.all(np.isfinite(np.asarray(final_eta)))
        ),
    }


def _calibration_rows(result, traces):
    history = result["history"]
    rows = []
    offsets = tuple(
        int(round(value * 1e-6 / DT)) for value in TIME_OFFSETS_US
    )
    for batch_id in range(result["radius_um"].size):
        insertion = int(result["insertion_steps"][batch_id])
        trace_id = int(result["trace_id"][batch_id])
        initial_index = max(insertion - 1, 0)
        final_mass = float(history[-1, batch_id, 0])
        initial_mass = (
            float(history[initial_index, batch_id, 0])
            if insertion >= 1 and result["implanted"][batch_id]
            else 0.0
        )
        initial_visible = (
            float(history[initial_index, batch_id, 1])
            if insertion >= 1 and result["implanted"][batch_id]
            else 0.0
        )
        metrics = {}
        for offset_us, offset_steps in zip(TIME_OFFSETS_US, offsets):
            index = min(
                max(insertion - 1 + offset_steps, 0),
                history.shape[0] - 1,
            )
            metrics[f"visible_volume_{offset_us:g}us_um3"] = float(
                history[index, batch_id, 1]
            )
            metrics[f"mass_{offset_us:g}us_um3"] = float(
                history[index, batch_id, 0]
            )
        robust = bool(
            result["implanted"][batch_id]
            and initial_visible > 0.0
            and float(history[-1, batch_id, 1])
            >= 0.5 * initial_visible
            and final_mass > initial_mass
        )
        rows.append(
            {
                "spacing_um": result["spacing_um"],
                "radius_um": float(result["radius_um"][batch_id]),
                "closure_undercooling_K": float(
                    result["closure_K"][batch_id]
                ),
                "trace_id": trace_id,
                "raw_trigger_step": int(result["raw_steps"][batch_id]),
                "raw_trigger_temperature_K": float(
                    traces[int(result["raw_steps"][batch_id]), trace_id]
                ),
                "actual_insertion_step": insertion,
                "actual_insertion_temperature_K": (
                    float(traces[insertion, trace_id])
                    if insertion >= 0
                    else np.nan
                ),
                "captured_before_insertion": bool(
                    result["captured"][batch_id]
                ),
                "implanted": bool(result["implanted"][batch_id]),
                "initial_visible_volume_um3": initial_visible,
                "initial_mass_um3": initial_mass,
                **metrics,
                "final_visible_volume_um3": float(
                    history[-1, batch_id, 1]
                ),
                "final_mass_um3": final_mass,
                "q_max": float(np.max(history[:, batch_id, 5])),
                "robust_survival": robust,
            }
        )
    return rows


def _summarize_calibration(rows):
    groups = {}
    for row in rows:
        key = (
            float(row["spacing_um"]),
            float(row["radius_um"]),
            float(row["closure_undercooling_K"]),
        )
        groups.setdefault(key, []).append(row)
    summaries = []
    for (spacing, radius, closure), group in sorted(groups.items()):
        raw_temperature = np.asarray(
            [row["raw_trigger_temperature_K"] for row in group]
        )
        actual_temperature = np.asarray(
            [
                row["actual_insertion_temperature_K"]
                for row in group
                if np.isfinite(row["actual_insertion_temperature_K"])
            ]
        )
        raw_std = float(np.std(raw_temperature))
        actual_std = (
            float(np.std(actual_temperature))
            if actual_temperature.size
            else 0.0
        )
        summaries.append(
            {
                "spacing_um": spacing,
                "radius_um": radius,
                "closure_undercooling_K": closure,
                "robust_survival_count": int(
                    sum(row["robust_survival"] for row in group)
                ),
                "implanted_count": int(
                    sum(row["implanted"] for row in group)
                ),
                "captured_count": int(
                    sum(
                        row["captured_before_insertion"] for row in group
                    )
                ),
                "median_final_visible_volume_um3": float(
                    np.median(
                        [row["final_visible_volume_um3"] for row in group]
                    )
                ),
                "raw_temperature_std_K": raw_std,
                "actual_temperature_std_K": actual_std,
                "temperature_std_retention": (
                    actual_std / raw_std if raw_std > 0.0 else 1.0
                ),
            }
        )
    return summaries


def _select_candidate(summary_2um, evaluate_1um):
    ordered = sorted(
        summary_2um,
        key=lambda row: (
            float(row["radius_um"]),
            float(row["closure_undercooling_K"]),
        ),
    )
    formal_2um = [
        row
        for row in ordered
        if row["robust_survival_count"] >= SURVIVAL_REQUIRED
        and row["temperature_std_retention"] >= 0.8
    ]
    evaluated = []
    for row in formal_2um:
        fine_summary, fine_rows = evaluate_1um(
            row["radius_um"], row["closure_undercooling_K"]
        )
        coarse_volume = row["median_final_visible_volume_um3"]
        fine_volume = fine_summary["median_final_visible_volume_um3"]
        relative_difference = abs(fine_volume - coarse_volume) / max(
            abs(coarse_volume), abs(fine_volume), 1e-12
        )
        candidate = {
            "coarse": row,
            "fine": fine_summary,
            "grid_median_volume_relative_difference": relative_difference,
            "formal_pass": bool(
                fine_summary["robust_survival_count"]
                >= SURVIVAL_REQUIRED
                and fine_summary["temperature_std_retention"] >= 0.8
                and relative_difference <= 0.25
            ),
        }
        evaluated.append((candidate, fine_rows))
        if candidate["formal_pass"]:
            return candidate, fine_rows, evaluated

    diagnostic_pool = evaluated
    if not diagnostic_pool:
        for row in ordered:
            fine_summary, fine_rows = evaluate_1um(
                row["radius_um"], row["closure_undercooling_K"]
            )
            coarse_volume = row["median_final_visible_volume_um3"]
            fine_volume = fine_summary["median_final_visible_volume_um3"]
            relative_difference = abs(fine_volume - coarse_volume) / max(
                abs(coarse_volume), abs(fine_volume), 1e-12
            )
            candidate = {
                "coarse": row,
                "fine": fine_summary,
                "grid_median_volume_relative_difference": relative_difference,
                "formal_pass": False,
            }
            diagnostic_pool.append((candidate, fine_rows))
    diagnostic_pool.sort(
        key=lambda item: (
            -min(
                item[0]["coarse"]["robust_survival_count"],
                item[0]["fine"]["robust_survival_count"],
            ),
            item[0]["coarse"]["radius_um"],
            item[0]["coarse"]["closure_undercooling_K"],
        )
    )
    selected, rows = diagnostic_pool[0]
    return selected, rows, evaluated


def run_stage_b(out_dir, logger):
    seed_rows, traces, thresholds = _load_thermal_source()
    raw_steps = seed_rows[:, 1]
    stage = out_dir / "02_stage_b"
    logger.info("stage B initial 2 um scan")
    coarse = _run_calibration_batch(
        traces,
        thresholds,
        raw_steps,
        INITIAL_RADII_UM,
        INITIAL_CLOSURES_K,
        spacing_um=2.0,
    )
    coarse_rows = _calibration_rows(coarse, traces)
    coarse_summary = _summarize_calibration(coarse_rows)
    if not any(
        row["robust_survival_count"] >= SURVIVAL_REQUIRED
        and row["temperature_std_retention"] >= 0.8
        for row in coarse_summary
    ):
        logger.info("stage B extending parameter grid")
        coarse = _run_calibration_batch(
            traces,
            thresholds,
            raw_steps,
            EXTENDED_RADII_UM,
            EXTENDED_CLOSURES_K,
            spacing_um=2.0,
        )
        coarse_rows = _calibration_rows(coarse, traces)
        coarse_summary = _summarize_calibration(coarse_rows)

    fine_cache = {}

    def evaluate_1um(radius, closure):
        key = (float(radius), float(closure))
        if key not in fine_cache:
            logger.info(
                "stage B fine-grid check radius=%g closure=%g",
                radius,
                closure,
            )
            result = _run_calibration_batch(
                traces,
                thresholds,
                raw_steps,
                (float(radius),),
                (float(closure),),
                spacing_um=1.0,
            )
            rows = _calibration_rows(result, traces)
            fine_cache[key] = (_summarize_calibration(rows)[0], rows)
        return fine_cache[key]

    selected, selected_fine_rows, evaluated = _select_candidate(
        coarse_summary, evaluate_1um
    )
    selected_radius = float(selected["coarse"]["radius_um"])
    selected_closure = float(
        selected["coarse"]["closure_undercooling_K"]
    )
    selected_coarse_rows = [
        row
        for row in coarse_rows
        if row["radius_um"] == selected_radius
        and row["closure_undercooling_K"] == selected_closure
    ]
    all_fine_rows = [
        row
        for _, rows in fine_cache.values()
        for row in rows
    ]
    _write_csv(stage / "reports" / "calibration_rows_2um.csv", coarse_rows)
    _write_csv(stage / "reports" / "calibration_summary_2um.csv", coarse_summary)
    _write_csv(stage / "reports" / "fine_grid_rows.csv", all_fine_rows)
    _write_json(
        stage / "reports" / "selected_config.json",
        {
            "selected_radius_um": selected_radius,
            "selected_closure_undercooling_K": selected_closure,
            "interface_width_um": DEFAULT_INTERFACE_WIDTH_UM,
            "formal_pass": selected["formal_pass"],
            "selection_order": "minimum radius then minimum closure",
            "survival_required": SURVIVAL_REQUIRED,
            "coarse": selected["coarse"],
            "fine": selected["fine"],
            "grid_median_volume_relative_difference": selected[
                "grid_median_volume_relative_difference"
            ],
            "initial_grid_extended": len(coarse_summary) > 16,
            "device": str(jax.devices()[0]),
            "source_probe": str(SOURCE_PROBE),
        },
    )
    np.savez_compressed(
        stage / "numpy" / "selected_histories.npz",
        traces_K=traces,
        seed_rows=seed_rows,
        raw_thresholds_K=thresholds,
        selected_coarse_rows=np.asarray(
            [
                (
                    row["trace_id"],
                    row["raw_trigger_step"],
                    row["actual_insertion_step"],
                    row["initial_visible_volume_um3"],
                    row["final_visible_volume_um3"],
                    row["initial_mass_um3"],
                    row["final_mass_um3"],
                    row["robust_survival"],
                )
                for row in selected_coarse_rows
            ],
            dtype=np.float64,
        ),
        selected_fine_rows=np.asarray(
            [
                (
                    row["trace_id"],
                    row["raw_trigger_step"],
                    row["actual_insertion_step"],
                    row["initial_visible_volume_um3"],
                    row["final_visible_volume_um3"],
                    row["initial_mass_um3"],
                    row["final_mass_um3"],
                    row["robust_survival"],
                )
                for row in selected_fine_rows
            ],
            dtype=np.float64,
        ),
    )
    plot_stage_b(
        coarse_summary,
        selected_coarse_rows,
        selected_fine_rows,
        stage / "figures" / "diffuse_sphere_calibration",
    )
    logger.info(
        "stage B selected radius=%g um closure=%g K formal_pass=%s",
        selected_radius,
        selected_closure,
        selected["formal_pass"],
    )
    return {
        "sphere_config": GaussianDiffuseSphereConfig(
            radius_um=selected_radius,
            interface_width_um=DEFAULT_INTERFACE_WIDTH_UM,
            closure_undercooling_K=selected_closure,
        ),
        "formal_pass": bool(selected["formal_pass"]),
        "seed_rows": seed_rows,
        "traces": traces,
        "thresholds": thresholds,
    }


def plot_stage_b(coarse_summary, coarse_rows, fine_rows, output):
    _configure_plotting()
    radii = sorted({row["radius_um"] for row in coarse_summary})
    closures = sorted(
        {row["closure_undercooling_K"] for row in coarse_summary}
    )
    matrix = np.full((len(radii), len(closures)), np.nan)
    for row in coarse_summary:
        matrix[radii.index(row["radius_um"]), closures.index(
            row["closure_undercooling_K"]
        )] = row["robust_survival_count"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    image = axes[0].imshow(
        matrix,
        origin="lower",
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=21,
    )
    axes[0].set_xticks(range(len(closures)), [f"{value:g}" for value in closures])
    axes[0].set_yticks(range(len(radii)), [f"{value:g}" for value in radii])
    axes[0].set_xlabel("Closure (K)")
    axes[0].set_ylabel("Radius (µm)")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[0].text(
                column,
                row,
                f"{int(matrix[row, column])}",
                ha="center",
                va="center",
                color="#111111",
                fontsize=7,
            )
    colorbar = fig.colorbar(image, ax=axes[0], fraction=0.05, pad=0.03)
    colorbar.set_label("Surviving traces")
    _panel_label(axes[0], "a")

    axes[1].plot(
        [row["trace_id"] for row in coarse_rows],
        [row["final_visible_volume_um3"] for row in coarse_rows],
        "o-",
        color="#355f8d",
        linewidth=1.3,
        markersize=3.5,
        label="2 µm",
    )
    axes[1].plot(
        [row["trace_id"] for row in fine_rows],
        [row["final_visible_volume_um3"] for row in fine_rows],
        "s-",
        color="#c45a3c",
        linewidth=1.3,
        markersize=3.2,
        label="1 µm",
    )
    axes[1].set_xlabel("Thermal trace")
    axes[1].set_ylabel("Final volume (µm³)")
    axes[1].legend(frameon=False)
    _panel_label(axes[1], "b")
    fig.tight_layout(w_pad=1.8)
    _save_figure(fig, output)


def _two_sphere_fields(
    shape,
    spacing_um,
    radius_um,
    distance_um,
    insertion_order=(0, 1),
):
    cells = int(prod(shape))
    center = np.asarray([(value - 1) // 2 for value in shape])
    separation_cells = int(round(distance_um / spacing_um))
    left = center.copy()
    right = center.copy()
    left[2] -= separation_cells // 2
    right[2] += separation_cells - separation_cells // 2
    axes = [
        (np.arange(size) - center[axis]) * spacing_um
        for axis, size in enumerate(shape)
    ]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    coordinates = np.stack((z, y, x), axis=-1)
    center_coordinates = np.stack(
        (
            (left - center) * spacing_um,
            (right - center) * spacing_um,
        )
    )
    contribution = np.zeros(shape + (3,), dtype=np.float32)
    for index in insertion_order:
        orientation = (1, 2)[index]
        distance = np.sqrt(
            np.sum(
                (coordinates - center_coordinates[index]) ** 2,
                axis=-1,
            )
        )
        core = radius_um - 0.5 * DEFAULT_INTERFACE_WIDTH_UM
        scaled = np.clip(
            (distance - core) / DEFAULT_INTERFACE_WIDTH_UM, 0.0, 1.0
        )
        kernel = 1.0 - 3.0 * scaled**2 + 2.0 * scaled**3
        kernel = np.where(
            distance <= core,
            1.0,
            np.where(
                distance
                < radius_um + 0.5 * DEFAULT_INTERFACE_WIDTH_UM,
                kernel,
                0.0,
            ),
        )
        contribution[..., orientation] += kernel
    flat = contribution.reshape(cells, 3)
    mass = flat.sum(axis=1)
    norm = np.sqrt(np.sum(flat**2, axis=1) + 1e-12)
    denominator_mass = 1.0 + 0.01 * np.logaddexp(
        0.0, (mass - 1.0) / 0.01
    )
    denominator_norm = 1.0 + 0.01 * np.logaddexp(
        0.0, (norm - 1.0) / 0.01
    )
    return (
        mass / denominator_mass,
        flat / denominator_norm[:, None],
        np.ravel_multi_index(tuple(left), shape),
        np.ravel_multi_index(tuple(right), shape),
    )


def run_stage_c(out_dir, stage_b, logger):
    stage = out_dir / "03_stage_c"
    sphere = stage_b["sphere_config"]
    traces = stage_b["traces"]
    thresholds = stage_b["thresholds"]
    representative = traces.shape[1] // 2
    trace = traces[:, representative]
    raw_step = int(stage_b["seed_rows"][representative, 1])
    undercooling = 1609.0 - trace
    candidates = np.flatnonzero(
        (np.arange(trace.size) >= raw_step)
        & (
            undercooling
            >= thresholds[representative]
            + sphere.closure_undercooling_K
        )
    )
    insertion_step = int(candidates[0])
    spacing_um = 2.0
    shape = (41, 41, 41)
    config = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=DT,
        num_orientations=3,
        material=GaussianMaterialConfig(),
    )
    distances = np.asarray(
        (0.0, 0.5, 1.0, 1.5, 2.0)
    ) * sphere.radius_um
    fields = [
        _two_sphere_fields(
            shape, spacing_um, sphere.radius_um, distance
        )
        for distance in distances
    ]
    reversed_fields = [
        _two_sphere_fields(
            shape,
            spacing_um,
            sphere.radius_um,
            distance,
            insertion_order=(1, 0),
        )
        for distance in distances
    ]
    order_invariant = bool(
        all(
            np.array_equal(forward[0], reverse[0])
            and np.array_equal(forward[1], reverse[1])
            for forward, reverse in zip(fields, reversed_fields)
        )
    )
    capped_mass = jnp.asarray(np.stack([item[0] for item in fields]))
    capped_field = jnp.asarray(np.stack([item[1] for item in fields]))
    centers_left = jnp.asarray([item[2] for item in fields])
    centers_right = jnp.asarray([item[3] for item in fields])
    batch = distances.size
    cells = int(prod(shape))
    eta0 = jnp.zeros((batch, cells, 3), dtype=jnp.float32)
    eta0 = eta0.at[:, :, 0].set(1.0)
    rhs = make_allen_cahn_rhs(config)
    trace_jax = jnp.asarray(trace)

    def one_step(eta, step):
        temperature = jnp.full(
            (batch, cells), trace_jax[step - 1]
        )
        eta_ac = eta + config.dt * jax.vmap(
            rhs, in_axes=(0, 0, None)
        )(eta, temperature, PARAMETERS)
        q_before = jnp.sum(eta_ac**2, axis=2)
        occupancy = (q_before < 0.1).astype(eta.dtype)
        inserted = (
            (1.0 - occupancy * capped_mass)[:, :, None] * eta_ac
            + occupancy[:, :, None] * capped_field
        )
        eta_next = jnp.where(
            step == insertion_step, inserted, eta_ac
        )
        q = jnp.sum(eta_next**2, axis=2)
        new_squared = eta_next[:, :, 1:] ** 2
        new_sum = jnp.sum(new_squared, axis=2)
        secondary_fraction = (
            jnp.min(new_squared, axis=2) / (new_sum + 1e-12)
        )
        left_q = eta_next[
            jnp.arange(batch), centers_left, 1
        ] ** 2
        right_q = eta_next[
            jnp.arange(batch), centers_right, 2
        ] ** 2
        metrics = jnp.stack(
            (
                jnp.max(q, axis=1),
                left_q,
                right_q,
                jnp.sum(
                    (new_sum > 0.05)
                    & (q < 0.5)
                    & (secondary_fraction >= 0.1),
                    axis=1,
                ),
                jnp.sum(
                    (q >= 0.5) & (secondary_fraction >= 0.1),
                    axis=1,
                ),
                jnp.all(jnp.isfinite(eta_next), axis=(1, 2)),
                jnp.sum(new_sum > 0.05, axis=1),
            ),
            axis=1,
        )
        return eta_next, metrics

    run = jax.jit(
        lambda: jax.lax.scan(
            one_step,
            eta0,
            jnp.arange(1, trace.size, dtype=jnp.int32),
        )
    )
    logger.info("stage C overlap scan")
    start = time.perf_counter()
    final_eta, history = run()
    final_eta.block_until_ready()
    elapsed = time.perf_counter() - start
    history = np.asarray(history)
    rows = []
    insertion_index = insertion_step - 1
    index_25us = min(
        insertion_index + int(round(25e-6 / DT)),
        history.shape[0] - 1,
    )
    index_50us = min(
        insertion_index + int(round(50e-6 / DT)),
        history.shape[0] - 1,
    )
    for index, distance in enumerate(distances):
        low_initial = float(history[insertion_index, index, 3])
        low_final = float(history[-1, index, 3])
        support_initial = float(history[insertion_index, index, 6])
        support_final = float(history[-1, index, 6])
        mixed_fraction_initial = low_initial / max(support_initial, 1.0)
        mixed_fraction_final = low_final / max(support_final, 1.0)
        mixed_solid_final = float(history[-1, index, 4])
        mixed_cell_fraction_final = (
            low_final + mixed_solid_final
        ) / max(support_final, 1.0)
        rows.append(
            {
                "distance_um": float(distance),
                "distance_over_radius": float(
                    distance / sphere.radius_um
                ),
                "q_max": float(np.max(history[:, index, 0])),
                "left_core_final_q": float(history[-1, index, 1]),
                "right_core_final_q": float(history[-1, index, 2]),
                "low_amplitude_cells_initial": low_initial,
                "low_amplitude_cells_25us": float(
                    history[index_25us, index, 3]
                ),
                "low_amplitude_cells_50us": float(
                    history[index_50us, index, 3]
                ),
                "low_amplitude_cells_final": low_final,
                "mixed_low_fraction_initial": mixed_fraction_initial,
                "mixed_low_fraction_final": mixed_fraction_final,
                "mixed_solid_cells_final": mixed_solid_final,
                "mixed_cell_fraction_final": mixed_cell_fraction_final,
                "all_finite": bool(np.all(history[:, index, 5])),
                "two_cores_survive": bool(
                    history[-1, index, 1] >= 0.5
                    and history[-1, index, 2] >= 0.5
                ),
                "mixed_region_contracts": bool(
                    mixed_fraction_final <= 0.1
                ),
            }
        )
    safety_pass = bool(
        order_invariant
        and all(
            row["all_finite"] and row["q_max"] <= 1.0 + 1e-5
            for row in rows
        )
    )
    resolution_pass = bool(
        all(
            row["mixed_region_contracts"]
            for row in rows
            if row["distance_over_radius"] >= 1.0
        )
        and all(
            row["two_cores_survive"]
            for row in rows
            if row["distance_over_radius"] >= 1.5
        )
    )
    _write_csv(stage / "reports" / "overlap_scan.csv", rows)
    _write_json(
        stage / "reports" / "report.json",
        {
            "sphere_config": sphere._asdict(),
            "insertion_step": insertion_step,
            "insertion_temperature_K": float(trace[insertion_step]),
            "input_order_invariant": order_invariant,
            "safety_pass": safety_pass,
            "resolution_pass": resolution_pass,
            "elapsed_seconds": elapsed,
            "device": str(jax.devices()[0]),
            "rows": rows,
        },
    )
    np.savez_compressed(
        stage / "numpy" / "overlap_histories.npz",
        distance_um=distances,
        metric_names=np.asarray(
            (
                "q_max",
                "left_core_q",
                "right_core_q",
                "low_amplitude_cells",
                "mixed_solid_cells",
                "all_finite",
                "new_support_cells",
            )
        ),
        history=history,
        temperature_K=trace[1:],
    )
    plot_stage_c(
        distances / sphere.radius_um,
        history,
        insertion_index,
        stage / "figures" / "diffuse_sphere_overlap",
    )
    logger.info(
        "stage C safety_pass=%s resolution_pass=%s",
        safety_pass,
        resolution_pass,
    )
    return {
        "safety_pass": safety_pass,
        "resolution_pass": resolution_pass,
    }


def plot_stage_c(distance_ratio, history, insertion_index, output):
    _configure_plotting()
    time_us = (
        np.arange(history.shape[0]) - insertion_index
    ) * DT * 1e6
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    colors = mpl.colormaps["viridis"](
        np.linspace(0.15, 0.85, len(distance_ratio))
    )
    for index, (ratio, color) in enumerate(zip(distance_ratio, colors)):
        axes[0].plot(
            time_us,
            history[:, index, 3],
            color=color,
            linewidth=1.2,
            label=f"{ratio:g}R",
        )
    axes[0].set_xlim(0.0, max(100.0, time_us[-1]))
    axes[0].set_xlabel("Time (µs)")
    axes[0].set_ylabel("Low-amplitude cells")
    axes[0].legend(frameon=False, ncol=2)
    _panel_label(axes[0], "a")

    axes[1].plot(
        distance_ratio,
        history[-1, :, 1],
        "o-",
        color="#355f8d",
        linewidth=1.3,
        label="Left core",
    )
    axes[1].plot(
        distance_ratio,
        history[-1, :, 2],
        "s-",
        color="#c45a3c",
        linewidth=1.3,
        label="Right core",
    )
    axes[1].axhline(0.5, color="#333333", linewidth=0.9, linestyle="--")
    axes[1].set_xlabel("Center distance / R")
    axes[1].set_ylabel("Final core q")
    axes[1].legend(frameon=False)
    _panel_label(axes[1], "b")
    fig.tight_layout(w_pad=1.8)
    _save_figure(fig, output)


def _dynamic_bank(shape):
    center = np.asarray([(value - 1) // 2 for value in shape])
    offsets = np.asarray(
        (
            (0, 0, -1),
            (0, 0, 0),
            (0, 0, 1),
            (-2, -2, -2),
            (-2, 2, 2),
            (2, -2, 2),
            (2, 2, -2),
        )
    )
    coordinates = center + offsets
    indices = np.ravel_multi_index(coordinates.T, shape)
    thresholds = np.asarray((12, 12, 12, 6, 10, 16, 20), dtype=np.float32)
    orientations = np.asarray((1, 2, 1, 2, 1, 2, 1), dtype=np.int32)
    priorities = np.asarray((0.2, 0.9, 0.5, 0.1, 0.3, 0.7, 0.4))
    cells = int(prod(shape))
    mask = np.zeros((cells,), dtype=bool)
    noise = np.zeros((cells,), dtype=np.float32)
    orientation = np.zeros((cells,), dtype=np.int32)
    priority = np.zeros((cells,), dtype=np.float32)
    mask[indices] = True
    noise[indices] = (thresholds - 12.0) / 6.0
    orientation[indices] = orientations
    priority[indices] = priorities
    return (
        GaussianNucleationBank(
            site_mask=jnp.asarray(mask),
            threshold_noise=jnp.asarray(noise),
            orientation_draw=jnp.asarray(orientation),
            priority_draw=jnp.asarray(priority),
        ),
        indices,
    )


def _dynamic_schedule():
    hold = jnp.full((401,), 1650.0, dtype=jnp.float32)
    cooling = jnp.linspace(
        1650.0, 1500.0, 151, dtype=jnp.float32
    )[1:]
    schedule = jnp.concatenate((hold, cooling))
    cooling_mask = (
        jnp.arange(schedule.size) > 400
    ).astype(jnp.float32)
    return schedule, cooling_mask


def _dynamic_trajectory(shape, implantation, sphere_config):
    cells = int(prod(shape))
    config = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=DT,
        num_orientations=3,
    )
    bank, indices = _dynamic_bank(shape)
    schedule, cooling_mask = _dynamic_schedule()
    initial_eta = jax.nn.one_hot(
        jnp.zeros((cells,), dtype=jnp.int32),
        3,
        dtype=jnp.float32,
    )
    kwargs = {}
    diffuse_stencil = None
    if implantation == "diffuse_sphere":
        kwargs["diffuse_sphere_config"] = sphere_config
        diffuse_stencil = build_diffuse_sphere_stencil(
            config, bank, sphere_config
        )
    initialize, step = make_gaussian_stepper(
        config, bank, implantation=implantation, **kwargs
    )

    def run():
        state = initialize(
            initial_eta, jnp.full((cells,), schedule[0])
        )

        def one(carry, temperature):
            next_state, diagnostic = step(
                carry, jnp.full((cells,), temperature), PARAMETERS
            )
            if implantation == "diffuse_sphere":
                raw_site = diagnostic.threshold.raw_gaussian_trigger
                raw = (
                    jnp.zeros((cells,), dtype=jnp.int32)
                    .at[diffuse_stencil.site_linear_indices]
                    .add(
                        (
                            raw_site & diffuse_stencil.site_valid
                        ).astype(jnp.int32)
                    )
                    > 0
                )
                actual = diagnostic.threshold.implant_event_hard
                captured = diagnostic.threshold.captured_now
                support = diagnostic.implantation.implantation_support_hard
                q_after = diagnostic.implantation.q_after
            else:
                raw = diagnostic.event_hard
                actual = diagnostic.event_hard
                captured = diagnostic.captured_now
                support = diagnostic.nucleus_hard
                q_after = jnp.sum(next_state.eta**2, axis=1)
            reductions = jnp.stack(
                (
                    jnp.sum(raw),
                    jnp.sum(actual),
                    jnp.sum(captured),
                    jnp.sum(support),
                    jnp.max(q_after),
                    jnp.sum(next_state.eta[:, 1] ** 2),
                )
            )
            return next_state, (reductions, raw)

        return jax.lax.scan(one, state, schedule[1:])

    start = time.perf_counter()
    final_state, (reductions, raw_masks) = jax.jit(run)()
    final_state.eta.block_until_ready()
    elapsed = time.perf_counter() - start

    def temperature_at_step(step, offset):
        return jnp.full(
            (cells,), schedule[step] + cooling_mask[step] * offset
        )

    simulate = make_gaussian_simulator(
        temperature_at_step,
        n_steps=schedule.size - 1,
        config=config,
        bank=bank,
        implantation=implantation,
        chunk=1,
        **kwargs,
    )

    def loss(offset):
        state = simulate(initial_eta, offset, PARAMETERS)
        return state.eta[cells // 2, 1] ** 2

    value, gradient = jax.jit(jax.value_and_grad(loss))(jnp.asarray(0.0))
    plus = loss(jnp.asarray(1.0))
    minus = loss(jnp.asarray(-1.0))
    hard_fd = (plus - minus) / 2.0
    reductions = np.asarray(reductions)
    memory_stats = jax.devices()[0].memory_stats()
    if memory_stats and "peak_bytes_in_use" in memory_stats:
        peak_memory_bytes = int(memory_stats["peak_bytes_in_use"])
        peak_memory_scope = "device"
    else:
        peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_memory_bytes = int(
            peak_memory if sys.platform == "darwin" else peak_memory * 1024
        )
        peak_memory_scope = "process_ru_maxrss"
    return {
        "implantation": implantation,
        "grid_shape": list(shape),
        "raw_events": float(np.sum(reductions[:, 0])),
        "actual_implant_events": float(np.sum(reductions[:, 1])),
        "captured_events": float(np.sum(reductions[:, 2])),
        "initial_support_cells": float(np.sum(reductions[:, 3])),
        "q_max": float(np.max(reductions[:, 4])),
        "final_new_orientation_mass": float(reductions[-1, 5]),
        "final_visible_new_cells": int(
            np.sum(np.asarray(final_state.eta[:, 1]) ** 2 >= VISIBLE_Q)
        ),
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_memory_bytes,
        "peak_memory_scope": peak_memory_scope,
        "gradient": {
            "loss": float(value),
            "st_gradient_per_K": float(gradient),
            "hard_crn_fd_per_K": float(hard_fd),
            "finite": bool(
                np.all(
                    np.isfinite(
                        (float(value), float(gradient), float(hard_fd))
                    )
                )
            ),
            "nonzero": bool(float(gradient) != 0.0),
            "sign_agreement": bool(
                float(gradient) != 0.0
                and float(hard_fd) != 0.0
                and np.sign(float(gradient)) == np.sign(float(hard_fd))
            ),
        },
        "raw_masks": np.asarray(raw_masks),
        "site_indices": indices,
    }


def run_stage_d(out_dir, stage_b, logger):
    stage = out_dir / "04_stage_d"
    sphere = stage_b["sphere_config"]
    reports = []
    raw_by_shape = {}
    for shape in ((7, 7, 7), (21, 21, 21)):
        raw_by_shape[shape] = {}
        for implantation in ("single_cell", "cube27", "diffuse_sphere"):
            logger.info("stage D shape=%s variant=%s", shape, implantation)
            result = _dynamic_trajectory(shape, implantation, sphere)
            raw_by_shape[shape][implantation] = result.pop("raw_masks")
            result.pop("site_indices")
            reports.append(result)
    comparisons = []
    for shape in raw_by_shape:
        raw = raw_by_shape[shape]
        comparisons.append(
            {
                "grid_shape": list(shape),
                "single_vs_cube_raw_equal": bool(
                    np.array_equal(raw["single_cell"], raw["cube27"])
                ),
                "single_vs_diffuse_raw_equal": bool(
                    np.array_equal(raw["single_cell"], raw["diffuse_sphere"])
                ),
            }
        )
    diffuse_reports = [
        row for row in reports if row["implantation"] == "diffuse_sphere"
    ]
    pass_gate = bool(
        all(row["q_max"] <= 1.0 + 1e-5 for row in reports)
        and all(item["single_vs_diffuse_raw_equal"] for item in comparisons)
        and all(
            row["gradient"]["finite"]
            and row["gradient"]["nonzero"]
            and row["gradient"]["sign_agreement"]
            for row in diffuse_reports
        )
    )
    _write_csv(stage / "reports" / "dynamic_comparison.csv", reports)
    _write_json(
        stage / "reports" / "report.json",
        {
            "sphere_config": sphere._asdict(),
            "pass": pass_gate,
            "comparisons": comparisons,
            "variants": reports,
            "device": str(jax.devices()[0]),
        },
    )
    plot_stage_d(
        reports,
        stage / "figures" / "diffuse_sphere_dynamic_comparison",
    )
    logger.info("stage D pass=%s", pass_gate)
    return {"pass": pass_gate, "reports": reports}


def plot_stage_d(reports, output):
    _configure_plotting()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    variants = ("single_cell", "cube27", "diffuse_sphere")
    colors = ("#8d99ae", "#d8a657", "#3f7d6c")
    positions = np.arange(len(variants))
    width = 0.34
    for shape_index, shape in enumerate(((7, 7, 7), (21, 21, 21))):
        subset = [
            next(
                row
                for row in reports
                if tuple(row["grid_shape"]) == shape
                and row["implantation"] == variant
            )
            for variant in variants
        ]
        axes[0].bar(
            positions + (shape_index - 0.5) * width,
            [row["final_visible_new_cells"] for row in subset],
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.65 + 0.3 * shape_index,
        )
    axes[0].set_xticks(positions, ("Single", "Cube27", "Sphere"))
    axes[0].set_ylabel("Visible new cells")
    _panel_label(axes[0], "a")

    sphere_rows = [
        row for row in reports if row["implantation"] == "diffuse_sphere"
    ]
    axes[1].bar(
        (0, 1),
        [abs(row["gradient"]["st_gradient_per_K"]) for row in sphere_rows],
        color="#3f7d6c",
        edgecolor="#222222",
        linewidth=0.6,
        label="ST",
    )
    axes[1].scatter(
        (0, 1),
        [abs(row["gradient"]["hard_crn_fd_per_K"]) for row in sphere_rows],
        color="#c45a3c",
        edgecolor="#222222",
        linewidth=0.5,
        zorder=3,
        label="Hard FD",
    )
    axes[1].set_xticks((0, 1), ("7³", "21³"))
    axes[1].set_ylabel(r"$|\mathrm{Gradient}|$ (K$^{-1}$)")
    axes[1].set_yscale("symlog", linthresh=1e-8)
    axes[1].legend(frameon=False)
    _panel_label(axes[1], "b")
    fig.tight_layout(w_pad=1.8)
    _save_figure(fig, output)


def run(out_dir):
    out_dir = Path(out_dir)
    _prepare_output(out_dir)
    logger = _configure_logging(
        out_dir / "02_stage_b" / "logs" / "validation.log"
    )
    stage_b = run_stage_b(out_dir, logger)
    stage_c = run_stage_c(out_dir, stage_b, logger)
    stage_d = run_stage_d(out_dir, stage_b, logger)
    summary = {
        "stage_b_formal_pass": stage_b["formal_pass"],
        "stage_c_safety_pass": stage_c["safety_pass"],
        "stage_c_resolution_pass": stage_c["resolution_pass"],
        "stage_d_pass": stage_d["pass"],
        "eligible_for_default_switch_before_full_case": bool(
            stage_b["formal_pass"]
            and stage_c["safety_pass"]
            and stage_c["resolution_pass"]
            and stage_d["pass"]
        ),
        "selected_sphere_config": stage_b["sphere_config"]._asdict(),
    }
    _write_json(out_dir / "validation_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
