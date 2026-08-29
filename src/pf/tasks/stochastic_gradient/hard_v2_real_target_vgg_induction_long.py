"""Shared 500-update real-target VGG induction for native hard-V2 grids."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_TEMPERATURE_SCALE_K,
    OVERFLOW_WEIGHT,
    _three_level_remat_scan,
    configure_vgg_target,
    make_differentiable_temperature,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import SOLID_PHI_MIN
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    STD_UNDERCOOLING_K,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_cet_forward_5um import (
    _make_control_forward,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
    common_fixed_roi,
    split_roi_halves,
    _morphology_metrics,
)
from src.pf.vgg_design import vgg_bridge


INITIAL_PROCESS = (310.0, 700.0)
TARGET_PROCESS = (190.0, 300.0)
N_UPDATES = 500
CAPACITY = 16
LEARNING_RATE = 0.00625
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
MELT_GUARD_ZERO_TOLERANCE = 1.0e-12
TARGET_SELF_TOLERANCE = 1.0e-8
INITIAL_TARGET_ABSOLUTE_MINIMUM = 1.0e-6
INITIAL_TARGET_SELF_FACTOR = 100.0
THREE_LEVEL_INNER_STEPS = 32
THREE_LEVEL_CHUNKS_PER_BLOCK = 16

CSV_FIELDS = (
    "update",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "total_loss",
    "vgg_loss",
    "melt_guard",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "melt_x_extent_um",
    "melt_depth_um",
    "touches_x_boundary",
    "touches_bottom",
    "best_vgg_loss_so_far",
    "best_update_so_far",
    "gradient_runtime_seconds",
)


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    return jnp.asarray(INITIAL_PROCESS, dtype=values.dtype) * jnp.exp(values)


def center_xz_artificial_boundary_mask(shape_zyx):
    nz, _, nx = (int(value) for value in shape_zyx)
    mask = np.zeros((nz, nx), dtype=bool)
    mask[:, 0] = True
    mask[:, -1] = True
    mask[0, :] = True
    return mask


def melt_guard_from_xz_maximum(maximum_temperature_xz, boundary_mask):
    maximum = jnp.asarray(maximum_temperature_xz)
    mask = np.asarray(boundary_mask, dtype=bool)
    if maximum.shape != mask.shape:
        raise ValueError("XZ maximum and artificial-boundary mask must match")
    indices = jnp.asarray(np.flatnonzero(mask.reshape(-1)), dtype=jnp.int32)
    excess = jax.nn.relu(
        (jnp.reshape(maximum, (-1,))[indices] - 1723.0)
        / OVERFLOW_TEMPERATURE_SCALE_K
    )
    return OVERFLOW_WEIGHT * jnp.mean(excess**2)


def make_center_xz_thermal_monitor(
    problem, n_steps, *, fixed_velocity_mm_per_s=None
):
    """Return native center-XZ peak temperature and its artificial-edge guard."""
    shape = tuple(int(value) for value in problem["shape_zyx"])
    nz, ny, nx = shape
    centroids = np.asarray(problem["centroids"]).reshape((nz, ny, nx, 3))
    center = centroids[:, int(problem["xz_index"]), :, :].reshape((-1, 3))
    temperature = make_differentiable_temperature(
        center,
        int(problem["thermal_integral_steps"]),
        kernel="separable",
        shape_zyx=(nz, 1, nx),
        fixed_velocity_mm_per_s=fixed_velocity_mm_per_s,
    )
    boundary_mask = center_xz_artificial_boundary_mask(shape)

    def monitor(process):
        initial = jnp.reshape(temperature(0, process), (nz, nx))

        def one_step(maximum, step_id):
            current = jnp.reshape(
                temperature(step_id + 1, process), (nz, nx)
            )
            return jnp.maximum(maximum, current)

        maximum = _three_level_remat_scan(
            one_step,
            initial,
            int(n_steps),
            inner_steps=THREE_LEVEL_INNER_STEPS,
            chunks_per_block=THREE_LEVEL_CHUNKS_PER_BLOCK,
            prevent_cse=True,
        )
        return maximum, melt_guard_from_xz_maximum(maximum, boundary_mask)

    return monitor


def xz_melt_metrics(maximum_temperature_xz, spacing_xyz_um, liquidus_K=1723.0):
    maximum = np.asarray(maximum_temperature_xz)
    if maximum.ndim != 2:
        raise ValueError("maximum_temperature_xz must be two-dimensional")
    spacing = tuple(float(value) for value in spacing_xyz_um)
    if len(spacing) != 3:
        raise ValueError("spacing_xyz_um must contain x, y, z")
    melted = maximum >= float(liquidus_K)
    occupied_x = np.any(melted, axis=0)
    occupied_z = np.any(melted, axis=1)
    return {
        "melt_x_extent_um": float(np.count_nonzero(occupied_x) * spacing[0]),
        "melt_depth_um": float(np.count_nonzero(occupied_z) * spacing[2]),
        "melt_cell_count_xz": int(np.count_nonzero(melted)),
        "touches_x_boundary": bool(occupied_x[0] or occupied_x[-1]),
        "touches_bottom": bool(occupied_z[0]),
    }


def _hard_maximum_xz(result, shape):
    values = np.asarray(result["maximum_temperature"])
    return values.reshape(shape)[:, shape[1] // 2, :]


def _track_xz(result, shape, liquidus_K):
    eta_xz = np.asarray(_eta_xz(result["eta"], shape))
    final_solid = np.sum(eta_xz, axis=-1) >= SOLID_PHI_MIN
    melted = _hard_maximum_xz(result, shape) >= float(liquidus_K)
    return melted, final_solid


def _boundary_components(eta, shape, fixed_roi, bounding_box):
    rendered = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(eta, shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    return rendered, vgg_bridge.components_np(rendered[None, ...])


def _software_valid(auxiliary, gradient):
    values = np.asarray(gradient, dtype=np.float64)
    return bool(
        values.shape == (2,)
        and np.all(np.isfinite(values))
        and _backward_result_valid(auxiliary)
    )


def _record_from_gradient(q, value, elapsed, spacing_xyz_um, liquidus_K):
    (total, auxiliary), gradient = value
    gradient_host = np.asarray(gradient, dtype=np.float64)
    maximum_xz = np.asarray(auxiliary["maximum_temperature_xz"])
    return {
        "q": np.asarray(q, dtype=np.float64),
        "process": np.asarray(auxiliary["process"], dtype=np.float64),
        "total_loss": float(total),
        "vgg_loss": float(auxiliary["vgg_loss"]),
        "melt_guard": float(auxiliary["melt_guard"]),
        "gradient": gradient_host,
        "gradient_runtime_seconds": float(elapsed),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "maximum_opportunities": int(auxiliary["maximum_opportunities"]),
        "software_valid": _software_valid(auxiliary, gradient_host),
        "overflow_count": int(auxiliary["overflow_count"]),
        "invalid_time_count": int(auxiliary["invalid_time_count"]),
        "ordering_error_count": int(auxiliary["ordering_error_count"]),
        **xz_melt_metrics(maximum_xz, spacing_xyz_um, liquidus_K),
    }


def _record_from_hard(
    q,
    result,
    vgg_components,
    shape,
    spacing_xyz_um,
    boundary_mask,
    liquidus_K,
):
    q_host = np.asarray(q, dtype=np.float64)
    maximum_xz = _hard_maximum_xz(result, shape)
    guard = float(melt_guard_from_xz_maximum(maximum_xz, boundary_mask))
    return {
        "q": q_host,
        "process": np.asarray(process_from_q(q_host), dtype=np.float64),
        "total_loss": float(vgg_components["total"]) + guard,
        "vgg_loss": float(vgg_components["total"]),
        "melt_guard": guard,
        "gradient": None,
        "gradient_runtime_seconds": None,
        "fired_count": int(np.count_nonzero(result["state"].fired)),
        "blocked_count": int(np.count_nonzero(result["blocked"])),
        "maximum_opportunities": int(result["maximum_crossings"]),
        "software_valid": bool(_hard_result_valid(result)),
        "overflow_count": int(result["overflow_count"]),
        "invalid_time_count": int(result["invalid_time_count"]),
        "ordering_error_count": int(result["ordering_error_count"]),
        **xz_melt_metrics(maximum_xz, spacing_xyz_um, liquidus_K),
    }


def update_best(best, record, update):
    loss = float(record["vgg_loss"])
    guard = float(record["melt_guard"])
    eligible = bool(
        record["software_valid"]
        and np.isfinite(loss)
        and np.isfinite(guard)
        and guard <= MELT_GUARD_ZERO_TOLERANCE
    )
    if not eligible or (best is not None and loss >= float(best["vgg_loss"])):
        return best, False
    fields = (
        "fired_count",
        "blocked_count",
        "maximum_opportunities",
        "melt_x_extent_um",
        "melt_depth_um",
        "touches_x_boundary",
        "touches_bottom",
    )
    output = {
        "update": int(update),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "vgg_loss": loss,
        "total_loss": float(record["total_loss"]),
        "melt_guard": guard,
    }
    output.update({name: record[name] for name in fields})
    return output, True


def history_row(update, record, best):
    gradient = record["gradient"]
    return {
        "update": int(update),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "total_loss": float(record["total_loss"]),
        "vgg_loss": float(record["vgg_loss"]),
        "melt_guard": float(record["melt_guard"]),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": "" if gradient is None else float(np.linalg.norm(gradient)),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
        "best_vgg_loss_so_far": float(best["vgg_loss"]),
        "best_update_so_far": int(best["update"]),
        "gradient_runtime_seconds": (
            ""
            if record["gradient_runtime_seconds"] is None
            else float(record["gradient_runtime_seconds"])
        ),
    }


def validate_complete_history(rows, n_updates=N_UPDATES):
    expected = int(n_updates)
    if len(rows) != expected + 1:
        raise RuntimeError(f"expected {expected + 1} states, found {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(expected + 1)):
        raise RuntimeError(f"history updates must be exactly 0..{expected}")
    for row in rows[:-1]:
        if row["gradient_runtime_seconds"] == "" or row["gradient_qP"] == "":
            raise RuntimeError("optimization updates must contain gradient fields")
    if any(
        rows[-1][name] != ""
        for name in (
            "gradient_qP",
            "gradient_qv",
            "gradient_norm",
            "gradient_runtime_seconds",
        )
    ):
        raise RuntimeError("the final pure-hard state must not contain a gradient")


def _write_history(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_checkpoint(
    path,
    *,
    q,
    optimizer_state,
    next_update,
    history,
    best,
    refreshes,
    configuration,
    accumulated_seconds,
    resume_count,
    complete,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adam, empty = optimizer_state
    if not isinstance(adam, optax.ScaleByAdamState) or not isinstance(
        empty, optax.EmptyState
    ):
        raise TypeError("checkpoint only supports the frozen Optax Adam state")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            q=np.asarray(q),
            adam_count=np.asarray(adam.count),
            adam_mu=np.asarray(adam.mu),
            adam_nu=np.asarray(adam.nu),
            next_update=np.asarray(int(next_update), dtype=np.int32),
            history_json=np.asarray(json.dumps(_jsonable(history), sort_keys=True)),
            best_json=np.asarray(json.dumps(_jsonable(best), sort_keys=True)),
            refreshes_json=np.asarray(
                json.dumps(_jsonable(refreshes), sort_keys=True)
            ),
            configuration_json=np.asarray(
                json.dumps(_jsonable(configuration), sort_keys=True)
            ),
            accumulated_seconds=np.asarray(float(accumulated_seconds)),
            resume_count=np.asarray(int(resume_count), dtype=np.int32),
            complete=np.asarray(bool(complete)),
        )
    os.replace(temporary, path)


def load_checkpoint(path, configuration, n_updates=N_UPDATES):
    with np.load(Path(path), allow_pickle=False) as archive:
        stored = json.loads(str(archive["configuration_json"].item()))
        if stored != _jsonable(configuration):
            raise RuntimeError("checkpoint configuration does not match this run")
        q = np.asarray(archive["q"], dtype=np.float32)
        count = np.asarray(archive["adam_count"], dtype=np.int32)
        mu = np.asarray(archive["adam_mu"], dtype=np.float32)
        nu = np.asarray(archive["adam_nu"], dtype=np.float32)
        next_update = int(archive["next_update"])
        history = json.loads(str(archive["history_json"].item()))
        best = json.loads(str(archive["best_json"].item()))
        refreshes = json.loads(str(archive["refreshes_json"].item()))
        accumulated = float(archive["accumulated_seconds"])
        resume_count = int(archive["resume_count"])
        complete = bool(archive["complete"])
    if q.shape != (2,) or mu.shape != (2,) or nu.shape != (2,):
        raise RuntimeError("checkpoint Adam arrays have the wrong shape")
    expected_rows = int(n_updates) + 1 if complete else next_update
    if len(history) != expected_rows:
        raise RuntimeError("checkpoint history and next update are inconsistent")
    if [int(row["update"]) for row in history] != list(range(len(history))):
        raise RuntimeError("checkpoint history is not contiguous")
    expected_count = int(n_updates) if complete else next_update
    if int(count) != expected_count:
        raise RuntimeError("checkpoint Adam count is inconsistent")
    state = (
        optax.ScaleByAdamState(
            count=jnp.asarray(count),
            mu=jnp.asarray(mu),
            nu=jnp.asarray(nu),
        ),
        optax.EmptyState(),
    )
    return {
        "q": q,
        "optimizer_state": state,
        "next_update": next_update,
        "history": history,
        "best": best,
        "refreshes": refreshes,
        "accumulated_seconds": accumulated,
        "resume_count": resume_count,
        "complete": complete,
    }


def _prepare_output(output_dir, resume_from):
    output = Path(output_dir).resolve()
    live_log = output / "logs" / "run.log"
    if resume_from is None and output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    for name in ("reports", "figures", "checkpoints", "logs"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def _partial_summary(resolution, history, best, refreshes, next_update, resume_count):
    return {
        "task": f"Stage V2-4B {resolution} long real-target VGG induction",
        "complete": False,
        "scientific_status": "not-evaluated",
        "next_update": int(next_update),
        "history_row_count": len(history),
        "best": best,
        "best_refresh_sequence": refreshes,
        "resume_count": int(resume_count),
        "stop_reason": "running",
    }


def _gradient_timing(rows, n_updates=N_UPDATES):
    values = np.asarray(
        [row["gradient_runtime_seconds"] for row in rows[:-1]],
        dtype=np.float64,
    )
    if values.shape != (int(n_updates),) or not np.all(np.isfinite(values)):
        raise RuntimeError("complete run has invalid gradient runtimes")
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "samples_seconds": values.tolist(),
    }


def _save_loss_figure(path, rows, n_updates=N_UPDATES):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    raw = np.asarray([row["vgg_loss"] for row in rows], dtype=np.float64)
    best = np.asarray(
        [row["best_vgg_loss_so_far"] for row in rows], dtype=np.float64
    )
    guard = np.asarray([row["melt_guard"] for row in rows], dtype=np.float64)
    has_guard = bool(np.any(guard > MELT_GUARD_ZERO_TOLERANCE))
    if has_guard:
        figure, axes = plt.subplots(
            2,
            1,
            figsize=(89.0 / 25.4, 90.0 / 25.4),
            sharex=True,
            gridspec_kw={"height_ratios": (3.0, 1.0), "hspace": 0.12},
        )
        loss_axis, guard_axis = axes
    else:
        figure, loss_axis = plt.subplots(figsize=(89.0 / 25.4, 64.0 / 25.4))
        guard_axis = None
    loss_axis.plot(updates, raw, color="#7A8793", linewidth=1.0, label="Raw VGG")
    loss_axis.plot(
        updates, best, color="#2166AC", linewidth=1.8, label="Best-so-far"
    )
    loss_axis.set_ylabel("VGG loss")
    loss_axis.legend(loc="best", fontsize=6.5, frameon=False)
    if guard_axis is None:
        loss_axis.set_xlabel("Update")
    else:
        guard_axis.plot(updates, guard, color="#B23A48", linewidth=1.2)
        guard_axis.set_ylabel("Guard")
        guard_axis.set_xlabel("Update")
    axes_to_style = (loss_axis,) if guard_axis is None else (loss_axis, guard_axis)
    for axis in axes_to_style:
        axis.set_xlim(0, int(n_updates))
        axis.tick_params(direction="in", width=0.88, length=3.0)
        for spine in axis.spines.values():
            spine.set_color("#202124")
            spine.set_linewidth(0.88)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _endpoint_half_metrics(
    problem,
    stencil,
    result,
    control,
    first_half,
    second_half,
):
    metrics = _morphology_metrics(
        problem,
        stencil,
        result["eta"],
        control["eta"],
        result["state"].fired,
        result["maximum_temperature"],
        first_half,
        second_half,
    )
    return {
        name: value
        for name, value in metrics.items()
        if name.startswith("first_half_") or name.startswith("second_half_")
    }


def run_long(
    output_dir,
    problem,
    *,
    resolution,
    expected_shape,
    expected_spacing_um,
    expected_bank_sha256,
    remat_mode,
    n_steps=POC_N_STEPS,
    resume_from=None,
    n_updates=N_UPDATES,
):
    n_updates = int(n_updates)
    if n_updates <= 0 or n_updates > N_UPDATES:
        raise ValueError("n_updates must lie in [1, 500]")
    output = _prepare_output(output_dir, resume_from)
    reports = output / "reports"
    figures = output / "figures"
    checkpoints = output / "checkpoints"
    _configure_style()
    session_started = time.perf_counter()
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if shape != tuple(expected_shape):
        raise RuntimeError(f"unexpected {resolution} shape {shape}")
    if not np.allclose(spacing_um, (float(expected_spacing_um),) * 3):
        raise RuntimeError(f"unexpected {resolution} spacing {spacing_um}")
    if problem["bank_sha256"] != expected_bank_sha256:
        raise RuntimeError(f"{resolution} candidate bank changed")
    if remat_mode not in ("two_level", "three_level"):
        raise ValueError("remat_mode must be two_level or three_level")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    boundary_mask = center_xz_artificial_boundary_mask(shape)
    suffix = resolution
    history_path = reports / f"real_target_vgg_induction_500step_{suffix}.csv"
    summary_path = reports / f"real_target_vgg_induction_summary_{suffix}.json"
    gate_path = reports / f"real_target_vgg_pipeline_gate_{suffix}.json"
    loss_figure_path = figures / f"real_target_vgg_induction_loss_{suffix}.png"
    morphology_figure_path = (
        figures / f"real_target_vgg_induction_morphology_{suffix}.png"
    )
    checkpoint_path = checkpoints / f"real_target_vgg_induction_{suffix}_latest.npz"
    configuration = {
        "resolution": resolution,
        "shape_zyx": shape,
        "spacing_xyz_um": spacing_um,
        "n_steps": int(n_steps),
        "updates": n_updates,
        "initial_process": INITIAL_PROCESS,
        "target_process": TARGET_PROCESS,
        "mean_undercooling_K": MEAN_UNDERCOOLING_K,
        "std_undercooling_K": STD_UNDERCOOLING_K,
        "q_occ_max": Q_OCC_MAX,
        "capacity": CAPACITY,
        "pf_integrator": "custom_vjp",
        "backward_kind": "time_only",
        "remat_mode": remat_mode,
        "remat_chunk_steps": REMAT_CHUNK_STEPS,
        "remat_inner_steps": THREE_LEVEL_INNER_STEPS,
        "remat_chunks_per_block": THREE_LEVEL_CHUNKS_PER_BLOCK,
        "adam": {
            "learning_rate": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
        },
    }

    if resume_from is not None:
        restored = load_checkpoint(resume_from, configuration, n_updates=n_updates)
        if restored["complete"]:
            if not summary_path.exists():
                raise RuntimeError("completed checkpoint has no final summary")
            return json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        restored = None

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=CAPACITY, q_occ_max=Q_OCC_MAX
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_forward_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    del initial_device, target_device
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    first_half, second_half, roi_midpoint = split_roi_halves(
        fixed_roi, bounding_box
    )
    target_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(target["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    initial_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(initial["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    configure_vgg_target(target_boundary, device="cpu")
    target_self_components = vgg_bridge.components_np(target_boundary[None, ...])
    initial_target_components = vgg_bridge.components_np(initial_boundary[None, ...])
    initial_guard = float(
        melt_guard_from_xz_maximum(
            _hard_maximum_xz(initial, shape), boundary_mask
        )
    )
    target_guard = float(
        melt_guard_from_xz_maximum(_hard_maximum_xz(target, shape), boundary_mask)
    )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode=remat_mode,
        remat_inner_steps=THREE_LEVEL_INNER_STEPS,
        remat_chunks_per_block=THREE_LEVEL_CHUNKS_PER_BLOCK,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)
    fixed_roi_device = jax.lax.stop_gradient(jnp.asarray(fixed_roi, jnp.float32))

    def objective(q):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        maximum_xz, melt_guard = thermal_monitor(process)
        rendered = roi_soft_boundary(
            _eta_xz(result["eta"], shape), fixed_roi_device, bounding_box
        )
        vgg_loss, _ = vgg_bridge.vgg_loss_with_aux(rendered[None, ...])
        auxiliary = {
            "process": process,
            "vgg_loss": vgg_loss,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return vgg_loss + melt_guard, auxiliary

    compile_started = time.perf_counter()
    gradient_compiled = jax.jit(
        jax.value_and_grad(objective, has_aux=True)
    ).lower(jnp.zeros((2,), dtype=jnp.float32)).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started
    optimizer = optax.adam(
        LEARNING_RATE, b1=BETA1, b2=BETA2, eps=ADAM_EPSILON
    )

    if restored is None:
        q_device = jnp.zeros((2,), dtype=jnp.float32)
        optimizer_state = optimizer.init(q_device)
        history = []
        best = None
        refreshes = []
        start_update = 0
        accumulated_before = 0.0
        resume_count = 0
        pending_value, pending_elapsed = _run_compiled(
            gradient_compiled, q_device
        )
        (_, q0_auxiliary), q0_gradient = pending_value
        q0_gradient_host = np.asarray(q0_gradient, dtype=np.float64)
        gate_checks = {
            "target_vs_target": bool(
                float(target_self_components["total"]) <= TARGET_SELF_TOLERANCE
            ),
            "initial_vs_target": bool(
                float(initial_target_components["total"])
                > max(
                    INITIAL_TARGET_ABSOLUTE_MINIMUM,
                    INITIAL_TARGET_SELF_FACTOR
                    * float(target_self_components["total"]),
                )
            ),
            "q0_gradient": bool(
                q0_gradient_host.shape == (2,)
                and np.all(np.isfinite(q0_gradient_host))
                and np.linalg.norm(q0_gradient_host) > 0.0
                and _backward_result_valid(q0_auxiliary)
            ),
            "initial_target_melt_guard": bool(
                initial_guard <= MELT_GUARD_ZERO_TOLERANCE
                and target_guard <= MELT_GUARD_ZERO_TOLERANCE
            ),
            "pf_custom_vjp": True,
        }
        gate_report = {
            "task": f"Stage V2-4B {resolution} real-target VGG pipeline gate",
            "passed": bool(all(gate_checks.values())),
            "checks": gate_checks,
            "target_vs_target_vgg_loss": float(target_self_components["total"]),
            "initial_vs_target_vgg_loss": float(
                initial_target_components["total"]
            ),
            "initial_melt_guard": initial_guard,
            "target_melt_guard": target_guard,
            "q0_gradient": q0_gradient_host,
            "q0_gradient_norm": float(np.linalg.norm(q0_gradient_host)),
            "q0_gradient_runtime_seconds": pending_elapsed,
            "common_roi_cell_count": int(np.count_nonzero(fixed_roi)),
            "common_roi_fraction_of_xz": float(np.mean(fixed_roi)),
            "roi_bounding_box_z0_z1_x0_x1": bounding_box,
            "capacity": CAPACITY,
            "pf_integrator": "custom_vjp",
            "remat_mode": remat_mode,
            "vgg": vgg_bridge.metadata(),
        }
        _write_json(gate_path, gate_report)
        print(json.dumps({"event": "pipeline_gate", **_jsonable(gate_report)}), flush=True)
        if not gate_report["passed"]:
            raise RuntimeError("real-target VGG pipeline gate failed")
    else:
        q_device = jnp.asarray(restored["q"], dtype=jnp.float32)
        optimizer_state = restored["optimizer_state"]
        history = restored["history"]
        best = restored["best"]
        refreshes = restored["refreshes"]
        start_update = int(restored["next_update"])
        accumulated_before = float(restored["accumulated_seconds"])
        resume_count = int(restored["resume_count"]) + 1
        pending_value = None
        pending_elapsed = None
        if not gate_path.exists():
            raise RuntimeError("resume requires the original passed gate report")
        gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
        if not gate_report.get("passed", False):
            raise RuntimeError("cannot resume a run whose q0 gate did not pass")
        _write_history(history_path, history)

    for update in range(start_update, n_updates):
        if update == 0 and pending_value is not None:
            value, elapsed = pending_value, pending_elapsed
        else:
            value, elapsed = _run_compiled(gradient_compiled, q_device)
        record = _record_from_gradient(
            np.asarray(jax.device_get(q_device), dtype=np.float64),
            value,
            elapsed,
            spacing_um,
            liquidus,
        )
        best, refreshed = update_best(best, record, update)
        if refreshed:
            refreshes.append(
                {"update": int(update), "vgg_loss": float(record["vgg_loss"])}
            )
        if best is None:
            raise RuntimeError("no guard-zero software-valid VGG state exists")
        history.append(history_row(update, record, best))
        if not record["software_valid"]:
            _write_history(history_path, history)
            _write_json(
                summary_path,
                _partial_summary(
                    resolution,
                    history,
                    best,
                    refreshes,
                    update,
                    resume_count,
                ),
            )
            raise RuntimeError("VGG induction encountered an invalid gradient state")
        updates, optimizer_state = optimizer.update(
            jnp.asarray(value[1], dtype=q_device.dtype),
            optimizer_state,
            q_device,
        )
        q_device = optax.apply_updates(q_device, updates)
        accumulated = accumulated_before + time.perf_counter() - session_started
        save_checkpoint(
            checkpoint_path,
            q=jax.device_get(q_device),
            optimizer_state=jax.device_get(optimizer_state),
            next_update=update + 1,
            history=history,
            best=best,
            refreshes=refreshes,
            configuration=configuration,
            accumulated_seconds=accumulated,
            resume_count=resume_count,
            complete=False,
        )
        _write_history(history_path, history)
        _write_json(
            summary_path,
            _partial_summary(
                resolution,
                history,
                best,
                refreshes,
                update + 1,
                resume_count,
            ),
        )
        print(json.dumps({"event": "state", **history[-1]}), flush=True)

    final_result_device, final_forward_seconds = _run_compiled(
        hard_compiled, process_from_q(q_device)
    )
    final_result = jax.device_get(final_result_device)
    if not _hard_result_valid(final_result):
        raise RuntimeError("final hard forward failed software gates")
    _, final_components = _boundary_components(
        final_result["eta"], shape, fixed_roi, bounding_box
    )
    final_record = _record_from_hard(
        jax.device_get(q_device),
        final_result,
        final_components,
        shape,
        spacing_um,
        boundary_mask,
        liquidus,
    )
    best, refreshed = update_best(best, final_record, n_updates)
    if refreshed:
        refreshes.append(
            {"update": n_updates, "vgg_loss": float(final_record["vgg_loss"])}
        )
    history.append(history_row(n_updates, final_record, best))
    validate_complete_history(history, n_updates=n_updates)
    _write_history(history_path, history)

    best_q = jnp.asarray(best["q"], dtype=jnp.float32)
    if int(best["update"]) == 0:
        best_result = initial
        best_forward_seconds = 0.0
    elif int(best["update"]) == n_updates:
        best_result = final_result
        best_forward_seconds = 0.0
    else:
        best_device, best_forward_seconds = _run_compiled(
            hard_compiled, process_from_q(best_q)
        )
        best_result = jax.device_get(best_device)
        if not _hard_result_valid(best_result):
            raise RuntimeError("best hard forward failed software gates")
    _, best_components = _boundary_components(
        best_result["eta"], shape, fixed_roi, bounding_box
    )
    if not np.isclose(
        float(best_components["total"]),
        float(best["vgg_loss"]),
        rtol=1.0e-5,
        atol=1.0e-8,
    ):
        raise RuntimeError("best hard morphology does not reproduce best VGG loss")

    control_forward = _make_control_forward(problem, n_steps=n_steps)

    def fixed_control_forward(process):
        return control_forward(process, parameters)

    compile_started = time.perf_counter()
    control_compiled = jax.jit(fixed_control_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    control_compile_seconds = time.perf_counter() - compile_started
    initial_control_device, initial_control_seconds = _run_compiled(
        control_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_control_device, target_control_seconds = _run_compiled(
        control_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    best_control_device, best_control_seconds = _run_compiled(
        control_compiled, process_from_q(best_q)
    )
    initial_control, target_control, best_control = jax.device_get(
        (initial_control_device, target_control_device, best_control_device)
    )
    if not all(
        bool(np.asarray(value["finite"]))
        for value in (initial_control, target_control, best_control)
    ):
        raise RuntimeError("endpoint no-nucleation control is nonfinite")
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    endpoint_halves = {
        "initial": _endpoint_half_metrics(
            problem, stencil, initial, initial_control, first_half, second_half
        ),
        "best": _endpoint_half_metrics(
            problem, stencil, best_result, best_control, first_half, second_half
        ),
        "target": _endpoint_half_metrics(
            problem, stencil, target, target_control, first_half, second_half
        ),
    }

    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_loss_figure(loss_figure_path, history, n_updates=n_updates)
    _save_morphology_figure(
        morphology_figure_path,
        problem,
        (
            ("Initial", INITIAL_PROCESS, initial),
            ("Best", tuple(best["process"]), best_result),
            ("Target", TARGET_PROCESS, target),
        ),
        colors,
    )
    initial_vgg = float(history[0]["vgg_loss"])
    best_vgg = float(best["vgg_loss"])
    improvement = (initial_vgg - best_vgg) / initial_vgg
    accumulated = accumulated_before + time.perf_counter() - session_started
    summary = {
        "task": f"Stage V2-4B {resolution} 500-update real-target VGG induction",
        "complete": True,
        "software_valid": True,
        "scientific_status": "pending-morphology-review",
        "configuration": configuration,
        "pipeline_gate": gate_report,
        "roi": {
            "definition": "initial_and_target_melted_and_final_solid",
            "cell_count": int(np.count_nonzero(fixed_roi)),
            "fraction_of_xz": float(np.mean(fixed_roi)),
            "bounding_box_z0_z1_x0_x1": bounding_box,
            "midpoint_x_index": roi_midpoint,
        },
        "initial": {
            "update": 0,
            "process": INITIAL_PROCESS,
            "vgg_loss": initial_vgg,
            "melt_guard": float(history[0]["melt_guard"]),
            **_hard_counts(initial),
            **endpoint_halves["initial"],
        },
        "target": {
            "process": TARGET_PROCESS,
            "vgg_self_loss": float(target_self_components["total"]),
            "melt_guard": target_guard,
            **_hard_counts(target),
            **endpoint_halves["target"],
        },
        "best": {
            **best,
            "vgg_components": best_components,
            **endpoint_halves["best"],
        },
        "final": {
            "update": n_updates,
            "q": [history[-1]["qP"], history[-1]["qv"]],
            "process": [history[-1]["power_W"], history[-1]["velocity_mm_per_s"]],
            "vgg_loss": history[-1]["vgg_loss"],
            "total_loss": history[-1]["total_loss"],
            "melt_guard": history[-1]["melt_guard"],
            **_hard_counts(final_result),
        },
        "best_refresh_sequence": refreshes,
        "initial_to_best_vgg_improvement_fraction": improvement,
        "initial_to_best_vgg_improvement_percent": 100.0 * improvement,
        "all_melt_guards_zero": bool(
            all(
                float(row["melt_guard"]) <= MELT_GUARD_ZERO_TOLERANCE
                for row in history
            )
        ),
        "maximum_observed_opportunities": max(
            int(row["maximum_opportunities"]) for row in history
        ),
        "completed_updates": n_updates,
        "history_row_count": len(history),
        "gradient_call_count": n_updates,
        "resume_count": resume_count,
        "stop_reason": f"completed-{n_updates}-updates",
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "gradient_compile_seconds": gradient_compile_seconds,
            "control_compile_seconds": control_compile_seconds,
            "initial_forward_seconds": initial_forward_seconds,
            "target_forward_seconds": target_forward_seconds,
            "final_forward_seconds": final_forward_seconds,
            "best_forward_seconds": best_forward_seconds,
            "initial_control_seconds": initial_control_seconds,
            "target_control_seconds": target_control_seconds,
            "best_control_seconds": best_control_seconds,
            "gradient": _gradient_timing(history, n_updates=n_updates),
            "accumulated_wall_seconds": accumulated,
        },
        "outputs": {
            "history": history_path,
            "summary": summary_path,
            "loss_figure": loss_figure_path,
            "morphology_figure": morphology_figure_path,
            "checkpoint": checkpoint_path,
        },
    }
    _write_json(summary_path, summary)
    save_checkpoint(
        checkpoint_path,
        q=jax.device_get(q_device),
        optimizer_state=jax.device_get(optimizer_state),
        next_update=n_updates + 1,
        history=history,
        best=best,
        refreshes=refreshes,
        configuration=configuration,
        accumulated_seconds=accumulated,
        resume_count=resume_count,
        complete=True,
    )
    print(json.dumps({"event": "complete", **_jsonable(summary)}), flush=True)
    return summary
