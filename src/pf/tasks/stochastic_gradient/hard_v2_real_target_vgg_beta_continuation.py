"""Fixed-schedule 5 um VGG boundary-beta continuation for hard V2."""

from __future__ import annotations

import csv
import json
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
    configure_vgg_target,
    roi_bounding_box,
    roi_soft_boundary,
)
from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    ADAM_EPSILON,
    BETA1,
    BETA2,
    CAPACITY,
    INITIAL_PROCESS,
    LEARNING_RATE,
    MELT_GUARD_ZERO_TOLERANCE,
    TARGET_PROCESS,
    TARGET_SELF_TOLERANCE,
    _endpoint_half_metrics,
    _hard_maximum_xz,
    _record_from_gradient,
    _record_from_hard,
    _track_xz,
    center_xz_artificial_boundary_mask,
    load_checkpoint,
    make_center_xz_thermal_monitor,
    melt_guard_from_xz_maximum,
    process_from_q,
    save_checkpoint,
)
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
    _draw_morphology,
    _hard_counts,
    _morphology_fields,
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_real_target_vgg_induction_20step_5um as induction_20step,
)
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


N_UPDATES = 100
BETA_SCHEDULE = (
    (0, 25, 10.0),
    (25, 50, 25.0),
    (50, 75, 50.0),
    (75, 100, 100.0),
)
BETA100_INITIAL_REFERENCE = 2.951456308364868
BETA100_REFERENCE_RTOL = 1.0e-4
BETA100_REFERENCE_ATOL = 1.0e-6

CSV_FIELDS = (
    "update",
    "beta",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "training_total_loss",
    "training_vgg_loss",
    "beta100_monitor_vgg_loss",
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
    "best_beta100_monitor_so_far",
    "best_update_so_far",
    "gradient_runtime_seconds",
)


def beta_for_update(update):
    update = int(update)
    if update < 0 or update >= N_UPDATES:
        raise ValueError("update must lie in [0, 99]")
    for start, stop, beta in BETA_SCHEDULE:
        if start <= update < stop:
            return float(beta)
    raise AssertionError("fixed beta schedule is incomplete")


def stage_end_states(n_updates=N_UPDATES):
    n_updates = int(n_updates)
    return tuple(
        (float(beta), int(stop))
        for _, stop, beta in BETA_SCHEDULE
        if stop <= n_updates
    )


def explicit_reference_components(boundaries, reference_boundaries):
    """Aggregate explicit-reference VGG layers without changing the target."""
    layers = vgg_bridge.layer_components_np(
        np.asarray(boundaries, dtype=np.float32),
        reference_boundaries=np.asarray(reference_boundaries, dtype=np.float32),
    )
    style = float(np.mean([float(value) for value in layers["style"].values()]))
    content = float(
        np.mean([float(value) for value in layers["content"].values()])
    )
    return {
        "total": vgg_config.STYLE_WEIGHT * style
        + vgg_config.CONTENT_WEIGHT * content,
        "style": style,
        "content": content,
        "reference": layers["reference"],
    }


def update_monitor_best(best, record, update):
    loss = float(record["beta100_monitor_vgg_loss"])
    guard = float(record["melt_guard"])
    eligible = bool(
        record["software_valid"]
        and np.isfinite(loss)
        and np.isfinite(guard)
        and guard <= MELT_GUARD_ZERO_TOLERANCE
    )
    if not eligible or (
        best is not None
        and loss >= float(best["beta100_monitor_vgg_loss"])
    ):
        return best, False
    output = {
        "update": int(update),
        "beta": float(record["beta"]),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "training_vgg_loss": float(record["training_vgg_loss"]),
        "training_total_loss": float(record["training_total_loss"]),
        "beta100_monitor_vgg_loss": loss,
        "melt_guard": guard,
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
    }
    return output, True


def history_row(update, record, best):
    gradient = record["gradient"]
    return {
        "update": int(update),
        "beta": float(record["beta"]),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "training_total_loss": float(record["training_total_loss"]),
        "training_vgg_loss": float(record["training_vgg_loss"]),
        "beta100_monitor_vgg_loss": float(
            record["beta100_monitor_vgg_loss"]
        ),
        "melt_guard": float(record["melt_guard"]),
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": (
            "" if gradient is None else float(np.linalg.norm(gradient))
        ),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "melt_x_extent_um": float(record["melt_x_extent_um"]),
        "melt_depth_um": float(record["melt_depth_um"]),
        "touches_x_boundary": bool(record["touches_x_boundary"]),
        "touches_bottom": bool(record["touches_bottom"]),
        "best_beta100_monitor_so_far": float(
            best["beta100_monitor_vgg_loss"]
        ),
        "best_update_so_far": int(best["update"]),
        "gradient_runtime_seconds": (
            ""
            if record["gradient_runtime_seconds"] is None
            else float(record["gradient_runtime_seconds"])
        ),
    }


def validate_complete_history(rows, n_updates=N_UPDATES):
    n_updates = int(n_updates)
    if len(rows) != n_updates + 1:
        raise RuntimeError(f"expected {n_updates + 1} states, found {len(rows)}")
    if [int(row["update"]) for row in rows] != list(range(n_updates + 1)):
        raise RuntimeError(f"history updates must be exactly 0..{n_updates}")
    for row in rows[:-1]:
        if row["gradient_qP"] == "" or row["gradient_runtime_seconds"] == "":
            raise RuntimeError("optimization states must contain gradients")
    for name in (
        "gradient_qP",
        "gradient_qv",
        "gradient_norm",
        "gradient_runtime_seconds",
    ):
        if rows[-1][name] != "":
            raise RuntimeError("the final state must not contain a gradient")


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
    if isinstance(value, Path):
        return str(value)
    return value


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


def _run_compiled_two_arguments(compiled, first, second):
    started = time.perf_counter()
    result = compiled(first, second)
    leaves = jax.tree_util.tree_leaves(result)
    if leaves:
        leaves[0].block_until_ready()
    return result, time.perf_counter() - started


def _monitor_components(boundary_beta100, target_boundary_beta100):
    return explicit_reference_components(
        np.asarray(boundary_beta100, dtype=np.float32)[None, ...],
        np.asarray(target_boundary_beta100, dtype=np.float32)[None, ...],
    )


def _gradient_record(
    q,
    beta,
    value,
    elapsed,
    spacing_um,
    liquidus,
    target_boundary_beta100,
):
    record = _record_from_gradient(
        q, value, elapsed, spacing_um, liquidus
    )
    (_, auxiliary), _ = value
    monitor = _monitor_components(
        auxiliary["beta100_boundary"], target_boundary_beta100
    )
    record.update(
        {
            "beta": float(beta),
            "training_total_loss": float(record["total_loss"]),
            "training_vgg_loss": float(record["vgg_loss"]),
            "beta100_monitor_vgg_loss": float(monitor["total"]),
            "beta100_monitor_components": monitor,
        }
    )
    return record


def _hard_record(
    q,
    beta,
    result,
    shape,
    spacing_um,
    boundary_mask,
    liquidus,
    fixed_roi,
    bounding_box,
    target_boundary_beta100,
):
    boundary_beta100 = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(result["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
            beta=100.0,
        ),
        dtype=np.float32,
    )
    monitor = _monitor_components(boundary_beta100, target_boundary_beta100)
    base = _record_from_hard(
        q,
        result,
        monitor,
        shape,
        spacing_um,
        boundary_mask,
        liquidus,
    )
    base.update(
        {
            "beta": float(beta),
            "training_total_loss": float(base["total_loss"]),
            "training_vgg_loss": float(monitor["total"]),
            "beta100_monitor_vgg_loss": float(monitor["total"]),
            "beta100_monitor_components": monitor,
        }
    )
    return base


def _save_monitor_figure(path, rows, n_updates=N_UPDATES):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    monitor = np.asarray(
        [row["beta100_monitor_vgg_loss"] for row in rows], dtype=np.float64
    )
    best = np.asarray(
        [row["best_beta100_monitor_so_far"] for row in rows], dtype=np.float64
    )
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 66.0 / 25.4))
    axis.plot(
        updates, monitor, color="#7A8793", linewidth=1.0, label="β100 monitor"
    )
    axis.plot(
        updates, best, color="#2166AC", linewidth=1.8, label="Best-so-far"
    )
    for transition in (25, 50, 75):
        if transition <= int(n_updates):
            axis.axvline(
                transition,
                color="#202124",
                linestyle="--",
                linewidth=0.8,
            )
    axis.set_xlabel("Update")
    axis.set_ylabel("β100 VGG loss")
    axis.set_xlim(0, int(n_updates))
    axis.legend(loc="best", fontsize=7.0, frameon=False)
    axis.tick_params(direction="in", width=0.9, length=3.2)
    for spine in axis.spines.values():
        spine.set_color("#202124")
        spine.set_linewidth(0.9)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_stage_morphology_figure(path, problem, panels, colors):
    panels = tuple(panels)
    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(60.0 * len(panels) / 25.4, 48.0 / 25.4),
        squeeze=False,
        gridspec_kw={"wspace": 0.18},
    )
    axes = axes[0]
    for index, (label, process, result) in enumerate(panels):
        _draw_morphology(
            axes[index],
            _morphology_fields(problem, result, colors),
            show_x=True,
            show_z=index == 0,
        )
        axes[index].text(
            0.5,
            1.07,
            f"{label}: P={process[0]:.1f} W, v={process[1]:.1f} mm/s",
            transform=axes[index].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
        )
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _gradient_timing(rows, n_updates=N_UPDATES):
    values = np.asarray(
        [row["gradient_runtime_seconds"] for row in rows[: int(n_updates)]],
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


def _transition_records(history):
    output = []
    for update in (25, 50, 75):
        if update >= len(history):
            continue
        before = history[update - 1]
        after = history[update]
        output.append(
            {
                "transition_update": update,
                "from_beta": float(before["beta"]),
                "to_beta": float(after["beta"]),
                "before": {
                    "power_W": before["power_W"],
                    "velocity_mm_per_s": before["velocity_mm_per_s"],
                    "training_vgg_loss": before["training_vgg_loss"],
                    "beta100_monitor_vgg_loss": before[
                        "beta100_monitor_vgg_loss"
                    ],
                    "gradient_norm": before["gradient_norm"],
                },
                "after": {
                    "power_W": after["power_W"],
                    "velocity_mm_per_s": after["velocity_mm_per_s"],
                    "training_vgg_loss": after["training_vgg_loss"],
                    "beta100_monitor_vgg_loss": after[
                        "beta100_monitor_vgg_loss"
                    ],
                    "gradient_norm": after["gradient_norm"],
                },
            }
        )
    return output


def _partial_summary(history, best, refreshes, next_update, resume_count):
    return {
        "task": "Stage V2-4D 5um VGG beta continuation",
        "complete": False,
        "scientific_status": "not-evaluated",
        "next_update": int(next_update),
        "history_row_count": len(history),
        "best": best,
        "best_refresh_sequence": refreshes,
        "resume_count": int(resume_count),
        "stop_reason": "running",
    }


def run_continuation(
    output_dir,
    problem,
    *,
    expected_shape,
    expected_spacing_um,
    expected_bank_sha256,
    n_steps=POC_N_STEPS,
    resume_from=None,
    n_updates=N_UPDATES,
    enforce_scientific_q0_gate=True,
):
    n_updates = int(n_updates)
    if n_updates <= 0 or n_updates > N_UPDATES:
        raise ValueError("n_updates must lie in [1, 100]")
    output = _prepare_output(output_dir, resume_from)
    reports = output / "reports"
    figures = output / "figures"
    checkpoints = output / "checkpoints"
    history_path = reports / "vgg_beta_continuation_5um_100step.csv"
    summary_path = reports / "vgg_beta_continuation_5um_summary.json"
    gate_path = reports / "vgg_beta_continuation_5um_pipeline_gate.json"
    monitor_figure_path = (
        figures / "vgg_beta_continuation_beta100_monitor.png"
    )
    morphology_figure_path = figures / "vgg_beta_continuation_morphology.png"
    stage_figure_path = figures / "vgg_beta_continuation_stage_ends.png"
    checkpoint_path = checkpoints / "vgg_beta_continuation_5um_latest.npz"
    _configure_style()
    session_started = time.perf_counter()

    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if shape != tuple(expected_shape):
        raise RuntimeError(f"unexpected 5um shape {shape}")
    if not np.allclose(spacing_um, (float(expected_spacing_um),) * 3):
        raise RuntimeError(f"unexpected 5um spacing {spacing_um}")
    if problem["bank_sha256"] != expected_bank_sha256:
        raise RuntimeError("5um candidate bank changed")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    boundary_mask = center_xz_artificial_boundary_mask(shape)
    configuration = {
        "resolution": "5um",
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
        "remat_mode": "two_level",
        "remat_chunk_steps": REMAT_CHUNK_STEPS,
        "beta_schedule": BETA_SCHEDULE,
        "beta100_monitor": True,
        "adam": {
            "learning_rate": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "epsilon": ADAM_EPSILON,
        },
    }
    restored = None
    if resume_from is not None:
        restored = load_checkpoint(
            resume_from, configuration, n_updates=n_updates
        )
        if restored["complete"]:
            if not summary_path.exists():
                raise RuntimeError("completed checkpoint has no final summary")
            return json.loads(summary_path.read_text(encoding="utf-8"))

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
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    initial_melted, initial_solid = _track_xz(initial, shape, liquidus)
    target_melted, target_solid = _track_xz(target, shape, liquidus)
    fixed_roi = induction_20step.common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    first_half, second_half, roi_midpoint = induction_20step.split_roi_halves(
        fixed_roi, bounding_box
    )
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    target_eta_xz = jnp.asarray(_eta_xz(target["eta"], shape))
    target_boundaries = {
        float(beta): np.asarray(
            roi_soft_boundary(
                target_eta_xz,
                fixed_roi_device,
                bounding_box,
                beta=float(beta),
            ),
            dtype=np.float32,
        )
        for _, _, beta in BETA_SCHEDULE
    }
    target_boundary_beta100 = target_boundaries[100.0]
    initial_guard = float(
        melt_guard_from_xz_maximum(
            _hard_maximum_xz(initial, shape), boundary_mask
        )
    )
    target_guard = float(
        melt_guard_from_xz_maximum(
            _hard_maximum_xz(target, shape), boundary_mask
        )
    )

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
    else:
        q_device = jnp.asarray(restored["q"], dtype=jnp.float32)
        optimizer_state = restored["optimizer_state"]
        history = restored["history"]
        best = restored["best"]
        refreshes = restored["refreshes"]
        start_update = int(restored["next_update"])
        accumulated_before = float(restored["accumulated_seconds"])
        resume_count = int(restored["resume_count"]) + 1
        if not gate_path.exists():
            raise RuntimeError("resume requires the original pipeline gate")
        gate_report = json.loads(gate_path.read_text(encoding="utf-8"))
        if not gate_report.get("passed", False):
            raise RuntimeError("cannot resume a failed q0 gate")
        _write_history(history_path, history)

    current_beta = beta_for_update(min(start_update, N_UPDATES - 1))
    configure_vgg_target(target_boundaries[current_beta], device="cpu")
    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        remat_mode="two_level",
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )
    thermal_monitor = make_center_xz_thermal_monitor(problem, n_steps)

    def objective(q, beta):
        process = process_from_q(q)
        result = time_forward(process, parameters)
        maximum_xz, melt_guard = thermal_monitor(process)
        eta_xz = _eta_xz(result["eta"], shape)
        rendered = roi_soft_boundary(
            eta_xz, fixed_roi_device, bounding_box, beta=beta
        )
        vgg_loss, _ = vgg_bridge.vgg_loss_with_aux(rendered[None, ...])
        beta100_boundary = jax.lax.stop_gradient(
            roi_soft_boundary(
                eta_xz, fixed_roi_device, bounding_box, beta=100.0
            )
        )
        auxiliary = {
            "process": process,
            "vgg_loss": vgg_loss,
            "melt_guard": melt_guard,
            "maximum_temperature_xz": maximum_xz,
            "beta100_boundary": beta100_boundary,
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
        jax.value_and_grad(objective, argnums=0, has_aux=True)
    ).lower(
        q_device, jnp.asarray(current_beta, dtype=jnp.float32)
    ).compile()
    gradient_compile_seconds = time.perf_counter() - compile_started

    pending_value = None
    pending_elapsed = None
    if restored is None:
        pending_value, pending_elapsed = _run_compiled_two_arguments(
            gradient_compiled,
            q_device,
            jnp.asarray(10.0, dtype=jnp.float32),
        )
        (_, q0_auxiliary), q0_gradient = pending_value
        q0_gradient_host = np.asarray(q0_gradient, dtype=np.float64)
        beta10_target_self = vgg_bridge.components_np(
            target_boundaries[10.0][None, ...]
        )
        q0_monitor = _monitor_components(
            q0_auxiliary["beta100_boundary"], target_boundary_beta100
        )
        checks = {
            "beta10_target_self": bool(
                float(beta10_target_self["total"]) <= TARGET_SELF_TOLERANCE
            ),
            "q0_gradient": bool(
                q0_gradient_host.shape == (2,)
                and np.all(np.isfinite(q0_gradient_host))
                and (
                    np.linalg.norm(q0_gradient_host) > 0.0
                    or not enforce_scientific_q0_gate
                )
                and _backward_result_valid(q0_auxiliary)
            ),
            "beta100_monitor": bool(
                np.isfinite(float(q0_monitor["total"]))
                and (
                    np.isclose(
                        float(q0_monitor["total"]),
                        BETA100_INITIAL_REFERENCE,
                        rtol=BETA100_REFERENCE_RTOL,
                        atol=BETA100_REFERENCE_ATOL,
                    )
                    or not enforce_scientific_q0_gate
                )
            ),
            "melt_guard": bool(
                initial_guard <= MELT_GUARD_ZERO_TOLERANCE
                and target_guard <= MELT_GUARD_ZERO_TOLERANCE
            ),
        }
        gate_report = {
            "task": "Stage V2-4D 5um beta-continuation pipeline gate",
            "passed": bool(all(checks.values())),
            "checks": checks,
            "beta10_target_vs_target_vgg_loss": float(
                beta10_target_self["total"]
            ),
            "beta100_initial_monitor_vgg_loss": float(q0_monitor["total"]),
            "beta100_expected_initial_vgg_loss": BETA100_INITIAL_REFERENCE,
            "q0_gradient": q0_gradient_host,
            "q0_gradient_norm": float(np.linalg.norm(q0_gradient_host)),
            "q0_gradient_runtime_seconds": float(pending_elapsed),
            "initial_melt_guard": initial_guard,
            "target_melt_guard": target_guard,
            "capacity": CAPACITY,
            "pf_integrator": "custom_vjp",
            "common_roi_cell_count": int(np.count_nonzero(fixed_roi)),
            "common_roi_fraction_of_xz": float(np.mean(fixed_roi)),
            "vgg": vgg_bridge.metadata(),
        }
        _write_json(gate_path, gate_report)
        print(
            json.dumps({"event": "pipeline_gate", **_jsonable(gate_report)}),
            flush=True,
        )
        if not gate_report["passed"]:
            raise RuntimeError("beta-continuation q0 pipeline gate failed")

    for update in range(start_update, n_updates):
        beta = beta_for_update(update)
        if beta != current_beta:
            configure_vgg_target(target_boundaries[beta], device="cpu")
            current_beta = beta
        if update == 0 and pending_value is not None:
            value, elapsed = pending_value, pending_elapsed
        else:
            value, elapsed = _run_compiled_two_arguments(
                gradient_compiled,
                q_device,
                jnp.asarray(beta, dtype=jnp.float32),
            )
        q_host = np.asarray(jax.device_get(q_device), dtype=np.float64)
        record = _gradient_record(
            q_host,
            beta,
            value,
            elapsed,
            spacing_um,
            liquidus,
            target_boundary_beta100,
        )
        best, refreshed = update_monitor_best(best, record, update)
        if refreshed:
            refreshes.append(
                {
                    "update": int(update),
                    "beta": float(beta),
                    "beta100_monitor_vgg_loss": float(
                        record["beta100_monitor_vgg_loss"]
                    ),
                }
            )
        if best is None:
            raise RuntimeError("no guard-zero software-valid monitor state exists")
        history.append(history_row(update, record, best))
        _write_history(history_path, history)
        if not record["software_valid"]:
            _write_json(
                summary_path,
                _partial_summary(
                    history, best, refreshes, update, resume_count
                ),
            )
            raise RuntimeError("continuation encountered an invalid gradient state")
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
        _write_json(
            summary_path,
            _partial_summary(
                history, best, refreshes, update + 1, resume_count
            ),
        )
        print(json.dumps({"event": "state", **history[-1]}), flush=True)
        if update + 1 in (25, 50, 75):
            print(
                json.dumps(
                    {
                        "event": "stage_transition",
                        "completed_beta": beta,
                        "next_beta": beta_for_update(update + 1),
                        "next_update": update + 1,
                    }
                ),
                flush=True,
            )

    final_beta = beta_for_update(min(n_updates - 1, N_UPDATES - 1))
    if final_beta != current_beta:
        configure_vgg_target(target_boundaries[final_beta], device="cpu")
    final_result_device, final_forward_seconds = _run_compiled(
        hard_compiled, process_from_q(q_device)
    )
    final_result = jax.device_get(final_result_device)
    if not _hard_result_valid(final_result):
        raise RuntimeError("final hard forward failed software gates")
    final_record = _hard_record(
        jax.device_get(q_device),
        final_beta,
        final_result,
        shape,
        spacing_um,
        boundary_mask,
        liquidus,
        fixed_roi,
        bounding_box,
        target_boundary_beta100,
    )
    best, refreshed = update_monitor_best(best, final_record, n_updates)
    if refreshed:
        refreshes.append(
            {
                "update": n_updates,
                "beta": float(final_beta),
                "beta100_monitor_vgg_loss": float(
                    final_record["beta100_monitor_vgg_loss"]
                ),
            }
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
    best_record = _hard_record(
        best_q,
        float(best["beta"]),
        best_result,
        shape,
        spacing_um,
        boundary_mask,
        liquidus,
        fixed_roi,
        bounding_box,
        target_boundary_beta100,
    )
    if not np.isclose(
        float(best_record["beta100_monitor_vgg_loss"]),
        float(best["beta100_monitor_vgg_loss"]),
        rtol=1.0e-5,
        atol=1.0e-8,
    ):
        raise RuntimeError("best hard morphology does not reproduce its monitor")

    stage_results = []
    stage_forward_seconds = {}
    for beta, state_index in stage_end_states(n_updates):
        row = history[state_index]
        if state_index == n_updates:
            result = final_result
            elapsed = 0.0
        else:
            device, elapsed = _run_compiled(
                hard_compiled,
                jnp.asarray(
                    (row["power_W"], row["velocity_mm_per_s"]),
                    dtype=jnp.float32,
                ),
            )
            result = jax.device_get(device)
            if not _hard_result_valid(result):
                raise RuntimeError(f"beta {beta:g} stage-end hard forward failed")
        stage_results.append((beta, state_index, row, result))
        stage_forward_seconds[str(int(beta))] = float(elapsed)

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
            problem,
            stencil,
            initial,
            initial_control,
            first_half,
            second_half,
        ),
        "best": _endpoint_half_metrics(
            problem,
            stencil,
            best_result,
            best_control,
            first_half,
            second_half,
        ),
        "target": _endpoint_half_metrics(
            problem,
            stencil,
            target,
            target_control,
            first_half,
            second_half,
        ),
    }

    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_monitor_figure(monitor_figure_path, history, n_updates=n_updates)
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
    if stage_results:
        _save_stage_morphology_figure(
            stage_figure_path,
            problem,
            tuple(
                (
                    f"beta {beta:g} end",
                    (row["power_W"], row["velocity_mm_per_s"]),
                    result,
                )
                for beta, _, row, result in stage_results
            ),
            colors,
        )

    initial_monitor = float(history[0]["beta100_monitor_vgg_loss"])
    best_monitor = float(best["beta100_monitor_vgg_loss"])
    improvement = (initial_monitor - best_monitor) / initial_monitor
    accumulated = accumulated_before + time.perf_counter() - session_started
    transitions = _transition_records(history)
    summary = {
        "task": "Stage V2-4D 5um VGG beta continuation",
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
            "beta100_monitor_vgg_loss": initial_monitor,
            "melt_guard": float(history[0]["melt_guard"]),
            **_hard_counts(initial),
            **endpoint_halves["initial"],
        },
        "target": {
            "process": TARGET_PROCESS,
            "beta100_self_vgg_loss": 0.0,
            "melt_guard": target_guard,
            **_hard_counts(target),
            **endpoint_halves["target"],
        },
        "best": {
            **best,
            "beta100_monitor_components": best_record[
                "beta100_monitor_components"
            ],
            **endpoint_halves["best"],
        },
        "final": {
            "update": n_updates,
            "beta": float(final_beta),
            "q": [history[-1]["qP"], history[-1]["qv"]],
            "process": [history[-1]["power_W"], history[-1]["velocity_mm_per_s"]],
            "training_vgg_loss": history[-1]["training_vgg_loss"],
            "beta100_monitor_vgg_loss": history[-1][
                "beta100_monitor_vgg_loss"
            ],
            "melt_guard": history[-1]["melt_guard"],
            **_hard_counts(final_result),
        },
        "stage_ends": [
            {
                "beta": float(beta),
                "state": int(state_index),
                "q": [row["qP"], row["qv"]],
                "process": [row["power_W"], row["velocity_mm_per_s"]],
                "beta100_monitor_vgg_loss": row[
                    "beta100_monitor_vgg_loss"
                ],
                **_hard_counts(result),
            }
            for beta, state_index, row, result in stage_results
        ],
        "stage_transitions": transitions,
        "best_refresh_sequence": refreshes,
        "initial_to_best_beta100_improvement_fraction": improvement,
        "initial_to_best_beta100_improvement_percent": 100.0 * improvement,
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
            "stage_forward_seconds": stage_forward_seconds,
            "initial_control_seconds": initial_control_seconds,
            "target_control_seconds": target_control_seconds,
            "best_control_seconds": best_control_seconds,
            "gradient": _gradient_timing(history, n_updates=n_updates),
            "accumulated_wall_seconds": accumulated,
        },
        "outputs": {
            "history": history_path,
            "summary": summary_path,
            "monitor_figure": monitor_figure_path,
            "morphology_figure": morphology_figure_path,
            "stage_figure": stage_figure_path,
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
