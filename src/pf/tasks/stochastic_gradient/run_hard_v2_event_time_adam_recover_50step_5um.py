"""Run 50 fixed-LR Adam updates with hard-V2 event-time gradients at 5 um.

Figure contract:
    Core conclusion: determine whether a non-monotone fixed-LR Adam trajectory
        continues to improve the best hard same-model Recover state.
    Evidence: raw and best-so-far loss trajectories, followed by a common-scale
        Initial/Best/Target XZ morphology plate with true solid-solid boundaries.
    Archetype: quantitative trend plus image plate; Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import optax

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    CENTER_PROCESS,
    HARD_CAPACITY,
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    SOLID_PHI_MIN,
    STD_UNDERCOOLING_K,
    TARGET_PROCESS,
    _backward_result_valid,
    _eta_xz,
    _hard_result_valid,
    _json_safe,
    _masked_eta_loss,
    _process_from_q,
    _run_compiled,
    _write_json,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    REMAT_CHUNK_STEPS,
    _hard_counts,
    _prepare_output,
    _save_morphology_figure,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _configure_style,
)


N_UPDATES = 50
ADAM_OPPORTUNITY_CAPACITY = 16
LEARNING_RATE = 0.00625
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPSILON = 1.0e-8
EXPECTED_BANK_SHA256 = (
    "2b172e4578c5ba86a219a4beea36828f78a2f2b1cfa90b29582da5bb0fc3afb0"
)
EXPECTED_INITIAL_LOSS = 0.027611033990979195
EXPECTED_INITIAL_FIRED = 1212
EXPECTED_INITIAL_BLOCKED = 47
V2_3A_BEST_LOSS = 0.0217779782
FORMAL_RTOL = 1.0e-6
FORMAL_ATOL = 1.0e-8
TARGET_Q = np.log(
    np.asarray(TARGET_PROCESS, dtype=np.float64)
    / np.asarray(CENTER_PROCESS, dtype=np.float64)
)
CSV_FIELDS = (
    "update",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "hard_total_loss",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "fired_count",
    "blocked_count",
    "maximum_opportunities",
    "distance_to_target",
    "best_so_far_loss",
    "best_so_far_update",
    "gradient_runtime_seconds",
)


def _write_history(path, rows):
    if not rows:
        raise ValueError("Adam history must contain at least one state")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _distance_to_target(q):
    values = np.asarray(q, dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("q must be a finite vector with shape (2,)")
    return float(np.linalg.norm(values - TARGET_Q))


def _updated_best(best, record, update):
    loss = float(record["loss"])
    if not np.isfinite(loss):
        return best, False
    if best is not None and loss >= float(best["loss"]):
        return best, False
    refreshed = {
        "update": int(update),
        "q": np.asarray(record["q"], dtype=np.float64).tolist(),
        "process": np.asarray(record["process"], dtype=np.float64).tolist(),
        "loss": loss,
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": (
            ""
            if record["maximum_opportunities"] is None
            else int(record["maximum_opportunities"])
        ),
        "distance_to_target": float(record["distance_to_target"]),
    }
    return refreshed, True


def _history_row(update, record, best, gradient, gradient_seconds):
    values = None if gradient is None else np.asarray(gradient, dtype=np.float64)
    return {
        "update": int(update),
        "qP": float(record["q"][0]),
        "qv": float(record["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "hard_total_loss": float(record["loss"]),
        "gradient_qP": "" if values is None else float(values[0]),
        "gradient_qv": "" if values is None else float(values[1]),
        "gradient_norm": (
            "" if values is None else float(np.linalg.norm(values))
        ),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "maximum_opportunities": (
            ""
            if record["maximum_opportunities"] is None
            else int(record["maximum_opportunities"])
        ),
        "distance_to_target": float(record["distance_to_target"]),
        "best_so_far_loss": float(best["loss"]),
        "best_so_far_update": int(best["update"]),
        "gradient_runtime_seconds": (
            "" if gradient_seconds is None else float(gradient_seconds)
        ),
    }


def _last_ten_trajectory(rows):
    selected = rows[-10:]
    return [
        {
            "update": int(row["update"]),
            "loss": float(row["hard_total_loss"]),
            "best_so_far_loss": float(row["best_so_far_loss"]),
            "distance_to_target": float(row["distance_to_target"]),
        }
        for row in selected
    ]


def _maximum_observed_opportunities(rows):
    values = [
        int(row["maximum_opportunities"])
        for row in rows
        if row["maximum_opportunities"] != ""
    ]
    if not values:
        raise RuntimeError("history contains no opportunity observations")
    return max(values)


def _validate_complete_history(rows):
    if len(rows) != N_UPDATES + 1:
        raise RuntimeError(
            f"expected {N_UPDATES + 1} Adam states, found {len(rows)}"
        )
    if [int(row["update"]) for row in rows] != list(range(N_UPDATES + 1)):
        raise RuntimeError("Adam history updates must be exactly 0..50")
    gradient_rows = rows[:-1]
    if any(row["gradient_runtime_seconds"] == "" for row in gradient_rows):
        raise RuntimeError("updates 0..49 must contain gradient runtimes")
    if any(row["maximum_opportunities"] == "" for row in gradient_rows):
        raise RuntimeError("updates 0..49 must contain opportunity counts")
    final = rows[-1]
    final_empty = (
        final["gradient_qP"] == ""
        and final["gradient_qv"] == ""
        and final["gradient_norm"] == ""
        and final["gradient_runtime_seconds"] == ""
    )
    if not final_empty:
        raise RuntimeError("update 50 must not contain gradient fields")


def _gradient_runtime_summary(seconds):
    values = np.asarray(seconds, dtype=np.float64)
    if values.shape != (N_UPDATES,) or not np.all(np.isfinite(values)):
        raise RuntimeError("a complete run requires 50 finite gradient runtimes")
    if np.any(values <= 0.0):
        raise RuntimeError("gradient runtimes must be positive")
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "samples_seconds": values.tolist(),
    }


def _save_loss_figure(path, rows):
    updates = np.asarray([row["update"] for row in rows], dtype=np.int32)
    raw = np.asarray([row["hard_total_loss"] for row in rows], dtype=np.float64)
    best = np.asarray(
        [row["best_so_far_loss"] for row in rows], dtype=np.float64
    )
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 64.0 / 25.4))
    axis.plot(
        updates,
        raw,
        color="#7A8793",
        linewidth=1.0,
        alpha=0.85,
        label="Raw hard loss",
    )
    axis.plot(
        updates,
        best,
        color="#2166AC",
        linewidth=1.8,
        label="Best-so-far",
    )
    axis.set_xlim(0, N_UPDATES)
    axis.set_xlabel("Update")
    axis.set_ylabel("Hard eta MSE")
    axis.tick_params(direction="in", width=0.88, length=3.0, top=False, right=False)
    axis.legend(loc="best", fontsize=6.5, frameon=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _gradient_record(q, compiled_value, elapsed):
    ((loss_device, auxiliary_device), gradient_device) = compiled_value
    loss, auxiliary, gradient = jax.device_get(
        (loss_device, auxiliary_device, gradient_device)
    )
    q_host = np.asarray(jax.device_get(q), dtype=np.float64)
    process = np.asarray(
        _process_from_q(jnp.asarray(q_host, dtype=jnp.float32)),
        dtype=np.float64,
    )
    gradient = np.asarray(gradient, dtype=np.float64)
    return {
        "q": q_host,
        "process": process,
        "loss": float(np.asarray(loss)),
        "gradient": gradient,
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "resolved_count": int(np.count_nonzero(auxiliary["resolved"])),
        "maximum_opportunities": int(
            np.asarray(auxiliary["maximum_opportunities"])
        ),
        "overflow_count": int(np.asarray(auxiliary["overflow_count"])),
        "invalid_time_count": int(
            np.asarray(auxiliary["invalid_time_count"])
        ),
        "ordering_error_count": int(
            np.asarray(auxiliary["ordering_error_count"])
        ),
        "distance_to_target": _distance_to_target(q_host),
        "gradient_runtime_seconds": float(elapsed),
        "software_valid": _backward_result_valid(auxiliary),
    }


def _hard_record(q, result, loss):
    q_host = np.asarray(q, dtype=np.float64)
    process = np.asarray(
        _process_from_q(jnp.asarray(q_host, dtype=jnp.float32)),
        dtype=np.float64,
    )
    counts = _hard_counts(result)
    return {
        "q": q_host,
        "process": process,
        "loss": float(loss),
        "fired_count": counts["fired_count"],
        "blocked_count": counts["blocked_count"],
        "resolved_count": counts["resolved_count"],
        "maximum_opportunities": None,
        "distance_to_target": _distance_to_target(q_host),
        "software_valid": _hard_result_valid(result),
    }


def _partial_summary(rows, best, refreshes, completed_updates, stop_reason):
    return {
        "task": "Stage V2-3B 50-step event-time Adam Recover",
        "complete": False,
        "software_valid": stop_reason == "running",
        "completed_updates": int(completed_updates),
        "history_row_count": len(rows),
        "best": best,
        "best_refresh_sequence": refreshes,
        "stop_reason": stop_reason,
    }


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports, figures = _prepare_output(output_dir)
    _configure_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "sans-serif",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"Adam Recover requires 5 um spacing, got {spacing_um}")
    formal_configuration = int(n_steps) == POC_N_STEPS
    if formal_configuration and problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("candidate bank does not match the frozen V2 reference")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )

    hard_forward = make_hard_v2_forward(
        problem,
        n_steps=n_steps,
        capacity=HARD_CAPACITY,
        q_occ_max=Q_OCC_MAX,
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started

    target_device, target_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    target = jax.device_get(target_device)
    if not _hard_result_valid(target):
        raise RuntimeError("target pure-hard forward failed software gates")
    target_eta_xz = np.asarray(_eta_xz(target["eta"], shape), dtype=np.float32)
    target_maximum_xz = np.asarray(
        target["maximum_temperature"].reshape(shape)[:, shape[1] // 2, :]
    )
    target_phi_xz = np.sum(target_eta_xz, axis=-1)
    target_mask_xz = (
        target_maximum_xz
        >= float(problem["config"].nucleation.liquidus_temperature)
    ) & (target_phi_xz >= SOLID_PHI_MIN)
    target_mask_count = int(np.count_nonzero(target_mask_xz))
    if target_mask_count <= 0:
        raise RuntimeError("frozen target track-solid ROI is empty")
    target_eta_device = jax.lax.stop_gradient(jnp.asarray(target_eta_xz))
    target_mask_device = jax.lax.stop_gradient(jnp.asarray(target_mask_xz))

    def hard_loss(result):
        return float(
            np.asarray(
                _masked_eta_loss(
                    result["eta"], target_eta_device, target_mask_device, shape
                )
            )
        )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=ADAM_OPPORTUNITY_CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=REMAT_CHUNK_STEPS,
        pf_integrator="custom_vjp",
        fixed_pf_parameters=parameters,
    )

    def time_objective(q):
        result = time_forward(_process_from_q(q), parameters)
        loss = _masked_eta_loss(
            result["eta"], target_eta_device, target_mask_device, shape
        )
        auxiliary = {
            "resolved": result["state"].resolved,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "maximum_opportunities": result["maximum_opportunities"],
            "finite": result["finite"],
            "overflow_count": result["overflow_count"],
            "invalid_time_count": result["invalid_time_count"],
            "ordering_error_count": result["ordering_error_count"],
        }
        return loss, auxiliary

    center_q = jnp.zeros((2,), dtype=jnp.float32)
    compile_started = time.perf_counter()
    time_compiled = jax.jit(
        jax.value_and_grad(time_objective, has_aux=True)
    ).lower(center_q).compile()
    time_compile_seconds = time.perf_counter() - compile_started

    optimizer = optax.adam(
        LEARNING_RATE,
        b1=BETA1,
        b2=BETA2,
        eps=ADAM_EPSILON,
    )
    q_device = center_q
    optimizer_state = optimizer.init(q_device)
    history = []
    best = None
    best_refreshes = []
    gradient_seconds = []
    completed_updates = 0
    stop_reason = "running"
    history_path = reports / "event_time_adam_recover_50step.csv"
    summary_path = reports / "event_time_adam_recover_summary.json"

    for update in range(N_UPDATES):
        value, elapsed = _run_compiled(time_compiled, q_device)
        record = _gradient_record(q_device, value, elapsed)
        gradient = record["gradient"]
        finite_gradient = bool(
            gradient.shape == (2,) and np.all(np.isfinite(gradient))
        )
        valid = bool(record["software_valid"] and finite_gradient)
        if formal_configuration and update == 0:
            valid = bool(
                valid
                and np.isclose(
                    record["loss"],
                    EXPECTED_INITIAL_LOSS,
                    rtol=FORMAL_RTOL,
                    atol=FORMAL_ATOL,
                )
                and record["fired_count"] == EXPECTED_INITIAL_FIRED
                and record["blocked_count"] == EXPECTED_INITIAL_BLOCKED
            )
        if valid:
            best, refreshed = _updated_best(best, record, update)
            if refreshed:
                best_refreshes.append(
                    {"update": int(update), "loss": float(record["loss"])}
                )
        if best is None:
            best = {
                "update": int(update),
                "q": record["q"].tolist(),
                "process": record["process"].tolist(),
                "loss": float(record["loss"]),
                "fired_count": int(record["fired_count"]),
                "blocked_count": int(record["blocked_count"]),
                "distance_to_target": float(record["distance_to_target"]),
            }
        history.append(_history_row(update, record, best, gradient, elapsed))
        gradient_seconds.append(float(elapsed))
        _write_history(history_path, history)
        print(json.dumps({"event": "state", **history[-1]}), flush=True)
        if not valid:
            if record["overflow_count"] > 0:
                stop_reason = "opportunity-capacity-overflow"
            elif record["invalid_time_count"] > 0:
                stop_reason = "invalid-event-time"
            elif record["ordering_error_count"] > 0:
                stop_reason = "event-ordering-error"
            elif formal_configuration and update == 0:
                stop_reason = "initial-baseline-mismatch"
            else:
                stop_reason = "nonfinite-or-invalid-gradient-state"
            _write_json(
                summary_path,
                _partial_summary(
                    history,
                    best,
                    best_refreshes,
                    completed_updates,
                    stop_reason,
                ),
            )
            break
        _write_json(
            summary_path,
            _partial_summary(
                history,
                best,
                best_refreshes,
                completed_updates,
                "running",
            ),
        )
        updates, optimizer_state = optimizer.update(
            value[1], optimizer_state, q_device
        )
        q_device = optax.apply_updates(q_device, updates)
        completed_updates = update + 1

    if completed_updates != N_UPDATES:
        raise RuntimeError(f"50-step Adam Recover stopped: {stop_reason}")

    final_process = _process_from_q(q_device)
    final_device, final_forward_seconds = _run_compiled(
        hard_compiled, final_process
    )
    final_result = jax.device_get(final_device)
    if not _hard_result_valid(final_result):
        stop_reason = "invalid-final-hard-forward"
        _write_json(
            summary_path,
            _partial_summary(
                history,
                best,
                best_refreshes,
                completed_updates,
                stop_reason,
            ),
        )
        raise RuntimeError(stop_reason)
    final_record = _hard_record(
        np.asarray(jax.device_get(q_device), dtype=np.float64),
        final_result,
        hard_loss(final_result),
    )
    best, refreshed = _updated_best(best, final_record, N_UPDATES)
    if refreshed:
        best_refreshes.append(
            {"update": N_UPDATES, "loss": float(final_record["loss"])}
        )
    history.append(
        _history_row(N_UPDATES, final_record, best, None, None)
    )
    _validate_complete_history(history)
    _write_history(history_path, history)
    print(json.dumps({"event": "state", **history[-1]}), flush=True)

    initial_device, initial_morphology_seconds = _run_compiled(
        hard_compiled, jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    )
    initial_result = jax.device_get(initial_device)
    if not _hard_result_valid(initial_result):
        raise RuntimeError("initial morphology forward failed software gates")
    best_q = np.asarray(best["q"], dtype=np.float32)
    if int(best["update"]) == 0:
        best_result = initial_result
        best_morphology_seconds = 0.0
    elif int(best["update"]) == N_UPDATES:
        best_result = final_result
        best_morphology_seconds = 0.0
    else:
        best_device, best_morphology_seconds = _run_compiled(
            hard_compiled,
            _process_from_q(jnp.asarray(best_q, dtype=jnp.float32)),
        )
        best_result = jax.device_get(best_device)
        if not _hard_result_valid(best_result):
            raise RuntimeError("best morphology forward failed software gates")

    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_loss_figure(
        figures / "event_time_adam_recover_loss.png",
        history,
    )
    _save_morphology_figure(
        figures / "event_time_adam_recover_morphology.png",
        problem,
        (
            ("Initial", CENTER_PROCESS, initial_result),
            ("Best", tuple(best["process"]), best_result),
            ("Target", TARGET_PROCESS, target),
        ),
        colors,
    )

    initial = history[0]
    update_one = history[1]
    final = history[-1]
    improvement_fraction = (
        float(initial["hard_total_loss"]) - float(best["loss"])
    ) / float(initial["hard_total_loss"])
    summary = {
        "task": "Stage V2-3B 50-step event-time Adam Recover",
        "complete": True,
        "software_valid": True,
        "scientific_status": "pending-morphology-review",
        "configuration": {
            "grid_shape_zyx": shape,
            "spacing_xyz_um": spacing_um,
            "n_steps": int(n_steps),
            "formal_configuration": formal_configuration,
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "bank_sha256": problem["bank_sha256"],
            "center_process": CENTER_PROCESS,
            "target_process": TARGET_PROCESS,
            "target_q": TARGET_Q,
            "hard_capacity": HARD_CAPACITY,
            "opportunity_capacity": ADAM_OPPORTUNITY_CAPACITY,
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "hard_fire_gradient": "stop_gradient",
            "adam": {
                "updates": N_UPDATES,
                "learning_rate": LEARNING_RATE,
                "beta1": BETA1,
                "beta2": BETA2,
                "epsilon": ADAM_EPSILON,
                "projection": False,
                "scheduler": False,
                "rollback": False,
            },
        },
        "target": {
            "track_solid_roi_cell_count": target_mask_count,
            **_hard_counts(target),
        },
        "initial": {
            "update": 0,
            "q": [initial["qP"], initial["qv"]],
            "process": [initial["power_W"], initial["velocity_mm_per_s"]],
            "loss": initial["hard_total_loss"],
            "distance_to_target": initial["distance_to_target"],
        },
        "update_1": {
            "q": [update_one["qP"], update_one["qv"]],
            "process": [
                update_one["power_W"],
                update_one["velocity_mm_per_s"],
            ],
            "loss": update_one["hard_total_loss"],
            "distance_to_target": update_one["distance_to_target"],
        },
        "best": best,
        "final": {
            "update": N_UPDATES,
            "q": [final["qP"], final["qv"]],
            "process": [final["power_W"], final["velocity_mm_per_s"]],
            "loss": final["hard_total_loss"],
            "fired_count": final["fired_count"],
            "blocked_count": final["blocked_count"],
            "distance_to_target": final["distance_to_target"],
        },
        "best_refresh_sequence": best_refreshes,
        "initial_to_best_improvement_fraction": improvement_fraction,
        "initial_to_best_improvement_percent": 100.0 * improvement_fraction,
        "v2_3a_single_step_best_loss": V2_3A_BEST_LOSS,
        "best_beats_v2_3a_single_step": bool(
            float(best["loss"]) < V2_3A_BEST_LOSS
        ),
        "last_10_trajectory": _last_ten_trajectory(history),
        "maximum_observed_opportunities": _maximum_observed_opportunities(
            history
        ),
        "completed_updates": completed_updates,
        "history_row_count": len(history),
        "gradient_call_count": len(gradient_seconds),
        "stop_reason": "completed-50-updates",
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "time_only_compile_seconds": time_compile_seconds,
            "target_forward_seconds": target_seconds,
            "final_forward_seconds": final_forward_seconds,
            "initial_morphology_forward_seconds": initial_morphology_seconds,
            "best_morphology_forward_seconds": best_morphology_seconds,
            "gradient": _gradient_runtime_summary(gradient_seconds),
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    _write_json(summary_path, summary)
    print(json.dumps({"event": "complete", **_json_safe(summary)}), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run 50-step hard-V2 event-time Adam Recover."
    )
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, arguments.tesr, arguments.n_steps)


if __name__ == "__main__":
    main()
