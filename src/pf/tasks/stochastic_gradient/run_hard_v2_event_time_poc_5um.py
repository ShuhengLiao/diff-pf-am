"""Repeated event-time gradients with pure-hard step selection at 5 um.

Figure contract:
    Core conclusion: test whether recomputed event-time gradients repeatedly
        identify a direction containing a strict pure-hard loss decrease.
    Archetype: one raw accepted-loss trace and one three-panel morphology plate.
    Backend: Python/matplotlib, PNG only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.orientations import build_orientation_bank
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    CENTER_PROCESS,
    FULL_FD_EPS_Q,
    GRADIENT_NORM_EPS,
    HARD_CAPACITY,
    MEAN_UNDERCOOLING_K,
    OPPORTUNITY_CAPACITY,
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
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _boundary_rgba,
    _configure_style,
    _draw_morphology,
    _orientation_rgb,
    hard_orientation_boundary,
)


STEP_FACTORS = (0.25, 0.5, 1.0, 2.0)
MAX_ACCEPTED_UPDATES = 15
REMAT_CHUNK_STEPS = 236
PARITY_RTOL = 1.0e-6
PARITY_ATOL = 1.0e-7


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    live_log = output / "logs" / "run.log"
    if output.exists():
        existing = [
            path
            for path in output.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {output}")
    reports = output / "reports"
    figures = output / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return output, reports, figures


def _write_history(path, rows):
    if not rows:
        raise ValueError("history must contain at least one gradient attempt")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _candidate_q(current_q, gradient, factor):
    values = np.asarray(gradient, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("gradient must be a finite vector with shape (2,)")
    if not np.isfinite(norm) or norm <= GRADIENT_NORM_EPS:
        raise ValueError("gradient must have nonzero norm")
    if factor not in STEP_FACTORS:
        raise ValueError(f"factor must be one of {STEP_FACTORS}")
    return np.asarray(current_q, dtype=np.float64) - (
        float(factor) * FULL_FD_EPS_Q * values / norm
    )


def _select_candidate(candidates):
    if tuple(record["radius_factor"] for record in candidates) != STEP_FACTORS:
        raise ValueError("candidate records must follow the fixed radius grid")
    if not all(np.isfinite(record["loss"]) for record in candidates):
        raise ValueError("candidate losses must be finite")
    return min(candidates, key=lambda record: (record["loss"], record["radius_factor"]))


def _strictly_accept(current_loss, candidate_loss):
    return bool(np.isfinite(candidate_loss) and candidate_loss < current_loss)


def _validate_accepted_losses(losses):
    values = np.asarray(losses, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("accepted losses must be one finite 1D sequence")
    if values.size > MAX_ACCEPTED_UPDATES + 1:
        raise ValueError("accepted trajectory exceeds the 15-update cap")
    if np.any(np.diff(values) >= 0.0):
        raise ValueError("accepted hard losses must be strictly decreasing")


def _quantitative_status(accepted_count, initial_loss, final_loss):
    if accepted_count < 0 or accepted_count > MAX_ACCEPTED_UPDATES:
        raise ValueError("accepted_count is outside the fixed update cap")
    if not np.isfinite(initial_loss) or not np.isfinite(final_loss):
        raise ValueError("status losses must be finite")
    if initial_loss <= 0.0:
        raise ValueError("initial loss must be positive")
    if accepted_count < 3:
        return "fail-stall"
    if (
        accepted_count == MAX_ACCEPTED_UPDATES
        and final_loss < initial_loss
        and final_loss <= 0.90 * initial_loss
    ):
        return "strong-pass-candidate"
    return "pass-candidate"


def _gradient_runtime_summary(seconds):
    values = np.asarray(seconds, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("gradient runtimes must be one nonempty finite sequence")
    if np.any(values <= 0.0):
        raise ValueError("gradient runtimes must be positive")
    return {
        "gradient_runtime_median_seconds": float(np.median(values)),
        "gradient_runtime_min_seconds": float(np.min(values)),
        "gradient_runtime_max_seconds": float(np.max(values)),
    }


def _hard_counts(result):
    return {
        "fired_count": int(np.count_nonzero(result["state"].fired)),
        "blocked_count": int(np.count_nonzero(result["blocked"])),
        "resolved_count": int(np.count_nonzero(result["state"].resolved)),
    }


def _check_time_primal(time_loss, auxiliary, hard_loss, hard_result):
    parity = {
        "loss": bool(
            np.isclose(float(time_loss), hard_loss, rtol=PARITY_RTOL, atol=1.0e-8)
        ),
        "eta": bool(
            np.allclose(
                np.asarray(auxiliary["eta"]),
                np.asarray(hard_result["eta"]),
                rtol=PARITY_RTOL,
                atol=PARITY_ATOL,
            )
        ),
        "resolved": bool(
            np.array_equal(
                np.asarray(auxiliary["resolved"]),
                np.asarray(hard_result["state"].resolved),
            )
        ),
        "fired": bool(
            np.array_equal(
                np.asarray(auxiliary["fired"]),
                np.asarray(hard_result["state"].fired),
            )
        ),
        "blocked": bool(
            np.array_equal(
                np.asarray(auxiliary["blocked"]),
                np.asarray(hard_result["blocked"]),
            )
        ),
    }
    if not all(parity.values()):
        raise RuntimeError(
            f"time-only primal differs from accepted hard point: {parity}"
        )
    return parity


def _morphology_fields(problem, result, colors):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    eta = np.asarray(result["eta"])
    eta_grid = eta.reshape((*shape, eta.shape[-1]))
    y_index = int(problem["xz_index"])
    eta_xz = eta_grid[:, y_index, :, :]
    melted_xz, morphology_xz = _morphology_observation_masks(problem, result)
    dominant_xz = np.argmax(eta_xz, axis=-1)
    boundary = hard_orientation_boundary(dominant_xz, morphology_xz)
    return {
        "orientation_rgb": _orientation_rgb(
            dominant_xz, morphology_xz, melted_xz, colors
        ),
        "boundary_rgba": _boundary_rgba(boundary),
        "melted_xz": melted_xz,
    }


def _morphology_observation_masks(problem, result):
    """Return native-XZ melt history and final non-liquid morphology masks."""
    shape = tuple(int(value) for value in problem["shape_zyx"])
    y_index = int(problem["xz_index"])
    eta = np.asarray(result["eta"])
    eta_xz = eta.reshape((*shape, eta.shape[-1]))[:, y_index, :, :]
    return _morphology_observation_masks_from_xz(
        eta_xz,
        np.asarray(result["temperature"]).reshape(shape)[:, y_index, :],
        np.asarray(result["maximum_temperature"]).reshape(shape)[:, y_index, :],
        float(problem["config"].nucleation.liquidus_temperature),
    )


def _morphology_observation_masks_from_xz(
    eta_xz,
    final_temperature_xz,
    maximum_temperature_xz,
    liquidus,
):
    """Return melt history and final non-liquid morphology support."""
    eta_values = np.asarray(eta_xz)
    final_temperature = np.asarray(final_temperature_xz)
    maximum_temperature = np.asarray(maximum_temperature_xz)
    expected_shape = eta_values.shape[:-1]
    if final_temperature.shape != expected_shape:
        raise ValueError("final temperature and eta XZ shapes differ")
    if maximum_temperature.shape != expected_shape:
        raise ValueError("maximum temperature and eta XZ shapes differ")
    return (
        maximum_temperature >= float(liquidus),
        final_temperature < float(liquidus),
    )


def _morphology_fields_from_xz(eta_xz, maximum_temperature_xz, liquidus, colors):
    eta_values = np.asarray(eta_xz)
    phi = np.sum(eta_values, axis=-1)
    dominant_xz = np.argmax(eta_values, axis=-1)
    solid_xz = phi >= SOLID_PHI_MIN
    melted_xz = np.asarray(maximum_temperature_xz) >= float(liquidus)
    boundary = hard_orientation_boundary(dominant_xz, solid_xz)
    return {
        "orientation_rgb": _orientation_rgb(
            dominant_xz, solid_xz, melted_xz, colors
        ),
        "boundary_rgba": _boundary_rgba(boundary),
        "melted_xz": melted_xz,
    }


def _save_loss_figure(path, trajectory):
    updates = np.asarray([row["accepted_update"] for row in trajectory])
    losses = np.asarray([row["loss"] for row in trajectory])
    figure, axis = plt.subplots(figsize=(89.0 / 25.4, 64.0 / 25.4))
    axis.plot(
        updates,
        losses,
        color="#2166AC",
        linewidth=1.6,
        marker="o",
        markersize=3.8,
    )
    axis.set_xlabel("Accepted update")
    axis.set_ylabel("Hard eta MSE")
    axis.set_xticks(updates)
    axis.tick_params(direction="in", width=0.88, length=3.0, top=False, right=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#202124")
        spine.set_linewidth(0.88)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _save_morphology_figure(path, problem, panels, colors, *, dpi=600):
    field_panels = tuple(
        (
            label,
            process,
            _morphology_fields(problem, result, colors),
        )
        for label, process, result in panels
    )
    _save_morphology_fields_figure(path, field_panels, dpi=dpi)


def _save_morphology_fields_figure(path, panels, *, dpi=600):
    if not panels:
        raise ValueError("at least one morphology panel is required")
    panel_count = len(panels)
    figure, axes = plt.subplots(
        1,
        panel_count,
        squeeze=False,
        figsize=(61.0 * panel_count / 25.4, 48.0 / 25.4),
        gridspec_kw={"wspace": 0.18},
    )
    axes = axes[0]
    for index, (label, process, fields) in enumerate(panels):
        _draw_morphology(
            axes[index],
            fields,
            show_x=True,
            show_z=index == 0,
        )
        axes[index].text(
            0.5,
            1.07,
            f"{label}\nP={process[0]:.1f} W, v={process[1]:.1f} mm/s",
            transform=axes[index].transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#111111",
            linespacing=1.05,
        )
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports, figures = _prepare_output(output_dir)
    _configure_style()
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"event-time POC requires 5 um spacing, got {spacing_um}")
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
    initial_device, initial_seconds = _run_compiled(
        hard_compiled, jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    )
    target = jax.device_get(target_device)
    initial = jax.device_get(initial_device)
    if not _hard_result_valid(target) or not _hard_result_valid(initial):
        raise RuntimeError("target or initial pure-hard forward failed software gates")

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
        capacity=OPPORTUNITY_CAPACITY,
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
            "eta": result["eta"],
            "resolved": result["state"].resolved,
            "fired": result["state"].fired,
            "blocked": result["blocked"],
            "exact_opportunity_count": result["exact_opportunity_count"],
            "guard_only_opportunity_count": result["guard_only_opportunity_count"],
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

    initial_loss = hard_loss(initial)
    current_q = np.zeros((2,), dtype=np.float64)
    current_result = initial
    current_loss = initial_loss
    current_process = np.asarray(CENTER_PROCESS, dtype=np.float64)
    initial_counts = _hard_counts(initial)
    accepted_trajectory = [
        {
            "accepted_update": 0,
            "q": current_q.copy(),
            "process": current_process.copy(),
            "loss": current_loss,
            **initial_counts,
            "radius_factor": None,
        }
    ]
    history = []
    accepted_count = 0
    stop_reason = None
    gradient_seconds = []
    hard_candidate_seconds = []
    history_path = reports / "event_time_poc_history.csv"

    while accepted_count < MAX_ACCEPTED_UPDATES:
        gradient_device, gradient_elapsed = _run_compiled(
            time_compiled, jnp.asarray(current_q, dtype=jnp.float32)
        )
        ((time_loss_device, auxiliary_device), gradient_device_value) = gradient_device
        time_loss, auxiliary, gradient = jax.device_get(
            (time_loss_device, auxiliary_device, gradient_device_value)
        )
        gradient_seconds.append(gradient_elapsed)
        if not _backward_result_valid(auxiliary):
            raise RuntimeError("time-only gradient point failed software gates")
        parity = _check_time_primal(
            float(time_loss), auxiliary, current_loss, current_result
        )
        gradient = np.asarray(gradient, dtype=np.float64)
        gradient_norm = float(np.linalg.norm(gradient))
        if not np.all(np.isfinite(gradient)) or not np.isfinite(gradient_norm):
            raise RuntimeError("time-only gradient is non-finite")

        current_counts = _hard_counts(current_result)
        base_row = {
            "attempt": len(history),
            "accepted_before": accepted_count,
            "current_qP": float(current_q[0]),
            "current_qv": float(current_q[1]),
            "current_power_W": float(current_process[0]),
            "current_velocity_mm_per_s": float(current_process[1]),
            "current_loss": current_loss,
            "gradient_qP": float(gradient[0]),
            "gradient_qv": float(gradient[1]),
            "gradient_norm": gradient_norm,
            "gradient_runtime_seconds": gradient_elapsed,
            "current_fired_count": current_counts["fired_count"],
            "current_blocked_count": current_counts["blocked_count"],
            "time_primal_parity": bool(all(parity.values())),
        }
        if gradient_norm <= GRADIENT_NORM_EPS:
            stop_reason = "zero-gradient-stall"
            row = dict(base_row)
            for factor in STEP_FACTORS:
                row[f"candidate_{factor:g}_loss"] = None
            row.update(
                {
                    "selected_radius_factor": None,
                    "selected_loss": None,
                    "selected_delta_loss": None,
                    "selected_fired_count": None,
                    "selected_blocked_count": None,
                    "accepted": False,
                }
            )
            history.append(row)
            _write_history(history_path, history)
            break

        candidate_records = []
        selected_record = None
        selected_result = None
        for factor in STEP_FACTORS:
            candidate_q = _candidate_q(current_q, gradient, factor)
            process = np.asarray(
                _process_from_q(jnp.asarray(candidate_q, dtype=jnp.float32)),
                dtype=np.float64,
            )
            result_device, elapsed = _run_compiled(
                hard_compiled, jnp.asarray(process, dtype=jnp.float32)
            )
            result = jax.device_get(result_device)
            hard_candidate_seconds.append(elapsed)
            if not _hard_result_valid(result):
                raise RuntimeError(
                    f"hard candidate attempt={len(history)} factor={factor:g} "
                    "failed software gates"
                )
            loss = hard_loss(result)
            counts = _hard_counts(result)
            record = {
                "radius_factor": factor,
                "radius_q": factor * FULL_FD_EPS_Q,
                "q": candidate_q,
                "process": process,
                "loss": loss,
                "delta_loss": loss - current_loss,
                **counts,
                "run_seconds": elapsed,
            }
            candidate_records.append(record)
            if selected_record is None or (
                loss,
                factor,
            ) < (selected_record["loss"], selected_record["radius_factor"]):
                selected_record = record
                selected_result = result
            print(
                json.dumps(
                    {
                        "candidate": {
                            "attempt": len(history),
                            **_json_safe(record),
                        }
                    }
                ),
                flush=True,
            )

        selected = _select_candidate(candidate_records)
        if selected_record["radius_factor"] != selected["radius_factor"]:
            raise RuntimeError(
                "online candidate selection disagrees with scalar selection"
            )
        accepted = _strictly_accept(current_loss, selected["loss"])
        row = dict(base_row)
        for record in candidate_records:
            row[f"candidate_{record['radius_factor']:g}_loss"] = record["loss"]
        row.update(
            {
                "selected_radius_factor": selected["radius_factor"],
                "selected_loss": selected["loss"],
                "selected_delta_loss": selected["delta_loss"],
                "selected_fired_count": selected["fired_count"],
                "selected_blocked_count": selected["blocked_count"],
                "accepted": accepted,
            }
        )
        history.append(row)
        _write_history(history_path, history)
        print(
            json.dumps(
                {
                    "attempt_complete": {
                        "attempt": len(history) - 1,
                        "accepted": accepted,
                        "selected_factor": selected["radius_factor"],
                        "delta_loss": selected["delta_loss"],
                    }
                }
            ),
            flush=True,
        )
        if not accepted:
            stop_reason = "no-strict-hard-descent"
            break

        accepted_count += 1
        current_q = np.asarray(selected["q"], dtype=np.float64)
        current_process = np.asarray(selected["process"], dtype=np.float64)
        current_loss = float(selected["loss"])
        current_result = selected_result
        accepted_trajectory.append(
            {
                "accepted_update": accepted_count,
                "q": current_q.copy(),
                "process": current_process.copy(),
                "loss": current_loss,
                "fired_count": selected["fired_count"],
                "blocked_count": selected["blocked_count"],
                "resolved_count": selected["resolved_count"],
                "radius_factor": selected["radius_factor"],
            }
        )

    if stop_reason is None:
        stop_reason = "accepted-update-cap"
    _validate_accepted_losses([row["loss"] for row in accepted_trajectory])
    status = _quantitative_status(accepted_count, initial_loss, current_loss)
    improvement_fraction = (initial_loss - current_loss) / initial_loss
    gradient_runtime_summary = _gradient_runtime_summary(gradient_seconds)

    colors = build_orientation_bank(
        int(problem["config"].num_orientations), seed=1
    ).ipf_z_colors
    _save_loss_figure(figures / "event_time_poc_loss.png", accepted_trajectory)
    _save_morphology_figure(
        figures / "event_time_poc_morphology.png",
        problem,
        (
            ("Initial", CENTER_PROCESS, initial),
            ("Best", current_process, current_result),
            ("Target", TARGET_PROCESS, target),
        ),
        colors,
    )

    summary = {
        "task": "Stage V2-3A repeated event-time gradient hard-forward POC",
        "complete": True,
        "software_valid": True,
        "configuration": {
            "grid_shape_zyx": shape,
            "spacing_xyz_um": spacing_um,
            "n_steps": int(n_steps),
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "bank_sha256": problem["bank_sha256"],
            "center_process": CENTER_PROCESS,
            "target_process": TARGET_PROCESS,
            "step_epsilon_q": FULL_FD_EPS_Q,
            "step_factors": STEP_FACTORS,
            "maximum_accepted_updates": MAX_ACCEPTED_UPDATES,
            "hard_capacity": HARD_CAPACITY,
            "opportunity_capacity": OPPORTUNITY_CAPACITY,
            "remat_chunk_steps": REMAT_CHUNK_STEPS,
            "pf_integrator": "custom_vjp",
        },
        "target": {
            "track_solid_roi_cell_count": target_mask_count,
            **_hard_counts(target),
        },
        "initial": {
            "q": (0.0, 0.0),
            "process": CENTER_PROCESS,
            "loss": initial_loss,
            **initial_counts,
        },
        "accepted_trajectory": accepted_trajectory,
        "accepted_update_count": accepted_count,
        "accepted_radius_factors": [
            row["radius_factor"] for row in accepted_trajectory[1:]
        ],
        "final": {
            "q": current_q,
            "process": current_process,
            "loss": current_loss,
            **_hard_counts(current_result),
        },
        "best": {
            "accepted_update": accepted_count,
            "q": current_q,
            "process": current_process,
            "loss": current_loss,
        },
        "initial_to_best_improvement_fraction": improvement_fraction,
        "initial_to_best_improvement_percent": 100.0 * improvement_fraction,
        "stop_reason": stop_reason,
        "quantitative_status": status,
        "morphology_review_required": True,
        "scientific_status": "pending-morphology-review",
        "history_row_count": len(history),
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "time_only_compile_seconds": time_compile_seconds,
            "target_forward_seconds": target_seconds,
            "initial_forward_seconds": initial_seconds,
            "gradient_seconds": gradient_seconds,
            **gradient_runtime_summary,
            "hard_candidate_seconds": hard_candidate_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    _write_json(reports / "event_time_poc_summary.json", summary)
    print(json.dumps({"final_summary": _json_safe(summary)}, indent=2), flush=True)
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run repeated event-time gradients with pure-hard step selection."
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
