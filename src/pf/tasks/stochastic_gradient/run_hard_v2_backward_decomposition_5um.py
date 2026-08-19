"""Isolate hard-V2 event-time AD and audit finite-radius topology changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
    make_hard_v2_backward_forward,
)
from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    CENTER_PROCESS,
    COSINE_GATE,
    FULL_FD_EPS_Q,
    GRADIENT_NORM_EPS,
    HARD_CAPACITY,
    MEAN_UNDERCOOLING_K,
    OPPORTUNITY_CAPACITY,
    POC_N_STEPS,
    PROPOSAL_RADIUS_Q,
    Q_OCC_MAX,
    SOLID_PHI_MIN,
    STD_UNDERCOOLING_K,
    TARGET_PROCESS,
    _backward_result_valid,
    _cosine,
    _eta_xz,
    _gradient_signs,
    _hard_result_valid,
    _json_safe,
    _masked_eta_loss,
    _prepare_output,
    _process_from_q,
    _run_compiled,
    _write_json,
)


def _load_comparison_report(path):
    source = Path(path).resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    if not report.get("complete") or not report.get("software_valid"):
        raise RuntimeError("comparison report is not a complete valid run")
    configuration = report["configuration"]
    expected = {
        "center_process": list(CENTER_PROCESS),
        "target_process": list(TARGET_PROCESS),
        "full_fd_epsilon_q": FULL_FD_EPS_Q,
    }
    for key, value in expected.items():
        if configuration.get(key) != value:
            raise RuntimeError(
                f"comparison report {key} mismatch: "
                f"{configuration.get(key)!r} != {value!r}"
            )
    return source, report


def _gradient_record(name, gradient, *, sensitivity):
    values = np.asarray(gradient, dtype=np.float64)
    return {
        "name": name,
        "sensitivity": sensitivity,
        "gradient": values,
        "gradient_norm": float(np.linalg.norm(values)),
        "gradient_signs": _gradient_signs(values),
    }


def _event_topology_record(center, perturbed):
    center_fired = np.asarray(center["state"].fired, dtype=bool)
    perturbed_fired = np.asarray(perturbed["state"].fired, dtype=bool)
    center_blocked = np.asarray(center["blocked"], dtype=bool)
    perturbed_blocked = np.asarray(perturbed["blocked"], dtype=bool)
    common_ids = np.flatnonzero(center_fired & perturbed_fired)

    median_shift = None
    rank_change_count = 0
    if common_ids.size:
        center_time = (
            np.asarray(center["resolution_step"], dtype=np.float64)
            + np.asarray(center["resolution_fraction"], dtype=np.float64)
        )
        perturbed_time = (
            np.asarray(perturbed["resolution_step"], dtype=np.float64)
            + np.asarray(perturbed["resolution_fraction"], dtype=np.float64)
        )
        common_shifts = perturbed_time[common_ids] - center_time[common_ids]
        if not np.all(np.isfinite(common_shifts)):
            raise RuntimeError("common fired event time shift is non-finite")
        median_shift = float(np.median(common_shifts))

        center_order = common_ids[
            np.lexsort((common_ids, center_time[common_ids]))
        ]
        perturbed_order = common_ids[
            np.lexsort((common_ids, perturbed_time[common_ids]))
        ]
        center_rank = np.empty(center_fired.shape[0], dtype=np.int64)
        perturbed_rank = np.empty(center_fired.shape[0], dtype=np.int64)
        center_rank[center_order] = np.arange(common_ids.size)
        perturbed_rank[perturbed_order] = np.arange(common_ids.size)
        rank_change_count = int(
            np.count_nonzero(
                center_rank[common_ids] != perturbed_rank[common_ids]
            )
        )

    fired_difference = int(np.count_nonzero(center_fired ^ perturbed_fired))
    blocked_difference = int(
        np.count_nonzero(center_blocked ^ perturbed_blocked)
    )
    return {
        "fired_count": int(np.count_nonzero(perturbed_fired)),
        "blocked_count": int(np.count_nonzero(perturbed_blocked)),
        "fired_id_symmetric_difference_count": fired_difference,
        "blocked_id_symmetric_difference_count": blocked_difference,
        "common_fired_count": int(common_ids.size),
        "common_fired_median_signed_event_time_shift_steps": median_shift,
        "common_fired_rank_change_count": rank_change_count,
        "identity_changed": bool(fired_difference or blocked_difference),
    }


def _select_verdict(
    *, delta_loss_full, cosine_time_vs_full, delta_loss_time, topology_changed
):
    if not np.isfinite(delta_loss_full):
        raise RuntimeError("full-hard proposal loss change is non-finite")
    if delta_loss_full >= 0.0:
        return "full-FD-reference-invalid"
    time_pass = bool(
        cosine_time_vs_full is not None
        and cosine_time_vs_full >= COSINE_GATE
        and delta_loss_time < 0.0
    )
    if time_pass:
        return "event-time-only"
    if topology_changed:
        return "topology-correction-needed"
    raise RuntimeError(
        "time-only failed but no finite-radius event identity change was found"
    )


def _write_markdown(path, report):
    gradients = report["gradients"]
    comparison = report["comparison"]
    proposals = report["proposals"]
    topology = report["topology_audit"]
    lines = [
        "# Hard V2 backward decomposition",
        "",
        "| Component | Gradient | Norm | Signs |",
        "|---|---:|---:|---:|",
    ]
    for key in ("time_only", "fire_st", "fire_local_fd", "full_hard_fd"):
        record = gradients[key]
        lines.append(
            f"| {key} | `{record['gradient']}` | "
            f"{record['gradient_norm']:.9g} | `{record['gradient_signs']}` |"
        )
    lines.extend(
        [
            "",
            f"Cosine(time-only, full-hard FD): "
            f"**{comparison['cosine_time_vs_full_hard_fd']}**",
            "",
            "| Proposal | Loss | Delta L |",
            "|---|---:|---:|",
            (
                f"| time-only | {proposals['time_only']['loss']:.9g} | "
                f"{proposals['time_only']['delta_loss']:.9g} |"
            ),
            (
                f"| full-hard FD | "
                f"{proposals['full_hard_fd']['loss']:.9g} | "
                f"{proposals['full_hard_fd']['delta_loss']:.9g} |"
            ),
            "",
            "| Point | Fired | Blocked | Fired ID diff | Blocked ID diff | "
            "Median event-time shift |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("qP_plus", "qP_minus", "qv_plus", "qv_minus"):
        record = topology["points"][key]
        lines.append(
            f"| {key} | {record['fired_count']} | "
            f"{record['blocked_count']} | "
            f"{record['fired_id_symmetric_difference_count']} | "
            f"{record['blocked_id_symmetric_difference_count']} | "
            f"{record['common_fired_median_signed_event_time_shift_steps']} |"
        )
    lines.extend(
        [
            "",
            f"Final verdict: **{report['decision']['verdict']}**",
            "",
        ]
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run(output_dir, tesr_path, comparison_report, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports = _prepare_output(output_dir)
    source_path, previous = _load_comparison_report(comparison_report)
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    if previous["configuration"].get("bank_sha256") != problem["bank_sha256"]:
        raise RuntimeError("comparison report candidate bank does not match")
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"decomposition requires 5 um spacing, got {spacing_um}")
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
    center_device, center_seconds = _run_compiled(
        hard_compiled, jnp.asarray(CENTER_PROCESS, dtype=jnp.float32)
    )
    target = jax.device_get(target_device)
    center = jax.device_get(center_device)
    if not _hard_result_valid(target) or not _hard_result_valid(center):
        raise RuntimeError("target or center pure-hard forward failed software gates")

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
    center_loss = float(
        np.asarray(
            _masked_eta_loss(
                center["eta"], target_eta_device, target_mask_device, shape
            )
        )
    )

    time_forward = make_hard_v2_backward_forward(
        problem,
        n_steps=n_steps,
        capacity=OPPORTUNITY_CAPACITY,
        backward_kind="time_only",
        q_occ_max=Q_OCC_MAX,
        remat_chunk_steps=236,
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
            "guard_only_opportunity_count": result[
                "guard_only_opportunity_count"
            ],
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
    time_result, time_seconds = _run_compiled(time_compiled, center_q)
    ((time_loss_device, time_auxiliary_device), time_gradient_device) = time_result
    time_loss, time_auxiliary, time_gradient = jax.device_get(
        (time_loss_device, time_auxiliary_device, time_gradient_device)
    )
    time_gradient = np.asarray(time_gradient, dtype=np.float64)
    if not _backward_result_valid(time_auxiliary):
        raise RuntimeError("time-only backward failed software gates")

    parity = {
        "eta_matches_pure_hard": bool(
            np.allclose(
                np.asarray(time_auxiliary["eta"]),
                np.asarray(center["eta"]),
                rtol=1.0e-6,
                atol=1.0e-7,
            )
        ),
        "loss_matches_pure_hard": bool(
            np.isclose(float(time_loss), center_loss, rtol=1.0e-6, atol=1.0e-8)
        ),
        "resolved_matches_pure_hard": bool(
            np.array_equal(
                np.asarray(time_auxiliary["resolved"]),
                np.asarray(center["state"].resolved),
            )
        ),
        "fired_matches_pure_hard": bool(
            np.array_equal(
                np.asarray(time_auxiliary["fired"]),
                np.asarray(center["state"].fired),
            )
        ),
        "blocked_matches_pure_hard": bool(
            np.array_equal(
                np.asarray(time_auxiliary["blocked"]),
                np.asarray(center["blocked"]),
            )
        ),
    }
    if not all(parity.values()):
        raise RuntimeError(f"time-only exact-primal parity failed: {parity}")

    previous_center_loss = float(previous["center_primal"]["loss"])
    if not np.isclose(center_loss, previous_center_loss, rtol=1.0e-6, atol=1.0e-8):
        raise RuntimeError("center loss does not match V2-2A")
    st_gradient = np.asarray(
        previous["gradients"]["st"]["gradient"], dtype=np.float64
    )
    local_fd_gradient = np.asarray(
        previous["gradients"]["local_fd"]["gradient"], dtype=np.float64
    )
    full_fd_gradient = np.asarray(
        previous["gradients"]["full_hard_fd"]["gradient"], dtype=np.float64
    )
    fire_st_gradient = st_gradient - time_gradient
    fire_local_fd_gradient = local_fd_gradient - time_gradient
    cosine_time_full = _cosine(time_gradient, full_fd_gradient)

    def evaluate_hard_q(label, q, *, topology=False):
        q_array = np.asarray(q, dtype=np.float64)
        process = np.asarray(
            _process_from_q(jnp.asarray(q_array, dtype=jnp.float32)),
            dtype=np.float64,
        )
        result_device, elapsed = _run_compiled(
            hard_compiled, jnp.asarray(process, dtype=jnp.float32)
        )
        result = jax.device_get(result_device)
        if not _hard_result_valid(result):
            raise RuntimeError(f"pure-hard point {label} failed software gates")
        loss = float(
            np.asarray(
                _masked_eta_loss(
                    result["eta"],
                    target_eta_device,
                    target_mask_device,
                    shape,
                )
            )
        )
        record = {
            "q": q_array,
            "process": process,
            "loss": loss,
            "run_seconds": elapsed,
        }
        if topology:
            record.update(_event_topology_record(center, result))
        print(json.dumps({"hard_point": label, **_json_safe(record)}), flush=True)
        return record

    topology_points = {
        "qP_plus": evaluate_hard_q(
            "qP_plus", (FULL_FD_EPS_Q, 0.0), topology=True
        ),
        "qP_minus": evaluate_hard_q(
            "qP_minus", (-FULL_FD_EPS_Q, 0.0), topology=True
        ),
        "qv_plus": evaluate_hard_q(
            "qv_plus", (0.0, FULL_FD_EPS_Q), topology=True
        ),
        "qv_minus": evaluate_hard_q(
            "qv_minus", (0.0, -FULL_FD_EPS_Q), topology=True
        ),
    }
    topology_by_coordinate = {
        "qP": bool(
            topology_points["qP_plus"]["identity_changed"]
            or topology_points["qP_minus"]["identity_changed"]
        ),
        "qv": bool(
            topology_points["qv_plus"]["identity_changed"]
            or topology_points["qv_minus"]["identity_changed"]
        ),
    }
    topology_changed = bool(any(topology_by_coordinate.values()))

    def proposal(name, gradient):
        values = np.asarray(gradient, dtype=np.float64)
        norm = float(np.linalg.norm(values))
        if not np.all(np.isfinite(values)) or norm <= GRADIENT_NORM_EPS:
            raise RuntimeError(f"{name} gradient is not a finite nonzero vector")
        direction = -values / norm
        q = PROPOSAL_RADIUS_Q * direction
        point = evaluate_hard_q(f"{name}_proposal", q)
        return {
            "direction": direction,
            "radius_q": PROPOSAL_RADIUS_Q,
            "q": q,
            "process": point["process"],
            "loss": point["loss"],
            "delta_loss": point["loss"] - center_loss,
            "run_seconds": point["run_seconds"],
        }

    proposals = {
        "time_only": proposal("time_only", time_gradient),
        "full_hard_fd": proposal("full_hard_fd", full_fd_gradient),
    }
    verdict = _select_verdict(
        delta_loss_full=proposals["full_hard_fd"]["delta_loss"],
        cosine_time_vs_full=cosine_time_full,
        delta_loss_time=proposals["time_only"]["delta_loss"],
        topology_changed=topology_changed,
    )

    gradients = {
        "time_only": {
            **_gradient_record(
                "time_only",
                time_gradient,
                sensitivity="continuous exact event-time AD only",
            ),
            "loss": float(time_loss),
            "fired_count": int(np.count_nonzero(time_auxiliary["fired"])),
            "blocked_count": int(np.count_nonzero(time_auxiliary["blocked"])),
            "resolved_count": int(np.count_nonzero(time_auxiliary["resolved"])),
            "exact_opportunity_count": int(
                np.asarray(time_auxiliary["exact_opportunity_count"])
            ),
            "guard_only_opportunity_count": int(
                np.asarray(time_auxiliary["guard_only_opportunity_count"])
            ),
            "maximum_opportunities": int(
                np.asarray(time_auxiliary["maximum_opportunities"])
            ),
            "run_seconds": time_seconds,
        },
        "fire_st": _gradient_record(
            "fire_st",
            fire_st_gradient,
            sensitivity="g_ST - g_time",
        ),
        "fire_local_fd": _gradient_record(
            "fire_local_fd",
            fire_local_fd_gradient,
            sensitivity="g_localFD - g_time",
        ),
        "st": _gradient_record(
            "st",
            st_gradient,
            sensitivity="loaded V2-2A total gradient",
        ),
        "local_fd": _gradient_record(
            "local_fd",
            local_fd_gradient,
            sensitivity="loaded V2-2A total gradient",
        ),
        "full_hard_fd": _gradient_record(
            "full_hard_fd",
            full_fd_gradient,
            sensitivity="loaded V2-2A centered full-hard finite difference",
        ),
    }
    report = {
        "task": "Stage V2-2B event-time gradient and hard-topology audit",
        "complete": True,
        "software_valid": True,
        "configuration": {
            "grid_shape_zyx": shape,
            "spacing_xyz_um": spacing_um,
            "n_steps": int(n_steps),
            "mean_undercooling_K": MEAN_UNDERCOOLING_K,
            "std_undercooling_K": STD_UNDERCOOLING_K,
            "q_occ_max": Q_OCC_MAX,
            "center_process": CENTER_PROCESS,
            "target_process": TARGET_PROCESS,
            "full_fd_epsilon_q": FULL_FD_EPS_Q,
            "proposal_radius_q": PROPOSAL_RADIUS_Q,
        },
        "comparison_report": source_path,
        "target": {"track_solid_roi_cell_count": target_mask_count},
        "center_primal": {
            "loss": center_loss,
            "fired_count": int(np.count_nonzero(center["state"].fired)),
            "blocked_count": int(np.count_nonzero(center["blocked"])),
            "resolved_count": int(np.count_nonzero(center["state"].resolved)),
            "time_only_parity": parity,
        },
        "gradients": gradients,
        "comparison": {
            "cosine_time_vs_full_hard_fd": cosine_time_full,
            "cosine_gate": COSINE_GATE,
        },
        "proposals": proposals,
        "topology_audit": {
            "points": topology_points,
            "identity_change_by_coordinate": topology_by_coordinate,
            "topology_changed": topology_changed,
        },
        "decision": {"verdict": verdict},
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "time_only_compile_seconds": time_compile_seconds,
            "target_forward_seconds": target_seconds,
            "center_forward_seconds": center_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    json_path = reports / "backward_decomposition.json"
    markdown_path = reports / "backward_decomposition.md"
    _write_json(json_path, report)
    safe_report = _json_safe(report)
    _write_markdown(markdown_path, safe_report)
    print(json.dumps({"final_report": safe_report}, indent=2), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Decompose hard-V2 event-time and fire gradients at 5 um."
    )
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--comparison-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.comparison_report,
        arguments.n_steps,
    )


if __name__ == "__main__":
    main()
