"""Compare ST and local-FD hard-event backward rules at 5 um."""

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
CENTER_PROCESS = (250.0, 500.0)
TARGET_PROCESS = (310.0, 700.0)
MEAN_UNDERCOOLING_K = 8.0
STD_UNDERCOOLING_K = 4.0
Q_OCC_MAX = 0.1
SOLID_PHI_MIN = 0.99
HARD_CAPACITY = 5
OPPORTUNITY_CAPACITY = 7
FULL_FD_EPS_Q = 0.00625
PROPOSAL_RADIUS_Q = 0.0015625
GRADIENT_NORM_EPS = 1.0e-12
COSINE_GATE = 0.80
POC_N_STEPS = 14167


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
    Path(path).write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    return output, reports


def _process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("probe q must have shape (2,)")
    return jnp.stack(
        (
            jnp.asarray(CENTER_PROCESS[0], dtype=values.dtype)
            * jnp.exp(values[0]),
            jnp.asarray(CENTER_PROCESS[1], dtype=values.dtype)
            * jnp.exp(values[1]),
        )
    )


def _eta_xz(eta, shape):
    nz, ny, nx = shape
    values = jnp.asarray(eta)
    return values.reshape((nz, ny, nx, values.shape[-1]))[:, ny // 2, :, :]


def _masked_eta_loss(eta, target_eta_xz, target_mask_xz, shape):
    eta_xz = _eta_xz(eta, shape)
    target = jax.lax.stop_gradient(jnp.asarray(target_eta_xz, eta_xz.dtype))
    mask = jax.lax.stop_gradient(
        jnp.asarray(target_mask_xz, dtype=eta_xz.dtype)
    )
    squared = (eta_xz - target) ** 2
    denominator = jnp.sum(mask) * eta_xz.shape[-1]
    return jnp.sum(squared * mask[..., None]) / denominator


def _hard_result_valid(result):
    return bool(
        np.asarray(result["finite"])
        and int(np.asarray(result["overflow_count"])) == 0
        and int(np.asarray(result["invalid_time_count"])) == 0
        and int(np.asarray(result["ordering_error_count"])) == 0
    )


def _backward_result_valid(auxiliary):
    return bool(
        np.asarray(auxiliary["finite"])
        and int(np.asarray(auxiliary["overflow_count"])) == 0
        and int(np.asarray(auxiliary["invalid_time_count"])) == 0
        and int(np.asarray(auxiliary["ordering_error_count"])) == 0
    )


def _cosine(left, right):
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denominator) or denominator <= GRADIENT_NORM_EPS:
        return None
    value = float(np.dot(a, b) / denominator)
    return value if np.isfinite(value) else None


def _gradient_signs(gradient):
    return [int(value) for value in np.sign(np.asarray(gradient)).tolist()]


def _run_compiled(compiled, argument):
    started = time.perf_counter()
    result = compiled(argument)
    leaves = jax.tree_util.tree_leaves(result)
    if leaves:
        leaves[0].block_until_ready()
    return result, time.perf_counter() - started


def _gradient_record(name, compiled, center_q):
    result, run_seconds = _run_compiled(compiled, center_q)
    ((loss_device, auxiliary_device), gradient_device) = result
    loss, auxiliary, gradient = jax.device_get(
        (loss_device, auxiliary_device, gradient_device)
    )
    gradient = np.asarray(gradient, dtype=np.float64)
    record = {
        "name": name,
        "sensitivity": "event-time AD + fire-decision sensitivity",
        "loss": float(np.asarray(loss)),
        "gradient": gradient,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "gradient_signs": _gradient_signs(gradient),
        "fired_count": int(np.count_nonzero(auxiliary["fired"])),
        "blocked_count": int(np.count_nonzero(auxiliary["blocked"])),
        "resolved_count": int(np.count_nonzero(auxiliary["resolved"])),
        "exact_opportunity_count": int(
            np.asarray(auxiliary["exact_opportunity_count"])
        ),
        "guard_only_opportunity_count": int(
            np.asarray(auxiliary["guard_only_opportunity_count"])
        ),
        "maximum_opportunities": int(
            np.asarray(auxiliary["maximum_opportunities"])
        ),
        "finite": bool(np.asarray(auxiliary["finite"])),
        "overflow_count": int(np.asarray(auxiliary["overflow_count"])),
        "invalid_time_count": int(
            np.asarray(auxiliary["invalid_time_count"])
        ),
        "ordering_error_count": int(
            np.asarray(auxiliary["ordering_error_count"])
        ),
        "run_seconds": run_seconds,
    }
    print(json.dumps({"gradient_complete": _json_safe(record)}), flush=True)
    return record, auxiliary


def _write_markdown(path, report):
    st = report["gradients"]["st"]
    local_fd = report["gradients"]["local_fd"]
    full_fd = report["gradients"]["full_hard_fd"]
    comparison = report["comparison"]
    proposals = report["proposals"]
    lines = [
        "# Hard V2 backward comparison",
        "",
        "Both differentiable gradients include ordinary continuous event-time "
        "AD plus the selected fire-decision sensitivity.",
        "",
        "| Method | Gradient | Norm | Cosine vs full FD | Hard proposal ΔL |",
        "|---|---:|---:|---:|---:|",
        (
            f"| ST | `{st['gradient']}` | {st['gradient_norm']:.9g} | "
            f"{comparison['cosine_st_vs_full_hard_fd']!s} | "
            f"{proposals['st']['delta_loss']:.9g} |"
        ),
        (
            f"| local-FD | `{local_fd['gradient']}` | "
            f"{local_fd['gradient_norm']:.9g} | "
            f"{comparison['cosine_local_fd_vs_full_hard_fd']!s} | "
            f"{proposals['local_fd']['delta_loss']:.9g} |"
        ),
        (
            f"| full hard FD | `{full_fd['gradient']}` | "
            f"{full_fd['gradient_norm']:.9g} | 1.0 | — |"
        ),
        "",
        f"Final selection: **{report['decision']['selection']}**",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run(output_dir, tesr_path, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports = _prepare_output(output_dir)
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"backward probe requires 5 um spacing, got {spacing_um}")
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
    print(
        json.dumps(
            {
                "hard_reference": {
                    "center_loss": center_loss,
                    "target_roi_cells": target_mask_count,
                    "center_fired": int(np.count_nonzero(center["state"].fired)),
                    "target_fired": int(np.count_nonzero(target["state"].fired)),
                }
            }
        ),
        flush=True,
    )

    center_q = jnp.zeros((2,), dtype=jnp.float32)
    compiled_gradients = {}
    compile_seconds = {}
    for name in ("st", "local_fd"):
        backward_forward = make_hard_v2_backward_forward(
            problem,
            n_steps=n_steps,
            capacity=OPPORTUNITY_CAPACITY,
            backward_kind=name,
            q_occ_max=Q_OCC_MAX,
            remat_chunk_steps=236,
        )

        def objective(q, forward=backward_forward):
            result = forward(_process_from_q(q), parameters)
            loss = _masked_eta_loss(
                result["eta"], target_eta_device, target_mask_device, shape
            )
            auxiliary = {
                "eta": result["eta"],
                "resolved": result["state"].resolved,
                "fired": result["state"].fired,
                "blocked": result["blocked"],
                "exact_opportunity_count": result[
                    "exact_opportunity_count"
                ],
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

        compile_started = time.perf_counter()
        compiled_gradients[name] = jax.jit(
            jax.value_and_grad(objective, has_aux=True)
        ).lower(center_q).compile()
        compile_seconds[name] = time.perf_counter() - compile_started
        print(
            json.dumps(
                {"gradient_compiled": name, "seconds": compile_seconds[name]}
            ),
            flush=True,
        )

    gradient_records = {}
    gradient_auxiliary = {}
    for name in ("st", "local_fd"):
        record, auxiliary = _gradient_record(
            name, compiled_gradients[name], center_q
        )
        gradient_records[name] = record
        gradient_auxiliary[name] = auxiliary

    parity = {}
    for name in ("st", "local_fd"):
        auxiliary = gradient_auxiliary[name]
        parity[name] = {
            "eta_matches_pure_hard": bool(
                np.allclose(
                    np.asarray(auxiliary["eta"]),
                    np.asarray(center["eta"]),
                    rtol=1.0e-6,
                    atol=1.0e-7,
                )
            ),
            "loss_matches_pure_hard": bool(
                np.isclose(
                    gradient_records[name]["loss"],
                    center_loss,
                    rtol=1.0e-6,
                    atol=1.0e-8,
                )
            ),
            "resolved_matches_pure_hard": bool(
                np.array_equal(
                    np.asarray(auxiliary["resolved"]),
                    np.asarray(center["state"].resolved),
                )
            ),
            "fired_matches_pure_hard": bool(
                np.array_equal(
                    np.asarray(auxiliary["fired"]),
                    np.asarray(center["state"].fired),
                )
            ),
            "blocked_matches_pure_hard": bool(
                np.array_equal(
                    np.asarray(auxiliary["blocked"]),
                    np.asarray(center["blocked"]),
                )
            ),
        }
        parity[name]["passed"] = bool(
            all(parity[name].values())
            and _backward_result_valid(auxiliary)
        )
    if not all(parity[name]["passed"] for name in parity):
        raise RuntimeError(f"center exact-primal parity failed: {parity}")

    hard_points = {}

    def evaluate_hard_q(label, q):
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
            "fired_count": int(np.count_nonzero(result["state"].fired)),
            "blocked_count": int(np.count_nonzero(result["blocked"])),
            "run_seconds": elapsed,
        }
        hard_points[label] = record
        print(json.dumps({"hard_point": label, **_json_safe(record)}), flush=True)
        return record

    eps = FULL_FD_EPS_Q
    p_plus = evaluate_hard_q("qP_plus", (eps, 0.0))
    p_minus = evaluate_hard_q("qP_minus", (-eps, 0.0))
    v_plus = evaluate_hard_q("qv_plus", (0.0, eps))
    v_minus = evaluate_hard_q("qv_minus", (0.0, -eps))
    full_fd_gradient = np.asarray(
        (
            (p_plus["loss"] - p_minus["loss"]) / (2.0 * eps),
            (v_plus["loss"] - v_minus["loss"]) / (2.0 * eps),
        ),
        dtype=np.float64,
    )
    full_fd_record = {
        "sensitivity": "full hard objective centered finite difference",
        "epsilon_q": eps,
        "gradient": full_fd_gradient,
        "gradient_norm": float(np.linalg.norm(full_fd_gradient)),
        "gradient_signs": _gradient_signs(full_fd_gradient),
        "points": hard_points,
    }

    proposals = {}
    for name in ("st", "local_fd"):
        gradient = np.asarray(gradient_records[name]["gradient"], dtype=np.float64)
        norm = float(np.linalg.norm(gradient))
        if not np.all(np.isfinite(gradient)) or norm <= GRADIENT_NORM_EPS:
            proposals[name] = {
                "evaluated": False,
                "q": None,
                "loss": None,
                "delta_loss": None,
            }
            continue
        direction = -gradient / norm
        proposal_q = PROPOSAL_RADIUS_Q * direction
        point = evaluate_hard_q(f"{name}_proposal", proposal_q)
        proposals[name] = {
            "evaluated": True,
            "direction": direction,
            "radius_q": PROPOSAL_RADIUS_Q,
            "q": proposal_q,
            "process": point["process"],
            "loss": point["loss"],
            "delta_loss": point["loss"] - center_loss,
            "fired_count": point["fired_count"],
            "blocked_count": point["blocked_count"],
        }

    comparison = {
        "cosine_st_vs_full_hard_fd": _cosine(
            gradient_records["st"]["gradient"], full_fd_gradient
        ),
        "cosine_local_fd_vs_full_hard_fd": _cosine(
            gradient_records["local_fd"]["gradient"], full_fd_gradient
        ),
        "cosine_st_vs_local_fd": _cosine(
            gradient_records["st"]["gradient"],
            gradient_records["local_fd"]["gradient"],
        ),
    }

    method_pass = {}
    for name, cosine_key in (
        ("st", "cosine_st_vs_full_hard_fd"),
        ("local_fd", "cosine_local_fd_vs_full_hard_fd"),
    ):
        cosine = comparison[cosine_key]
        proposal = proposals[name]
        method_pass[name] = bool(
            np.isfinite(gradient_records[name]["gradient_norm"])
            and gradient_records[name]["gradient_norm"] > GRADIENT_NORM_EPS
            and cosine is not None
            and cosine >= COSINE_GATE
            and proposal["evaluated"]
            and proposal["delta_loss"] < 0.0
        )
    if method_pass["st"]:
        selection = "ST"
    elif method_pass["local_fd"]:
        selection = "local-FD"
    else:
        selection = "neither"

    report = {
        "task": "Stage V2-2A ST vs local-FD vs full-hard reference",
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
            "hard_capacity": HARD_CAPACITY,
            "opportunity_capacity": OPPORTUNITY_CAPACITY,
            "remat_chunk_steps": 236,
            "full_fd_epsilon_q": FULL_FD_EPS_Q,
            "proposal_radius_q": PROPOSAL_RADIUS_Q,
        },
        "sensitivity_architecture": {
            "event_time": (
                "ordinary AD through g0,g1 -> exact tau -> fractional PF"
            ),
            "fire_decision": (
                "ST or local-FD only on melt_peak,g0,g1,q_support -> hard fire"
            ),
            "exact_tau_stop_gradient": False,
            "guard_only_tau_anchor_stop_gradient": True,
            "reported_gradients_are_total": True,
        },
        "target": {
            "track_solid_roi_cell_count": target_mask_count,
            "fired_count": int(np.count_nonzero(target["state"].fired)),
            "blocked_count": int(np.count_nonzero(target["blocked"])),
        },
        "center_primal": {
            "loss": center_loss,
            "fired_count": int(np.count_nonzero(center["state"].fired)),
            "blocked_count": int(np.count_nonzero(center["blocked"])),
            "resolved_count": int(np.count_nonzero(center["state"].resolved)),
            "parity": parity,
        },
        "gradients": {
            "st": gradient_records["st"],
            "local_fd": gradient_records["local_fd"],
            "full_hard_fd": full_fd_record,
        },
        "comparison": comparison,
        "proposals": proposals,
        "decision": {
            "cosine_gate": COSINE_GATE,
            "st_pass": method_pass["st"],
            "local_fd_pass": method_pass["local_fd"],
            "selection": selection,
            "st_priority_when_both_pass": True,
        },
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "target_forward_seconds": target_seconds,
            "center_forward_seconds": center_seconds,
            "gradient_compile_seconds": compile_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    json_path = reports / "backward_comparison.json"
    markdown_path = reports / "backward_comparison.md"
    _write_json(json_path, report)
    _write_markdown(markdown_path, _json_safe(report))
    print(json.dumps({"final_report": _json_safe(report)}, indent=2), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Compare hard-V2 ST and local-FD backward rules at 5 um."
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
