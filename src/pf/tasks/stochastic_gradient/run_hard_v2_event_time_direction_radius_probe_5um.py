"""Probe the pure-hard loss along the frozen event-time direction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    CENTER_PROCESS,
    FULL_FD_EPS_Q,
    GRADIENT_NORM_EPS,
    HARD_CAPACITY,
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    Q_OCC_MAX,
    SOLID_PHI_MIN,
    STD_UNDERCOOLING_K,
    TARGET_PROCESS,
    _eta_xz,
    _hard_result_valid,
    _json_safe,
    _masked_eta_loss,
    _prepare_output,
    _process_from_q,
    _run_compiled,
    _write_json,
)


PROFILE_FACTORS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
NONZERO_FACTORS = tuple(factor for factor in PROFILE_FACTORS if factor != 0.0)
CONSISTENCY_RTOL = 1.0e-5
CONSISTENCY_ATOL = 1.0e-8
CSV_FIELDS = (
    "radius_factor",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "loss",
    "delta_loss",
    "absolute_delta_loss",
    "fired_count",
    "blocked_count",
    "fired_id_symmetric_difference_count",
    "blocked_id_symmetric_difference_count",
)


def _load_decomposition_report(path):
    source = Path(path).resolve()
    report = json.loads(source.read_text(encoding="utf-8"))
    if not report.get("complete") or not report.get("software_valid"):
        raise RuntimeError("decomposition report is not a complete valid run")
    configuration = report["configuration"]
    expected = {
        "center_process": list(CENTER_PROCESS),
        "target_process": list(TARGET_PROCESS),
        "full_fd_epsilon_q": FULL_FD_EPS_Q,
    }
    for key, value in expected.items():
        if configuration.get(key) != value:
            raise RuntimeError(
                f"decomposition report {key} mismatch: "
                f"{configuration.get(key)!r} != {value!r}"
            )
    gradient = np.asarray(
        report["gradients"]["time_only"]["gradient"], dtype=np.float64
    )
    if gradient.shape != (2,) or not np.all(np.isfinite(gradient)):
        raise RuntimeError("saved event-time gradient must be a finite 2-vector")
    return source, report, gradient


def _saved_bank_sha(report):
    bank_sha = report["configuration"].get("bank_sha256")
    if bank_sha is not None:
        return bank_sha
    comparison_path = Path(report["comparison_report"])
    if not comparison_path.is_file():
        raise RuntimeError("source comparison report is unavailable for bank check")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    bank_sha = comparison["configuration"].get("bank_sha256")
    if bank_sha is None:
        raise RuntimeError("source reports do not identify the candidate bank")
    return bank_sha


def _descent_direction(gradient):
    values = np.asarray(gradient, dtype=np.float64)
    norm = float(np.linalg.norm(values))
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("event-time gradient must be a finite 2-vector")
    if norm <= GRADIENT_NORM_EPS:
        raise ValueError("event-time gradient must be nonzero")
    return -values / norm


def _q_for_factor(factor, direction, epsilon_q=FULL_FD_EPS_Q):
    values = np.asarray(direction, dtype=np.float64)
    if values.shape != (2,):
        raise ValueError("line direction must have shape (2,)")
    return float(factor) * float(epsilon_q) * values


def _identity_differences(center, perturbed):
    center_fired = np.asarray(center["state"].fired, dtype=bool)
    perturbed_fired = np.asarray(perturbed["state"].fired, dtype=bool)
    center_blocked = np.asarray(center["blocked"], dtype=bool)
    perturbed_blocked = np.asarray(perturbed["blocked"], dtype=bool)
    return {
        "fired_id_symmetric_difference_count": int(
            np.count_nonzero(center_fired ^ perturbed_fired)
        ),
        "blocked_id_symmetric_difference_count": int(
            np.count_nonzero(center_blocked ^ perturbed_blocked)
        ),
    }


def _row_identity_changed(row):
    return bool(
        row["fired_id_symmetric_difference_count"]
        or row["blocked_id_symmetric_difference_count"]
    )


def _row_summary(row):
    return {
        "radius_factor": row["radius_factor"],
        "delta_loss": row["delta_loss"],
        "absolute_delta_loss": row["absolute_delta_loss"],
        "event_identity_changed": _row_identity_changed(row),
        "fired_id_symmetric_difference_count": row[
            "fired_id_symmetric_difference_count"
        ],
        "blocked_id_symmetric_difference_count": row[
            "blocked_id_symmetric_difference_count"
        ],
    }


def _select_radius_verdict(rows):
    positive = sorted(
        (row for row in rows if row["radius_factor"] > 0.0),
        key=lambda row: row["radius_factor"],
    )
    negative = sorted(
        (row for row in rows if row["radius_factor"] < 0.0),
        key=lambda row: abs(row["radius_factor"]),
    )
    positive_descent = [row for row in positive if row["delta_loss"] < 0.0]
    negative_descent = [row for row in negative if row["delta_loss"] < 0.0]
    best_positive = min(positive, key=lambda row: row["delta_loss"])

    if positive_descent:
        first = positive_descent[0]
        best = min(positive_descent, key=lambda row: row["delta_loss"])
        verdict = "event-time-direction-usable"
    elif negative_descent:
        first = None
        best = min(negative_descent, key=lambda row: row["delta_loss"])
        verdict = "event-time-direction-wrong"
    else:
        first = None
        best = min(
            (row for row in rows if row["radius_factor"] != 0.0),
            key=lambda row: row["delta_loss"],
        )
        verdict = "finite-radius-barrier"

    return {
        "verdict": verdict,
        "strict_descent_definition": "delta_loss < 0",
        "positive_descent_count": len(positive_descent),
        "negative_descent_count": len(negative_descent),
        "first_positive_descent": (
            _row_summary(first) if first is not None else None
        ),
        "best_descent_or_tested_point": _row_summary(best),
        "best_tested_positive_point": _row_summary(best_positive),
        "numerical_noise_note": (
            "Verdict uses strict sign only; inspect absolute_delta_loss for "
            "near-zero changes."
        ),
    }


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in CSV_FIELDS})


def run(output_dir, tesr_path, decomposition_report, n_steps=POC_N_STEPS):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

    output, reports = _prepare_output(output_dir)
    source_path, source, time_gradient = _load_decomposition_report(
        decomposition_report
    )
    if int(source["configuration"]["n_steps"]) != int(n_steps):
        raise RuntimeError("radius probe n_steps must match decomposition report")
    started = time.perf_counter()
    problem = build_poc_problem(tesr_path)
    if _saved_bank_sha(source) != problem["bank_sha256"]:
        raise RuntimeError("decomposition report candidate bank does not match")
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    if spacing_um != (5.0, 5.0, 5.0):
        raise RuntimeError(f"radius probe requires 5 um spacing, got {spacing_um}")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    direction = _descent_direction(time_gradient)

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
    if not np.isclose(
        center_loss,
        float(source["center_primal"]["loss"]),
        rtol=CONSISTENCY_RTOL,
        atol=CONSISTENCY_ATOL,
    ):
        raise RuntimeError("center loss does not reproduce V2-2B")

    center_row = {
        "radius_factor": 0.0,
        "qP": 0.0,
        "qv": 0.0,
        "power_W": CENTER_PROCESS[0],
        "velocity_mm_per_s": CENTER_PROCESS[1],
        "loss": center_loss,
        "delta_loss": 0.0,
        "absolute_delta_loss": 0.0,
        "fired_count": int(np.count_nonzero(center["state"].fired)),
        "blocked_count": int(np.count_nonzero(center["blocked"])),
        "fired_id_symmetric_difference_count": 0,
        "blocked_id_symmetric_difference_count": 0,
        "run_seconds": center_seconds,
    }
    rows_by_factor = {0.0: center_row}

    for factor in NONZERO_FACTORS:
        q = _q_for_factor(factor, direction)
        process = np.asarray(
            _process_from_q(jnp.asarray(q, dtype=jnp.float32)),
            dtype=np.float64,
        )
        result_device, elapsed = _run_compiled(
            hard_compiled, jnp.asarray(process, dtype=jnp.float32)
        )
        result = jax.device_get(result_device)
        if not _hard_result_valid(result):
            raise RuntimeError(
                f"pure-hard radius factor {factor} failed software gates"
            )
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
        delta_loss = loss - center_loss
        row = {
            "radius_factor": factor,
            "qP": float(q[0]),
            "qv": float(q[1]),
            "power_W": float(process[0]),
            "velocity_mm_per_s": float(process[1]),
            "loss": loss,
            "delta_loss": delta_loss,
            "absolute_delta_loss": abs(delta_loss),
            "fired_count": int(np.count_nonzero(result["state"].fired)),
            "blocked_count": int(np.count_nonzero(result["blocked"])),
            **_identity_differences(center, result),
            "run_seconds": elapsed,
        }
        rows_by_factor[factor] = row
        print(json.dumps({"radius_point": _json_safe(row)}), flush=True)

    rows = [rows_by_factor[factor] for factor in PROFILE_FACTORS]
    quarter = rows_by_factor[0.25]
    source_quarter = source["proposals"]["time_only"]
    consistency = {
        "q_matches": bool(
            np.allclose(
                (quarter["qP"], quarter["qv"]),
                source_quarter["q"],
                rtol=CONSISTENCY_RTOL,
                atol=CONSISTENCY_ATOL,
            )
        ),
        "process_matches": bool(
            np.allclose(
                (quarter["power_W"], quarter["velocity_mm_per_s"]),
                source_quarter["process"],
                rtol=CONSISTENCY_RTOL,
                atol=CONSISTENCY_ATOL,
            )
        ),
        "delta_loss_matches": bool(
            np.isclose(
                quarter["delta_loss"],
                source_quarter["delta_loss"],
                rtol=CONSISTENCY_RTOL,
                atol=CONSISTENCY_ATOL,
            )
        ),
        "rtol": CONSISTENCY_RTOL,
        "atol": CONSISTENCY_ATOL,
    }
    consistency["passed"] = bool(
        consistency["q_matches"]
        and consistency["process_matches"]
        and consistency["delta_loss_matches"]
    )
    if not consistency["passed"]:
        raise RuntimeError(f"+0.25 proposal consistency failed: {consistency}")

    decision = _select_radius_verdict(rows)
    report = {
        "task": "Stage V2-2C event-time direction hard-loss radius probe",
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
            "epsilon_q": FULL_FD_EPS_Q,
            "profile_factors": PROFILE_FACTORS,
        },
        "decomposition_report": source_path,
        "saved_event_time_gradient": time_gradient,
        "descent_direction": direction,
        "target_track_solid_roi_cell_count": target_mask_count,
        "center_loss": center_loss,
        "quarter_radius_consistency": consistency,
        "profile": rows,
        "decision": decision,
        "timing": {
            "hard_compile_seconds": hard_compile_seconds,
            "target_forward_seconds": target_seconds,
            "center_forward_seconds": center_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "output_dir": output,
    }
    csv_path = reports / "event_time_direction_radius_probe.csv"
    json_path = reports / "event_time_direction_radius_probe.json"
    _write_csv(csv_path, rows)
    _write_json(json_path, report)
    print(json.dumps({"final_report": _json_safe(report)}, indent=2), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Probe pure-hard loss along the saved event-time direction."
    )
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--decomposition-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.decomposition_report,
        arguments.n_steps,
    )


if __name__ == "__main__":
    main()
