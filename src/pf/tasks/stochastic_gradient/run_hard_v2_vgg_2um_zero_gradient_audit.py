"""Audit the zero event-time VGG gradient at the native 2 um q0 point."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

BOOTSTRAP_RADIUS_Q = 0.0125
SHAPE_ZYX = (50, 100, 260)
INITIAL_PROCESS = (310.0, 700.0)
TARGET_PROCESS = (190.0, 300.0)
POC_N_STEPS = 14167
EXPECTED_Q0_VGG = 0.03055563196539879
Q0_VGG_RTOL = 1.0e-5
Q0_VGG_ATOL = 1.0e-8

DIRECTION_SPECS = (
    ("+P", (1.0, 0.0)),
    ("-P", (-1.0, 0.0)),
    ("+v", (0.0, 1.0)),
    ("-v", (0.0, -1.0)),
    ("+P,+v", (1.0, 1.0)),
    ("+P,-v", (1.0, -1.0)),
    ("-P,+v", (-1.0, 1.0)),
    ("-P,-v", (-1.0, -1.0)),
)

CANDIDATE_FIELDS = (
    "direction",
    "direction_index",
    "qP",
    "qv",
    "power_W",
    "velocity_mm_per_s",
    "vgg_loss",
    "delta_vgg_loss",
    "fired_count",
    "blocked_count",
    "melt_guard",
    "maximum_opportunities",
    "finite",
    "overflow_count",
    "invalid_time_count",
    "ordering_error_count",
    "software_valid",
)


def process_from_q(q):
    values = jnp.asarray(q)
    if values.shape != (2,):
        raise ValueError("q must have shape (2,)")
    return jnp.asarray(INITIAL_PROCESS, dtype=values.dtype) * jnp.exp(values)


def bootstrap_points(radius=BOOTSTRAP_RADIUS_Q):
    points = []
    for index, (name, raw) in enumerate(DIRECTION_SPECS):
        direction = np.asarray(raw, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        q = float(radius) * direction
        process = np.asarray(process_from_q(q), dtype=np.float64)
        points.append(
            {
                "direction": name,
                "direction_index": index,
                "direction_vector": direction,
                "q": q,
                "process": process,
            }
        )
    return points


def select_best_descending_candidate(rows, q0_loss):
    descending = [
        row
        for row in rows
        if row["software_valid"] and float(row["vgg_loss"]) < float(q0_loss)
    ]
    if not descending:
        return None
    return min(
        descending,
        key=lambda row: (float(row["vgg_loss"]), int(row["direction_index"])),
    )


def audit_verdict(terminal_nonzero, rows, q0_loss, bootstrap_gradient=None):
    if not terminal_nonzero:
        return "terminal-vgg-gradient-zero"
    selected = select_best_descending_candidate(rows, q0_loss)
    if selected is None:
        return "no-descending-bootstrap-candidate"
    gradient = np.asarray(bootstrap_gradient, dtype=np.float64)
    if gradient.shape != (2,) or not np.all(np.isfinite(gradient)):
        raise ValueError("bootstrap gradient must be one finite 2-vector")
    if np.any(gradient != 0.0):
        return "bootstrap-restores-event-time-gradient"
    return "bootstrap-gradient-zero"


def _vgg_loss_with_aux(boundaries):
    from src.pf.vgg_design import vgg_bridge

    return vgg_bridge.vgg_loss_with_aux(boundaries)


def terminal_vgg_loss(eta, shape, fixed_roi, bounding_box, beta=100.0):
    from src.pf.ss316l_design.roi_vgg_design import roi_soft_boundary
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        _eta_xz,
    )

    rendered = roi_soft_boundary(
        _eta_xz(eta, shape),
        jax.lax.stop_gradient(jnp.asarray(fixed_roi, dtype=jnp.float32)),
        bounding_box,
        beta=beta,
    )
    loss, _ = _vgg_loss_with_aux(rendered[None, ...])
    return loss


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


def _write_candidates(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in CANDIDATE_FIELDS})


def _candidate_row(point, record, q0_loss):
    return {
        "direction": point["direction"],
        "direction_index": int(point["direction_index"]),
        "qP": float(point["q"][0]),
        "qv": float(point["q"][1]),
        "power_W": float(record["process"][0]),
        "velocity_mm_per_s": float(record["process"][1]),
        "vgg_loss": float(record["vgg_loss"]),
        "delta_vgg_loss": float(record["vgg_loss"] - q0_loss),
        "fired_count": int(record["fired_count"]),
        "blocked_count": int(record["blocked_count"]),
        "melt_guard": float(record["melt_guard"]),
        "maximum_opportunities": int(record["maximum_opportunities"]),
        "finite": bool(record["software_valid"]),
        "overflow_count": int(record["overflow_count"]),
        "invalid_time_count": int(record["invalid_time_count"]),
        "ordering_error_count": int(record["ordering_error_count"]),
        "software_valid": bool(record["software_valid"]),
    }


def _prepare_output(output_dir):
    output = Path(output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    return output, reports


def run(output_dir, n_steps=POC_N_STEPS):
    from src.pf.gaussian_nucleation.hard_v2.backward_solver import (
        make_hard_v2_backward_forward,
    )
    from src.pf.gaussian_nucleation.hard_v2.solver import make_hard_v2_forward
    from src.pf.ss316l_design.roi_vgg_design import (
        configure_vgg_target,
        roi_bounding_box,
        roi_soft_boundary,
    )
    from src.pf.tasks.stochastic_gradient import (
        hard_v2_real_target_vgg_induction_long as long_run,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
        MEAN_UNDERCOOLING_K,
        Q_OCC_MAX,
        STD_UNDERCOOLING_K,
        _eta_xz,
        _hard_result_valid,
        _run_compiled,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
        REMAT_CHUNK_STEPS,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )
    from src.pf.vgg_design import vgg_bridge

    _, reports = _prepare_output(output_dir)
    csv_path = reports / "vgg_2um_bootstrap_candidates.csv"
    json_path = reports / "vgg_2um_zero_gradient_audit.json"
    _write_candidates(csv_path, [])
    started = time.perf_counter()

    problem = build_2um_problem()
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if shape != SHAPE_ZYX:
        raise RuntimeError(f"unexpected native 2 um shape {shape}")
    spacing_um = tuple(1000.0 * float(value) for value in problem["config"].spacing)
    if spacing_um != (2.0, 2.0, 2.0):
        raise RuntimeError(f"unexpected native 2 um spacing {spacing_um}")
    parameters = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    liquidus = float(problem["config"].nucleation.liquidus_temperature)
    boundary_mask = long_run.center_xz_artificial_boundary_mask(shape)

    hard_forward = make_hard_v2_forward(
        problem, n_steps=n_steps, capacity=long_run.CAPACITY, q_occ_max=Q_OCC_MAX
    )

    def fixed_hard_forward(process):
        return hard_forward(process, parameters)

    compile_started = time.perf_counter()
    hard_compiled = jax.jit(fixed_hard_forward).lower(
        jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    ).compile()
    hard_compile_seconds = time.perf_counter() - compile_started
    initial_device, initial_seconds = _run_compiled(
        hard_compiled, jnp.asarray(INITIAL_PROCESS, dtype=jnp.float32)
    )
    target_device, target_seconds = _run_compiled(
        hard_compiled, jnp.asarray(TARGET_PROCESS, dtype=jnp.float32)
    )
    initial, target = jax.device_get((initial_device, target_device))
    if not _hard_result_valid(initial) or not _hard_result_valid(target):
        raise RuntimeError("Initial or Target hard forward failed software gates")

    initial_melted, initial_solid = long_run._track_xz(initial, shape, liquidus)
    target_melted, target_solid = long_run._track_xz(target, shape, liquidus)
    fixed_roi = long_run.common_fixed_roi(
        initial_melted, initial_solid, target_melted, target_solid
    )
    bounding_box = roi_bounding_box(fixed_roi, padding=1)
    target_boundary = np.asarray(
        roi_soft_boundary(
            jnp.asarray(_eta_xz(target["eta"], shape)),
            jnp.asarray(fixed_roi, dtype=jnp.float32),
            bounding_box,
        ),
        dtype=np.float32,
    )
    configure_vgg_target(target_boundary, device="cpu")
    target_self = vgg_bridge.components_np(target_boundary[None, ...])
    initial_boundary, initial_components = long_run._boundary_components(
        initial["eta"], shape, fixed_roi, bounding_box
    )
    del initial_boundary
    q0_loss = float(initial_components["total"])
    if not np.isclose(
        q0_loss, EXPECTED_Q0_VGG, rtol=Q0_VGG_RTOL, atol=Q0_VGG_ATOL
    ):
        raise RuntimeError(
            f"q0 VGG loss changed: {q0_loss} != {EXPECTED_Q0_VGG}"
        )

    def terminal_vgg(eta):
        return terminal_vgg_loss(eta, shape, fixed_roi, bounding_box)

    terminal_compile_started = time.perf_counter()
    terminal_compiled = jax.jit(jax.value_and_grad(terminal_vgg)).lower(
        jnp.asarray(initial["eta"], dtype=jnp.float32)
    ).compile()
    terminal_compile_seconds = time.perf_counter() - terminal_compile_started
    terminal_device, terminal_seconds = _run_compiled(
        terminal_compiled, jnp.asarray(initial["eta"], dtype=jnp.float32)
    )
    terminal_loss_device, terminal_gradient_device = terminal_device
    terminal_loss, terminal_gradient = jax.device_get(
        (terminal_loss_device, terminal_gradient_device)
    )
    if not np.isclose(
        float(terminal_loss), q0_loss, rtol=Q0_VGG_RTOL, atol=Q0_VGG_ATOL
    ):
        raise RuntimeError("terminal-only VGG loss does not reproduce q0")
    terminal_gradient = np.asarray(terminal_gradient, dtype=np.float64)
    terminal_finite = bool(np.all(np.isfinite(terminal_gradient)))
    if not terminal_finite:
        raise RuntimeError("terminal VGG cotangent is non-finite")
    terminal_nonzero = bool(np.any(terminal_gradient != 0.0))
    terminal_report = {
        "vgg_loss": float(terminal_loss),
        "gradient_l2_norm": float(np.linalg.norm(terminal_gradient.ravel())),
        "gradient_max_abs": float(np.max(np.abs(terminal_gradient))),
        "gradient_finite": terminal_finite,
        "gradient_strict_nonzero": terminal_nonzero,
        "compile_seconds": terminal_compile_seconds,
        "run_seconds": terminal_seconds,
    }

    rows = []
    selected = None
    bootstrap_report = None
    fixed_roi_device = jax.lax.stop_gradient(
        jnp.asarray(fixed_roi, dtype=jnp.float32)
    )
    if terminal_nonzero:
        for point in bootstrap_points():
            candidate_device, candidate_seconds = _run_compiled(
                hard_compiled,
                jnp.asarray(point["process"], dtype=jnp.float32),
            )
            candidate = jax.device_get(candidate_device)
            if not _hard_result_valid(candidate):
                raise RuntimeError(
                    f"hard candidate {point['direction']} failed software gates"
                )
            _, components = long_run._boundary_components(
                candidate["eta"], shape, fixed_roi, bounding_box
            )
            record = long_run._record_from_hard(
                point["q"],
                candidate,
                components,
                shape,
                spacing_um,
                boundary_mask,
                liquidus,
            )
            row = _candidate_row(point, record, q0_loss)
            row["run_seconds"] = candidate_seconds
            rows.append(row)
            print(json.dumps({"event": "bootstrap_candidate", **row}), flush=True)
        _write_candidates(csv_path, rows)
        selected = select_best_descending_candidate(rows, q0_loss)

        if selected is not None:
            q_boot = jnp.asarray(
                (selected["qP"], selected["qv"]), dtype=jnp.float32
            )
            time_forward = make_hard_v2_backward_forward(
                problem,
                n_steps=n_steps,
                capacity=long_run.CAPACITY,
                backward_kind="time_only",
                q_occ_max=Q_OCC_MAX,
                remat_chunk_steps=REMAT_CHUNK_STEPS,
                remat_mode="three_level",
                remat_inner_steps=long_run.THREE_LEVEL_INNER_STEPS,
                remat_chunks_per_block=long_run.THREE_LEVEL_CHUNKS_PER_BLOCK,
                pf_integrator="custom_vjp",
                fixed_pf_parameters=parameters,
            )
            thermal_monitor = long_run.make_center_xz_thermal_monitor(
                problem, n_steps
            )

            def objective(q):
                process = process_from_q(q)
                result = time_forward(process, parameters)
                maximum_xz, melt_guard = thermal_monitor(process)
                rendered = roi_soft_boundary(
                    _eta_xz(result["eta"], shape),
                    fixed_roi_device,
                    bounding_box,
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

            gradient_compile_started = time.perf_counter()
            gradient_compiled = jax.jit(
                jax.value_and_grad(objective, has_aux=True)
            ).lower(q_boot).compile()
            gradient_compile_seconds = time.perf_counter() - gradient_compile_started
            gradient_device, gradient_seconds = _run_compiled(
                gradient_compiled, q_boot
            )
            gradient_value = jax.device_get(gradient_device)
            record = long_run._record_from_gradient(
                q_boot,
                gradient_value,
                gradient_seconds,
                spacing_um,
                liquidus,
            )
            if not record["software_valid"]:
                raise RuntimeError("bootstrap time-only gradient failed software gates")
            bootstrap_gradient = np.asarray(record["gradient"], dtype=np.float64)
            bootstrap_report = {
                "direction": selected["direction"],
                "q": record["q"],
                "process": record["process"],
                "hard_vgg_loss": float(selected["vgg_loss"]),
                "time_only_vgg_loss": float(record["vgg_loss"]),
                "melt_guard": float(record["melt_guard"]),
                "gradient": bootstrap_gradient,
                "gradient_l2_norm": float(np.linalg.norm(bootstrap_gradient)),
                "gradient_max_abs": float(np.max(np.abs(bootstrap_gradient))),
                "gradient_strict_nonzero": bool(
                    np.any(bootstrap_gradient != 0.0)
                ),
                "fired_count": int(record["fired_count"]),
                "blocked_count": int(record["blocked_count"]),
                "maximum_opportunities": int(record["maximum_opportunities"]),
                "compile_seconds": gradient_compile_seconds,
                "run_seconds": gradient_seconds,
            }
        else:
            bootstrap_gradient = None
    else:
        bootstrap_gradient = None

    verdict = audit_verdict(
        terminal_nonzero,
        rows,
        q0_loss,
        bootstrap_gradient=bootstrap_gradient,
    )
    report = {
        "task": "Stage V2-4C 2um VGG zero-gradient audit",
        "complete": True,
        "verdict": verdict,
        "configuration": {
            "resolution": "2um",
            "shape_zyx": shape,
            "spacing_um": spacing_um,
            "n_steps": int(n_steps),
            "initial_process": INITIAL_PROCESS,
            "target_process": TARGET_PROCESS,
            "capacity": long_run.CAPACITY,
            "bootstrap_radius_q": BOOTSTRAP_RADIUS_Q,
            "bootstrap_direction_count": len(DIRECTION_SPECS),
            "pf_integrator": "custom_vjp",
            "backward_kind": "time_only",
            "remat_mode": "three_level",
        },
        "q0": {
            "vgg_loss": q0_loss,
            "expected_vgg_loss": EXPECTED_Q0_VGG,
            "fired_count": int(np.count_nonzero(initial["state"].fired)),
            "blocked_count": int(np.count_nonzero(initial["blocked"])),
            "melt_guard": float(
                long_run._record_from_hard(
                    np.zeros(2),
                    initial,
                    initial_components,
                    shape,
                    spacing_um,
                    boundary_mask,
                    liquidus,
                )["melt_guard"]
            ),
        },
        "target_self_vgg_loss": float(target_self["total"]),
        "common_roi_cell_count": int(np.count_nonzero(fixed_roi)),
        "roi_bounding_box_z0_z1_x0_x1": bounding_box,
        "terminal_eta_audit": terminal_report,
        "bootstrap_candidate_count": len(rows),
        "descending_candidate_count": int(
            sum(float(row["delta_vgg_loss"]) < 0.0 for row in rows)
        ),
        "best_bootstrap_candidate": selected,
        "bootstrap_time_only": bootstrap_report,
        "timings": {
            "hard_compile_seconds": hard_compile_seconds,
            "initial_hard_forward_seconds": initial_seconds,
            "target_hard_forward_seconds": target_seconds,
            "total_seconds": time.perf_counter() - started,
        },
        "outputs": {
            "report": json_path,
            "candidates": csv_path,
        },
    }
    _write_json(json_path, report)
    print(json.dumps({"event": "audit_complete", "verdict": verdict}), flush=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Audit the native 2 um q0 VGG zero event-time gradient."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, n_steps=arguments.n_steps)


if __name__ == "__main__":
    main()
