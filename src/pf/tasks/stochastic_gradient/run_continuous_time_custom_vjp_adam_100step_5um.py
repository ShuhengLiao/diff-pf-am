"""Run 100 fixed-large-LR Adam updates with production PF custom VJP."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
    make_crossing_preflight,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.stochastic_gradient.run_continuous_time_custom_vjp_adam_smoke_5um import (
    _block_tree,
    _capacity,
    _compile,
    _gpu_info,
    _load_json,
    _time_call,
    _write_json,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_production_forward,
)


N_UPDATES = 100
LEARNING_RATE = 2.0e-4
BETA1 = 0.9
BETA2 = 0.999
EXPECTED_INITIAL_LOSS = 1.30159592628479
PREVIOUS_CONTINUOUS_BEST = 1.3014296293258667
LEGACY_BEST = 1.2966525554656982
CSV_FIELDS = (
    "update",
    "q_logP",
    "q_logv",
    "P",
    "v",
    "total_loss",
    "VGG_loss",
    "melt_loss",
    "overflow_loss",
    "overflow_weighted_contribution",
    "fired",
    "written",
    "gradient_qP",
    "gradient_qv",
    "gradient_norm",
    "value_and_grad_wall_time",
    "final_forward_wall_time",
    "best_so_far_loss",
    "best_so_far_update",
)


def _record(q, value, value_and_grad_seconds=None):
    loss_aux, gradient_device = value
    loss_device, aux_device = loss_aux
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        components,
    ) = aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    q_host = np.asarray(jax.device_get(q), dtype=np.float64)
    gradient_host = (
        None
        if gradient_device is None
        else np.asarray(jax.device_get(gradient_device), dtype=np.float64)
    )
    process = np.asarray(process, dtype=np.float64)
    components = jax.tree.map(lambda leaf: float(np.asarray(leaf)), components)
    loss = float(np.asarray(loss))
    closure = (
        components["vgg_loss"]
        + components["melt_loss"]
        + components["overflow_weighted_contribution"]
    )
    return {
        "q": q_host,
        "P": float(process[0]),
        "v": float(process[1]),
        "loss": loss,
        "vgg_loss": components["vgg_loss"],
        "melt_loss": components["melt_loss"],
        "overflow_loss": components["overflow_loss"],
        "overflow_weighted_contribution": components[
            "overflow_weighted_contribution"
        ],
        "loss_component_closure_error": float(loss - closure),
        "fired": fired,
        "written": written,
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "capacity_overflow": int(np.asarray(overflow)),
        "max_crossings": int(np.asarray(max_crossings)),
        "invalid_times": int(np.asarray(invalid_times)),
        "ordering_errors": int(np.asarray(ordering_errors)),
        "gradient": gradient_host,
        "gradient_norm": (
            None
            if gradient_host is None
            else float(np.linalg.norm(gradient_host))
        ),
        "value_and_grad_seconds": value_and_grad_seconds,
    }


def _valid(record, require_gradient):
    values = (
        record["q"],
        record["P"],
        record["v"],
        record["loss"],
        record["vgg_loss"],
        record["melt_loss"],
        record["overflow_loss"],
        record["overflow_weighted_contribution"],
        record["loss_component_closure_error"],
    )
    valid = bool(
        all(np.all(np.isfinite(value)) for value in values)
        and abs(record["loss_component_closure_error"]) <= 1.0e-6
        and record["fired_count"] == record["written_count"]
        and np.array_equal(record["fired"], record["written"])
        and record["capacity_overflow"] == 0
        and record["invalid_times"] == 0
        and record["ordering_errors"] == 0
    )
    if require_gradient:
        valid = bool(
            valid
            and record["gradient"] is not None
            and np.all(np.isfinite(record["gradient"]))
        )
    return valid


def _row(update, record, best, final_forward_seconds=""):
    gradient = record["gradient"]
    return {
        "update": update,
        "q_logP": float(record["q"][0]),
        "q_logv": float(record["q"][1]),
        "P": record["P"],
        "v": record["v"],
        "total_loss": record["loss"],
        "VGG_loss": record["vgg_loss"],
        "melt_loss": record["melt_loss"],
        "overflow_loss": record["overflow_loss"],
        "overflow_weighted_contribution": record[
            "overflow_weighted_contribution"
        ],
        "fired": record["fired_count"],
        "written": record["written_count"],
        "gradient_qP": "" if gradient is None else float(gradient[0]),
        "gradient_qv": "" if gradient is None else float(gradient[1]),
        "gradient_norm": (
            "" if record["gradient_norm"] is None else record["gradient_norm"]
        ),
        "value_and_grad_wall_time": (
            ""
            if record["value_and_grad_seconds"] is None
            else record["value_and_grad_seconds"]
        ),
        "final_forward_wall_time": final_forward_seconds,
        "best_so_far_loss": best["loss"],
        "best_so_far_update": best["update"],
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _trajectory_summary(rows):
    return {
        "loss": [float(row["total_loss"]) for row in rows],
        "vgg_loss": [float(row["VGG_loss"]) for row in rows],
        "melt_loss": [float(row["melt_loss"]) for row in rows],
        "fired": [int(row["fired"]) for row in rows],
        "written": [int(row["written"]) for row in rows],
        "gradient_norm": [
            None if row["gradient_norm"] == "" else float(row["gradient_norm"])
            for row in rows
        ],
    }


def _last_twenty_trend(rows):
    selected = [row for row in rows if int(row["update"]) >= 80]
    if len(selected) < 21:
        return None
    updates = np.asarray([int(row["update"]) for row in selected], dtype=np.float64)
    losses = np.asarray([float(row["total_loss"]) for row in selected])
    slope = float(np.polyfit(updates, losses, 1)[0])
    best_index = int(np.argmin(losses))
    return {
        "update_80_loss": float(losses[0]),
        "update_100_loss": float(losses[-1]),
        "delta_80_to_100": float(losses[-1] - losses[0]),
        "linear_slope_per_update": slope,
        "best_loss": float(losses[best_index]),
        "best_update": int(updates[best_index]),
    }


def _legacy_evaluation(problem, target, scales, best_q):
    accepted = int(problem["bank"].accepted_count)
    forward = _make_production_forward(problem, target, scales)
    shift = jnp.asarray(np.asarray(best_q) - Q13, dtype=jnp.float32)
    compiled, compile_info = _compile(forward, shift)
    result = jax.device_get(_block_tree(compiled(shift)))
    fired = np.asarray(result["hard_fired"][:accepted], dtype=bool)
    overflow_loss = float(np.asarray(result["overflow_loss"]))
    weighted = float(
        np.asarray(result["L_ref"])
        - np.asarray(result["vgg_roi_loss_normalized"])
        - np.asarray(result["mask_loss_normalized"])
    )
    return {
        "total_loss": float(np.asarray(result["L_ref"])),
        "vgg_loss": float(np.asarray(result["vgg_roi_loss_normalized"])),
        "melt_loss": float(np.asarray(result["mask_loss_normalized"])),
        "overflow_loss": overflow_loss,
        "overflow_weighted_contribution": weighted,
        "fired_count": int(np.count_nonzero(fired)),
        "process": np.asarray(result["process"], dtype=np.float64).tolist(),
        "compile": compile_info,
        "existing_legacy_best_loss": LEGACY_BEST,
        "below_existing_legacy_best": bool(
            float(np.asarray(result["L_ref"])) < LEGACY_BEST
        ),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "continuous_time_custom_vjp_adam_100step.csv"
    summary_path = reports / "summary.json"

    c2 = _load_json(arguments.c2_summary)
    if not c2.get("passed"):
        raise RuntimeError("C2 summary did not pass")
    q0_exact = np.asarray(c2["q0_exact_source"], dtype=np.float64)
    q0_runtime = np.asarray(c2["q0_runtime_float32"], dtype=np.float64)
    if not np.array_equal(q0_runtime, q0_exact.astype(np.float32).astype(np.float64)):
        raise RuntimeError("C2 runtime q0 is not the float32 authoritative q0")

    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    gpu = _gpu_info(arguments.physical_gpu)

    q_device = jnp.asarray(q0_runtime, dtype=jnp.float32)
    preflight = jax.jit(make_crossing_preflight(problem)).lower(q_device).compile()
    observed = int(np.asarray(jax.device_get(preflight(q_device))))
    capacity = _capacity(observed)
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_loss_components=True,
    )
    value_and_grad = jax.value_and_grad(forward, has_aux=True)
    forward_compiled, forward_compile = _compile(forward, q_device)
    vg_compiled, vg_compile = _compile(value_and_grad, q_device)

    optimizer = optax.adam(LEARNING_RATE, b1=BETA1, b2=BETA2)
    optimizer_state = optimizer.init(q_device)
    rows = []
    best = None
    completed_updates = 0
    stop_reason = "completed_100_updates"
    peak_memory_samples = []

    base_summary = {
        "scope": "production_pf_custom_vjp_adam_100step",
        "q0_exact_source": q0_exact.tolist(),
        "q0_runtime_float32": q0_runtime.tolist(),
        "adam": {
            "learning_rate": LEARNING_RATE,
            "beta1": BETA1,
            "beta2": BETA2,
            "updates": N_UPDATES,
            "moments_initialized_to_zero": True,
        },
        "gpu": gpu,
        "capacity": capacity,
        "preflight_max_crossings": observed,
        "compile": {
            "value_and_grad": vg_compile,
            "final_forward": forward_compile,
        },
    }

    for update in range(N_UPDATES):
        value, seconds, peak = _time_call(
            vg_compiled, q_device, arguments.physical_gpu
        )
        peak_memory_samples.append(peak)
        record = _record(
            q_device,
            value,
            value_and_grad_seconds=seconds,
        )
        if best is None or record["loss"] < best["loss"]:
            best = {**record, "update": update}
        rows.append(_row(update, record, best))
        print(json.dumps({"event": "state", **rows[-1]}), flush=True)
        _write_csv(csv_path, rows)
        partial = {
            **base_summary,
            "completed_updates": completed_updates,
            "stop_reason": "running",
            "trajectory": _trajectory_summary(rows),
            "best_update": best["update"],
            "best_loss": best["loss"],
            "run_exit_code": None,
        }
        _write_json(summary_path, partial)
        initial_matches = bool(
            update != 0
            or np.isclose(
                record["loss"], EXPECTED_INITIAL_LOSS, rtol=1.0e-6, atol=1.0e-6
            )
        )
        if not _valid(record, require_gradient=True) or not initial_matches:
            if record["capacity_overflow"] != 0:
                stop_reason = "capacity_overflow"
            elif not initial_matches:
                stop_reason = "initial_loss_changed"
            elif record["gradient"] is not None and not np.all(
                np.isfinite(record["gradient"])
            ):
                stop_reason = "nonfinite_gradient"
            else:
                stop_reason = "nonfinite_or_invalid_forward"
            break
        updates, optimizer_state = optimizer.update(
            value[1], optimizer_state, q_device
        )
        q_device = optax.apply_updates(q_device, updates)
        completed_updates = update + 1

    if completed_updates == N_UPDATES:
        final_value, final_seconds, final_peak = _time_call(
            forward_compiled, q_device, arguments.physical_gpu
        )
        peak_memory_samples.append(final_peak)
        final_record = _record(
            q_device,
            (final_value, None),
            value_and_grad_seconds=None,
        )
        if best is None or final_record["loss"] < best["loss"]:
            best = {**final_record, "update": N_UPDATES}
        rows.append(
            _row(
                N_UPDATES,
                final_record,
                best,
                final_forward_seconds=final_seconds,
            )
        )
        print(json.dumps({"event": "state", **rows[-1]}), flush=True)
        if not _valid(final_record, require_gradient=False):
            stop_reason = "invalid_final_forward"

    _write_csv(csv_path, rows)
    loss_values = [float(row["total_loss"]) for row in rows]
    first_below_initial = next(
        (
            int(row["update"])
            for row in rows[1:]
            if float(row["total_loss"]) < loss_values[0]
        ),
        None,
    )
    timings = np.asarray(
        [
            float(row["value_and_grad_wall_time"])
            for row in rows
            if row["value_and_grad_wall_time"] != ""
        ],
        dtype=np.float64,
    )
    success = bool(
        completed_updates == N_UPDATES
        and len(rows) == N_UPDATES + 1
        and stop_reason == "completed_100_updates"
    )
    legacy = None
    if success:
        legacy = _legacy_evaluation(
            problem, target, scales, np.asarray(best["q"], dtype=np.float64)
        )

    summary = {
        **base_summary,
        "completed_updates": completed_updates,
        "stop_reason": stop_reason,
        "passed": success,
        "run_exit_code": 0 if success else 1,
        "initial": {
            "q": [rows[0]["q_logP"], rows[0]["q_logv"]],
            "q_logP": rows[0]["q_logP"],
            "q_logv": rows[0]["q_logv"],
            "P": rows[0]["P"],
            "v": rows[0]["v"],
            "loss": rows[0]["total_loss"],
            "expected_loss": EXPECTED_INITIAL_LOSS,
        },
        "final": {
            "update": int(rows[-1]["update"]),
            "q": [rows[-1]["q_logP"], rows[-1]["q_logv"]],
            "P": rows[-1]["P"],
            "v": rows[-1]["v"],
            "loss": rows[-1]["total_loss"],
            "fired": int(rows[-1]["fired"]),
            "written": int(rows[-1]["written"]),
        },
        "best": {
            "update": int(best["update"]),
            "q": np.asarray(best["q"], dtype=np.float64).tolist(),
            "P": best["P"],
            "v": best["v"],
            "loss": best["loss"],
            "vgg_loss": best["vgg_loss"],
            "melt_loss": best["melt_loss"],
            "overflow_loss": best["overflow_loss"],
            "fired": best["fired_count"],
            "written": best["written_count"],
        },
        "trajectory": _trajectory_summary(rows),
        "first_update_below_initial": first_below_initial,
        "previous_bests": {
            "continuous_loss": PREVIOUS_CONTINUOUS_BEST,
            "legacy_loss": LEGACY_BEST,
            "best_below_previous_continuous": bool(
                best["loss"] < PREVIOUS_CONTINUOUS_BEST
            ),
            "best_below_previous_legacy": bool(best["loss"] < LEGACY_BEST),
        },
        "last_20_updates": _last_twenty_trend(rows),
        "timing": {
            "samples_seconds": timings.tolist(),
            "median_seconds": float(np.median(timings)),
            "mean_seconds": float(np.mean(timings)),
            "min_seconds": float(np.min(timings)),
            "max_seconds": float(np.max(timings)),
            "final_forward_seconds": (
                None
                if rows[-1]["final_forward_wall_time"] == ""
                else float(rows[-1]["final_forward_wall_time"])
            ),
        },
        "peak_gpu_memory_mib": max(
            value for value in peak_memory_samples if value is not None
        ),
        "legacy_evaluation_at_best": legacy,
    }
    _write_json(summary_path, summary)
    print(
        json.dumps(
            {
                "event": "complete",
                "passed": success,
                "completed_updates": completed_updates,
                "best_update": best["update"],
                "best_loss": best["loss"],
                "stop_reason": stop_reason,
            }
        ),
        flush=True,
    )
    if not success:
        raise RuntimeError(f"100-step Adam stopped: {stop_reason}")


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--c2-summary", type=Path, required=True)
    value.add_argument("--physical-gpu", type=int, default=1)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
