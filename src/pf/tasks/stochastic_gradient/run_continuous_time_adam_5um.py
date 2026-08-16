"""Run a 20-update Adam smoke with dynamic continuous-time hard nucleation."""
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
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import LOSS_ATOL, LOSS_RTOL
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem, prepare_target
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import make_continuous_hard_forward, make_crossing_preflight
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import _event_result
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import _make_event_time_forward


N_UPDATES = 20
LEARNING_RATE = 5.0e-5
CSV_FIELDS = ("update", "q_logP", "q_logv", "P", "v", "continuous_hard_loss", "fired_events", "gradient_norm")
LEGACY_BEST_LOSS = 1.2966525554656982


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _capacity(observed):
    required = max(8, 2 * int(observed))
    value = 1
    while value < required:
        value *= 2
    if value > 128:
        raise RuntimeError(f"crossing capacity {value} exceeds limit 128")
    return value


def _record(q, loss, aux, gradient_norm):
    (
        process,
        fired,
        written,
        overflow,
        max_cross,
        invalid_times,
        ordering_errors,
    ) = jax.device_get(aux)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    fired_count = int(np.count_nonzero(fired))
    values = np.asarray((loss, *np.asarray(process), fired_count, int(np.asarray(max_cross))), dtype=np.float64)
    return {
        "q": np.asarray(q, dtype=np.float64), "P": float(np.asarray(process)[0]), "v": float(np.asarray(process)[1]),
        "loss": float(loss), "fired": fired, "fired_count": fired_count,
        "written_count": int(np.count_nonzero(written)), "max_crossings": int(np.asarray(max_cross)),
        "overflow_count": int(np.asarray(overflow)),
        "invalid_time_count": int(np.asarray(invalid_times)),
        "ordering_error_count": int(np.asarray(ordering_errors)),
        "unwritten_fired_count": int(np.count_nonzero(fired & (~written))),
        "written_without_firing_count": int(np.count_nonzero(written & (~fired))),
        "finite": bool(np.all(np.isfinite(values))),
        "gradient_norm": gradient_norm,
    }


def run(args):
    output = Path(args.output_dir).resolve(); reports = output / "reports"; logs = output / "logs"
    if reports.exists() and any(reports.iterdir()): raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    source = _load_json(args.mismatch_summary)
    q = np.asarray(source["current"]["q"], dtype=np.float64)
    normalization = _load_json(args.normalization)
    problem = build_poc_problem(args.tesr); target = prepare_target(args.target)
    scales = {"vgg": float(normalization["vgg"]), "mask": float(normalization["mask"])}
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    preflight = jax.jit(make_crossing_preflight(problem)).lower(jnp.asarray(q, jnp.float32)).compile()
    observed = int(np.asarray(jax.device_get(preflight(jnp.asarray(q, jnp.float32)))))
    capacity = _capacity(observed)
    forward = make_continuous_hard_forward(problem, target, scales, capacity)
    q_sample = jnp.asarray(q, dtype=jnp.float32)
    forward_compiled = jax.jit(forward).lower(q_sample).compile()
    vg_compiled = jax.jit(jax.value_and_grad(forward, has_aux=True)).lower(q_sample).compile()

    forward_value, forward_aux = forward_compiled(q_sample)
    value_aux, gradient_device = vg_compiled(q_sample)
    value, aux = value_aux
    value.block_until_ready()
    if not np.isclose(float(value), float(forward_value), rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError("forward-only and value_and_grad primals differ")

    accepted = int(problem["bank"].accepted_count)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    legacy_compiled = jax.jit(event_forward).lower(jnp.zeros(2, jnp.float32), jnp.zeros(accepted, jnp.float32)).compile()
    legacy_current = _event_result(legacy_compiled(jnp.asarray(q - Q13, jnp.float32), jnp.zeros(accepted, jnp.float32)), accepted)
    if not np.isclose(
        legacy_current["loss"], LEGACY_BEST_LOSS, rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("legacy q0 benchmark changed")

    q0_gradient = np.asarray(jax.device_get(gradient_device), dtype=np.float64)
    q0_gradient_norm = float(np.linalg.norm(q0_gradient))
    initial_record = _record(
        q,
        float(value),
        aux,
        q0_gradient_norm,
    )
    if not initial_record["finite"]:
        raise FloatingPointError("q0 continuous forward is non-finite")
    if initial_record["overflow_count"] != 0:
        raise RuntimeError("q0 continuous event capacity overflow")
    if initial_record["invalid_time_count"] != 0:
        raise RuntimeError("q0 continuous event time is invalid")
    if initial_record["ordering_error_count"] != 0:
        raise RuntimeError("q0 continuous event order is invalid")
    if initial_record["unwritten_fired_count"] != 0:
        raise RuntimeError("q0 fired event had no hard write")
    if initial_record["written_without_firing_count"] != 0:
        raise RuntimeError("q0 wrote an event that did not fire")
    initial_common = int(
        np.count_nonzero(initial_record["fired"] & legacy_current["fired"])
    )
    initial_new = int(
        np.count_nonzero(initial_record["fired"] & ~legacy_current["fired"])
    )
    initial_lost = int(
        np.count_nonzero(~initial_record["fired"] & legacy_current["fired"])
    )

    optimizer = optax.adam(LEARNING_RATE, b1=0.9, b2=0.999)
    q_device = q_sample; opt_state = optimizer.init(q_device)
    rows = []; trajectory = []; fired_trajectory = []; best = None; stop_reason = "completed_20_updates"
    current_value, current_aux, current_gradient = value, aux, gradient_device
    completed = 0
    for update in range(N_UPDATES + 1):
        gradient_norm = None
        if update < N_UPDATES:
            gradient = np.asarray(jax.device_get(current_gradient), dtype=np.float64)
            gradient_norm = float(np.linalg.norm(gradient))
        record = _record(jax.device_get(q_device), float(current_value), current_aux, gradient_norm)
        row = {"update": update, "q_logP": float(record["q"][0]), "q_logv": float(record["q"][1]), "P": record["P"], "v": record["v"], "continuous_hard_loss": record["loss"], "fired_events": record["fired_count"], "gradient_norm": "" if gradient_norm is None else gradient_norm}
        rows.append(row); trajectory.append(record["loss"]); fired_trajectory.append(record["fired_count"])
        if best is None or record["loss"] < best["loss"]: best = record | {"update": update}
        print(json.dumps({"event": "state", **row}), flush=True)
        if not record["finite"]:
            stop_reason = "nonfinite_forward"
            break
        if record["overflow_count"] != 0:
            stop_reason = "capacity_overflow"
            break
        if record["invalid_time_count"] != 0:
            stop_reason = "invalid_event_time"
            break
        if record["ordering_error_count"] != 0:
            stop_reason = "invalid_event_order"
            break
        if record["unwritten_fired_count"] != 0:
            stop_reason = "fired_event_without_hard_write"
            break
        if record["written_without_firing_count"] != 0:
            stop_reason = "hard_write_without_firing"
            break
        if update == N_UPDATES: completed = N_UPDATES; break
        if not np.all(np.isfinite(gradient)):
            stop_reason = "nonfinite_gradient"
            break
        if gradient_norm <= 1.0e-12:
            stop_reason = "zero_gradient"
            break
        updates, opt_state = optimizer.update(current_gradient, opt_state, q_device)
        q_device = optax.apply_updates(q_device, updates); completed = update + 1
        if update + 1 < N_UPDATES:
            (next_value_aux, current_gradient) = vg_compiled(q_device); current_value, current_aux = next_value_aux
        else:
            current_value, current_aux = forward_compiled(q_device)

    legacy_best = _event_result(legacy_compiled(jnp.asarray(best["q"] - Q13, jnp.float32), jnp.zeros(accepted, jnp.float32)), accepted)
    with (reports / "continuous_time_adam_20step.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS); writer.writeheader(); writer.writerows(rows)
    summary = {
        "initial_continuous_loss": trajectory[0],
        "loss_trajectory": trajectory,
        "fired_count_trajectory": fired_trajectory,
        "completed_updates": completed,
        "best_update": best["update"],
        "best_q": best["q"].tolist(),
        "best_P": best["P"],
        "best_v": best["v"],
        "best_continuous_loss": best["loss"],
        "final_q": [rows[-1]["q_logP"], rows[-1]["q_logv"]],
        "final_P": rows[-1]["P"],
        "final_v": rows[-1]["v"],
        "final_continuous_loss": rows[-1]["continuous_hard_loss"],
        "legacy_benchmark_loss": LEGACY_BEST_LOSS,
        "legacy_production_loss_at_continuous_best": legacy_best["loss"],
        "legacy_fired_count_at_continuous_best": int(
            np.count_nonzero(legacy_best["fired"])
        ),
        "initial_fired_set_comparison": {
            "common": initial_common,
            "new": initial_new,
            "lost": initial_lost,
        },
        "capacity": capacity,
        "preflight_max_crossings": observed,
        "nan_fix_applied": True,
        "q0_gradient": {
            "logP": float(q0_gradient[0]),
            "logv": float(q0_gradient[1]),
            "norm": q0_gradient_norm,
        },
        "q0_validation": {
            "forward_loss": float(forward_value),
            "value_and_grad_primal_loss": float(value),
            "fired_events": initial_record["fired_count"],
            "written_events": initial_record["written_count"],
            "invalid_event_times": initial_record["invalid_time_count"],
            "ordering_errors": initial_record["ordering_error_count"],
            "capacity_overflow": initial_record["overflow_count"],
        },
        "stop_reason": stop_reason,
    }
    _write_json(reports / "summary.json", summary); print(json.dumps({"event": "complete", **summary}), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")); p.add_argument("--target", type=Path, required=True); p.add_argument("--normalization", type=Path, required=True); p.add_argument("--mismatch-summary", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); return p


if __name__ == "__main__": run(parser().parse_args())
