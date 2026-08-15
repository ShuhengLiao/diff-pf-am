"""Audit the zero pure Event-Time gradient at Recover rollout update 6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.event_time_utility_rollout_5um import (
    CSV_FIELDS,
    FIXED_STEP,
    Q13_LOSS,
    Q13_PROCESS,
    _write_csv,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    _make_pure_event_time_component_evaluator,
    _normalize,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_production_forward,
)


AUDITED_UPDATE = 6
EXPECTED_Q6_LOSS = 1.4539743661880493
PROCESS_ATOL = 1.0e-5
VECTOR_ATOL = 1.0e-12
VECTOR_RTOL = 1.0e-6
TOP_EVENT_COUNT = 10


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_rollout_reference(path):
    text = Path(path).read_text(encoding="utf-8")
    events = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            events.append(json.loads(stripped))
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"invalid JSON event at rollout log line {line_number}"
            ) from error

    hard = {}
    gradients = {}
    completed = {}
    for event in events:
        name = event.get("event")
        if name == "hard_forward" and "update" in event:
            update = int(event["update"])
            if update in hard:
                raise RuntimeError(f"duplicate hard_forward for update {update}")
            hard[update] = event
        elif name == "event_time_gradient":
            applied = int(event["applied_to_update"])
            if applied in gradients:
                raise RuntimeError(f"duplicate gradient for update {applied}")
            gradients[applied] = event
        elif name == "update_complete":
            update = int(event["update"])
            if update in completed:
                raise RuntimeError(f"duplicate update_complete for update {update}")
            completed[update] = event

    expected_hard = set(range(AUDITED_UPDATE + 1))
    expected_updates = set(range(1, AUDITED_UPDATE + 1))
    if set(hard) != expected_hard:
        raise RuntimeError(
            f"rollout log hard updates changed: {sorted(hard)}"
        )
    if set(gradients) != expected_updates:
        raise RuntimeError(
            f"rollout log gradient updates changed: {sorted(gradients)}"
        )
    if set(completed) != expected_updates:
        raise RuntimeError(
            f"rollout log completed updates changed: {sorted(completed)}"
        )
    if "FloatingPointError: pure Event-Time gradient is zero" not in text:
        raise RuntimeError("rollout log does not contain the update-6 zero-gradient stop")
    if "run_exit_code=1" not in text:
        raise RuntimeError("rollout log does not contain run_exit_code=1")

    for update in expected_updates:
        if int(gradients[update]["gradient_evaluated_at_update"]) != update - 1:
            raise RuntimeError(f"gradient ownership changed at update {update}")
        for key in ("P", "v", "hard_loss"):
            if float(completed[update][key]) != float(hard[update][key]):
                raise RuntimeError(
                    f"hard_forward and update_complete differ at update {update}"
                )
    return {"hard": hard, "gradients": gradients, "completed": completed}


def _make_hard_evaluator(problem, target, scales):
    accepted = int(problem["bank"].accepted_count)
    production_forward = _make_production_forward(problem, target, scales)

    def objective(log_shift):
        result = production_forward(log_shift)
        return (
            result["L_ref"],
            result["process"],
            result["hard_fired"][:accepted],
        )

    zero = jnp.zeros((2,), dtype=jnp.float32)
    compiled = jax.jit(objective).lower(zero).compile()

    def evaluate(log_shift):
        loss_device, process_device, fired_device = compiled(
            jnp.asarray(log_shift, dtype=jnp.float32)
        )
        loss_device.block_until_ready()
        loss, process, fired = jax.device_get(
            (loss_device, process_device, fired_device)
        )
        loss = float(np.asarray(loss))
        process = np.asarray(process, dtype=np.float64)
        fired = np.asarray(fired, dtype=bool)
        if not np.all(np.isfinite((loss, *process))):
            raise FloatingPointError("production hard result is non-finite")
        return {"loss": loss, "process": process, "fired": fired}

    return evaluate


def _assert_loss(actual, expected, name):
    if not np.isclose(actual, expected, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _assert_process(actual, expected, name):
    if not np.allclose(actual, expected, rtol=0.0, atol=PROCESS_ATOL):
        raise RuntimeError(
            f"{name} changed: {actual.tolist()} vs {np.asarray(expected).tolist()}"
        )


def _assert_vector(actual, expected, name):
    if not np.allclose(
        actual, expected, rtol=VECTOR_RTOL, atol=VECTOR_ATOL
    ):
        raise RuntimeError(
            f"{name} changed: {np.asarray(actual).tolist()} vs "
            f"{np.asarray(expected).tolist()}"
        )


def _event_ids(mask):
    return np.flatnonzero(np.asarray(mask, dtype=bool)).astype(np.int32)


def _set_difference(left, right):
    return np.setdiff1d(left, right, assume_unique=True).astype(np.int32)


def _set_intersection(left, right):
    return np.intersect1d(left, right, assume_unique=True).astype(np.int32)


def _probe_row(name, shift, baseline, evaluate_hard):
    result = evaluate_hard(shift)
    fired_ids = _event_ids(result["fired"])
    baseline_ids = _event_ids(baseline["fired"])
    new_ids = _set_difference(fired_ids, baseline_ids)
    lost_ids = _set_difference(baseline_ids, fired_ids)
    row = {
        "probe": name,
        "P": float(result["process"][0]),
        "v": float(result["process"][1]),
        "hard_loss": result["loss"],
        "fired_event_count": int(fired_ids.size),
        "new_event_count_vs_q6": int(new_ids.size),
        "lost_event_count_vs_q6": int(lost_ids.size),
        "decreased_vs_q6": bool(result["loss"] < baseline["loss"]),
    }
    print(json.dumps({"event": "hard_probe_complete", **row}), flush=True)
    return row


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    reference = _load_rollout_reference(arguments.rollout_log)
    normalization = json.loads(
        Path(arguments.normalization).read_text(encoding="utf-8")
    )
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_components = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )

    current_shift = np.zeros((2,), dtype=np.float64)
    current_hard = evaluate_hard(current_shift)
    _assert_loss(current_hard["loss"], Q13_LOSS, "q13 hard loss")
    _assert_process(current_hard["process"], Q13_PROCESS, "q13 process")
    _assert_loss(
        current_hard["loss"],
        float(reference["hard"][0]["hard_loss"]),
        "replayed update-0 loss",
    )
    shifts = {0: current_shift.copy()}
    hard_results = {0: current_hard}
    rows = [
        {
            "update": 0,
            "P": float(current_hard["process"][0]),
            "v": float(current_hard["process"][1]),
            "hard_loss": current_hard["loss"],
            "best_so_far": current_hard["loss"],
            "g_ET_logP": "",
            "g_ET_logv": "",
            "direction_logP": "",
            "direction_logv": "",
        }
    ]
    best_so_far = current_hard["loss"]

    for applied_update in range(1, AUDITED_UPDATE + 1):
        gradient_update = applied_update - 1
        components = evaluate_components(current_shift)
        _assert_loss(
            components["loss"],
            current_hard["loss"],
            f"update-{gradient_update} Event-Time primal",
        )
        gradient = components["g_et"]
        direction, _ = _normalize(
            -gradient,
            f"pure Event-Time gradient at update {gradient_update}",
        )
        expected_gradient = reference["gradients"][applied_update]
        _assert_vector(
            gradient,
            np.asarray(expected_gradient["g_ET"], dtype=np.float64),
            f"update-{gradient_update} gradient",
        )
        _assert_vector(
            direction,
            np.asarray(expected_gradient["direction"], dtype=np.float64),
            f"update-{gradient_update} direction",
        )

        current_shift = current_shift + FIXED_STEP * direction
        current_hard = evaluate_hard(current_shift)
        expected = reference["completed"][applied_update]
        _assert_process(
            current_hard["process"],
            np.asarray((expected["P"], expected["v"]), dtype=np.float64),
            f"update-{applied_update} process",
        )
        _assert_loss(
            current_hard["loss"],
            float(expected["hard_loss"]),
            f"update-{applied_update} hard loss",
        )
        best_so_far = min(best_so_far, current_hard["loss"])
        row = {
            "update": applied_update,
            "P": float(current_hard["process"][0]),
            "v": float(current_hard["process"][1]),
            "hard_loss": current_hard["loss"],
            "best_so_far": best_so_far,
            "g_ET_logP": float(gradient[0]),
            "g_ET_logv": float(gradient[1]),
            "direction_logP": float(direction[0]),
            "direction_logv": float(direction[1]),
        }
        rows.append(row)
        shifts[applied_update] = current_shift.copy()
        hard_results[applied_update] = current_hard
        print(json.dumps({"event": "replay_update_complete", **row}), flush=True)

    if tuple(CSV_FIELDS) != tuple(rows[0]):
        raise RuntimeError("partial rollout CSV fields changed")
    _write_csv(reports / "partial_rollout_0_6.csv", rows)

    q6 = hard_results[AUDITED_UPDATE]
    _assert_loss(q6["loss"], EXPECTED_Q6_LOSS, "update-6 hard loss")
    q6_components = evaluate_components(shifts[AUDITED_UPDATE])
    _assert_loss(
        q6_components["loss"], q6["loss"], "update-6 Event-Time primal"
    )
    timing_cotangent = q6_components["timing_cotangent"]
    sensitivity = q6_components["dtstar_dq"]
    contributions = q6_components["contributions"]
    contribution_sum = np.sum(contributions, axis=0, dtype=np.float64)
    explicit_contraction = timing_cotangent @ sensitivity
    if not np.allclose(
        contribution_sum,
        explicit_contraction,
        rtol=1.0e-12,
        atol=1.0e-15,
    ):
        raise RuntimeError("per-event contribution sum does not close")
    g_et = q6_components["g_et"]
    if not np.allclose(g_et, explicit_contraction, rtol=0.0, atol=0.0):
        raise RuntimeError("raw Event-Time gradient differs from contraction")
    g_et_norm = float(np.linalg.norm(g_et))
    if not np.isfinite(g_et_norm) or g_et_norm > GRADIENT_EPSILON:
        raise RuntimeError(
            f"update-6 Event-Time gradient is not zero: {g_et.tolist()}"
        )

    sensitivity_norms = np.linalg.norm(sensitivity, axis=1)
    contribution_norms = np.linalg.norm(contributions, axis=1)
    fired_ids = q6_components["fired_ids"]
    firing_steps = q6_components["firing_steps"]
    top_indices = sorted(
        range(fired_ids.size),
        key=lambda index: (-contribution_norms[index], int(fired_ids[index])),
    )[:TOP_EVENT_COUNT]
    top_events = []
    for index in top_indices:
        top_events.append(
            {
                "event_id": int(fired_ids[index]),
                "firing_step": int(firing_steps[index]),
                "dL_dstep": float(timing_cotangent[index]),
                "dstep_dlogP": float(sensitivity[index, 0]),
                "dstep_dlogv": float(sensitivity[index, 1]),
                "g_i_logP": float(contributions[index, 0]),
                "g_i_logv": float(contributions[index, 1]),
                "g_i_norm": float(contribution_norms[index]),
            }
        )

    q5_ids = _event_ids(hard_results[5]["fired"])
    q6_ids = _event_ids(q6["fired"])
    common_ids = _set_intersection(q5_ids, q6_ids)
    new_ids = _set_difference(q6_ids, q5_ids)
    lost_ids = _set_difference(q5_ids, q6_ids)
    if common_ids.size + lost_ids.size != q5_ids.size:
        raise RuntimeError("update-5 fired-set accounting does not close")
    if common_ids.size + new_ids.size != q6_ids.size:
        raise RuntimeError("update-6 fired-set accounting does not close")

    basis = {
        "plus_logP": np.asarray((1.0, 0.0), dtype=np.float64),
        "minus_logP": np.asarray((-1.0, 0.0), dtype=np.float64),
        "plus_logv": np.asarray((0.0, 1.0), dtype=np.float64),
        "minus_logv": np.asarray((0.0, -1.0), dtype=np.float64),
    }
    probes = [
        _probe_row(
            name,
            shifts[AUDITED_UPDATE] + FIXED_STEP * direction,
            q6,
            evaluate_hard,
        )
        for name, direction in basis.items()
    ]
    descent_found = any(row["decreased_vs_q6"] for row in probes)
    descent_with_event_change = any(
        row["decreased_vs_q6"]
        and (
            row["new_event_count_vs_q6"] > 0
            or row["lost_event_count_vs_q6"] > 0
        )
        for row in probes
    )

    report = {
        "fixed_step": FIXED_STEP,
        "nonzero_epsilon": GRADIENT_EPSILON,
        "timing_coordinate": "continuous production step s=t/dt",
        "update_6": {
            "P": float(q6["process"][0]),
            "v": float(q6["process"][1]),
            "hard_loss": q6["loss"],
            "fired_event_count": int(fired_ids.size),
        },
        "zero_gradient_decomposition": {
            "dL_dstep_nonzero_count": int(
                np.count_nonzero(np.abs(timing_cotangent) > GRADIENT_EPSILON)
            ),
            "dstep_dq_nonzero_count": int(
                np.count_nonzero(sensitivity_norms > GRADIENT_EPSILON)
            ),
            "event_contribution_nonzero_count": int(
                np.count_nonzero(contribution_norms > GRADIENT_EPSILON)
            ),
            "g_ET_logP": float(g_et[0]),
            "g_ET_logv": float(g_et[1]),
            "g_ET_norm": g_et_norm,
            "sum_event_contribution_norms": float(
                np.sum(contribution_norms, dtype=np.float64)
            ),
            "top_events_by_contribution_norm": top_events,
        },
        "update_5_to_6_fired_set": {
            "update_5_fired_count": int(q5_ids.size),
            "update_6_fired_count": int(q6_ids.size),
            "common_count": int(common_ids.size),
            "new_at_update_6_event_ids": new_ids.tolist(),
            "lost_at_update_6_event_ids": lost_ids.tolist(),
        },
        "axis_hard_probes": probes,
        "tested_axis_descent_found": descent_found,
        "tested_axis_descent_with_fired_set_change": descent_with_event_change,
        "interpretation_scope": (
            "If none of the four tested axis directions decreases the loss, "
            "the result only shows that those four directions found no descent; "
            "it does not rule out descent elsewhere near update 6."
        ),
    }
    _write_json(reports / "update6_zero_gradient_audit.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "g_ET_norm": g_et_norm,
                "tested_axis_descent_found": descent_found,
                "tested_axis_descent_with_fired_set_change": (
                    descent_with_event_change
                ),
            }
        ),
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--rollout-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
