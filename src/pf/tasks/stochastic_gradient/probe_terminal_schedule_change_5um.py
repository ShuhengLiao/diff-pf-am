"""Diagnose the terminal h/16 combined-gradient schedule change at 5 um."""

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
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.event_time_utility_rollout_5um import (
    FIXED_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_direct_plus_event_time_gradient_5um import (
    _gradient_record,
    _make_dynamic_direct_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    Q13,
    _make_pure_event_time_component_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _make_replay_forward,
    _run_replay,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_zero_gradient_5um import (
    _make_hard_evaluator,
)
from src.pf.tasks.stochastic_gradient.run_direct_plus_event_time_rollout_5um import (
    _schedule_from_event_time,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _make_event_time_forward,
)


EXPECTED_CURRENT_PROCESS = np.asarray(
    (202.43087768554688, 366.7119140625), dtype=np.float64
)
EXPECTED_CURRENT_LOSS = 1.2966525554656982
EXPECTED_CANDIDATE_LOSS = 1.3124499320983887
EXPECTED_CURRENT_SCHEDULE_LOSS = 1.3001632690429688
EXPECTED_FIRED_COUNT = 201
EXPECTED_H16_STEP = FIXED_STEP / 16.0


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_loss(actual, expected, name):
    if not np.isclose(actual, expected, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _load_terminal_point(path):
    summary = _load_json(path)
    if summary.get("stop_reason") != "all_step_scales_not_improved":
        raise RuntimeError("continuation did not stop after all step scales failed")
    q = np.asarray(summary["final_q"], dtype=np.float64)
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise RuntimeError("continuation final_q is not a finite two-vector")
    _assert_loss(
        float(summary["final_loss"]),
        EXPECTED_CURRENT_LOSS,
        "continuation final loss",
    )
    process = np.asarray(
        (summary["final_P"], summary["final_v"]), dtype=np.float64
    )
    if not np.allclose(process, EXPECTED_CURRENT_PROCESS, rtol=0.0, atol=1.0e-5):
        raise RuntimeError("continuation final process changed")

    terminal = summary["terminal_failure_diagnostic"]
    if int(terminal["current_fired_events"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("continuation current fired count changed")
    if int(terminal["h16_fired_events"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("continuation h/16 fired count changed")
    if int(terminal["new_event_count"]) != 0 or int(
        terminal["lost_event_count"]
    ) != 0:
        raise RuntimeError("continuation h/16 fired IDs were not unchanged")
    h16_step = float(terminal["h16_step"])
    if h16_step != EXPECTED_H16_STEP:
        raise RuntimeError("continuation h/16 step changed")
    _assert_loss(
        float(terminal["h16_production_hard_loss"]),
        EXPECTED_CANDIDATE_LOSS,
        "continuation h/16 production loss",
    )
    _assert_loss(
        float(terminal["h16_fixed_schedule_loss"]),
        EXPECTED_CURRENT_SCHEDULE_LOSS,
        "continuation h/16 fixed-schedule loss",
    )
    return q, h16_step


def _make_schedule_evaluator(problem, target, scales):
    accepted = int(problem["bank"].accepted_count)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)

    def objective(log_shift):
        result = event_forward(log_shift, zero_timing)
        return (
            result["L_ref"],
            result["process"],
            result["hard_fired"][:accepted],
            result["first_fire_step"],
            result["event_transition_mismatch_count"],
        )

    compiled = jax.jit(objective).lower(zero_q).compile()

    def evaluate(log_shift):
        devices = compiled(jnp.asarray(log_shift, dtype=jnp.float32))
        devices[0].block_until_ready()
        loss, process, fired, steps, mismatch = jax.device_get(devices)
        loss = float(np.asarray(loss))
        process = np.asarray(process, dtype=np.float64)
        fired = np.asarray(fired, dtype=bool)
        steps = np.asarray(steps, dtype=np.int32)
        mismatch = int(np.asarray(mismatch))
        if not np.all(np.isfinite((loss, *process))):
            raise FloatingPointError("schedule production result is non-finite")
        if mismatch != 0:
            raise RuntimeError("event_hard differs from fired transition")
        if not np.array_equal(fired, steps >= 0):
            raise RuntimeError("fired IDs and first firing steps disagree")
        fired_steps = steps[fired]
        if np.any((fired_steps < 1) | (fired_steps > POC_N_STEPS)):
            raise RuntimeError("firing step lies outside the simulation")
        return {
            "loss": loss,
            "process": process,
            "fired": fired,
            "first_fire_step": steps,
        }

    return evaluate


def _point_record(q, result):
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(result["process"][0]),
        "v_mm_per_s": float(result["process"][1]),
        "production_hard_loss": float(result["loss"]),
        "fired_event_count": int(np.count_nonzero(result["fired"])),
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    current_q, h16_step = _load_terminal_point(arguments.continuation_summary)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    current_shift = current_q - Q13
    _, padded_count = _make_replay_forward(
        problem, target, scales, jnp.asarray(current_shift, dtype=jnp.float32)
    )
    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_schedule = _make_schedule_evaluator(problem, target, scales)
    evaluate_event_time = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )
    evaluate_direct = _make_dynamic_direct_evaluator(
        problem, target, scales, padded_count
    )

    current_hard = evaluate_hard(current_shift)
    _assert_loss(current_hard["loss"], EXPECTED_CURRENT_LOSS, "current hard loss")
    if not np.allclose(
        current_hard["process"], EXPECTED_CURRENT_PROCESS, rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError("current hard process changed")
    if np.count_nonzero(current_hard["fired"]) != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current hard fired count changed")

    current_schedule_result = evaluate_schedule(current_shift)
    _assert_loss(
        current_schedule_result["loss"], current_hard["loss"], "current schedule primal"
    )
    if not np.array_equal(
        current_schedule_result["fired"], current_hard["fired"]
    ):
        raise RuntimeError("current schedule and production fired IDs differ")

    event_time = evaluate_event_time(current_shift)
    _assert_loss(event_time["loss"], current_hard["loss"], "current Event-Time primal")
    schedule_current, selected, fired_count = _schedule_from_event_time(
        event_time, current_hard["fired"], padded_count
    )
    if fired_count != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current Event-Time fired count changed")
    current_ids = np.asarray(event_time["fired_ids"], dtype=np.int32)
    current_steps = np.asarray(event_time["firing_steps"], dtype=np.int32)
    if not np.array_equal(
        current_schedule_result["first_fire_step"][current_ids], current_steps
    ):
        raise RuntimeError("current Event-Time firing steps changed")

    direct = evaluate_direct(current_shift, schedule_current, selected)
    if direct["implanted"] != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current fixed schedule did not fully implant")
    if direct["loss"] != current_hard["loss"]:
        raise RuntimeError("current fixed schedule did not exactly reproduce production")
    g_direct = np.asarray(direct["gradient"], dtype=np.float64)
    g_et = np.asarray(event_time["g_et"], dtype=np.float64)
    g_combined = g_direct + g_et
    all_gradients = np.concatenate((g_direct, g_et, g_combined))
    if not np.all(np.isfinite(all_gradients)):
        raise FloatingPointError("direct, Event-Time, or combined gradient is non-finite")
    combined_norm = float(np.linalg.norm(g_combined))
    if combined_norm <= GRADIENT_EPSILON:
        raise FloatingPointError("combined gradient cannot be normalized")
    direction = -g_combined / combined_norm
    candidate_q = current_q + h16_step * direction
    candidate_shift = candidate_q - Q13

    candidate_hard = evaluate_hard(candidate_shift)
    _assert_loss(
        candidate_hard["loss"], EXPECTED_CANDIDATE_LOSS, "candidate hard loss"
    )
    candidate_schedule_result = evaluate_schedule(candidate_shift)
    _assert_loss(
        candidate_schedule_result["loss"],
        candidate_hard["loss"],
        "candidate schedule primal",
    )
    if not np.array_equal(
        candidate_schedule_result["fired"], candidate_hard["fired"]
    ):
        raise RuntimeError("candidate schedule and production fired IDs differ")
    candidate_ids = np.flatnonzero(candidate_hard["fired"]).astype(np.int32)
    if candidate_ids.size != EXPECTED_FIRED_COUNT:
        raise RuntimeError("candidate fired count changed")
    if not np.array_equal(candidate_ids, current_ids):
        raise RuntimeError("current and candidate fired IDs differ")
    candidate_steps = candidate_schedule_result["first_fire_step"][candidate_ids]

    step_difference = candidate_steps - current_steps
    changed = step_difference != 0
    changed_events = [
        {
            "event_id": int(event_id),
            "current_firing_step": int(current_step),
            "candidate_firing_step": int(candidate_step),
            "step_difference": int(difference),
        }
        for event_id, current_step, candidate_step, difference in zip(
            current_ids[changed],
            current_steps[changed],
            candidate_steps[changed],
            step_difference[changed],
        )
    ]
    absolute_change = np.abs(step_difference)
    step_summary = {
        "unchanged_count": int(np.count_nonzero(~changed)),
        "changed_count": int(np.count_nonzero(changed)),
        "earlier_count": int(np.count_nonzero(step_difference < 0)),
        "later_count": int(np.count_nonzero(step_difference > 0)),
        "mean_absolute_step_change": float(np.mean(absolute_change)),
        "max_absolute_step_change": int(np.max(absolute_change)),
        "changed_events": changed_events,
    }

    schedule_candidate = np.full((padded_count,), -1, dtype=np.int32)
    schedule_candidate[candidate_ids] = candidate_steps
    replay_forward, replay_padded_count = _make_replay_forward(
        problem, target, scales, jnp.asarray(candidate_shift, dtype=jnp.float32)
    )
    if replay_padded_count != padded_count:
        raise RuntimeError("replay padded site count changed")
    zero_schedule = jnp.full((padded_count,), -1, dtype=jnp.int32)
    zero_selected = jnp.zeros((padded_count,), dtype=bool)
    replay_compiled = jax.jit(replay_forward).lower(
        zero_schedule, zero_selected
    ).compile()
    replay_a = _run_replay(
        replay_compiled,
        schedule_current,
        selected,
        EXPECTED_FIRED_COUNT,
        "candidate_with_current_schedule",
    )
    replay_b = _run_replay(
        replay_compiled,
        schedule_candidate,
        selected,
        EXPECTED_FIRED_COUNT,
        "candidate_with_candidate_schedule",
    )
    if replay_a["implanted_count"] != EXPECTED_FIRED_COUNT:
        raise RuntimeError("Replay A did not implant 201/201 events")
    if replay_b["implanted_count"] != EXPECTED_FIRED_COUNT:
        raise RuntimeError("Replay B did not implant 201/201 events")
    _assert_loss(
        replay_a["loss"], EXPECTED_CURRENT_SCHEDULE_LOSS, "Replay A loss"
    )

    directional_derivatives = {
        "direct": float(np.dot(g_direct, direction)),
        "event_time": float(np.dot(g_et, direction)),
        "combined": float(np.dot(g_combined, direction)),
    }
    current_loss = float(current_hard["loss"])
    candidate_loss = float(candidate_hard["loss"])
    decomposition = {
        "fixed_schedule_delta": float(replay_a["loss"] - current_loss),
        "schedule_change_delta": float(replay_b["loss"] - replay_a["loss"]),
        "production_extra_over_fixed": float(candidate_loss - replay_a["loss"]),
        "unexplained_residual": float(candidate_loss - replay_b["loss"]),
    }
    finite = np.asarray(
        (*directional_derivatives.values(), *decomposition.values()),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(finite)):
        raise FloatingPointError("directional derivative or loss delta is non-finite")

    report = {
        "current": _point_record(current_q, current_hard),
        "candidate": _point_record(candidate_q, candidate_hard),
        "h16_step": h16_step,
        "gradients": {
            "direct": _gradient_record(g_direct),
            "event_time": _gradient_record(g_et),
            "combined": _gradient_record(g_combined),
            "descent_direction": direction.tolist(),
            "directional_derivatives": directional_derivatives,
        },
        "firing_step_changes": step_summary,
        "replays": {
            "candidate_with_current_schedule": replay_a,
            "candidate_with_candidate_schedule": replay_b,
        },
        "decomposition": decomposition,
        "interpretation_policy": "report_only_no_automatic_causal_verdict",
    }
    _write_json(reports / "terminal_schedule_change_diagnostic.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--continuation-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
