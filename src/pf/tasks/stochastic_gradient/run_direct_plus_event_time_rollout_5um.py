"""Run a short accepted-step direct plus Event-Time rollout at 5 micrometres."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.event_time_utility_rollout_5um import (
    FIXED_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_direct_plus_event_time_gradient_5um import (
    _make_dynamic_direct_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    Q13,
    _make_pure_event_time_component_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _make_replay_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_zero_gradient_5um import (
    _make_hard_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_q5_q6_timing_contribution_5um import (
    _assert_loss,
    _assert_process,
)


MAX_ACCEPTED_UPDATES = 8
EXPECTED_START_PROCESS = np.asarray(
    (199.56117248535156, 371.6141662597656), dtype=np.float64
)
EXPECTED_START_LOSS = 1.4409480094909668
EXPECTED_START_FIRED = 208
CSV_FIELDS = (
    "update",
    "P",
    "v",
    "hard_loss",
    "fired_events",
    "direct_grad_norm",
    "event_time_grad_norm",
    "combined_grad_norm",
    "accepted_step",
)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _load_start(probe_summary):
    summary = _load_json(probe_summary)
    if summary.get("pass") is not True:
        raise RuntimeError("single-point combined-gradient probe did not pass")
    start = summary["q_down"]
    q = np.asarray(start["q"], dtype=np.float64)
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise RuntimeError("probe q_down is not a finite two-vector")
    _assert_process(
        np.asarray((start["P_W"], start["v_mm_per_s"]), dtype=np.float64),
        EXPECTED_START_PROCESS,
        "probe q_down process",
    )
    _assert_loss(
        float(start["production_hard_loss"]),
        EXPECTED_START_LOSS,
        "probe q_down loss",
    )
    if int(start["fired_event_count"]) != EXPECTED_START_FIRED:
        raise RuntimeError("probe q_down fired count changed")
    return q


def _schedule_from_event_time(event_time, production_fired, padded_count):
    fired_ids = np.asarray(event_time["fired_ids"], dtype=np.int32)
    production_ids = np.flatnonzero(production_fired).astype(np.int32)
    if not np.array_equal(fired_ids, production_ids):
        raise RuntimeError("Event-Time and production fired IDs differ")
    firing_steps = np.asarray(event_time["firing_steps"], dtype=np.int32)
    if np.any((firing_steps < 1) | (firing_steps > POC_N_STEPS)):
        raise RuntimeError("current firing step lies outside the simulation")
    schedule = np.full((padded_count,), -1, dtype=np.int32)
    selected = np.zeros((padded_count,), dtype=bool)
    schedule[fired_ids] = firing_steps
    selected[fired_ids] = True
    return schedule, selected, int(fired_ids.size)


def _state_row(update, result, gradient_norms, accepted_step):
    if gradient_norms is None:
        direct_norm = ""
        event_time_norm = ""
        combined_norm = ""
    else:
        direct_norm, event_time_norm, combined_norm = gradient_norms
    return {
        "update": update,
        "P": float(result["process"][0]),
        "v": float(result["process"][1]),
        "hard_loss": float(result["loss"]),
        "fired_events": int(np.count_nonzero(result["fired"])),
        "direct_grad_norm": direct_norm,
        "event_time_grad_norm": event_time_norm,
        "combined_grad_norm": combined_norm,
        "accepted_step": accepted_step,
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    start_q = _load_start(arguments.probe_summary)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    start_shift = start_q - Q13
    _, padded_count = _make_replay_forward(
        problem,
        target,
        scales,
        jnp.asarray(start_shift, dtype=jnp.float32),
    )
    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_event_time = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )
    evaluate_direct = _make_dynamic_direct_evaluator(
        problem, target, scales, padded_count
    )

    current_q = start_q.copy()
    current_hard = evaluate_hard(current_q - Q13)
    _assert_process(current_hard["process"], EXPECTED_START_PROCESS, "start process")
    _assert_loss(current_hard["loss"], EXPECTED_START_LOSS, "start hard loss")
    if np.count_nonzero(current_hard["fired"]) != EXPECTED_START_FIRED:
        raise RuntimeError("start fired count changed")

    rows = [_state_row(0, current_hard, None, 0.0)]
    accepted_updates = 0
    stop_reason = None

    while accepted_updates < MAX_ACCEPTED_UPDATES:
        source_update = accepted_updates
        current_shift = current_q - Q13
        event_time = evaluate_event_time(current_shift)
        _assert_loss(
            event_time["loss"],
            current_hard["loss"],
            f"update-{source_update} Event-Time primal",
        )
        schedule, selected, fired_count = _schedule_from_event_time(
            event_time, current_hard["fired"], padded_count
        )
        direct = evaluate_direct(current_shift, schedule, selected)
        if direct["implanted"] != fired_count:
            raise RuntimeError(
                f"update-{source_update} fixed schedule implanted "
                f"{direct['implanted']} of {fired_count}"
            )
        if direct["loss"] != current_hard["loss"]:
            raise RuntimeError(
                f"update-{source_update} fixed-schedule primal changed: "
                f"{direct['loss']} vs {current_hard['loss']}"
            )

        g_direct = np.asarray(direct["gradient"], dtype=np.float64)
        g_et = np.asarray(event_time["g_et"], dtype=np.float64)
        g_combined = g_direct + g_et
        if not np.all(
            np.isfinite(np.concatenate((g_direct, g_et, g_combined)))
        ):
            raise FloatingPointError(
                f"update-{source_update} gradient is non-finite"
            )
        direct_norm = float(np.linalg.norm(g_direct))
        event_time_norm = float(np.linalg.norm(g_et))
        combined_norm = float(np.linalg.norm(g_combined))
        if combined_norm <= GRADIENT_EPSILON:
            stop_reason = "zero_combined_gradient"
            print(
                json.dumps(
                    {
                        "event": "rollout_stop",
                        "update": source_update,
                        "stop_reason": stop_reason,
                        "combined_grad_norm": combined_norm,
                    }
                ),
                flush=True,
            )
            break

        direction = -g_combined / combined_norm
        gradient_norms = (direct_norm, event_time_norm, combined_norm)
        target_update = source_update + 1
        print(
            json.dumps(
                {
                    "event": "gradient_complete",
                    "gradient_evaluated_at_update": source_update,
                    "applied_to_update": target_update,
                    "direct_grad_norm": direct_norm,
                    "event_time_grad_norm": event_time_norm,
                    "combined_grad_norm": combined_norm,
                }
            ),
            flush=True,
        )

        full_q = current_q + FIXED_STEP * direction
        full_hard = evaluate_hard(full_q - Q13)
        if full_hard["loss"] < current_hard["loss"]:
            accepted_q = full_q
            accepted_hard = full_hard
            accepted_step = FIXED_STEP
        else:
            half_step = 0.5 * FIXED_STEP
            half_q = current_q + half_step * direction
            half_hard = evaluate_hard(half_q - Q13)
            if half_hard["loss"] < current_hard["loss"]:
                accepted_q = half_q
                accepted_hard = half_hard
                accepted_step = half_step
            else:
                stop_reason = "full_and_half_step_not_improved"
                print(
                    json.dumps(
                        {
                            "event": "rollout_stop",
                            "update": source_update,
                            "stop_reason": stop_reason,
                            "current_loss": current_hard["loss"],
                            "full_step_loss": full_hard["loss"],
                            "half_step_loss": half_hard["loss"],
                        }
                    ),
                    flush=True,
                )
                break

        accepted_updates = target_update
        current_q = accepted_q
        current_hard = accepted_hard
        row = _state_row(
            accepted_updates,
            current_hard,
            gradient_norms,
            accepted_step,
        )
        rows.append(row)
        print(
            json.dumps(
                {
                    "event": "update_accepted",
                    "gradient_evaluated_at_update": source_update,
                    "applied_to_update": accepted_updates,
                    **row,
                }
            ),
            flush=True,
        )

    if stop_reason is None:
        stop_reason = "max_accepted_updates"
    if [int(row["update"]) for row in rows] != list(
        range(accepted_updates + 1)
    ):
        raise RuntimeError("accepted update sequence is incomplete")
    losses = [float(row["hard_loss"]) for row in rows]
    if any(next_loss >= loss for loss, next_loss in zip(losses, losses[1:])):
        raise RuntimeError("accepted hard-loss trajectory is not strictly decreasing")
    best_update = int(np.argmin(np.asarray(losses, dtype=np.float64)))
    best = rows[best_update]
    final = rows[-1]
    summary = {
        "accepted_updates": accepted_updates,
        "loss_trajectory": losses,
        "best_update": best_update,
        "best_P": float(best["P"]),
        "best_v": float(best["v"]),
        "best_loss": float(best["hard_loss"]),
        "final_P": float(final["P"]),
        "final_v": float(final["v"]),
        "final_loss": float(final["hard_loss"]),
        "stop_reason": stop_reason,
    }
    _write_csv(reports / "direct_plus_event_time_rollout.csv", rows)
    _write_json(reports / "summary.json", summary)
    print(json.dumps({"event": "complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--probe-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
