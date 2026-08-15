"""Continue the 5 um direct plus Event-Time rollout with step backtracking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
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
from src.pf.tasks.stochastic_gradient.run_direct_plus_event_time_rollout_5um import (
    CSV_FIELDS as PRIOR_CSV_FIELDS,
    _load_start,
    _schedule_from_event_time,
)


START_UPDATE = 3
MAX_NEW_ACCEPTED_UPDATES = 5
STEP_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625)
CSV_FIELDS = (
    "update",
    "q_logP",
    "q_logv",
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


def _load_prior_rollout(csv_path, summary_path):
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != tuple(PRIOR_CSV_FIELDS):
            raise RuntimeError("prior rollout CSV fields changed")
        rows = list(reader)
    if [int(row["update"]) for row in rows] != list(range(START_UPDATE + 1)):
        raise RuntimeError("prior rollout must contain updates 0 through 3")
    summary = _load_json(summary_path)
    if int(summary["accepted_updates"]) != START_UPDATE:
        raise RuntimeError("prior accepted update count changed")
    if summary["stop_reason"] != "full_and_half_step_not_improved":
        raise RuntimeError("prior rollout stop reason changed")
    losses = [float(row["hard_loss"]) for row in rows]
    if losses != [float(value) for value in summary["loss_trajectory"]]:
        raise RuntimeError("prior CSV and summary loss trajectories differ")
    return rows


def _assert_scalar(actual, expected, name):
    if not np.isclose(actual, expected, rtol=1.0e-9, atol=1.0e-12):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _gradient_at(
    update,
    q,
    hard,
    padded_count,
    evaluate_event_time,
    evaluate_direct,
):
    shift = q - Q13
    event_time = evaluate_event_time(shift)
    _assert_loss(
        event_time["loss"], hard["loss"], f"update-{update} Event-Time primal"
    )
    schedule, selected, fired_count = _schedule_from_event_time(
        event_time, hard["fired"], padded_count
    )
    direct = evaluate_direct(shift, schedule, selected)
    if direct["implanted"] != fired_count:
        raise RuntimeError(
            f"update-{update} fixed schedule implanted "
            f"{direct['implanted']} of {fired_count}"
        )
    if direct["loss"] != hard["loss"]:
        raise RuntimeError(
            f"update-{update} fixed-schedule primal changed: "
            f"{direct['loss']} vs {hard['loss']}"
        )
    g_direct = np.asarray(direct["gradient"], dtype=np.float64)
    g_et = np.asarray(event_time["g_et"], dtype=np.float64)
    g_combined = g_direct + g_et
    if not np.all(np.isfinite(np.concatenate((g_direct, g_et, g_combined)))):
        raise FloatingPointError(f"update-{update} gradient is non-finite")
    norms = (
        float(np.linalg.norm(g_direct)),
        float(np.linalg.norm(g_et)),
        float(np.linalg.norm(g_combined)),
    )
    return g_combined, norms, schedule, selected, fired_count


def _replay_to_update_3(
    exact_q0,
    prior_rows,
    padded_count,
    evaluate_hard,
    evaluate_event_time,
    evaluate_direct,
):
    current_q = exact_q0.copy()
    current_hard = evaluate_hard(current_q - Q13)
    row0 = prior_rows[0]
    _assert_process(
        current_hard["process"],
        np.asarray((float(row0["P"]), float(row0["v"]))),
        "replayed update-0 process",
    )
    _assert_loss(current_hard["loss"], float(row0["hard_loss"]), "update-0 loss")
    if np.count_nonzero(current_hard["fired"]) != int(row0["fired_events"]):
        raise RuntimeError("replayed update-0 fired count changed")

    for source_update in range(START_UPDATE):
        target_update = source_update + 1
        gradient, norms, _, _, _ = _gradient_at(
            source_update,
            current_q,
            current_hard,
            padded_count,
            evaluate_event_time,
            evaluate_direct,
        )
        expected = prior_rows[target_update]
        for actual, field in zip(
            norms,
            ("direct_grad_norm", "event_time_grad_norm", "combined_grad_norm"),
        ):
            _assert_scalar(
                actual,
                float(expected[field]),
                f"replayed update-{source_update} {field}",
            )
        accepted_step = float(expected["accepted_step"])
        if accepted_step != FIXED_STEP:
            raise RuntimeError("prior update was not an accepted full step")
        combined_norm = norms[2]
        if combined_norm <= GRADIENT_EPSILON:
            raise RuntimeError("prior combined gradient became zero during replay")
        current_q = current_q - accepted_step * gradient / combined_norm
        current_hard = evaluate_hard(current_q - Q13)
        _assert_process(
            current_hard["process"],
            np.asarray((float(expected["P"]), float(expected["v"]))),
            f"replayed update-{target_update} process",
        )
        _assert_loss(
            current_hard["loss"],
            float(expected["hard_loss"]),
            f"replayed update-{target_update} loss",
        )
        if np.count_nonzero(current_hard["fired"]) != int(
            expected["fired_events"]
        ):
            raise RuntimeError(
                f"replayed update-{target_update} fired count changed"
            )
        print(
            json.dumps(
                {
                    "event": "prior_update_replayed",
                    "update": target_update,
                    "q": current_q.tolist(),
                    "hard_loss": current_hard["loss"],
                }
            ),
            flush=True,
        )
    return current_q, current_hard


def _make_fixed_schedule_evaluator(problem, target, scales, padded_count):
    def objective(log_shift, schedule, selected):
        replay_forward, _ = _make_replay_forward(
            problem, target, scales, log_shift
        )
        return replay_forward(schedule, selected)

    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_schedule = jnp.full((padded_count,), -1, dtype=jnp.int32)
    zero_selected = jnp.zeros((padded_count,), dtype=bool)
    compiled = jax.jit(objective).lower(
        zero_q, zero_schedule, zero_selected
    ).compile()

    def evaluate(log_shift, schedule, selected):
        loss_device, implanted_device = compiled(
            jnp.asarray(log_shift, dtype=jnp.float32),
            jnp.asarray(schedule, dtype=jnp.int32),
            jnp.asarray(selected, dtype=bool),
        )
        loss_device.block_until_ready()
        loss, implanted = jax.device_get((loss_device, implanted_device))
        loss = float(np.asarray(loss))
        implanted = int(np.asarray(implanted))
        if not np.isfinite(loss):
            raise FloatingPointError("terminal fixed-schedule loss is non-finite")
        return loss, implanted

    return evaluate


def _state_row(update, q, hard, gradient_norms, accepted_step):
    if gradient_norms is None:
        direct_norm = event_time_norm = combined_norm = ""
    else:
        direct_norm, event_time_norm, combined_norm = gradient_norms
    return {
        "update": update,
        "q_logP": float(q[0]),
        "q_logv": float(q[1]),
        "P": float(hard["process"][0]),
        "v": float(hard["process"][1]),
        "hard_loss": float(hard["loss"]),
        "fired_events": int(np.count_nonzero(hard["fired"])),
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

    prior_rows = _load_prior_rollout(
        arguments.prior_rollout, arguments.prior_summary
    )
    exact_q0 = _load_start(arguments.probe_summary)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    _, padded_count = _make_replay_forward(
        problem,
        target,
        scales,
        jnp.asarray(exact_q0 - Q13, dtype=jnp.float32),
    )
    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_event_time = _make_pure_event_time_component_evaluator(
        problem, target, scales
    )
    evaluate_direct = _make_dynamic_direct_evaluator(
        problem, target, scales, padded_count
    )
    current_q, current_hard = _replay_to_update_3(
        exact_q0,
        prior_rows,
        padded_count,
        evaluate_hard,
        evaluate_event_time,
        evaluate_direct,
    )

    starting_loss = float(current_hard["loss"])
    rows = [_state_row(START_UPDATE, current_q, current_hard, None, 0.0)]
    accepted_updates = 0
    stop_reason = None
    terminal_diagnostic = None

    while accepted_updates < MAX_NEW_ACCEPTED_UPDATES:
        source_update = START_UPDATE + accepted_updates
        gradient, norms, schedule, selected, fired_count = _gradient_at(
            source_update,
            current_q,
            current_hard,
            padded_count,
            evaluate_event_time,
            evaluate_direct,
        )
        combined_norm = norms[2]
        if combined_norm <= GRADIENT_EPSILON:
            stop_reason = "zero_combined_gradient"
            break
        direction = -gradient / combined_norm
        target_update = source_update + 1
        print(
            json.dumps(
                {
                    "event": "gradient_complete",
                    "gradient_evaluated_at_update": source_update,
                    "applied_to_update": target_update,
                    "direct_grad_norm": norms[0],
                    "event_time_grad_norm": norms[1],
                    "combined_grad_norm": norms[2],
                }
            ),
            flush=True,
        )

        accepted = None
        last_trial = None
        for scale in STEP_SCALES:
            step = FIXED_STEP * scale
            trial_q = current_q + step * direction
            trial_hard = evaluate_hard(trial_q - Q13)
            last_trial = (step, trial_q, trial_hard)
            print(
                json.dumps(
                    {
                        "event": "candidate_complete",
                        "source_update": source_update,
                        "target_update": target_update,
                        "step": step,
                        "hard_loss": trial_hard["loss"],
                        "fired_events": int(np.count_nonzero(trial_hard["fired"])),
                    }
                ),
                flush=True,
            )
            if trial_hard["loss"] < current_hard["loss"]:
                accepted = (step, trial_q, trial_hard)
                break

        if accepted is None:
            stop_reason = "all_step_scales_not_improved"
            h16_step, h16_q, h16_hard = last_trial
            evaluate_fixed = _make_fixed_schedule_evaluator(
                problem, target, scales, padded_count
            )
            fixed_loss, fixed_implanted = evaluate_fixed(
                h16_q - Q13, schedule, selected
            )
            if fixed_implanted != fired_count:
                raise RuntimeError(
                    "terminal h/16 fixed schedule did not fully implant"
                )
            current_ids = np.flatnonzero(current_hard["fired"])
            h16_ids = np.flatnonzero(h16_hard["fired"])
            new_ids = np.setdiff1d(h16_ids, current_ids, assume_unique=True)
            lost_ids = np.setdiff1d(current_ids, h16_ids, assume_unique=True)
            terminal_diagnostic = {
                "current_fired_events": int(current_ids.size),
                "h16_fired_events": int(h16_ids.size),
                "new_event_count": int(new_ids.size),
                "lost_event_count": int(lost_ids.size),
                "current_loss": float(current_hard["loss"]),
                "h16_production_hard_loss": float(h16_hard["loss"]),
                "h16_fixed_schedule_loss": fixed_loss,
                "h16_step": h16_step,
            }
            print(
                json.dumps(
                    {"event": "terminal_diagnostic", **terminal_diagnostic}
                ),
                flush=True,
            )
            break

        accepted_step, current_q, current_hard = accepted
        accepted_updates += 1
        row = _state_row(
            START_UPDATE + accepted_updates,
            current_q,
            current_hard,
            norms,
            accepted_step,
        )
        rows.append(row)
        print(
            json.dumps(
                {
                    "event": "update_accepted",
                    "gradient_evaluated_at_update": source_update,
                    "applied_to_update": START_UPDATE + accepted_updates,
                    **row,
                }
            ),
            flush=True,
        )

    if stop_reason is None:
        stop_reason = "max_new_accepted_updates"
    expected_updates = list(
        range(START_UPDATE, START_UPDATE + accepted_updates + 1)
    )
    if [int(row["update"]) for row in rows] != expected_updates:
        raise RuntimeError("continuation update sequence is incomplete")
    losses = [float(row["hard_loss"]) for row in rows]
    if any(next_loss >= loss for loss, next_loss in zip(losses, losses[1:])):
        raise RuntimeError("accepted continuation trajectory is not decreasing")
    best = min(rows, key=lambda row: float(row["hard_loss"]))
    final = rows[-1]
    summary = {
        "starting_loss": starting_loss,
        "loss_trajectory": losses,
        "accepted_updates": accepted_updates,
        "best_q": [float(best["q_logP"]), float(best["q_logv"])],
        "best_P": float(best["P"]),
        "best_v": float(best["v"]),
        "best_loss": float(best["hard_loss"]),
        "final_q": [float(final["q_logP"]), float(final["q_logv"])],
        "final_P": float(final["P"]),
        "final_v": float(final["v"]),
        "final_loss": float(final["hard_loss"]),
        "stop_reason": stop_reason,
    }
    if terminal_diagnostic is not None:
        summary["terminal_failure_diagnostic"] = terminal_diagnostic
    _write_csv(reports / "direct_plus_event_time_continuation.csv", rows)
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
    parser.add_argument("--prior-rollout", type=Path, required=True)
    parser.add_argument("--prior-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
