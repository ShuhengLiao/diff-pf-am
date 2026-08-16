"""Probe a finite hard firing-schedule correction at the terminal 5 um point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
from src.pf.tasks.stochastic_gradient.continue_direct_plus_event_time_rollout_5um import (
    _make_fixed_schedule_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_direct_plus_event_time_gradient_5um import (
    _gradient_record,
    _make_dynamic_direct_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    GRADIENT_EPSILON,
    Q13,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _make_replay_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_zero_gradient_5um import (
    _make_hard_evaluator,
)
from src.pf.tasks.stochastic_gradient.probe_terminal_schedule_change_5um import (
    EXPECTED_FIRED_COUNT,
    EXPECTED_H16_STEP,
    _make_schedule_evaluator,
)


AXES = (
    ("logP", np.asarray((1.0, 0.0), dtype=np.float64)),
    ("logv", np.asarray((0.0, 1.0), dtype=np.float64)),
)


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
    report = _load_json(path)
    q = np.asarray(report["current"]["q"], dtype=np.float64)
    if q.shape != (2,) or not np.all(np.isfinite(q)):
        raise RuntimeError("terminal current q must be a finite two-vector")
    loss = float(report["current"]["production_hard_loss"])
    fired_count = int(report["current"]["fired_event_count"])
    delta = float(report["h16_step"])
    if not np.isfinite(loss):
        raise RuntimeError("terminal current loss is non-finite")
    if fired_count != EXPECTED_FIRED_COUNT:
        raise RuntimeError("terminal current fired count changed")
    if delta != EXPECTED_H16_STEP:
        raise RuntimeError(f"terminal h/16 step changed: {delta}")
    return q, loss, delta


def _current_schedule(result, padded_count):
    fired_ids = np.flatnonzero(result["fired"]).astype(np.int32)
    if fired_ids.size != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current fired count changed")
    firing_steps = np.asarray(
        result["first_fire_step"][fired_ids], dtype=np.int32
    )
    if np.any((firing_steps < 1) | (firing_steps > POC_N_STEPS)):
        raise RuntimeError("current firing step lies outside the simulation")
    schedule = np.full((padded_count,), -1, dtype=np.int32)
    selected = np.zeros((padded_count,), dtype=bool)
    schedule[fired_ids] = firing_steps
    selected[fired_ids] = True
    return fired_ids, firing_steps, schedule, selected


def _schedule_change_metrics(current_ids, current_steps, candidate):
    candidate_ids = np.flatnonzero(candidate["fired"]).astype(np.int32)
    common = np.intersect1d(current_ids, candidate_ids, assume_unique=True)
    new_ids = np.setdiff1d(candidate_ids, current_ids, assume_unique=True)
    lost_ids = np.setdiff1d(current_ids, candidate_ids, assume_unique=True)
    current_lookup = np.full(
        (max(int(np.max(current_ids)), int(np.max(candidate_ids))) + 1,),
        -1,
        dtype=np.int32,
    )
    current_lookup[current_ids] = current_steps
    candidate_steps = np.asarray(
        candidate["first_fire_step"][common], dtype=np.int32
    )
    differences = candidate_steps - current_lookup[common]
    return {
        "fired_event_count": int(candidate_ids.size),
        "new_event_count": int(new_ids.size),
        "lost_event_count": int(lost_ids.size),
        "common_event_count": int(common.size),
        "common_firing_step_changed_count": int(np.count_nonzero(differences)),
        "common_mean_absolute_firing_step_change": float(
            np.mean(np.abs(differences)) if common.size else 0.0
        ),
        "fired_ids_unchanged": bool(
            np.array_equal(candidate_ids, current_ids)
        ),
    }


def _evaluate_production(
    name,
    q,
    current_ids,
    current_steps,
    evaluate_hard,
    evaluate_schedule,
):
    shift = q - Q13
    hard = evaluate_hard(shift)
    schedule = evaluate_schedule(shift)
    _assert_loss(schedule["loss"], hard["loss"], f"{name} production")
    if not np.array_equal(schedule["fired"], hard["fired"]):
        raise RuntimeError(f"{name} hard and schedule fired IDs differ")
    fired_steps = schedule["first_fire_step"][schedule["fired"]]
    if np.any((fired_steps < 1) | (fired_steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing step lies outside the simulation")
    return {
        "q": np.asarray(q, dtype=np.float64).tolist(),
        "P_W": float(hard["process"][0]),
        "v_mm_per_s": float(hard["process"][1]),
        "production_hard_loss": float(hard["loss"]),
        **_schedule_change_metrics(current_ids, current_steps, schedule),
    }


def _cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= GRADIENT_EPSILON:
        return None
    return float(np.dot(left, right) / denominator)


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    current_q, expected_current_loss, delta = _load_terminal_point(
        arguments.terminal_diagnostic
    )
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
        problem, target, scales, current_shift
    )
    evaluate_hard = _make_hard_evaluator(problem, target, scales)
    evaluate_schedule = _make_schedule_evaluator(problem, target, scales)
    evaluate_direct = _make_dynamic_direct_evaluator(
        problem, target, scales, padded_count
    )
    evaluate_fixed = _make_fixed_schedule_evaluator(
        problem, target, scales, padded_count
    )

    current_hard = evaluate_hard(current_shift)
    _assert_loss(
        current_hard["loss"], expected_current_loss, "current hard loss"
    )
    current_schedule_result = evaluate_schedule(current_shift)
    _assert_loss(
        current_schedule_result["loss"],
        current_hard["loss"],
        "current schedule result",
    )
    if not np.array_equal(
        current_schedule_result["fired"], current_hard["fired"]
    ):
        raise RuntimeError("current hard and schedule fired IDs differ")
    current_ids, current_steps, schedule, selected = _current_schedule(
        current_schedule_result, padded_count
    )

    direct = evaluate_direct(current_shift, schedule, selected)
    if direct["implanted"] != EXPECTED_FIRED_COUNT:
        raise RuntimeError("current direct replay did not implant 201/201 events")
    if direct["loss"] != current_hard["loss"]:
        raise RuntimeError(
            "current fixed-schedule primal did not exactly reproduce production"
        )
    g_direct = np.asarray(direct["gradient"], dtype=np.float64)
    if not np.all(np.isfinite(g_direct)):
        raise FloatingPointError("current direct gradient is non-finite")

    axis_results = {}
    production_pairs = []
    fixed_pairs = []
    all_fixed_complete = True
    all_fired_ids_unchanged = True
    for axis_name, axis in AXES:
        signed_results = {}
        production_losses = []
        fixed_losses = []
        for sign_name, sign in (("plus", 1.0), ("minus", -1.0)):
            candidate_q = current_q + sign * delta * axis
            production = _evaluate_production(
                f"{axis_name}_{sign_name}",
                candidate_q,
                current_ids,
                current_steps,
                evaluate_hard,
                evaluate_schedule,
            )
            fixed_loss, implanted = evaluate_fixed(
                candidate_q - Q13, schedule, selected
            )
            skipped = EXPECTED_FIRED_COUNT - implanted
            if skipped < 0:
                raise RuntimeError("fixed replay implanted more than 201 events")
            fixed = {
                "loss": float(fixed_loss),
                "implanted_count": int(implanted),
                "skipped_count": int(skipped),
            }
            signed_results[sign_name] = {
                "production": production,
                "current_schedule_replay": fixed,
            }
            production_losses.append(production["production_hard_loss"])
            fixed_losses.append(fixed["loss"])
            all_fixed_complete = all_fixed_complete and implanted == EXPECTED_FIRED_COUNT
            all_fired_ids_unchanged = (
                all_fired_ids_unchanged and production["fired_ids_unchanged"]
            )
            print(
                json.dumps(
                    {
                        "event": "axis_probe_complete",
                        "axis": axis_name,
                        "sign": sign_name,
                        **signed_results[sign_name],
                    }
                ),
                flush=True,
            )
        axis_results[axis_name] = signed_results
        production_pairs.append(production_losses)
        fixed_pairs.append(fixed_losses)

    production_pairs = np.asarray(production_pairs, dtype=np.float64)
    fixed_pairs = np.asarray(fixed_pairs, dtype=np.float64)
    g_prod_fd = (production_pairs[:, 0] - production_pairs[:, 1]) / (
        2.0 * delta
    )
    g_fixed_fd = (fixed_pairs[:, 0] - fixed_pairs[:, 1]) / (2.0 * delta)
    g_schedule = g_prod_fd - g_fixed_fd
    g_new = g_direct + g_schedule
    gradient_values = np.concatenate(
        (g_direct, g_fixed_fd, g_prod_fd, g_schedule, g_new)
    )
    gradients_finite = bool(np.all(np.isfinite(gradient_values)))
    g_new_norm = float(np.linalg.norm(g_new))

    down = None
    up = None
    direction = None
    if gradients_finite and g_new_norm > GRADIENT_EPSILON:
        direction = -g_new / g_new_norm
        down = _evaluate_production(
            "down",
            current_q + delta * direction,
            current_ids,
            current_steps,
            evaluate_hard,
            evaluate_schedule,
        )
        up = _evaluate_production(
            "up",
            current_q - delta * direction,
            current_ids,
            current_steps,
            evaluate_hard,
            evaluate_schedule,
        )

    attribution_valid = bool(
        all_fixed_complete and all_fired_ids_unchanged
    )
    gates = {
        "g_schedule_finite": bool(np.all(np.isfinite(g_schedule))),
        "g_new_finite_nonzero": bool(
            np.all(np.isfinite(g_new)) and g_new_norm > GRADIENT_EPSILON
        ),
        "down_below_current": bool(
            down is not None
            and down["production_hard_loss"] < current_hard["loss"]
        ),
        "down_below_up": bool(
            down is not None
            and up is not None
            and down["production_hard_loss"] < up["production_hard_loss"]
        ),
    }
    direction_gate_pass = bool(all(gates.values()))
    passed = bool(attribution_valid and direction_gate_pass)
    if not all_fixed_complete:
        verdict = "inconclusive_fixed_schedule_skipped"
    elif not all_fired_ids_unchanged:
        verdict = "inconclusive_fired_set_changed"
    elif passed:
        verdict = "pass"
    else:
        verdict = "fail"

    report = {
        "current": {
            "q": current_q.tolist(),
            "P_W": float(current_hard["process"][0]),
            "v_mm_per_s": float(current_hard["process"][1]),
            "production_hard_loss": float(current_hard["loss"]),
            "fired_event_count": int(current_ids.size),
            "fixed_schedule_implanted_count": int(direct["implanted"]),
        },
        "delta": delta,
        "axis_probes": axis_results,
        "gradients": {
            "interpretation": (
                "local direct thermal/PF gradient plus finite-scale "
                "hard firing-schedule correction; not an exact objective gradient"
            ),
            "g_direct": _gradient_record(g_direct),
            "g_fixed_fd": _gradient_record(g_fixed_fd),
            "g_prod_fd": _gradient_record(g_prod_fd),
            "g_schedule": _gradient_record(g_schedule),
            "g_new": _gradient_record(g_new),
            "cosine_g_fixed_fd_vs_g_direct": _cosine(
                g_fixed_fd, g_direct
            ),
            "descent_direction": (
                None if direction is None else direction.tolist()
            ),
        },
        "q_down": down,
        "q_up": up,
        "fixed_schedule_replays_complete": bool(all_fixed_complete),
        "axis_probe_fired_ids_unchanged": bool(all_fired_ids_unchanged),
        "attribution_valid": attribution_valid,
        "direction_gate_pass": direction_gate_pass,
        "gates": gates,
        "pass": passed,
        "verdict": verdict,
    }
    _write_json(reports / "hard_schedule_correction_probe.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--terminal-diagnostic", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
