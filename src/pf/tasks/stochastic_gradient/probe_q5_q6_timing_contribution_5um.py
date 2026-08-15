"""Attribute the q5-to-q6 hard-loss improvement to common-event timing."""

from __future__ import annotations

import argparse
import csv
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
    CSV_FIELDS,
    FIXED_STEP,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _event_result,
    _make_replay_forward,
    _run_replay,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
    _make_event_time_forward,
)


EXPECTED_Q5_PROCESS = np.asarray(
    (198.31256103515625, 375.3909912109375), dtype=np.float64
)
EXPECTED_Q6_PROCESS = np.asarray(
    (198.61636352539062, 373.1253356933594), dtype=np.float64
)
EXPECTED_Q5_LOSS = 1.5597190856933594
EXPECTED_Q6_LOSS = 1.4539743661880493
EXPECTED_Q5_FIRED = 213
EXPECTED_Q6_FIRED = 209
EXPECTED_COMMON = 206
EXPECTED_Q6_ONLY = 3
EXPECTED_Q5_ONLY = 7
PROCESS_ATOL = 1.0e-5


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _process_from_shift(log_shift):
    return np.asarray(
        jax.device_get(
            _locked_process(jnp.asarray(log_shift, dtype=jnp.float32))
        ),
        dtype=np.float64,
    )


def _assert_process(actual, expected, name):
    if not np.allclose(actual, expected, rtol=0.0, atol=PROCESS_ATOL):
        raise RuntimeError(
            f"{name} changed: {np.asarray(actual).tolist()} vs "
            f"{np.asarray(expected).tolist()}"
        )


def _assert_loss(actual, expected, name):
    if not np.isclose(actual, expected, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} changed: {actual} vs {expected}")


def _load_partial_rollout(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != tuple(CSV_FIELDS):
            raise RuntimeError("partial rollout CSV fields changed")
        rows = list(reader)
    if [int(row["update"]) for row in rows] != list(range(7)):
        raise RuntimeError("partial rollout must contain updates 0 through 6")

    shifts = {0: np.zeros((2,), dtype=np.float64)}
    _assert_process(
        _process_from_shift(shifts[0]),
        np.asarray((float(rows[0]["P"]), float(rows[0]["v"]))),
        "partial rollout update-0 process",
    )
    for update in range(1, 7):
        row = rows[update]
        direction = np.asarray(
            (float(row["direction_logP"]), float(row["direction_logv"])),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(direction)) or not np.isclose(
            np.linalg.norm(direction), 1.0, rtol=1.0e-9, atol=1.0e-9
        ):
            raise RuntimeError(f"partial rollout update-{update} direction is invalid")
        shifts[update] = shifts[update - 1] + FIXED_STEP * direction
        _assert_process(
            _process_from_shift(shifts[update]),
            np.asarray((float(row["P"]), float(row["v"]))),
            f"partial rollout update-{update} process",
        )
    return rows, shifts


def _validate_event_result(name, result, expected_process, expected_loss):
    _assert_process(result["process"], expected_process, f"{name} process")
    _assert_loss(result["loss"], expected_loss, f"{name} hard loss")
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event_hard differs from fired transition")
    if not np.array_equal(result["fired"], result["first_fire_step"] >= 0):
        raise RuntimeError(f"{name} fired set disagrees with firing steps")
    fired_steps = result["first_fire_step"][result["fired"]]
    if np.any((fired_steps < 1) | (fired_steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing step lies outside the simulation")


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    rollout_rows, shifts = _load_partial_rollout(arguments.partial_rollout)
    q5_expected_loss = float(rollout_rows[5]["hard_loss"])
    q6_expected_loss = float(rollout_rows[6]["hard_loss"])
    _assert_loss(q5_expected_loss, EXPECTED_Q5_LOSS, "partial rollout q5 loss")
    _assert_loss(q6_expected_loss, EXPECTED_Q6_LOSS, "partial rollout q6 loss")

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

    accepted = int(problem["bank"].accepted_count)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((accepted,), dtype=jnp.float32)
    event_forward, _, _ = _make_event_time_forward(problem, target, scales)
    event_compiled = jax.jit(event_forward).lower(zero_q, zero_timing).compile()
    q5 = _event_result(
        event_compiled(jnp.asarray(shifts[5], dtype=jnp.float32), zero_timing),
        accepted,
    )
    q6 = _event_result(
        event_compiled(jnp.asarray(shifts[6], dtype=jnp.float32), zero_timing),
        accepted,
    )
    _validate_event_result(
        "q5", q5, EXPECTED_Q5_PROCESS, q5_expected_loss
    )
    _validate_event_result(
        "q6", q6, EXPECTED_Q6_PROCESS, q6_expected_loss
    )

    q5_ids = np.flatnonzero(q5["fired"]).astype(np.int32)
    q6_ids = np.flatnonzero(q6["fired"]).astype(np.int32)
    common_ids = np.intersect1d(q5_ids, q6_ids, assume_unique=True).astype(
        np.int32
    )
    q6_only_ids = np.setdiff1d(q6_ids, q5_ids, assume_unique=True)
    q5_only_ids = np.setdiff1d(q5_ids, q6_ids, assume_unique=True)
    counts = (
        q5_ids.size,
        q6_ids.size,
        common_ids.size,
        q6_only_ids.size,
        q5_only_ids.size,
    )
    expected_counts = (
        EXPECTED_Q5_FIRED,
        EXPECTED_Q6_FIRED,
        EXPECTED_COMMON,
        EXPECTED_Q6_ONLY,
        EXPECTED_Q5_ONLY,
    )
    if counts != expected_counts:
        raise RuntimeError(f"q5/q6 fired-set counts changed: {counts}")
    if common_ids.size + q5_only_ids.size != q5_ids.size:
        raise RuntimeError("q5 fired-set accounting does not close")
    if common_ids.size + q6_only_ids.size != q6_ids.size:
        raise RuntimeError("q6 fired-set accounting does not close")
    print(
        json.dumps(
            {
                "event": "production_complete",
                "q5_loss": q5["loss"],
                "q6_loss": q6["loss"],
                "q5_fired_count": int(q5_ids.size),
                "q6_fired_count": int(q6_ids.size),
                "common_event_count": int(common_ids.size),
            }
        ),
        flush=True,
    )

    replay_forward, padded_count = _make_replay_forward(
        problem, target, scales, shifts[6]
    )
    selected = np.zeros((padded_count,), dtype=bool)
    selected[common_ids] = True
    q5_schedule = np.full((padded_count,), -1, dtype=np.int32)
    q6_schedule = np.full((padded_count,), -1, dtype=np.int32)
    q5_schedule[common_ids] = q5["first_fire_step"][common_ids]
    q6_schedule[common_ids] = q6["first_fire_step"][common_ids]
    for name, schedule in (("q5", q5_schedule), ("q6", q6_schedule)):
        selected_steps = schedule[common_ids]
        if np.any((selected_steps < 1) | (selected_steps > POC_N_STEPS)):
            raise RuntimeError(f"{name} common-event schedule is outside the simulation")

    compiled_replay = jax.jit(replay_forward).lower(
        jnp.asarray(q5_schedule), jnp.asarray(selected)
    ).compile()
    common_q5time = _run_replay(
        compiled_replay,
        jnp.asarray(q5_schedule),
        jnp.asarray(selected),
        int(common_ids.size),
        "common_q5time",
    )
    common_q6time = _run_replay(
        compiled_replay,
        jnp.asarray(q6_schedule),
        jnp.asarray(selected),
        int(common_ids.size),
        "common_q6time",
    )

    delta_total = q5["loss"] - q6["loss"]
    if not np.isfinite(delta_total) or delta_total <= 0.0:
        raise RuntimeError("q5-to-q6 hard-loss improvement is not positive")
    delta_timing = common_q5time["loss"] - common_q6time["loss"]
    timing_fraction = delta_timing / delta_total
    if not np.all(
        np.isfinite(
            (
                common_q5time["loss"],
                common_q6time["loss"],
                delta_timing,
                timing_fraction,
            )
        )
    ):
        raise FloatingPointError("replay loss or timing contribution is non-finite")

    attribution_valid = bool(
        common_q5time["implanted_count"] == EXPECTED_COMMON
        and common_q5time["skipped_count"] == 0
        and common_q6time["implanted_count"] == EXPECTED_COMMON
        and common_q6time["skipped_count"] == 0
    )
    if not attribution_valid:
        verdict = "inconclusive_skipped_common_events"
        threshold_result = None
        conclusion = (
            "At least one replay skipped a common event, so the controlled "
            "timing attribution is invalid and the 0.70 threshold is not applied."
        )
    elif timing_fraction >= 0.70:
        verdict = "common_event_timing_explains_most_under_fixed_q6_conditions"
        threshold_result = True
        conclusion = (
            "With q6 thermal history and the 206 common events fixed, the "
            "firing-time change explains most of the q5-to-q6 improvement."
        )
    else:
        verdict = "common_event_timing_below_0_70_under_fixed_q6_conditions"
        threshold_result = False
        conclusion = (
            "With q6 thermal history and the 206 common events fixed, the "
            "firing-time change does not explain 70 percent of the q5-to-q6 "
            "improvement."
        )

    report = {
        "points": {
            "q5": {
                "P_W": float(q5["process"][0]),
                "v_mm_per_s": float(q5["process"][1]),
                "hard_loss": q5["loss"],
            },
            "q6": {
                "P_W": float(q6["process"][0]),
                "v_mm_per_s": float(q6["process"][1]),
                "hard_loss": q6["loss"],
            },
        },
        "event_counts": {
            "q5_fired": int(q5_ids.size),
            "q6_fired": int(q6_ids.size),
            "common": int(common_ids.size),
            "q6_only": int(q6_only_ids.size),
            "q5_only": int(q5_only_ids.size),
        },
        "common_q5time_replay": common_q5time,
        "common_q6time_replay": common_q6time,
        "delta_total": float(delta_total),
        "delta_timing": float(delta_timing),
        "timing_fraction": float(timing_fraction),
        "attribution_valid": attribution_valid,
        "timing_fraction_at_least_0_70": threshold_result,
        "verdict": verdict,
        "conclusion": conclusion,
        "interpretation_scope": (
            "This controlled contrast fixes q6 thermal history and the 206 "
            "common events; it is not a complete decomposition of every "
            "q5-to-q6 change."
        ),
    }
    _write_json(reports / "q5_q6_timing_contribution.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "timing_fraction": float(timing_fraction),
                "attribution_valid": attribution_valid,
                "verdict": verdict,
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
    parser.add_argument("--partial-rollout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
