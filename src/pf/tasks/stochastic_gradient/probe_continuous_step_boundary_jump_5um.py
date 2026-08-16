"""Isolate lifecycle-order effects at four continuous event boundaries."""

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
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_boundary_lifecycle_replay_forward,
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_adam_path_smoothness_5um import (
    _forward_record,
)


ALPHA0 = 0.0
ALPHA0125 = 0.125
BOUNDARY_EVENT_PAIRS = (
    (5627, 3800),
    (6394, 3932),
    (6935, 3468),
    (7034, 3573),
)
EXPECTED_ALPHA0_LOSS = 1.303039789199829
EXPECTED_ALPHA0125_LOSS = 1.3123390674591064


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _path_point(report, alpha):
    matches = [
        value
        for value in report["points"]
        if float(value["alpha"]) == float(alpha)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"path report has {len(matches)} alpha={alpha} points")
    return matches[0]


def _validate_path_input(report):
    if report["verdict"] != "ordinal_stable_manual_loss_shape_review_required":
        raise RuntimeError("path smoothness input verdict changed")
    if not report["path_fired_set_and_order_stable"]:
        raise RuntimeError("path input fired set/order is not stable")
    endpoint = report["endpoint_validation"]
    if (
        not endpoint["fired_ids_identical"]
        or not endpoint["complete_order_identical"]
        or int(endpoint["interval_changed_count"]) != 69
    ):
        raise RuntimeError("path endpoint validation changed")
    ordinal = report["crossing_ordinal_analysis"]
    if not ordinal["all_ordinals_unchanged"]:
        raise RuntimeError("path input contains a crossing ordinal change")
    alpha0 = _path_point(report, ALPHA0)
    alpha0125 = _path_point(report, ALPHA0125)
    if not np.isclose(
        float(alpha0["continuous_hard_loss"]),
        EXPECTED_ALPHA0_LOSS,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0 input loss changed")
    if not np.isclose(
        float(alpha0125["continuous_hard_loss"]),
        EXPECTED_ALPHA0125_LOSS,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0.125 input loss changed")
    if int(alpha0["fired_event_count"]) != 202 or int(
        alpha0125["fired_event_count"]
    ) != 202:
        raise RuntimeError("locked path point fired count changed")
    if alpha0["fired_ids"] != alpha0125["fired_ids"]:
        raise RuntimeError("locked path point fired IDs changed")
    if alpha0["complete_firing_order"] != alpha0125[
        "complete_firing_order"
    ]:
        raise RuntimeError("locked path point complete order changed")
    return alpha0, alpha0125


def _locked_crossing_rows(report):
    by_id = {
        int(value["event_id"]): value
        for value in report["crossing_ordinal_analysis"]["events"]
    }
    rows = []
    for boundary, event_id in BOUNDARY_EVENT_PAIRS:
        if event_id not in by_id:
            raise RuntimeError(f"event {event_id} lacks ordinal history")
        event = by_id[event_id]
        points = {
            float(value["alpha"]): value for value in event["trajectory"]
        }
        left = points[ALPHA0]
        right = points[ALPHA0125]
        if int(left["crossing_ordinal"]) != int(right["crossing_ordinal"]):
            raise RuntimeError(f"event {event_id} changed crossing ordinal")
        if int(left["crossing_interval"]) != boundary - 1:
            raise RuntimeError(f"event {event_id} alpha=0 interval changed")
        if int(right["crossing_interval"]) != boundary:
            raise RuntimeError(f"event {event_id} alpha=0.125 interval changed")
        if not (
            float(left["continuous_firing_time"]) < boundary
            < float(right["continuous_firing_time"])
        ):
            raise RuntimeError(f"event {event_id} does not cross boundary")
        rows.append(
            {
                "event_id": event_id,
                "integer_boundary": boundary,
                "alpha0": {
                    "continuous_firing_time": float(
                        left["continuous_firing_time"]
                    ),
                    "crossing_interval": int(left["crossing_interval"]),
                    "crossing_ordinal": int(left["crossing_ordinal"]),
                },
                "alpha0125": {
                    "continuous_firing_time": float(
                        right["continuous_firing_time"]
                    ),
                    "crossing_interval": int(right["crossing_interval"]),
                    "crossing_ordinal": int(right["crossing_ordinal"]),
                },
            }
        )
    return rows


def _build_schedule(point, capacity):
    events = sorted(point["fired_events"], key=lambda value: value["firing_rank"])
    if len(events) != 202:
        raise RuntimeError("fixed schedule does not contain 202 events")
    event_ids = np.zeros((POC_N_STEPS, capacity), dtype=np.int32)
    fractions = np.ones((POC_N_STEPS, capacity), dtype=np.float32)
    valid = np.zeros((POC_N_STEPS, capacity), dtype=bool)
    per_interval = np.zeros((POC_N_STEPS,), dtype=np.int32)
    for event in events:
        interval = int(event["crossing_interval"])
        fraction = float(event["crossing_fraction"])
        if interval < 0 or interval >= POC_N_STEPS:
            raise RuntimeError("fixed event interval lies outside the simulation")
        if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
            raise RuntimeError("fixed event fraction is invalid")
        slot = int(per_interval[interval])
        if slot >= capacity:
            raise RuntimeError("fixed schedule exceeds event capacity")
        event_ids[interval, slot] = int(event["event_id"])
        fractions[interval, slot] = fraction
        valid[interval, slot] = True
        per_interval[interval] += 1
    for boundary, event_id in BOUNDARY_EVENT_PAIRS:
        indices = np.flatnonzero(valid[boundary])
        if indices.size != 1:
            raise RuntimeError(
                f"boundary interval {boundary} contains {indices.size} events"
            )
        if int(event_ids[boundary, indices[0]]) != event_id:
            raise RuntimeError(f"boundary {boundary} contains the wrong event")
    return {
        "event_ids": event_ids,
        "fractions": fractions,
        "valid": valid,
        "maximum_events_in_one_interval": int(np.max(per_interval)),
    }


def _validate_default_result(device_result, expected, accepted, name):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    if len(aux) != 7:
        raise RuntimeError("default continuous aux contract changed")
    if not np.isclose(
        float(np.asarray(loss)), expected["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(f"{name} default continuous loss changed")
    if np.asarray(aux[1]).shape != (accepted,):
        raise RuntimeError("default fired-set shape changed")
    if not np.array_equal(np.asarray(aux[1], dtype=bool), expected["fired"]):
        raise RuntimeError(f"{name} default fired set changed")
    if not np.array_equal(np.asarray(aux[2], dtype=bool), expected["fired"]):
        raise RuntimeError(f"{name} default written set changed")


def _replay_record(device_result, expected_point, name):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        attempted,
        delayed_target_failures,
        pending_active,
        invalid_times,
        ordering_errors,
        maximum_events,
        diagnostics,
    ) = aux
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    attempted = np.asarray(attempted, dtype=bool)
    expected_ids = np.asarray(expected_point["fired_ids"], dtype=np.int32)
    expected_mask = np.zeros(fired.shape, dtype=bool)
    expected_mask[expected_ids] = True
    diagnostics = {key: np.asarray(value) for key, value in diagnostics.items()}
    ranks = diagnostics["fire_rank"][expected_ids].astype(np.int32)
    rank_valid = np.array_equal(np.sort(ranks), np.arange(expected_ids.size))
    sequence = expected_ids[np.argsort(ranks, kind="stable")]
    expected_sequence = np.asarray(
        expected_point["complete_firing_order"], dtype=np.int32
    )
    order_match = bool(rank_valid and np.array_equal(sequence, expected_sequence))
    expected_events = {
        int(value["event_id"]): value for value in expected_point["fired_events"]
    }
    time_errors = []
    for event_id in expected_ids:
        expected = expected_events[int(event_id)]
        interval = int(diagnostics["fire_interval"][event_id])
        fraction = float(diagnostics["fire_fraction"][event_id])
        if interval != int(expected["crossing_interval"]):
            time_errors.append(int(event_id))
            continue
        if not np.isclose(
            fraction,
            float(expected["crossing_fraction"]),
            rtol=0.0,
            atol=1.0e-6,
        ):
            time_errors.append(int(event_id))
    record = {
        "name": name,
        "loss": float(np.asarray(loss)),
        "P_W": float(np.asarray(process)[0]),
        "v_mm_per_s": float(np.asarray(process)[1]),
        "fired_count": int(np.count_nonzero(fired)),
        "written_count": int(np.count_nonzero(written)),
        "locked_schedule_event_count": int(expected_ids.size),
        "attempted_event_id_count": int(np.count_nonzero(attempted)),
        "fired_ids_match": bool(np.array_equal(fired, expected_mask)),
        "written_ids_match": bool(np.array_equal(written, expected_mask)),
        "complete_firing_order_match": order_match,
        "continuous_firing_times_match": not time_errors,
        "continuous_firing_time_mismatch_ids": time_errors,
        "delayed_target_failures": int(np.asarray(delayed_target_failures)),
        "pending_active_at_end": bool(np.asarray(pending_active)),
        "invalid_event_times": int(np.asarray(invalid_times)),
        "ordering_errors": int(np.asarray(ordering_errors)),
        "maximum_events_in_one_interval": int(np.asarray(maximum_events)),
    }
    record["valid"] = bool(
        np.isfinite(record["loss"])
        and record["fired_ids_match"]
        and record["written_ids_match"]
        and record["complete_firing_order_match"]
        and record["continuous_firing_times_match"]
        and record["delayed_target_failures"] == 0
        and not record["pending_active_at_end"]
        and record["invalid_event_times"] == 0
        and record["ordering_errors"] == 0
    )
    return record, diagnostics


def _boundary_report(diagnostics, fired_ids):
    if not np.all(diagnostics["recorded"]):
        raise RuntimeError("not all locked boundaries were recorded")
    result = []
    for index, (boundary, event_id) in enumerate(BOUNDARY_EVENT_PAIRS):
        armed_ids = fired_ids[
            diagnostics["armed_changed"][index, fired_ids]
        ]
        captured_ids = fired_ids[
            diagnostics["captured_changed"][index, fired_ids]
        ]
        result.append(
            {
                "event_id": event_id,
                "integer_boundary": boundary,
                "before_lifecycle": {
                    "armed": bool(diagnostics["pre_armed"][index]),
                    "captured": bool(diagnostics["pre_captured"][index]),
                    "fired": bool(diagnostics["pre_fired"][index]),
                    "q_site": float(diagnostics["q_site"][index]),
                    "q_nucleation_pass": bool(
                        diagnostics["q_nucleation_pass"][index]
                    ),
                },
                "after_baseline_lifecycle": {
                    "armed": bool(diagnostics["post_armed"][index]),
                    "captured": bool(diagnostics["post_captured"][index]),
                    "fired": bool(diagnostics["post_fired"][index]),
                    "q_site": float(diagnostics["q_site"][index]),
                    "q_nucleation_pass": bool(
                        diagnostics["q_nucleation_pass"][index]
                    ),
                },
                "armed_changed_count_among_202": int(armed_ids.size),
                "armed_changed_ids_among_202": armed_ids.astype(int).tolist(),
                "captured_changed_count_among_202": int(captured_ids.size),
                "captured_changed_ids_among_202": captured_ids.astype(int).tolist(),
            }
        )
    return result


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    path_report = _load_json(arguments.path_smoothness)
    alpha0_input, alpha0125_input = _validate_path_input(path_report)
    crossing_rows = _locked_crossing_rows(path_report)
    q0 = np.asarray(alpha0_input["q"], dtype=np.float64)
    q0125 = np.asarray(alpha0125_input["q"], dtype=np.float64)
    capacity = int(path_report["capacity"])
    schedule = _build_schedule(alpha0125_input, capacity)

    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)
    q_sample = jnp.asarray(q0, dtype=jnp.float32)

    diagnostic_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_event_diagnostics=True,
    )
    diagnostic_compiled = jax.jit(diagnostic_forward).lower(q_sample).compile()
    default_forward = make_continuous_hard_forward(
        problem, target, scales, capacity
    )
    default_compiled = jax.jit(default_forward).lower(q_sample).compile()
    dynamic_records = []
    for alpha, q, expected_loss in (
        (ALPHA0, q0, EXPECTED_ALPHA0_LOSS),
        (ALPHA0125, q0125, EXPECTED_ALPHA0125_LOSS),
    ):
        record = _forward_record(
            diagnostic_compiled(jnp.asarray(q, dtype=jnp.float32)),
            q,
            alpha,
            accepted,
        )
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"alpha={alpha} dynamic baseline loss changed")
        dynamic_records.append(record)
        _validate_default_result(
            default_compiled(jnp.asarray(q, dtype=jnp.float32)),
            record,
            accepted,
            f"alpha_{alpha}",
        )
    if not np.array_equal(
        dynamic_records[0]["fired_ids"], dynamic_records[1]["fired_ids"]
    ) or not np.array_equal(
        dynamic_records[0]["fire_sequence"],
        dynamic_records[1]["fire_sequence"],
    ):
        raise RuntimeError("dynamic baseline fired set/order changed")

    boundary_steps = tuple(value[0] for value in BOUNDARY_EVENT_PAIRS)
    boundary_events = tuple(value[1] for value in BOUNDARY_EVENT_PAIRS)
    replay_forward = make_boundary_lifecycle_replay_forward(
        problem,
        target,
        scales,
        capacity,
        boundary_steps,
        boundary_events,
    )
    replay_compiled = jax.jit(replay_forward).lower(
        jnp.asarray(q0125, dtype=jnp.float32),
        jnp.asarray(dynamic_records[1]["fired"], dtype=bool),
        jnp.zeros((len(BOUNDARY_EVENT_PAIRS),), dtype=bool),
    ).compile()
    replay_arguments = (
        jnp.asarray(q0125, dtype=jnp.float32),
        jnp.asarray(dynamic_records[1]["fired"], dtype=bool),
    )
    baseline_replay, baseline_diagnostics = _replay_record(
        replay_compiled(
            *replay_arguments,
            jnp.zeros((len(BOUNDARY_EVENT_PAIRS),), dtype=bool),
        ),
        alpha0125_input,
        "alpha0125_fixed_schedule_baseline",
    )
    if not baseline_replay["valid"] or not np.isclose(
        baseline_replay["loss"],
        dynamic_records[1]["loss"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("fixed-schedule baseline did not reproduce alpha=0.125")
    delayed_replay, _ = _replay_record(
        replay_compiled(
            *replay_arguments,
            jnp.ones((len(BOUNDARY_EVENT_PAIRS),), dtype=bool),
        ),
        alpha0125_input,
        "alpha0125_delayed_lifecycle",
    )

    boundary_states = _boundary_report(
        baseline_diagnostics, dynamic_records[1]["fired_ids"]
    )
    alpha0_loss = dynamic_records[0]["loss"]
    baseline_loss = dynamic_records[1]["loss"]
    baseline_jump = baseline_loss - alpha0_loss
    delayed_loss = delayed_replay["loss"]
    delayed_jump = delayed_loss - alpha0_loss
    recovered_jump = baseline_jump - delayed_jump
    recovery_fraction = recovered_jump / baseline_jump
    attribution_valid = bool(delayed_replay["valid"])
    report = {
        "scope": "existing_alpha_0_and_alpha_0.125_only",
        "locked_crossings": crossing_rows,
        "fixed_schedule": {
            "event_count": 202,
            "maximum_events_in_one_interval": schedule[
                "maximum_events_in_one_interval"
            ],
            "locked_boundary_intervals_each_contain_only_target": True,
        },
        "alpha0_baseline_loss": alpha0_loss,
        "alpha0125_baseline_loss": baseline_loss,
        "alpha0125_fixed_schedule_baseline": baseline_replay,
        "alpha0125_delayed_lifecycle": delayed_replay,
        "delayed_lifecycle_loss": delayed_loss,
        "baseline_jump": baseline_jump,
        "delayed_lifecycle_jump": delayed_jump,
        "recovered_jump": recovered_jump,
        "recovery_fraction_unclipped": recovery_fraction,
        "boundary_states": boundary_states,
        "attribution_valid": attribution_valid,
        "interpretation": (
            "manual_attribution_required"
            if attribution_valid
            else "invalid_or_inconclusive"
        ),
        "pending_lifecycle_uses_original_boundary_snapshot": True,
        "no_gradient_optimizer_or_forward_physics_change": True,
    }
    _write_json(reports / "continuous_step_boundary_jump.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "alpha0_loss": alpha0_loss,
                "alpha0125_baseline_loss": baseline_loss,
                "delayed_lifecycle_loss": delayed_loss,
                "baseline_jump": baseline_jump,
                "delayed_lifecycle_jump": delayed_jump,
                "recovery_fraction_unclipped": recovery_fraction,
                "attribution_valid": attribution_valid,
            }
        ),
        flush=True,
    )


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--path-smoothness", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
