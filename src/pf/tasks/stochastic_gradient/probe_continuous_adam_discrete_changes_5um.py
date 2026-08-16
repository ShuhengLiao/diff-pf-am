"""Audit hard discrete changes at the first unstable continuous Adam steps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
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
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_time_nucleation_replay_5um import (
    _make_continuous_replay_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
)


TRANSITION_UPDATES = ((3, 4), (4, 5))


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {}
    for row in rows:
        update = int(row["update"])
        if update in indexed:
            raise RuntimeError(f"duplicate Adam update {update}")
        indexed[update] = {
            "update": update,
            "q": np.asarray(
                (float(row["q_logP"]), float(row["q_logv"])),
                dtype=np.float64,
            ),
            "process": np.asarray(
                (float(row["P"]), float(row["v"])), dtype=np.float64
            ),
            "loss": float(row["continuous_hard_loss"]),
            "fired_count": int(row["fired_events"]),
        }
    required = {value for pair in TRANSITION_UPDATES for value in pair}
    if not required.issubset(indexed):
        raise RuntimeError("Adam trajectory lacks update 3, 4, or 5")
    return indexed


def _validate_inputs(rows, summary):
    if int(summary["best_update"]) != 3:
        raise RuntimeError("continuous Adam best update changed")
    if int(summary["completed_updates"]) != 20:
        raise RuntimeError("continuous Adam rollout is incomplete")
    if summary["stop_reason"] != "completed_20_updates":
        raise RuntimeError("continuous Adam rollout did not complete normally")
    if not np.isclose(
        rows[3]["loss"],
        float(summary["best_continuous_loss"]),
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("update 3 does not match the summary best")
    for source_update, destination_update in TRANSITION_UPDATES:
        source = rows[source_update]
        destination = rows[destination_update]
        if destination["loss"] <= source["loss"]:
            raise RuntimeError("locked transition is not loss-increasing")
        if destination["fired_count"] != source["fired_count"]:
            raise RuntimeError("locked transition changed its fired count")


def _make_fixed_interval_crossing_evaluator(problem):
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    site_indices = stencil.site_linear_indices[:accepted]
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        problem["parameters"].mean_undercooling_K,
        problem["parameters"].std_undercooling_K,
    )[:accepted]
    melting = jnp.asarray(
        problem["config"].material.melting_temperature, dtype=jnp.float32
    )
    temperature = problem["temperature_for_process"]

    def evaluate(q, source_intervals):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        previous = jnp.reshape(temperature(0, process), (-1,))[
            site_indices
        ]
        valid = jnp.zeros((accepted,), dtype=bool)
        fractions = jnp.full((accepted,), jnp.nan, dtype=jnp.float32)

        def one_step(carry, step_id):
            prior, valid_value, fraction_value = carry
            following = jnp.reshape(
                temperature(step_id + 1, process), (-1,)
            )[site_indices]
            g0 = melting - prior - critical
            g1 = melting - following - critical
            due = source_intervals == step_id
            bracket = (
                (following < prior) & (g0 < 0.0) & (g1 >= 0.0)
            )
            denominator = g1 - g0
            safe_denominator = jnp.where(bracket, denominator, 1.0)
            candidate_fraction = -g0 / safe_denominator
            valid_value = jnp.where(due, bracket, valid_value)
            fraction_value = jnp.where(
                due & bracket, candidate_fraction, fraction_value
            )
            return (following, valid_value, fraction_value), None

        (_, valid, fractions), _ = jax.lax.scan(
            one_step,
            (previous, valid, fractions),
            jnp.arange(POC_N_STEPS, dtype=jnp.int32),
        )
        return valid, fractions

    return evaluate


def _device_record(device_result, row, accepted, name):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    values = jax.device_get((loss_device, aux_device))
    loss = float(np.asarray(values[0]))
    (
        process,
        fired,
        written,
        overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        diagnostics,
    ) = values[1]
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    diagnostics = {
        key: np.asarray(value) for key, value in diagnostics.items()
    }
    if not np.isclose(
        loss, row["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(f"{name} loss changed: {loss} vs {row['loss']}")
    if not np.allclose(
        np.asarray(process), row["process"], rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError(f"{name} process changed")
    if fired.shape != (accepted,) or written.shape != (accepted,):
        raise RuntimeError(f"{name} event array has the wrong shape")
    if int(np.count_nonzero(fired)) != row["fired_count"]:
        raise RuntimeError(f"{name} fired count changed")
    if not np.array_equal(fired, written):
        raise RuntimeError(f"{name} fired/written sets do not close")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError(f"{name} overflowed event capacity")
    if int(np.asarray(invalid_times)) != 0:
        raise RuntimeError(f"{name} has invalid event times")
    if int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError(f"{name} has event ordering errors")

    fired_ids = np.flatnonzero(fired).astype(np.int32)
    ranks = diagnostics["fire_rank"][fired_ids].astype(np.int32)
    if not np.array_equal(np.sort(ranks), np.arange(fired_ids.size)):
        raise RuntimeError(f"{name} firing ranks are not contiguous")
    sequence = fired_ids[np.argsort(ranks, kind="stable")]
    intervals = diagnostics["fire_interval"][sequence].astype(np.int32)
    fractions = diagnostics["fire_fraction"][sequence].astype(np.float64)
    times = intervals.astype(np.float64) + fractions
    if np.any((intervals < 0) | (intervals >= POC_N_STEPS)):
        raise RuntimeError(f"{name} firing interval lies outside the run")
    if not np.all(np.isfinite(fractions)) or np.any(
        (fractions < 0.0) | (fractions > 1.0)
    ):
        raise RuntimeError(f"{name} firing fraction is invalid")
    if np.any(times[1:] < times[:-1]):
        raise RuntimeError(f"{name} complete firing order is not chronological")
    tied = times[1:] == times[:-1]
    if np.any(tied & (sequence[1:] < sequence[:-1])):
        raise RuntimeError(f"{name} simultaneous event order changed")
    if int(np.asarray(diagnostics["next_fire_rank"])) != fired_ids.size:
        raise RuntimeError(f"{name} final firing rank disagrees with count")
    return {
        "name": name,
        "update": row["update"],
        "q": row["q"],
        "process": np.asarray(process, dtype=np.float64),
        "loss": loss,
        "fired": fired,
        "written": written,
        "fired_ids": fired_ids,
        "fire_sequence": sequence,
        "diagnostics": diagnostics,
        "max_crossings": int(np.asarray(max_crossings)),
    }


def _validate_default_aux(default_result, diagnostic_record, accepted):
    loss_device, aux_device = default_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    if not np.isclose(
        float(np.asarray(loss)),
        diagnostic_record["loss"],
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("diagnostic mode changed the default primal")
    if len(aux) != 7:
        raise RuntimeError("default continuous aux contract changed")
    if not np.array_equal(
        np.asarray(aux[1], dtype=bool), diagnostic_record["fired"]
    ):
        raise RuntimeError("diagnostic mode changed the default fired set")
    if not np.array_equal(
        np.asarray(aux[2], dtype=bool), diagnostic_record["written"]
    ):
        raise RuntimeError("diagnostic mode changed the default written set")
    if np.asarray(aux[1]).shape != (accepted,):
        raise RuntimeError("default fired-set shape changed")


def _event_state(record, event_id):
    diagnostics = record["diagnostics"]
    fired = bool(record["fired"][event_id])
    intrinsic_count = int(
        diagnostics["intrinsic_crossing_count"][event_id]
    )
    if fired:
        interval = int(diagnostics["fire_interval"][event_id])
        fraction = float(diagnostics["fire_fraction"][event_id])
        return {
            "event_id": int(event_id),
            "fired": True,
            "intrinsic_crossing_count": intrinsic_count,
            "selected_crossing": "actual_fire",
            "interval": interval,
            "fraction": fraction,
            "continuous_time": interval + fraction,
            "armed": bool(diagnostics["fire_armed"][event_id]),
            "prior_captured": bool(
                diagnostics["fire_prior_captured"][event_id]
            ),
            "q_nucleation_pass": bool(
                diagnostics["fire_qpass"][event_id]
            ),
        }
    interval = int(diagnostics["first_crossing_interval"][event_id])
    if intrinsic_count <= 0 or interval < 0:
        return {
            "event_id": int(event_id),
            "fired": False,
            "intrinsic_crossing_count": intrinsic_count,
            "selected_crossing": "unavailable",
            "interval": None,
            "fraction": None,
            "continuous_time": None,
            "armed": None,
            "prior_captured": None,
            "q_nucleation_pass": None,
        }
    fraction = float(diagnostics["first_crossing_fraction"][event_id])
    qpass_known = bool(
        diagnostics["first_crossing_qpass_known"][event_id]
    )
    return {
        "event_id": int(event_id),
        "fired": False,
        "intrinsic_crossing_count": intrinsic_count,
        "selected_crossing": "first_intrinsic",
        "interval": interval,
        "fraction": fraction,
        "continuous_time": interval + fraction,
        "armed": bool(diagnostics["first_crossing_armed"][event_id]),
        "prior_captured": bool(
            diagnostics["first_crossing_prior_captured"][event_id]
        ),
        "q_nucleation_pass": (
            bool(diagnostics["first_crossing_qpass"][event_id])
            if qpass_known
            else None
        ),
    }


def _compare_discrete_choices(source, destination):
    source_ids = source["fired_ids"]
    destination_ids = destination["fired_ids"]
    common = np.intersect1d(source_ids, destination_ids, assume_unique=True)
    new = np.setdiff1d(destination_ids, source_ids, assume_unique=True)
    lost = np.setdiff1d(source_ids, destination_ids, assume_unique=True)
    source_intervals = source["diagnostics"]["fire_interval"][common]
    destination_intervals = destination["diagnostics"]["fire_interval"][
        common
    ]
    interval_changed = common[source_intervals != destination_intervals]

    common_mask = np.zeros(source["fired"].shape, dtype=bool)
    common_mask[common] = True
    source_common_order = source["fire_sequence"][
        common_mask[source["fire_sequence"]]
    ]
    destination_common_order = destination["fire_sequence"][
        common_mask[destination["fire_sequence"]]
    ]
    if not np.array_equal(np.sort(source_common_order), common):
        raise RuntimeError("source common order is incomplete")
    if not np.array_equal(np.sort(destination_common_order), common):
        raise RuntimeError("destination common order is incomplete")
    source_position = np.empty(source["fired"].shape, dtype=np.int32)
    destination_position = np.empty(source["fired"].shape, dtype=np.int32)
    source_position[source_common_order] = np.arange(common.size)
    destination_position[destination_common_order] = np.arange(common.size)
    rank_changed = common[
        source_position[common] != destination_position[common]
    ]
    changed_states = []
    for event_id in np.concatenate((new, lost)):
        changed_states.append(
            {
                "event_id": int(event_id),
                "change": "new" if event_id in set(new.tolist()) else "lost",
                "source": _event_state(source, int(event_id)),
                "destination": _event_state(destination, int(event_id)),
            }
        )
    return {
        "common_count": int(common.size),
        "new_ids": new.astype(int).tolist(),
        "lost_ids": lost.astype(int).tolist(),
        "crossing_interval": {
            "unchanged_count": int(common.size - interval_changed.size),
            "changed_count": int(interval_changed.size),
            "changed_ids": interval_changed.astype(int).tolist(),
        },
        "common_event_order": {
            "identical": bool(
                np.array_equal(source_common_order, destination_common_order)
            ),
            "rank_changed_count": int(rank_changed.size),
            "rank_changed_ids": rank_changed.astype(int).tolist(),
        },
        "new_lost_event_states": changed_states,
    }


def _source_intervals(record, accepted):
    intervals = np.full((accepted,), -1, dtype=np.int32)
    intervals[record["fired_ids"]] = record["diagnostics"][
        "fire_interval"
    ][record["fired_ids"]]
    return intervals


def _prepare_source_choice_schedule(
    source, destination_valid, destination_fraction, capacity
):
    sequence = source["fire_sequence"]
    intervals = source["diagnostics"]["fire_interval"][sequence].astype(
        np.int32
    )
    valid = np.asarray(destination_valid, dtype=bool)[sequence]
    fractions = np.asarray(destination_fraction, dtype=np.float64)[sequence]
    invalid_bracket = sequence[~valid]
    invalid_fraction = sequence[
        valid & ((~np.isfinite(fractions)) | (fractions < 0.0) | (fractions > 1.0))
    ]
    times = intervals.astype(np.float64) + fractions
    order_bad = np.zeros(sequence.shape, dtype=bool)
    if sequence.size > 1:
        bad_pairs = times[1:] < times[:-1]
        order_bad[1:] |= bad_pairs
        order_bad[:-1] |= bad_pairs
    invalid_order = sequence[order_bad]
    invalid_reasons = []
    if invalid_bracket.size:
        invalid_reasons.append("missing_destination_crossing_in_source_interval")
    if invalid_fraction.size:
        invalid_reasons.append("invalid_destination_crossing_fraction")
    if invalid_order.size:
        invalid_reasons.append("destination_times_violate_source_order")
    validation = {
        "valid": not invalid_reasons,
        "reasons": invalid_reasons,
        "missing_bracket_ids": invalid_bracket.astype(int).tolist(),
        "invalid_fraction_ids": invalid_fraction.astype(int).tolist(),
        "order_violation_ids": np.unique(invalid_order).astype(int).tolist(),
    }
    if invalid_reasons:
        return None, validation

    dense_ids = np.zeros((POC_N_STEPS, capacity), dtype=np.int32)
    dense_fractions = np.ones(
        (POC_N_STEPS, capacity), dtype=np.float32
    )
    dense_valid = np.zeros((POC_N_STEPS, capacity), dtype=bool)
    per_interval = np.zeros((POC_N_STEPS,), dtype=np.int32)
    for event_id, interval, fraction in zip(
        sequence, intervals, fractions, strict=True
    ):
        slot = int(per_interval[interval])
        if slot >= capacity:
            validation["valid"] = False
            validation["reasons"].append("source_order_exceeds_capacity")
            return None, validation
        dense_ids[interval, slot] = int(event_id)
        dense_fractions[interval, slot] = float(fraction)
        dense_valid[interval, slot] = True
        per_interval[interval] += 1
    schedule = {
        "ids": dense_ids,
        "fractions": dense_fractions,
        "valid": dense_valid,
        "event_count": int(sequence.size),
        "maximum_events_in_one_interval": int(np.max(per_interval)),
    }
    return schedule, validation


def _run_source_choice_replay(
    compiled, destination_q, schedule, source_count
):
    devices = compiled(
        jnp.asarray(destination_q - Q13, dtype=jnp.float32),
        jnp.asarray(schedule["ids"], dtype=jnp.int32),
        jnp.asarray(schedule["fractions"], dtype=jnp.float32),
        jnp.asarray(schedule["valid"], dtype=bool),
    )
    devices[0].block_until_ready()
    loss, process, scheduled, written = jax.device_get(devices)
    record = {
        "loss": float(np.asarray(loss)),
        "P_W": float(np.asarray(process)[0]),
        "v_mm_per_s": float(np.asarray(process)[1]),
        "scheduled_event_count": int(np.asarray(scheduled)),
        "written_event_count": int(np.asarray(written)),
        "maximum_events_in_one_interval": schedule[
            "maximum_events_in_one_interval"
        ],
    }
    record["valid"] = (
        np.isfinite(record["loss"])
        and record["scheduled_event_count"] == source_count
        and record["written_event_count"] == source_count
    )
    if not record["valid"]:
        record["invalid_reason"] = "source_events_not_fully_scheduled_and_written"
    return record


def _transition_verdict(source, destination, comparison, replay):
    observed = []
    if comparison["new_ids"] or comparison["lost_ids"]:
        observed.append("fired_set")
    if comparison["crossing_interval"]["changed_count"]:
        observed.append("crossing_interval")
    if not comparison["common_event_order"]["identical"]:
        observed.append("event_order")
    state_rows = comparison["new_lost_event_states"]
    if any(
        row["source"]["q_nucleation_pass"]
        != row["destination"]["q_nucleation_pass"]
        or row["source"]["prior_captured"]
        != row["destination"]["prior_captured"]
        for row in state_rows
    ):
        observed.append("qmax_or_capture")
    if replay is None or not replay["valid"]:
        verdict = "inconclusive_source_choice_replay_invalid"
    elif replay["loss"] < source["loss"] < destination["loss"]:
        verdict = "hard_discrete_choices_changed_a_descent_into_an_increase"
    elif replay["loss"] >= source["loss"]:
        verdict = "source_choices_replay_also_left_the_local_descent_region"
    else:
        verdict = "destination_full_did_not_match_a_simple_branch_split"
    return {"verdict": verdict, "observed_discrete_changes": observed}


def _endpoint_json(record):
    return {
        "update": record["update"],
        "q": record["q"].tolist(),
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "continuous_hard_loss": record["loss"],
        "fired_event_count": int(record["fired_ids"].size),
        "maximum_intrinsic_crossings_in_one_interval": record[
            "max_crossings"
        ],
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(arguments.adam_trajectory)
    summary = _load_json(arguments.adam_summary)
    _validate_inputs(rows, summary)
    capacity = int(summary["capacity"])
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(
        target["frozen"]["boundary_soft_roi"], device="cpu"
    )
    accepted = int(problem["bank"].accepted_count)
    q_sample = jnp.asarray(rows[3]["q"], dtype=jnp.float32)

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
    crossing_evaluator = _make_fixed_interval_crossing_evaluator(problem)
    crossing_compiled = jax.jit(crossing_evaluator).lower(
        q_sample, jnp.full((accepted,), -1, dtype=jnp.int32)
    ).compile()
    replay_forward = _make_continuous_replay_forward(
        problem, target, scales, capacity
    )
    replay_compiled = jax.jit(replay_forward).lower(
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.zeros((POC_N_STEPS, capacity), dtype=jnp.int32),
        jnp.ones((POC_N_STEPS, capacity), dtype=jnp.float32),
        jnp.zeros((POC_N_STEPS, capacity), dtype=bool),
    ).compile()

    records = {}
    for update in (3, 4, 5):
        record = _device_record(
            diagnostic_compiled(
                jnp.asarray(rows[update]["q"], dtype=jnp.float32)
            ),
            rows[update],
            accepted,
            f"update_{update}",
        )
        records[update] = record
        print(
            json.dumps(
                {
                    "event": "endpoint",
                    **_endpoint_json(record),
                }
            ),
            flush=True,
        )
    _validate_default_aux(
        default_compiled(q_sample), records[3], accepted
    )

    transition_reports = []
    for source_update, destination_update in TRANSITION_UPDATES:
        source = records[source_update]
        destination = records[destination_update]
        comparison = _compare_discrete_choices(source, destination)
        source_intervals = _source_intervals(source, accepted)
        destination_valid, destination_fractions = jax.device_get(
            crossing_compiled(
                jnp.asarray(destination["q"], dtype=jnp.float32),
                jnp.asarray(source_intervals, dtype=jnp.int32),
            )
        )
        schedule, schedule_validation = _prepare_source_choice_schedule(
            source,
            destination_valid,
            destination_fractions,
            capacity,
        )
        replay = None
        attribution_valid = False
        if schedule_validation["valid"]:
            replay = _run_source_choice_replay(
                replay_compiled,
                destination["q"],
                schedule,
                int(source["fired_ids"].size),
            )
            attribution_valid = bool(replay["valid"])
        verdict = _transition_verdict(
            source, destination, comparison, replay
        )
        transition_report = {
            "name": f"update_{source_update}_to_{destination_update}",
            "source": _endpoint_json(source),
            "destination": _endpoint_json(destination),
            "discrete_choices": comparison,
            "source_choice_schedule_validation": schedule_validation,
            "source_choice_replay": replay,
            "replay_attribution_valid": attribution_valid,
            **verdict,
        }
        transition_reports.append(transition_report)
        print(
            json.dumps(
                {
                    "event": "transition",
                    "name": transition_report["name"],
                    "replay_attribution_valid": attribution_valid,
                    **verdict,
                }
            ),
            flush=True,
        )

    report = {
        "scope": "existing_continuous_adam_updates_3_4_5_only",
        "default_forward_contract_unchanged": True,
        "capacity": capacity,
        "transitions": transition_reports,
        "no_new_parameter_points": True,
        "no_gradient_optimizer_or_surrogate": True,
    }
    _write_json(
        reports / "continuous_adam_discrete_change_audit.json", report
    )
    print(json.dumps({"event": "complete"}), flush=True)


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--tesr",
        type=Path,
        default=Path("data/neper/ex2_full_5um/raster.tesr"),
    )
    value.add_argument("--target", type=Path, required=True)
    value.add_argument("--normalization", type=Path, required=True)
    value.add_argument("--adam-trajectory", type=Path, required=True)
    value.add_argument("--adam-summary", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
