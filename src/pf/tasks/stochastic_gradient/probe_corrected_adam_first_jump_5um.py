"""Audit the actual corrected-Adam update 3 to 4 path."""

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
from src.pf.tasks.stochastic_gradient.continuous_time_hard_forward_5um import (
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_adam_discrete_changes_5um import (
    _event_state,
    _validate_default_aux,
)
from src.pf.tasks.stochastic_gradient.probe_continuous_adam_path_smoothness_5um import (
    CROSSING_MATCH_ATOL,
    _make_crossing_collector,
    _make_crossing_counter,
)


ALPHAS = tuple(index / 8.0 for index in range(9))
SOURCE_UPDATE = 3
DESTINATION_UPDATE = 4


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_endpoints(path):
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            update = int(row["update"])
            if update not in (SOURCE_UPDATE, DESTINATION_UPDATE):
                continue
            rows[update] = {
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
    if set(rows) != {SOURCE_UPDATE, DESTINATION_UPDATE}:
        raise RuntimeError("Adam trajectory lacks update 3 or 4")
    return rows


def _validate_inputs(rows, summary):
    if int(summary["completed_updates"]) != 20:
        raise RuntimeError("corrected Adam rollout is incomplete")
    if summary["stop_reason"] != "completed_20_updates":
        raise RuntimeError("corrected Adam rollout did not finish normally")
    if int(summary["best_update"]) != SOURCE_UPDATE:
        raise RuntimeError("corrected Adam best update is not 3")
    if not np.isclose(
        rows[SOURCE_UPDATE]["loss"],
        float(summary["best_continuous_loss"]),
        rtol=0.0,
        atol=0.0,
    ):
        raise RuntimeError("update 3 does not match the summary best")
    if rows[DESTINATION_UPDATE]["loss"] <= rows[SOURCE_UPDATE]["loss"]:
        raise RuntimeError("locked update 3 to 4 transition is not increasing")
    if (
        rows[DESTINATION_UPDATE]["fired_count"]
        != rows[SOURCE_UPDATE]["fired_count"]
    ):
        raise RuntimeError("locked update 3 to 4 fired count changed")


def _interpolated_q(source, destination, alpha):
    return np.asarray(
        source.astype(np.float64)
        + np.float64(alpha)
        * (destination.astype(np.float64) - source.astype(np.float64)),
        dtype=np.float32,
    )


def _forward_record(device_result, q, alpha, accepted):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    (
        process,
        fired,
        written,
        overflow,
        max_crossings,
        invalid_times,
        ordering_errors,
        diagnostics,
    ) = aux
    loss = float(np.asarray(loss))
    process = np.asarray(process, dtype=np.float64)
    fired = np.asarray(fired, dtype=bool)
    written = np.asarray(written, dtype=bool)
    diagnostics = {
        key: np.asarray(value) for key, value in diagnostics.items()
    }
    captured = np.asarray(diagnostics["final_captured"], dtype=bool)
    if fired.shape != (accepted,) or written.shape != (accepted,):
        raise RuntimeError("continuous event arrays have the wrong shape")
    if captured.shape != (accepted,):
        raise RuntimeError("final captured mask has the wrong shape")
    if not np.isfinite(loss) or not np.all(np.isfinite(process)):
        raise RuntimeError("continuous forward is non-finite")
    if not np.array_equal(fired, written):
        raise RuntimeError("fired and written event sets do not close")
    if np.any(fired & captured):
        raise RuntimeError("final fired and captured sets overlap")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError("continuous forward overflowed event capacity")
    if int(np.asarray(invalid_times)) != 0:
        raise RuntimeError("continuous forward has invalid event times")
    if int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError("continuous forward has event ordering errors")

    fired_ids = np.flatnonzero(fired).astype(np.int32)
    ranks = diagnostics["fire_rank"][fired_ids].astype(np.int32)
    if not np.array_equal(np.sort(ranks), np.arange(fired_ids.size)):
        raise RuntimeError("firing ranks are not contiguous")
    sequence = fired_ids[np.argsort(ranks, kind="stable")]
    intervals = diagnostics["fire_interval"][sequence].astype(np.int32)
    fractions = diagnostics["fire_fraction"][sequence].astype(np.float64)
    times = intervals.astype(np.float64) + fractions
    if np.any((intervals < 0) | (intervals >= POC_N_STEPS)):
        raise RuntimeError("firing interval lies outside the simulation")
    if not np.all(np.isfinite(fractions)) or np.any(
        (fractions < 0.0) | (fractions > 1.0)
    ):
        raise RuntimeError("continuous firing fraction is invalid")
    if np.any(times[1:] < times[:-1]):
        raise RuntimeError("complete firing order is not chronological")
    tied = times[1:] == times[:-1]
    if np.any(tied & (sequence[1:] < sequence[:-1])):
        raise RuntimeError("simultaneous event ID order is invalid")
    if int(np.asarray(diagnostics["next_fire_rank"])) != fired_ids.size:
        raise RuntimeError("final firing rank disagrees with fired count")
    return {
        "alpha": float(alpha),
        "q": np.asarray(q, dtype=np.float64),
        "process": process,
        "loss": loss,
        "fired": fired,
        "written": written,
        "captured": captured,
        "fired_ids": fired_ids,
        "fire_sequence": sequence,
        "captured_ids": np.flatnonzero(captured).astype(np.int32),
        "interval_by_id": diagnostics["fire_interval"].astype(np.int32),
        "time_by_id": diagnostics["fire_interval"].astype(np.float64)
        + diagnostics["fire_fraction"].astype(np.float64),
        "diagnostics": diagnostics,
        "processed_attempt_count": int(
            np.asarray(diagnostics["processed_attempt_count"])
        ),
        "maximum_intrinsic_crossings_in_one_interval": int(
            np.asarray(max_crossings)
        ),
    }


def _filtered_order(sequence, common, accepted):
    common_mask = np.zeros((accepted,), dtype=bool)
    common_mask[common] = True
    return sequence[common_mask[sequence]]


def _adjacent_comparison(source, destination, accepted):
    common = np.intersect1d(
        source["fired_ids"], destination["fired_ids"], assume_unique=True
    )
    new = np.setdiff1d(
        destination["fired_ids"], source["fired_ids"], assume_unique=True
    )
    lost = np.setdiff1d(
        source["fired_ids"], destination["fired_ids"], assume_unique=True
    )
    source_order = _filtered_order(
        source["fire_sequence"], common, accepted
    )
    destination_order = _filtered_order(
        destination["fire_sequence"], common, accepted
    )
    source_position = np.full((accepted,), -1, dtype=np.int32)
    destination_position = np.full((accepted,), -1, dtype=np.int32)
    source_position[source_order] = np.arange(common.size)
    destination_position[destination_order] = np.arange(common.size)
    rank_changed = common[
        source_position[common] != destination_position[common]
    ]
    interval_changed = common[
        source["interval_by_id"][common]
        != destination["interval_by_id"][common]
    ]
    captured_new = np.setdiff1d(
        destination["captured_ids"],
        source["captured_ids"],
        assume_unique=True,
    )
    captured_lost = np.setdiff1d(
        source["captured_ids"],
        destination["captured_ids"],
        assume_unique=True,
    )
    return {
        "alpha_from": source["alpha"],
        "alpha_to": destination["alpha"],
        "loss_change": destination["loss"] - source["loss"],
        "common_fired_count": int(common.size),
        "new_fired_ids": new.astype(int).tolist(),
        "lost_fired_ids": lost.astype(int).tolist(),
        "common_event_order_identical": bool(
            np.array_equal(source_order, destination_order)
        ),
        "order_rank_changed_ids": rank_changed.astype(int).tolist(),
        "crossing_interval_changed_ids": interval_changed.astype(int).tolist(),
        "captured_added_ids": captured_new.astype(int).tolist(),
        "captured_removed_ids": captured_lost.astype(int).tolist(),
        "crossing_ordinal_changed_ids": [],
    }


def _collect_ordinals(problem, records, selected_ids):
    if selected_ids.size == 0:
        return {}
    q_sample = jnp.asarray(records[0]["q"], dtype=jnp.float32)
    counter = _make_crossing_counter(problem, selected_ids)
    counter_compiled = jax.jit(counter).lower(q_sample).compile()
    count_rows = []
    for record in records:
        count_rows.append(
            np.asarray(
                jax.device_get(
                    counter_compiled(
                        jnp.asarray(record["q"], dtype=jnp.float32)
                    )
                ),
                dtype=np.int32,
            )
        )
    capacity = int(max(np.max(counts) for counts in count_rows))
    if capacity <= 0:
        raise RuntimeError("interval-changed events have no intrinsic crossing")
    collector = _make_crossing_collector(problem, selected_ids, capacity)
    collector_compiled = jax.jit(collector).lower(q_sample).compile()
    result = {}
    for record, expected_counts in zip(records, count_rows, strict=True):
        counts_device, intervals_device, fractions_device, overflow_device = (
            collector_compiled(jnp.asarray(record["q"], dtype=jnp.float32))
        )
        counts, intervals, fractions, overflow = jax.device_get(
            (
                counts_device,
                intervals_device,
                fractions_device,
                overflow_device,
            )
        )
        counts = np.asarray(counts, dtype=np.int32)
        intervals = np.asarray(intervals, dtype=np.int32)
        fractions = np.asarray(fractions, dtype=np.float64)
        if bool(np.asarray(overflow)):
            raise RuntimeError("intrinsic crossing storage overflow")
        if not np.array_equal(counts, expected_counts):
            raise RuntimeError("crossing count and collection disagree")
        point = {}
        for event_row, event_id in enumerate(selected_ids):
            if not record["fired"][event_id]:
                point[int(event_id)] = None
                continue
            count = int(counts[event_row])
            crossing_times = (
                intervals[event_row, :count].astype(np.float64)
                + fractions[event_row, :count]
            )
            fire_time = float(record["time_by_id"][event_id])
            matches = np.flatnonzero(
                np.isclose(
                    crossing_times,
                    fire_time,
                    rtol=0.0,
                    atol=CROSSING_MATCH_ATOL,
                )
            )
            if matches.size != 1:
                raise RuntimeError(
                    f"event {event_id} at alpha {record['alpha']} "
                    f"matched {matches.size} intrinsic crossings"
                )
            point[int(event_id)] = {
                "ordinal": int(matches[0]),
                "intrinsic_crossing_count": count,
                "continuous_firing_time": fire_time,
            }
        result[record["alpha"]] = point
    return result


def _point_json(record):
    return {
        "alpha": record["alpha"],
        "q": record["q"].tolist(),
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "corrected_continuous_loss": record["loss"],
        "total_crossing_attempts": record["processed_attempt_count"],
        "fired_count": int(record["fired_ids"].size),
        "written_count": int(np.count_nonzero(record["written"])),
        "fired_ids": record["fired_ids"].astype(int).tolist(),
        "complete_firing_order": record["fire_sequence"].astype(int).tolist(),
        "captured_count": int(record["captured_ids"].size),
        "captured_ids": record["captured_ids"].astype(int).tolist(),
        "maximum_intrinsic_crossings_in_one_interval": record[
            "maximum_intrinsic_crossings_in_one_interval"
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

    rows = _load_endpoints(arguments.adam_trajectory)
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
    q3 = rows[SOURCE_UPDATE]["q"]
    q4 = rows[DESTINATION_UPDATE]["q"]
    q_sample = jnp.asarray(q3, dtype=jnp.float32)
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

    records = []
    for alpha in ALPHAS:
        q = _interpolated_q(q3, q4, alpha)
        record = _forward_record(
            diagnostic_compiled(jnp.asarray(q, dtype=jnp.float32)),
            q,
            alpha,
            accepted,
        )
        records.append(record)
        print(
            json.dumps(
                {
                    "event": "path_point",
                    "alpha": alpha,
                    "loss": record["loss"],
                    "attempts": record["processed_attempt_count"],
                    "fired": int(record["fired_ids"].size),
                    "captured": int(record["captured_ids"].size),
                }
            ),
            flush=True,
        )

    for record, update in (
        (records[0], SOURCE_UPDATE),
        (records[-1], DESTINATION_UPDATE),
    ):
        locked = rows[update]
        if not np.isclose(
            record["loss"], locked["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"update {update} loss changed")
        if not np.allclose(
            record["process"], locked["process"], rtol=0.0, atol=1.0e-5
        ):
            raise RuntimeError(f"update {update} process changed")
        if record["fired_ids"].size != locked["fired_count"]:
            raise RuntimeError(f"update {update} fired count changed")
    _validate_default_aux(default_compiled(q_sample), records[0], accepted)

    adjacent = [
        _adjacent_comparison(source, destination, accepted)
        for source, destination in zip(records[:-1], records[1:], strict=True)
    ]
    selected_ids = np.asarray(
        sorted(
            {
                event_id
                for comparison in adjacent
                for event_id in comparison[
                    "crossing_interval_changed_ids"
                ]
            }
        ),
        dtype=np.int32,
    )
    ordinal_rows = _collect_ordinals(problem, records, selected_ids)
    for comparison in adjacent:
        source_ordinals = ordinal_rows.get(comparison["alpha_from"], {})
        destination_ordinals = ordinal_rows.get(comparison["alpha_to"], {})
        changed = []
        for event_id in comparison["crossing_interval_changed_ids"]:
            source_value = source_ordinals.get(event_id)
            destination_value = destination_ordinals.get(event_id)
            if source_value is None or destination_value is None:
                raise RuntimeError("common fired event lacks crossing ordinal")
            if source_value["ordinal"] != destination_value["ordinal"]:
                changed.append(event_id)
        comparison["crossing_ordinal_changed_ids"] = changed

    positive_indices = [
        index
        for index, comparison in enumerate(adjacent)
        if comparison["loss_change"] > 0.0
    ]
    first_increase = None
    if positive_indices:
        index = positive_indices[0]
        comparison = adjacent[index]
        changed_ids = sorted(
            set(comparison["new_fired_ids"])
            | set(comparison["lost_fired_ids"])
            | set(comparison["order_rank_changed_ids"])
            | set(comparison["crossing_interval_changed_ids"])
            | set(comparison["crossing_ordinal_changed_ids"])
            | set(comparison["captured_added_ids"])
            | set(comparison["captured_removed_ids"])
        )
        source = records[index]
        destination = records[index + 1]
        first_increase = {
            **comparison,
            "selection_rule": "first_strictly_positive_adjacent_loss_change",
            "related_event_ids": changed_ids,
            "related_event_states": [
                {
                    "event_id": event_id,
                    "source": _event_state(source, event_id),
                    "destination": _event_state(destination, event_id),
                }
                for event_id in changed_ids
            ],
        }

    report = {
        "scope": "corrected_adam_actual_update_3_to_4_only",
        "source_update": SOURCE_UPDATE,
        "destination_update": DESTINATION_UPDATE,
        "alphas": list(ALPHAS),
        "loss_trajectory": [record["loss"] for record in records],
        "points": [_point_json(record) for record in records],
        "adjacent_segments": adjacent,
        "first_strict_loss_increase": first_increase,
        "ordinal_analysis": {
            "selected_interval_changed_ids": selected_ids.astype(int).tolist(),
            "per_alpha": ordinal_rows,
        },
        "default_forward_contract_unchanged": True,
        "final_captured_is_read_only_diagnostic": True,
        "structure_valid": True,
        "verdict": "manual_loss_shape_and_concurrent_branch_review_required",
        "no_gradient_optimizer_or_forward_physics_change": True,
    }
    _write_json(reports / "corrected_adam_first_jump.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "loss_trajectory": report["loss_trajectory"],
                "first_strict_loss_increase": first_increase,
                "verdict": report["verdict"],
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
    value.add_argument("--adam-trajectory", type=Path, required=True)
    value.add_argument("--adam-summary", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
