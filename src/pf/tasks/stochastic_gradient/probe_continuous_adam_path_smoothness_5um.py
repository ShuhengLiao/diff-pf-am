"""Audit continuous-hard loss and crossing identity along Adam update 4 to 5."""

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
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
)


ALPHAS = tuple(value / 8.0 for value in range(9))
SOURCE_UPDATE = 4
DESTINATION_UPDATE = 5
CROSSING_MATCH_ATOL = 1.0e-6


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
        raise RuntimeError("Adam trajectory lacks update 4 or 5")
    return rows


def _validate_summary(rows, summary):
    if int(summary["completed_updates"]) != 20:
        raise RuntimeError("continuous Adam rollout is incomplete")
    if summary["stop_reason"] != "completed_20_updates":
        raise RuntimeError("continuous Adam rollout did not complete normally")
    for row in rows.values():
        if row["fired_count"] != 202:
            raise RuntimeError("locked endpoint fired count changed")
    if rows[DESTINATION_UPDATE]["loss"] <= rows[SOURCE_UPDATE]["loss"]:
        raise RuntimeError("locked update 4 to 5 transition no longer rises")


def _interpolated_q(source, destination, alpha):
    return np.asarray(
        source + np.float64(alpha) * (destination - source),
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
    if fired.shape != (accepted,) or written.shape != (accepted,):
        raise RuntimeError("continuous event arrays have the wrong shape")
    if not np.isfinite(loss) or not np.all(np.isfinite(process)):
        raise RuntimeError("continuous forward is non-finite")
    if not np.array_equal(fired, written):
        raise RuntimeError("fired and written event sets do not close")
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

    event_rows = []
    for rank, event_id in enumerate(sequence):
        event_rows.append(
            {
                "event_id": int(event_id),
                "firing_rank": rank,
                "continuous_firing_time": float(times[rank]),
                "crossing_interval": int(intervals[rank]),
                "crossing_fraction": float(fractions[rank]),
                "intrinsic_crossing_count": int(
                    diagnostics["intrinsic_crossing_count"][event_id]
                ),
            }
        )
    return {
        "alpha": float(alpha),
        "q": np.asarray(q, dtype=np.float64),
        "process": process,
        "loss": loss,
        "fired": fired,
        "fired_ids": fired_ids,
        "fire_sequence": sequence,
        "interval_by_id": diagnostics["fire_interval"].astype(np.int32),
        "time_by_id": diagnostics["fire_interval"].astype(np.float64)
        + diagnostics["fire_fraction"].astype(np.float64),
        "events": event_rows,
        "maximum_intrinsic_crossings_in_one_interval": int(
            np.asarray(max_crossings)
        ),
    }


def _make_crossing_counter(problem, selected_ids):
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    selected_ids = jnp.asarray(selected_ids, dtype=jnp.int32)
    site_indices = stencil.site_linear_indices[selected_ids]
    critical_all = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        problem["parameters"].mean_undercooling_K,
        problem["parameters"].std_undercooling_K,
    )
    critical = critical_all[selected_ids]
    melting = jnp.asarray(
        problem["config"].material.melting_temperature, dtype=jnp.float32
    )
    temperature = problem["temperature_for_process"]

    def evaluate(q):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        previous = jnp.reshape(temperature(0, process), (-1,))[site_indices]
        counts = jnp.zeros(selected_ids.shape, dtype=jnp.int32)

        def step(carry, step_id):
            prior, prior_counts = carry
            following = jnp.reshape(
                temperature(step_id + 1, process), (-1,)
            )[site_indices]
            g0 = melting - prior - critical
            g1 = melting - following - critical
            crossing = (
                (following < prior) & (g0 < 0.0) & (g1 >= 0.0)
            )
            return (
                following,
                prior_counts + crossing.astype(jnp.int32),
            ), None

        (_, final_counts), _ = jax.lax.scan(
            step,
            (previous, counts),
            jnp.arange(POC_N_STEPS, dtype=jnp.int32),
        )
        return final_counts

    return evaluate


def _make_crossing_collector(problem, selected_ids, capacity):
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    selected_ids = jnp.asarray(selected_ids, dtype=jnp.int32)
    event_rows = jnp.arange(selected_ids.size, dtype=jnp.int32)
    site_indices = stencil.site_linear_indices[selected_ids]
    critical_all = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        problem["parameters"].mean_undercooling_K,
        problem["parameters"].std_undercooling_K,
    )
    critical = critical_all[selected_ids]
    melting = jnp.asarray(
        problem["config"].material.melting_temperature, dtype=jnp.float32
    )
    temperature = problem["temperature_for_process"]

    def evaluate(q):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        previous = jnp.reshape(temperature(0, process), (-1,))[site_indices]
        counts = jnp.zeros(selected_ids.shape, dtype=jnp.int32)
        intervals = jnp.full(
            (selected_ids.size, capacity), -1, dtype=jnp.int32
        )
        fractions = jnp.full(
            (selected_ids.size, capacity), jnp.nan, dtype=jnp.float32
        )
        overflow = jnp.asarray(False)

        def step(carry, step_id):
            (
                prior,
                prior_counts,
                prior_intervals,
                prior_fractions,
                prior_overflow,
            ) = carry
            following = jnp.reshape(
                temperature(step_id + 1, process), (-1,)
            )[site_indices]
            g0 = melting - prior - critical
            g1 = melting - following - critical
            crossing = (
                (following < prior) & (g0 < 0.0) & (g1 >= 0.0)
            )
            denominator = g1 - g0
            safe_denominator = jnp.where(crossing, denominator, 1.0)
            fraction = -g0 / safe_denominator
            slot = jnp.minimum(prior_counts, capacity - 1)
            old_interval = prior_intervals[event_rows, slot]
            old_fraction = prior_fractions[event_rows, slot]
            next_intervals = prior_intervals.at[event_rows, slot].set(
                jnp.where(crossing, step_id, old_interval)
            )
            next_fractions = prior_fractions.at[event_rows, slot].set(
                jnp.where(crossing, fraction, old_fraction)
            )
            next_overflow = prior_overflow | jnp.any(
                crossing & (prior_counts >= capacity)
            )
            return (
                following,
                prior_counts + crossing.astype(jnp.int32),
                next_intervals,
                next_fractions,
                next_overflow,
            ), None

        (
            _,
            final_counts,
            final_intervals,
            final_fractions,
            final_overflow,
        ), _ = jax.lax.scan(
            step,
            (previous, counts, intervals, fractions, overflow),
            jnp.arange(POC_N_STEPS, dtype=jnp.int32),
        )
        return (
            final_counts,
            final_intervals,
            final_fractions,
            final_overflow,
        )

    return evaluate


def _reference_comparison(reference, record):
    same_ids = np.array_equal(record["fired_ids"], reference["fired_ids"])
    same_order = np.array_equal(
        record["fire_sequence"], reference["fire_sequence"]
    )
    changed_ids = np.empty((0,), dtype=np.int32)
    if same_ids:
        ids = reference["fired_ids"]
        changed_ids = ids[
            record["interval_by_id"][ids]
            != reference["interval_by_id"][ids]
        ]
    return {
        "fired_ids_identical_to_alpha_0": bool(same_ids),
        "complete_order_identical_to_alpha_0": bool(same_order),
        "interval_changed_count_from_alpha_0": int(changed_ids.size),
        "interval_changed_ids_from_alpha_0": changed_ids.astype(int).tolist(),
    }


def _adjacent_comparison(previous, current, prior_reference_changed):
    same_ids = np.array_equal(previous["fired_ids"], current["fired_ids"])
    changed_ids = np.empty((0,), dtype=np.int32)
    if same_ids:
        ids = previous["fired_ids"]
        changed_ids = ids[
            previous["interval_by_id"][ids]
            != current["interval_by_id"][ids]
        ]
    reference_changed = set(
        current["reference_comparison"]["interval_changed_ids_from_alpha_0"]
    )
    newly_changed = sorted(reference_changed - prior_reference_changed)
    return {
        "alpha_from": float(previous["alpha"]),
        "alpha_to": float(current["alpha"]),
        "loss_change": float(current["loss"] - previous["loss"]),
        "fired_ids_identical_across_segment": bool(same_ids),
        "complete_order_identical_across_segment": bool(
            np.array_equal(previous["fire_sequence"], current["fire_sequence"])
        ),
        "interval_changed_count_across_segment": int(changed_ids.size),
        "interval_changed_ids_across_segment": changed_ids.astype(int).tolist(),
        "newly_changed_from_alpha_0_count": len(newly_changed),
        "newly_changed_from_alpha_0_ids": newly_changed,
    }


def _point_json(record):
    return {
        "alpha": record["alpha"],
        "q": record["q"].tolist(),
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "continuous_hard_loss": record["loss"],
        "fired_event_count": int(record["fired_ids"].size),
        "fired_ids": record["fired_ids"].astype(int).tolist(),
        "complete_firing_order": record["fire_sequence"].astype(int).tolist(),
        "maximum_intrinsic_crossings_in_one_interval": record[
            "maximum_intrinsic_crossings_in_one_interval"
        ],
        "reference_comparison": record["reference_comparison"],
        "fired_events": record["events"],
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
    _validate_summary(rows, summary)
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
    q4 = rows[SOURCE_UPDATE]["q"]
    q5 = rows[DESTINATION_UPDATE]["q"]
    q_sample = jnp.asarray(q4, dtype=jnp.float32)
    forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        capacity,
        return_event_diagnostics=True,
    )
    compiled = jax.jit(forward).lower(q_sample).compile()

    records = []
    for alpha in ALPHAS:
        q = _interpolated_q(q4, q5, alpha)
        record = _forward_record(
            compiled(jnp.asarray(q, dtype=jnp.float32)),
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
                    "fired_events": int(record["fired_ids"].size),
                }
            ),
            flush=True,
        )

    for endpoint_record, update in (
        (records[0], SOURCE_UPDATE),
        (records[-1], DESTINATION_UPDATE),
    ):
        locked = rows[update]
        if not np.isclose(
            endpoint_record["loss"],
            locked["loss"],
            rtol=LOSS_RTOL,
            atol=LOSS_ATOL,
        ):
            raise RuntimeError(f"update {update} loss changed")
        if not np.allclose(
            endpoint_record["process"],
            locked["process"],
            rtol=0.0,
            atol=1.0e-5,
        ):
            raise RuntimeError(f"update {update} process changed")

    reference = records[0]
    for record in records:
        record["reference_comparison"] = _reference_comparison(
            reference, record
        )
    endpoint_ids_equal = np.array_equal(
        records[0]["fired_ids"], records[-1]["fired_ids"]
    )
    endpoint_order_equal = np.array_equal(
        records[0]["fire_sequence"], records[-1]["fire_sequence"]
    )
    if not endpoint_ids_equal or not endpoint_order_equal:
        raise RuntimeError("locked endpoints no longer share fired IDs/order")
    changed_ids = records[-1]["fired_ids"][
        records[0]["interval_by_id"][records[-1]["fired_ids"]]
        != records[-1]["interval_by_id"][records[-1]["fired_ids"]]
    ]
    if changed_ids.size != 69:
        raise RuntimeError(
            f"endpoint interval-changed count is {changed_ids.size}, not 69"
        )

    path_choices_stable = all(
        record["reference_comparison"][
            "fired_ids_identical_to_alpha_0"
        ]
        and record["reference_comparison"][
            "complete_order_identical_to_alpha_0"
        ]
        for record in records
    )
    ordinal_report = None
    ordinal_changed_ids = []
    if path_choices_stable:
        counter = _make_crossing_counter(problem, changed_ids)
        counter_compiled = jax.jit(counter).lower(q_sample).compile()
        count_rows = []
        for record in records:
            counts = np.asarray(
                jax.device_get(
                    counter_compiled(
                        jnp.asarray(record["q"], dtype=jnp.float32)
                    )
                ),
                dtype=np.int32,
            )
            count_rows.append(counts)
        crossing_capacity = int(max(np.max(value) for value in count_rows))
        if crossing_capacity <= 0:
            raise RuntimeError("selected events have no intrinsic crossings")
        collector = _make_crossing_collector(
            problem, changed_ids, crossing_capacity
        )
        collector_compiled = jax.jit(collector).lower(q_sample).compile()
        collected = []
        for record, expected_counts in zip(
            records, count_rows, strict=True
        ):
            (
                counts_device,
                intervals_device,
                fractions_device,
                overflow_device,
            ) = (
                collector_compiled(
                    jnp.asarray(record["q"], dtype=jnp.float32)
                )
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
                raise RuntimeError("crossing count/collection passes disagree")
            collected.append((counts, intervals, fractions))

        event_trajectories = []
        for event_row, event_id in enumerate(changed_ids):
            trajectory = []
            ordinals = []
            for record, (counts, intervals, fractions) in zip(
                records, collected, strict=True
            ):
                count = counts[event_row]
                crossing_intervals = intervals[event_row, :count]
                crossing_fractions = fractions[event_row, :count]
                crossing_times = (
                    crossing_intervals.astype(np.float64)
                    + crossing_fractions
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
                ordinal = int(matches[0])
                ordinals.append(ordinal)
                trajectory.append(
                    {
                        "alpha": record["alpha"],
                        "continuous_firing_time": fire_time,
                        "crossing_interval": int(
                            record["interval_by_id"][event_id]
                        ),
                        "intrinsic_crossing_count": int(counts[event_row]),
                        "crossing_ordinal": ordinal,
                        "intrinsic_crossing_times": crossing_times.tolist(),
                    }
                )
            if len(set(ordinals)) != 1:
                ordinal_changed_ids.append(int(event_id))
            event_trajectories.append(
                {
                    "event_id": int(event_id),
                    "ordinal_changed": len(set(ordinals)) != 1,
                    "maximum_abs_adjacent_firing_time_change": float(
                        np.max(
                            np.abs(
                                np.diff(
                                    [
                                        point["continuous_firing_time"]
                                        for point in trajectory
                                    ]
                                )
                            )
                        )
                    ),
                    "trajectory": trajectory,
                }
            )
        ordinal_report = {
            "crossing_match_atol": CROSSING_MATCH_ATOL,
            "collection_capacity": crossing_capacity,
            "all_ordinals_unchanged": not ordinal_changed_ids,
            "ordinal_changed_count": len(ordinal_changed_ids),
            "ordinal_changed_ids": ordinal_changed_ids,
            "events": event_trajectories,
        }

    adjacent = []
    prior_reference_changed = set()
    for index in range(1, len(records)):
        current = records[index]
        item = _adjacent_comparison(
            records[index - 1], current, prior_reference_changed
        )
        adjacent.append(item)
        prior_reference_changed = set(
            current["reference_comparison"][
                "interval_changed_ids_from_alpha_0"
            ]
        )

    if not path_choices_stable:
        verdict = "inconclusive_additional_discrete_change_on_path"
    elif ordinal_changed_ids:
        verdict = "crossing_ordinal_changed_case_c"
    else:
        verdict = "ordinal_stable_manual_loss_shape_review_required"
    report = {
        "scope": "exact_continuous_adam_update_4_to_5_line_only",
        "alphas": list(ALPHAS),
        "capacity": capacity,
        "endpoint_validation": {
            "fired_ids_identical": endpoint_ids_equal,
            "complete_order_identical": endpoint_order_equal,
            "interval_changed_count": int(changed_ids.size),
            "interval_changed_ids": changed_ids.astype(int).tolist(),
        },
        "path_fired_set_and_order_stable": path_choices_stable,
        "loss_trajectory": [record["loss"] for record in records],
        "interval_changed_count_trajectory": [
            record["reference_comparison"][
                "interval_changed_count_from_alpha_0"
            ]
            for record in records
        ],
        "points": [_point_json(record) for record in records],
        "adjacent_segments": adjacent,
        "crossing_ordinal_analysis": ordinal_report,
        "verdict": verdict,
        "no_gradient_forward_change_or_optimizer_adjustment": True,
    }
    _write_json(
        reports / "continuous_adam_path_smoothness.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "loss_trajectory": report["loss_trajectory"],
                "interval_changed_count_trajectory": report[
                    "interval_changed_count_trajectory"
                ],
                "verdict": verdict,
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
