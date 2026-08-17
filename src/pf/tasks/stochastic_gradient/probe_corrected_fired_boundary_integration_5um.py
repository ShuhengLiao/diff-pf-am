"""Isolate fired-event PF segmentation at the corrected Adam first jump."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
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
from src.pf.tasks.stochastic_gradient.probe_continuous_boundary_pf_integration_5um import (
    CAPACITY,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
)


SOURCE_ALPHA = 0.625
DESTINATION_ALPHA = 0.75
EXPECTED_EVENT_BOUNDARIES = {
    2077: 6519,
    2687: 6537,
    3133: 7313,
    3604: 6861,
    3813: 7303,
    4063: 7107,
}
THERMAL_ENDPOINT_ATOL_K = 2.0e-3
ATTEMPT_TIME_ATOL = 1.0e-6


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _point(report, alpha):
    matches = [
        point
        for point in report["points"]
        if float(point["alpha"]) == float(alpha)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"first-jump report has {len(matches)} alpha={alpha} points")
    return matches[0]


def _validate_input(report):
    jump = report["first_strict_loss_increase"]
    if (
        float(jump["alpha_from"]) != SOURCE_ALPHA
        or float(jump["alpha_to"]) != DESTINATION_ALPHA
    ):
        raise RuntimeError("first corrected jump no longer lies at 0.625 to 0.75")
    if jump["new_fired_ids"] or jump["lost_fired_ids"]:
        raise RuntimeError("first corrected jump changed its fired set")
    if not jump["common_event_order_identical"]:
        raise RuntimeError("first corrected jump changed its firing order")
    if jump["captured_added_ids"] or jump["captured_removed_ids"]:
        raise RuntimeError("first corrected jump changed its captured set")
    if jump["crossing_ordinal_changed_ids"]:
        raise RuntimeError("first corrected jump changed crossing ordinal")
    changed = set(int(value) for value in jump["crossing_interval_changed_ids"])
    if changed != set(EXPECTED_EVENT_BOUNDARIES):
        raise RuntimeError("first corrected jump target event IDs changed")
    state_by_id = {
        int(value["event_id"]): value for value in jump["related_event_states"]
    }
    for event_id, boundary in EXPECTED_EVENT_BOUNDARIES.items():
        row = state_by_id[event_id]
        source = row["source"]
        destination = row["destination"]
        if (
            not source["fired"]
            or not destination["fired"]
            or int(source["interval"]) != boundary - 1
            or int(destination["interval"]) != boundary
            or int(source["intrinsic_crossing_count"]) != 1
            or int(destination["intrinsic_crossing_count"]) != 1
            or not source["armed"]
            or not destination["armed"]
            or source["prior_captured"]
            or destination["prior_captured"]
            or not source["q_nucleation_pass"]
            or not destination["q_nucleation_pass"]
        ):
            raise RuntimeError(f"event {event_id} no longer has the locked crossing state")
    return (
        _point(report, SOURCE_ALPHA),
        _point(report, DESTINATION_ALPHA),
    )


def _event_record(device_result, q, name, accepted):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    if len(aux) != 8:
        raise RuntimeError("diagnostic continuous aux contract changed")
    (
        process,
        fired,
        written,
        overflow,
        maximum_crossings,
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
        raise RuntimeError(f"{name} event arrays have the wrong shape")
    if captured.shape != (accepted,):
        raise RuntimeError(f"{name} captured mask has the wrong shape")
    if not np.isfinite(loss) or not np.all(np.isfinite(process)):
        raise RuntimeError(f"{name} result is non-finite")
    if not np.array_equal(fired, written):
        raise RuntimeError(f"{name} fired/written sets differ")
    if np.any(fired & captured):
        raise RuntimeError(f"{name} fired/captured sets overlap")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError(f"{name} overflowed attempt capacity")
    if int(np.asarray(invalid_times)) != 0:
        raise RuntimeError(f"{name} has invalid event times")
    if int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError(f"{name} has event ordering errors")

    fired_ids = np.flatnonzero(fired).astype(np.int32)
    ranks = diagnostics["fire_rank"][fired_ids].astype(np.int32)
    if not np.array_equal(np.sort(ranks), np.arange(fired_ids.size)):
        raise RuntimeError(f"{name} firing ranks do not close")
    sequence = fired_ids[np.argsort(ranks, kind="stable")]
    intervals = diagnostics["fire_interval"][sequence].astype(np.int32)
    fractions = diagnostics["fire_fraction"][sequence].astype(np.float64)
    times = intervals.astype(np.float64) + fractions
    if np.any((intervals < 0) | (intervals >= POC_N_STEPS)):
        raise RuntimeError(f"{name} firing interval is invalid")
    if not np.all(np.isfinite(fractions)) or np.any(
        (fractions < 0.0) | (fractions > 1.0)
    ):
        raise RuntimeError(f"{name} firing fraction is invalid")
    if np.any(times[1:] < times[:-1]):
        raise RuntimeError(f"{name} firing order is not chronological")
    tied = times[1:] == times[:-1]
    if np.any(tied & (sequence[1:] < sequence[:-1])):
        raise RuntimeError(f"{name} simultaneous event order is invalid")

    attempt_event_ids = diagnostics["attempt_event_ids"].astype(np.int32)
    attempt_fractions = diagnostics["attempt_fractions"].astype(np.float64)
    attempt_valid = diagnostics["attempt_valid"].astype(bool)
    if attempt_event_ids.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError(f"{name} attempt event IDs have the wrong shape")
    if attempt_fractions.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError(f"{name} attempt fractions have the wrong shape")
    if attempt_valid.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError(f"{name} attempt mask has the wrong shape")
    counts = np.count_nonzero(attempt_valid, axis=1)
    expected_valid = np.arange(CAPACITY)[None, :] < counts[:, None]
    if not np.array_equal(attempt_valid, expected_valid):
        raise RuntimeError(f"{name} attempt slots are not a contiguous prefix")
    selected_fractions = attempt_fractions[attempt_valid]
    if not np.all(np.isfinite(selected_fractions)) or np.any(
        (selected_fractions < 0.0) | (selected_fractions > 1.0)
    ):
        raise RuntimeError(f"{name} attempt fraction is invalid")
    processed = int(np.asarray(diagnostics["processed_attempt_count"]))
    if int(np.sum(counts)) != processed:
        raise RuntimeError(f"{name} attempt count does not close")
    return {
        "name": name,
        "q": np.asarray(q, dtype=np.float64),
        "process": process,
        "loss": loss,
        "fired": fired,
        "written": written,
        "captured": captured,
        "fired_ids": fired_ids,
        "sequence": sequence,
        "interval_by_id": diagnostics["fire_interval"].astype(np.int32),
        "fraction_by_id": diagnostics["fire_fraction"].astype(np.float64),
        "attempt_event_ids": attempt_event_ids,
        "attempt_fractions": attempt_fractions,
        "attempt_valid": attempt_valid,
        "processed_attempt_count": processed,
        "maximum_crossings": int(np.asarray(maximum_crossings)),
    }


def _default_contract(device_result, baseline, accepted):
    loss_device, aux_device = device_result
    loss_device.block_until_ready()
    loss, aux = jax.device_get((loss_device, aux_device))
    if len(aux) != 7:
        raise RuntimeError("default continuous aux contract changed")
    if not np.isclose(
        float(np.asarray(loss)), baseline["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError("diagnostic mode changed the default primal")
    if np.asarray(aux[1]).shape != (accepted,):
        raise RuntimeError("default fired mask has the wrong shape")
    if not np.array_equal(np.asarray(aux[1], dtype=bool), baseline["fired"]):
        raise RuntimeError("diagnostic mode changed the default fired set")
    if not np.array_equal(np.asarray(aux[2], dtype=bool), baseline["written"]):
        raise RuntimeError("diagnostic mode changed the default written set")


def _attempt_stream_matches(candidate, baseline):
    if not np.array_equal(candidate["attempt_valid"], baseline["attempt_valid"]):
        return False, "attempt_valid_changed"
    valid = baseline["attempt_valid"]
    if not np.array_equal(
        candidate["attempt_event_ids"][valid],
        baseline["attempt_event_ids"][valid],
    ):
        return False, "attempt_event_ids_changed"
    if not np.allclose(
        candidate["attempt_fractions"][valid],
        baseline["attempt_fractions"][valid],
        rtol=0.0,
        atol=ATTEMPT_TIME_ATOL,
    ):
        return False, "attempt_times_changed"
    return True, None


def _comparison(candidate, baseline):
    attempt_match, attempt_reason = _attempt_stream_matches(
        candidate, baseline
    )
    time_mismatch_ids = []
    for event_id in baseline["fired_ids"]:
        if candidate["interval_by_id"][event_id] != baseline[
            "interval_by_id"
        ][event_id]:
            time_mismatch_ids.append(int(event_id))
            continue
        if not np.isclose(
            candidate["fraction_by_id"][event_id],
            baseline["fraction_by_id"][event_id],
            rtol=0.0,
            atol=ATTEMPT_TIME_ATOL,
        ):
            time_mismatch_ids.append(int(event_id))
    return {
        "loss": candidate["loss"],
        "P_W": float(candidate["process"][0]),
        "v_mm_per_s": float(candidate["process"][1]),
        "processed_attempt_count": candidate["processed_attempt_count"],
        "fired_count": int(candidate["fired_ids"].size),
        "written_count": int(np.count_nonzero(candidate["written"])),
        "captured_count": int(np.count_nonzero(candidate["captured"])),
        "attempt_stream_matches_baseline": attempt_match,
        "attempt_stream_mismatch_reason": attempt_reason,
        "fired_ids_match_baseline": bool(
            np.array_equal(candidate["fired"], baseline["fired"])
        ),
        "complete_order_matches_baseline": bool(
            np.array_equal(candidate["sequence"], baseline["sequence"])
        ),
        "captured_set_matches_baseline": bool(
            np.array_equal(candidate["captured"], baseline["captured"])
        ),
        "continuous_times_match_baseline": not time_mismatch_ids,
        "continuous_time_mismatch_ids": time_mismatch_ids,
    }


def _make_thermal_audit(problem, event_ids, boundaries, site_indices):
    temperature = problem["temperature_for_process"]
    event_ids = tuple(int(value) for value in event_ids)
    boundaries = tuple(int(value) for value in boundaries)
    site_indices = tuple(int(value) for value in site_indices)

    def evaluate(q, intervals, fractions):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        event_temperatures = []
        endpoint_errors = []
        for row, (event_id, boundary, site_index) in enumerate(
            zip(event_ids, boundaries, site_indices, strict=True)
        ):
            del event_id
            interval = intervals[row]
            fraction = fractions[row]
            previous = jnp.reshape(temperature(interval, process), (-1,))[
                site_index
            ]
            following = jnp.reshape(
                temperature(interval + 1, process), (-1,)
            )[site_index]
            event_temperatures.append(
                previous + fraction * (following - previous)
            )

            left = jnp.reshape(temperature(boundary - 1, process), (-1,))
            middle = jnp.reshape(temperature(boundary, process), (-1,))
            right = jnp.reshape(temperature(boundary + 1, process), (-1,))
            left_endpoint = left + (middle - left)
            right_endpoint = middle + jnp.asarray(0.0, q.dtype) * (
                right - middle
            )
            endpoint_errors.append(
                jnp.max(jnp.abs(left_endpoint - right_endpoint))
            )
        return jnp.stack(event_temperatures), jnp.stack(endpoint_errors)

    return evaluate


def _window_attempts(record, boundaries):
    rows = []
    for boundary in boundaries:
        attempts = []
        for interval in (boundary - 1, boundary):
            valid_slots = np.flatnonzero(record["attempt_valid"][interval])
            for slot in valid_slots:
                absolute_time = interval + float(
                    record["attempt_fractions"][interval, slot]
                )
                if boundary - 0.25 <= absolute_time <= boundary + 0.25:
                    attempts.append(
                        {
                            "event_id": int(
                                record["attempt_event_ids"][interval, slot]
                            ),
                            "continuous_time": absolute_time,
                        }
                    )
        rows.append(
            {
                "integer_boundary": int(boundary),
                "attempt_count": len(attempts),
                "attempts": attempts,
            }
        )
    return rows


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    input_report = _load_json(arguments.corrected_first_jump)
    source_point, destination_point = _validate_input(input_report)
    source_q = np.asarray(source_point["q"], dtype=np.float32)
    destination_q = np.asarray(destination_point["q"], dtype=np.float32)
    target_ids = np.asarray(sorted(EXPECTED_EVENT_BOUNDARIES), dtype=np.int32)
    boundaries = np.asarray(
        [EXPECTED_EVENT_BOUNDARIES[int(value)] for value in target_ids],
        dtype=np.int32,
    )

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
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    site_indices = np.asarray(
        stencil.site_linear_indices[target_ids], dtype=np.int32
    )

    baseline_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
    )
    refined_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        pf_integrator="baseline",
        return_event_diagnostics=True,
        return_attempt_stream=True,
        boundary_neutral_steps=tuple(boundaries.tolist()),
    )
    default_forward = make_continuous_hard_forward(
        problem, target, scales, CAPACITY
    )
    q_sample = jnp.asarray(source_q, dtype=jnp.float32)
    baseline_compiled = jax.jit(baseline_forward).lower(q_sample).compile()
    refined_compiled = jax.jit(refined_forward).lower(q_sample).compile()
    default_compiled = jax.jit(default_forward).lower(q_sample).compile()

    baselines = []
    refined = []
    for name, q, expected_loss in (
        ("A_alpha0625_baseline", source_q, float(source_point["corrected_continuous_loss"])),
        ("B_alpha075_baseline", destination_q, float(destination_point["corrected_continuous_loss"])),
    ):
        record = _event_record(
            baseline_compiled(jnp.asarray(q)), q, name, accepted
        )
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"{name} loss changed")
        baselines.append(record)
    _default_contract(default_compiled(q_sample), baselines[0], accepted)

    if not np.array_equal(baselines[0]["fired"], baselines[1]["fired"]):
        raise RuntimeError("baseline fired IDs changed")
    if not np.array_equal(baselines[0]["sequence"], baselines[1]["sequence"]):
        raise RuntimeError("baseline firing order changed")
    if not np.array_equal(baselines[0]["captured"], baselines[1]["captured"]):
        raise RuntimeError("baseline captured set changed")
    for source, destination, event_id, boundary in zip(
        [baselines[0]] * target_ids.size,
        [baselines[1]] * target_ids.size,
        target_ids,
        boundaries,
        strict=True,
    ):
        if (
            source["interval_by_id"][event_id] != boundary - 1
            or destination["interval_by_id"][event_id] != boundary
        ):
            raise RuntimeError(f"event {event_id} no longer crosses boundary {boundary}")

    for name, q in (
        ("C_alpha0625_refined", source_q),
        ("D_alpha075_refined", destination_q),
    ):
        refined.append(
            _event_record(refined_compiled(jnp.asarray(q)), q, name, accepted)
        )

    baseline_outputs = [
        _comparison(record, record) for record in baselines
    ]
    refined_outputs = [
        _comparison(record, baseline)
        for record, baseline in zip(refined, baselines, strict=True)
    ]
    attribution_valid = all(
        value["attempt_stream_matches_baseline"]
        and value["fired_ids_match_baseline"]
        and value["complete_order_matches_baseline"]
        and value["captured_set_matches_baseline"]
        and value["continuous_times_match_baseline"]
        and value["fired_count"] == 202
        and value["written_count"] == 202
        for value in refined_outputs
    )

    thermal = _make_thermal_audit(
        problem, target_ids, boundaries, site_indices
    )
    thermal_compiled = jax.jit(thermal).lower(
        q_sample,
        jnp.zeros((target_ids.size,), dtype=jnp.int32),
        jnp.zeros((target_ids.size,), dtype=jnp.float32),
    ).compile()
    thermal_rows = []
    endpoint_rows = []
    for label, record in zip(
        ("alpha_0.625", "alpha_0.75"), baselines, strict=True
    ):
        intervals = record["interval_by_id"][target_ids]
        fractions = record["fraction_by_id"][target_ids]
        temperatures_device, errors_device = thermal_compiled(
            jnp.asarray(record["q"], dtype=jnp.float32),
            jnp.asarray(intervals, dtype=jnp.int32),
            jnp.asarray(fractions, dtype=jnp.float32),
        )
        temperatures, errors = jax.device_get(
            (temperatures_device, errors_device)
        )
        temperatures = np.asarray(temperatures, dtype=np.float64)
        errors = np.asarray(errors, dtype=np.float64)
        thermal_rows.append((label, temperatures))
        endpoint_rows.append(
            {
                "point": label,
                "boundaries": [
                    {
                        "integer_boundary": int(boundary),
                        "max_abs_endpoint_error_K": float(error),
                        "within_tolerance": bool(
                            error <= THERMAL_ENDPOINT_ATOL_K
                        ),
                    }
                    for boundary, error in zip(
                        boundaries, errors, strict=True
                    )
                ],
            }
        )
    thermal_events = []
    source_temperatures = thermal_rows[0][1]
    destination_temperatures = thermal_rows[1][1]
    for row, (event_id, boundary) in enumerate(
        zip(target_ids, boundaries, strict=True)
    ):
        thermal_events.append(
            {
                "event_id": int(event_id),
                "integer_boundary": int(boundary),
                "alpha_0.625": {
                    "interval": int(baselines[0]["interval_by_id"][event_id]),
                    "s_fire": float(
                        baselines[0]["interval_by_id"][event_id]
                        + baselines[0]["fraction_by_id"][event_id]
                    ),
                    "site_temperature_K": float(source_temperatures[row]),
                },
                "alpha_0.75": {
                    "interval": int(baselines[1]["interval_by_id"][event_id]),
                    "s_fire": float(
                        baselines[1]["interval_by_id"][event_id]
                        + baselines[1]["fraction_by_id"][event_id]
                    ),
                    "site_temperature_K": float(destination_temperatures[row]),
                },
                "temperature_change_K": float(
                    destination_temperatures[row] - source_temperatures[row]
                ),
            }
        )

    thermal_valid = all(
        row["within_tolerance"]
        for point in endpoint_rows
        for row in point["boundaries"]
    ) and all(
        np.isfinite(value["alpha_0.625"]["site_temperature_K"])
        and np.isfinite(value["alpha_0.75"]["site_temperature_K"])
        for value in thermal_events
    )
    attribution_valid = attribution_valid and thermal_valid
    a_loss = baselines[0]["loss"]
    b_loss = baselines[1]["loss"]
    c_loss = refined[0]["loss"]
    d_loss = refined[1]["loss"]
    report = {
        "scope": "corrected_dynamic_fired_boundary_alpha_0.625_to_0.75",
        "target_event_boundaries": {
            str(event_id): int(boundary)
            for event_id, boundary in EXPECTED_EVENT_BOUNDARIES.items()
        },
        "fixed_absolute_time_grid": {
            "window_width_timestep": 0.5,
            "segment_count": 16,
            "segment_width_timestep": 0.03125,
            "exact_attempt_times_inserted": True,
            "temperature_sampled_at_absolute_segment_midpoint": True,
        },
        "A_alpha0625_baseline": baseline_outputs[0],
        "B_alpha075_baseline": baseline_outputs[1],
        "C_alpha0625_refined": refined_outputs[0],
        "D_alpha075_refined": refined_outputs[1],
        "baseline_jump": b_loss - a_loss,
        "refined_jump": d_loss - c_loss,
        "jump_change": (d_loss - c_loss) - (b_loss - a_loss),
        "event_time_temperatures": thermal_events,
        "thermal_endpoint_continuity": endpoint_rows,
        "attempt_windows": {
            "alpha_0.625": _window_attempts(baselines[0], boundaries),
            "alpha_0.75": _window_attempts(baselines[1], boundaries),
        },
        "attribution_valid": attribution_valid,
        "interpretation": (
            "manual_jump_comparison_required"
            if attribution_valid
            else "invalid_or_inconclusive"
        ),
        "default_forward_contract_unchanged": True,
        "corrected_rejected_attempt_semantics_enabled": True,
        "no_gradient_optimizer_or_forward_physics_change": True,
    }
    _write_json(
        reports / "corrected_fired_boundary_integration.json", report
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "A": a_loss,
                "B": b_loss,
                "C": c_loss,
                "D": d_loss,
                "baseline_jump": report["baseline_jump"],
                "refined_jump": report["refined_jump"],
                "jump_change": report["jump_change"],
                "attribution_valid": attribution_valid,
                "interpretation": report["interpretation"],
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
    value.add_argument("--corrected-first-jump", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
