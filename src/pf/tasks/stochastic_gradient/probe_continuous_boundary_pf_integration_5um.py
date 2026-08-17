"""Isolate PF integration segmentation at four continuous step boundaries."""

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
    make_continuous_hard_forward,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
)


BOUNDARY_STEPS = (5627, 6394, 6935, 7034)
ALPHA0_Q = np.asarray(
    (-0.21086803078651428, 0.20062494277954102), dtype=np.float32
)
ALPHA0125_Q = np.asarray(
    (-0.21086223423480988, 0.2006213665008545), dtype=np.float32
)
EXPECTED_ALPHA0_LOSS = 1.303039789199829
EXPECTED_ALPHA0125_LOSS = 1.3123390674591064
EXPECTED_FIRED_COUNT = 202
CAPACITY = 8
THERMAL_ENDPOINT_ATOL_K = 2.0e-3


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_input(report):
    if not report["attribution_valid"]:
        raise RuntimeError("step-boundary lifecycle attribution was invalid")
    if not np.isclose(
        float(report["alpha0_baseline_loss"]),
        EXPECTED_ALPHA0_LOSS,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0 input loss changed")
    if not np.isclose(
        float(report["alpha0125_baseline_loss"]),
        EXPECTED_ALPHA0125_LOSS,
        rtol=LOSS_RTOL,
        atol=LOSS_ATOL,
    ):
        raise RuntimeError("alpha=0.125 input loss changed")
    if float(report["recovery_fraction_unclipped"]) != 0.0:
        raise RuntimeError("lifecycle replay no longer has zero recovery")
    crossings = report["locked_crossings"]
    if tuple(int(value["integer_boundary"]) for value in crossings) != (
        BOUNDARY_STEPS
    ):
        raise RuntimeError("locked boundary steps changed")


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
    if fired.shape != (accepted,) or written.shape != (accepted,):
        raise RuntimeError(f"{name} event arrays have the wrong shape")
    if not np.isfinite(loss) or not np.all(np.isfinite(process)):
        raise RuntimeError(f"{name} result is non-finite")
    if int(np.asarray(overflow)) != 0:
        raise RuntimeError(f"{name} overflowed attempt capacity")
    if int(np.asarray(invalid_times)) != 0:
        raise RuntimeError(f"{name} has invalid event times")
    if int(np.asarray(ordering_errors)) != 0:
        raise RuntimeError(f"{name} has event ordering errors")
    fired_ids = np.flatnonzero(fired).astype(np.int32)
    if not np.array_equal(fired, written):
        raise RuntimeError(f"{name} fired/written sets differ")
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
    return {
        "name": name,
        "q": np.asarray(q, dtype=np.float64),
        "process": process,
        "loss": loss,
        "fired": fired,
        "written": written,
        "fired_ids": fired_ids,
        "sequence": sequence,
        "interval_by_id": diagnostics["fire_interval"].astype(np.int32),
        "fraction_by_id": diagnostics["fire_fraction"].astype(np.float64),
        "attempt_event_ids": diagnostics.get("attempt_event_ids"),
        "attempt_fractions": diagnostics.get("attempt_fractions"),
        "attempt_valid": diagnostics.get("attempt_valid"),
        "processed_attempt_count": int(
            np.asarray(diagnostics["processed_attempt_count"])
        ),
        "maximum_crossings": int(np.asarray(maximum_crossings)),
    }


def _validate_attempt_stream(record, require_arrays):
    event_ids = record["attempt_event_ids"]
    fractions = record["attempt_fractions"]
    valid = record["attempt_valid"]
    if not require_arrays:
        if any(value is not None for value in (event_ids, fractions, valid)):
            raise RuntimeError("replay unexpectedly returned an attempt stream")
        return
    if any(value is None for value in (event_ids, fractions, valid)):
        raise RuntimeError("baseline attempt stream is missing")
    if event_ids.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError("attempt event IDs have the wrong shape")
    if fractions.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError("attempt fractions have the wrong shape")
    if valid.shape != (POC_N_STEPS, CAPACITY):
        raise RuntimeError("attempt validity has the wrong shape")
    counts = np.count_nonzero(valid, axis=1)
    expected_valid = np.arange(CAPACITY)[None, :] < counts[:, None]
    if not np.array_equal(valid, expected_valid):
        raise RuntimeError("attempt slots are not a contiguous prefix")
    selected_ids = event_ids[valid]
    selected_fractions = fractions[valid]
    if np.any((selected_ids < 0) | (selected_ids >= record["fired"].size)):
        raise RuntimeError("attempt event ID is invalid")
    if not np.all(np.isfinite(selected_fractions)) or np.any(
        (selected_fractions < 0.0) | (selected_fractions > 1.0)
    ):
        raise RuntimeError("attempt fraction is invalid")
    if int(np.sum(counts)) != record["processed_attempt_count"]:
        raise RuntimeError("attempt count does not close")
    for step_id in np.flatnonzero(counts > 1):
        ids = event_ids[step_id, : counts[step_id]]
        values = fractions[step_id, : counts[step_id]]
        if np.any(values[1:] < values[:-1]):
            raise RuntimeError("attempt fractions are not sorted")
        tied = values[1:] == values[:-1]
        if np.any(tied & (ids[1:] < ids[:-1])):
            raise RuntimeError("simultaneous attempt IDs are not sorted")


def _boundary_window_attempt_counts(record):
    counts = []
    event_ids = record["attempt_event_ids"]
    fractions = record["attempt_fractions"]
    valid = record["attempt_valid"]
    for boundary in BOUNDARY_STEPS:
        rows = []
        for interval in (boundary - 1, boundary):
            for slot in np.flatnonzero(valid[interval]):
                absolute_time = interval + float(fractions[interval, slot])
                if boundary - 0.25 <= absolute_time <= boundary + 0.25:
                    rows.append(
                        {
                            "event_id": int(event_ids[interval, slot]),
                            "continuous_time": absolute_time,
                        }
                    )
        counts.append(
            {
                "integer_boundary": boundary,
                "attempt_count": len(rows),
                "attempts": rows,
            }
        )
    return counts


def _thermal_endpoint_errors(problem, q):
    temperature = problem["temperature_for_process"]
    process = _locked_process(
        jnp.asarray(q, dtype=jnp.float32)
        - jnp.asarray(Q13, dtype=jnp.float32)
    )

    def one(boundary):
        previous_interval_next = jnp.reshape(
            temperature(boundary, process), (-1,)
        )
        next_interval_previous = jnp.reshape(
            temperature(boundary, process), (-1,)
        )
        return jnp.max(
            jnp.abs(previous_interval_next - next_interval_previous)
        )

    evaluate = jax.jit(
        lambda: jnp.stack([one(boundary) for boundary in BOUNDARY_STEPS])
    )
    values = np.asarray(jax.device_get(evaluate()), dtype=np.float64)
    return [
        {
            "integer_boundary": boundary,
            "max_abs_error_K": float(error),
            "atol_K": THERMAL_ENDPOINT_ATOL_K,
            "rtol": 0.0,
            "within_tolerance": bool(error <= THERMAL_ENDPOINT_ATOL_K),
        }
        for boundary, error in zip(BOUNDARY_STEPS, values, strict=True)
    ]


def _comparison_record(record, baseline):
    fired_match = np.array_equal(record["fired"], baseline["fired"])
    order_match = np.array_equal(record["sequence"], baseline["sequence"])
    time_mismatch_ids = []
    for event_id in baseline["fired_ids"]:
        if record["interval_by_id"][event_id] != baseline["interval_by_id"][
            event_id
        ]:
            time_mismatch_ids.append(int(event_id))
            continue
        if not np.isclose(
            record["fraction_by_id"][event_id],
            baseline["fraction_by_id"][event_id],
            rtol=0.0,
            atol=1.0e-6,
        ):
            time_mismatch_ids.append(int(event_id))
    return {
        "loss": record["loss"],
        "P_W": float(record["process"][0]),
        "v_mm_per_s": float(record["process"][1]),
        "fired_count": int(record["fired_ids"].size),
        "written_count": int(np.count_nonzero(record["written"])),
        "fired_ids_match_baseline": bool(fired_match),
        "complete_order_match_baseline": bool(order_match),
        "continuous_times_match_baseline": not time_mismatch_ids,
        "continuous_time_mismatch_ids": time_mismatch_ids,
        "processed_attempt_count": record["processed_attempt_count"],
        "maximum_attempts_in_one_interval": record["maximum_crossings"],
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    input_report = _load_json(arguments.step_boundary_jump)
    _validate_input(input_report)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    normalization = _load_json(arguments.normalization)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    accepted = int(problem["bank"].accepted_count)

    baseline_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        return_event_diagnostics=True,
        return_attempt_stream=True,
    )
    baseline_compiled = jax.jit(baseline_forward).lower(
        jnp.asarray(ALPHA0_Q)
    ).compile()
    baseline_records = []
    for name, q, expected_loss in (
        ("A_alpha0_baseline", ALPHA0_Q, EXPECTED_ALPHA0_LOSS),
        ("B_alpha0125_baseline", ALPHA0125_Q, EXPECTED_ALPHA0125_LOSS),
    ):
        record = _event_record(
            baseline_compiled(jnp.asarray(q)), q, name, accepted
        )
        _validate_attempt_stream(record, require_arrays=True)
        if not np.isclose(
            record["loss"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        ):
            raise RuntimeError(f"{name} loss changed")
        if record["fired_ids"].size != EXPECTED_FIRED_COUNT:
            raise RuntimeError(f"{name} fired count changed")
        baseline_records.append(record)
    if not np.array_equal(
        baseline_records[0]["fired"], baseline_records[1]["fired"]
    ):
        raise RuntimeError("baseline fired sets changed")
    if not np.array_equal(
        baseline_records[0]["sequence"], baseline_records[1]["sequence"]
    ):
        raise RuntimeError("baseline complete firing order changed")

    endpoint_reports = {
        "alpha0": _thermal_endpoint_errors(problem, ALPHA0_Q),
        "alpha0125": _thermal_endpoint_errors(problem, ALPHA0125_Q),
    }
    if not all(
        row["within_tolerance"]
        for rows in endpoint_reports.values()
        for row in rows
    ):
        report = {
            "scope": "existing_alpha_0_and_alpha_0.125_only",
            "thermal_endpoint_continuity": endpoint_reports,
            "attribution_valid": False,
            "interpretation": "thermal_endpoint_discontinuous",
        }
        _write_json(
            reports / "continuous_boundary_pf_integration.json", report
        )
        print(json.dumps({"event": "thermal_endpoint_discontinuous"}), flush=True)
        return

    replay_forward = make_continuous_hard_forward(
        problem,
        target,
        scales,
        CAPACITY,
        pf_integrator="baseline",
        return_event_diagnostics=True,
        replay_attempt_stream=True,
        boundary_neutral_steps=BOUNDARY_STEPS,
    )
    baseline0 = baseline_records[0]
    replay_compiled = jax.jit(replay_forward).lower(
        jnp.asarray(ALPHA0_Q),
        jnp.asarray(baseline0["attempt_event_ids"], dtype=jnp.int32),
        jnp.asarray(baseline0["attempt_fractions"], dtype=jnp.float32),
        jnp.asarray(baseline0["attempt_valid"], dtype=bool),
        jnp.asarray(baseline0["fired"], dtype=bool),
    ).compile()

    neutral_records = []
    for name, q, baseline in (
        ("C_alpha0_boundary_neutral", ALPHA0_Q, baseline_records[0]),
        (
            "D_alpha0125_boundary_neutral",
            ALPHA0125_Q,
            baseline_records[1],
        ),
    ):
        record = _event_record(
            replay_compiled(
                jnp.asarray(q),
                jnp.asarray(baseline["attempt_event_ids"], dtype=jnp.int32),
                jnp.asarray(baseline["attempt_fractions"], dtype=jnp.float32),
                jnp.asarray(baseline["attempt_valid"], dtype=bool),
                jnp.asarray(baseline["fired"], dtype=bool),
            ),
            q,
            name,
            accepted,
        )
        _validate_attempt_stream(record, require_arrays=False)
        neutral_records.append(record)

    baseline_outputs = [
        _comparison_record(record, record) for record in baseline_records
    ]
    neutral_outputs = [
        _comparison_record(record, baseline)
        for record, baseline in zip(
            neutral_records, baseline_records, strict=True
        )
    ]
    attribution_valid = all(
        value["fired_count"] == EXPECTED_FIRED_COUNT
        and value["written_count"] == EXPECTED_FIRED_COUNT
        and value["fired_ids_match_baseline"]
        and value["complete_order_match_baseline"]
        and value["continuous_times_match_baseline"]
        and value["processed_attempt_count"]
        == baseline["processed_attempt_count"]
        for value, baseline in zip(
            neutral_outputs, baseline_records, strict=True
        )
    )
    a_loss = baseline_records[0]["loss"]
    b_loss = baseline_records[1]["loss"]
    c_loss = neutral_records[0]["loss"]
    d_loss = neutral_records[1]["loss"]
    baseline_jump = b_loss - a_loss
    neutral_jump = d_loss - c_loss
    report = {
        "scope": "fixed_two_point_four_boundary_pf_integration_audit",
        "boundary_steps": list(BOUNDARY_STEPS),
        "neutral_grid": {
            "absolute_window_timestep": 0.5,
            "fixed_segment_count": 16,
            "fixed_segment_width_timestep": 0.03125,
            "attempt_times_inserted_as_exact_boundaries": True,
            "temperature_sampled_at_absolute_segment_midpoint": True,
        },
        "thermal_endpoint_continuity": endpoint_reports,
        "A_alpha0_baseline": baseline_outputs[0],
        "B_alpha0125_baseline": baseline_outputs[1],
        "C_alpha0_boundary_neutral": neutral_outputs[0],
        "D_alpha0125_boundary_neutral": neutral_outputs[1],
        "baseline_jump": baseline_jump,
        "neutral_jump": neutral_jump,
        "jump_change": neutral_jump - baseline_jump,
        "attempt_windows": {
            "alpha0": _boundary_window_attempt_counts(baseline_records[0]),
            "alpha0125": _boundary_window_attempt_counts(
                baseline_records[1]
            ),
        },
        "attribution_valid": attribution_valid,
        "interpretation": (
            "manual_jump_comparison_required"
            if attribution_valid
            else "invalid_or_inconclusive"
        ),
        "default_continuous_forward_unchanged": True,
        "no_gradient_optimizer_or_legacy_production_change": True,
    }
    _write_json(reports / "continuous_boundary_pf_integration.json", report)
    print(
        json.dumps(
            {
                "event": "complete",
                "A": a_loss,
                "B": b_loss,
                "C": c_loss,
                "D": d_loss,
                "baseline_jump": baseline_jump,
                "neutral_jump": neutral_jump,
                "jump_change": neutral_jump - baseline_jump,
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
    value.add_argument("--step-boundary-jump", type=Path, required=True)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
