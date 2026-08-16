"""Probe fixed-event nucleation replay at continuous firing times."""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.implantation import (
    apply_compact_spheres,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_integrator,
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.ss316l_design.roi_vgg_design import (
    _two_level_remat_scan,
    configure_vgg_target,
    melt_soft_mask,
    overflow_relu_loss,
    xz_center_slice,
)
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    LOSS_ATOL,
    LOSS_RTOL,
)
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    _continuous_crossing,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    Q13,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _event_result,
)
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import (
    _locked_process,
    _make_event_time_forward,
    _make_loss_snapshot,
)


EXPECTED_EVENT_COUNT = 201
EXPECTED_CURRENT_LOSS = 1.2966525554656982
EXPECTED_CANDIDATE_LOSS = 1.3124499320983887
EXPECTED_CURRENT_PROCESS = np.asarray(
    (202.43087768554688, 366.7119140625), dtype=np.float64
)
EXPECTED_CANDIDATE_PROCESS = np.asarray(
    (202.49026489257812, 366.6175842285156), dtype=np.float64
)
TIMING_OFFSETS = (-0.1, 0.0, 0.1)
INTEGRATOR_ATOL = 2.0e-6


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


def _load_points(path):
    diagnostic = _load_json(path)
    result = {}
    locked = {
        "current": (EXPECTED_CURRENT_LOSS, EXPECTED_CURRENT_PROCESS),
        "candidate": (EXPECTED_CANDIDATE_LOSS, EXPECTED_CANDIDATE_PROCESS),
    }
    for name, (expected_loss, expected_process) in locked.items():
        point = diagnostic[name]
        q = np.asarray(point["q"], dtype=np.float64)
        process = np.asarray(
            (point["P_W"], point["v_mm_per_s"]), dtype=np.float64
        )
        loss = float(point["production_hard_loss"])
        fired_count = int(point["fired_event_count"])
        if q.shape != (2,) or not np.all(np.isfinite(q)):
            raise RuntimeError(f"{name} q is not a finite two-vector")
        if not np.allclose(process, expected_process, rtol=0.0, atol=1.0e-5):
            raise RuntimeError(f"{name} process changed")
        _assert_loss(loss, expected_loss, f"{name} input loss")
        if fired_count != EXPECTED_EVENT_COUNT:
            raise RuntimeError(f"{name} fired count changed")
        result[name] = {"q": q, "process": process, "loss": loss}
    return result


def _validate_event_result(name, result, point):
    _assert_loss(result["loss"], point["loss"], f"{name} production loss")
    if not np.allclose(
        result["process"], point["process"], rtol=0.0, atol=1.0e-5
    ):
        raise RuntimeError(f"{name} production process changed")
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event transition mismatch is nonzero")
    if not np.array_equal(result["fired"], result["first_fire_step"] >= 0):
        raise RuntimeError(f"{name} fired set and first steps disagree")
    if np.count_nonzero(result["fired"]) != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} production fired count changed")


def _continuous_times(result, event_ids, name):
    steps = result["first_fire_step"][event_ids]
    before = result["guard_before_fire"][event_ids]
    after = result["guard_at_fire"][event_ids]
    if np.any((steps < 1) | (steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} firing step lies outside the simulation")
    if not np.all((before < 0.0) & (after >= 0.0)):
        raise RuntimeError(f"{name} firing guard does not bracket zero")
    times = np.asarray(
        _continuous_crossing(steps, before, after), dtype=np.float64
    )
    if not np.all(np.isfinite(times)):
        raise FloatingPointError(f"{name} continuous firing time is non-finite")
    if not np.array_equal(np.ceil(times).astype(np.int32), steps):
        raise RuntimeError(f"{name} continuous time does not map to firing step")
    return times


def _schedule_slot_count(schedule_specs):
    maximum = 0
    for _, times in schedule_specs:
        steps = np.ceil(times).astype(np.int32)
        counts = np.bincount(steps, minlength=POC_N_STEPS + 1)
        maximum = max(maximum, int(np.max(counts)))
    if maximum <= 0:
        raise RuntimeError("continuous schedules contain no events")
    return maximum


def _build_dense_schedule(event_ids, times, max_slots, name):
    times = np.asarray(times, dtype=np.float64)
    event_ids = np.asarray(event_ids, dtype=np.int32)
    if event_ids.shape != times.shape:
        raise ValueError(f"{name} IDs and continuous times differ in shape")
    steps = np.ceil(times).astype(np.int32)
    fractions = times - (steps.astype(np.float64) - 1.0)
    if np.any((steps < 1) | (steps > POC_N_STEPS)):
        raise RuntimeError(f"{name} offset schedule lies outside the simulation")
    if np.any((fractions < 0.0) | (fractions > 1.0)):
        raise RuntimeError(f"{name} within-step fraction is invalid")

    dense_ids = np.zeros((POC_N_STEPS, max_slots), dtype=np.int32)
    dense_fractions = np.ones((POC_N_STEPS, max_slots), dtype=np.float32)
    dense_valid = np.zeros((POC_N_STEPS, max_slots), dtype=bool)
    order = np.lexsort((event_ids, fractions, steps))
    per_step = np.zeros((POC_N_STEPS,), dtype=np.int32)
    for index in order:
        row = int(steps[index] - 1)
        slot = int(per_step[row])
        if slot >= max_slots:
            raise RuntimeError(f"{name} exceeds the compiled event-slot count")
        dense_ids[row, slot] = int(event_ids[index])
        dense_fractions[row, slot] = float(fractions[index])
        dense_valid[row, slot] = True
        per_step[row] += 1
    if int(np.count_nonzero(dense_valid)) != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} schedule does not contain 201 events")
    return {
        "event_ids": dense_ids,
        "fractions": dense_fractions,
        "valid": dense_valid,
        "step_min": int(np.min(steps)),
        "step_max": int(np.max(steps)),
        "maximum_events_in_one_step": int(np.max(per_step)),
    }


def _build_dense_schedule_jax(event_ids, times, max_slots):
    """Route a differentiable event stream into fixed per-step slots."""
    event_ids = jnp.asarray(event_ids, dtype=jnp.int32)
    times = jnp.asarray(times)
    if event_ids.ndim != 1 or times.shape != event_ids.shape:
        raise ValueError("event IDs and continuous times must be matching vectors")
    if max_slots <= 0:
        raise ValueError("max_slots must be positive")

    sorted_times, sorted_ids = jax.lax.sort(
        (times, event_ids),
        dimension=0,
        is_stable=True,
        num_keys=2,
    )
    steps = jnp.ceil(sorted_times).astype(jnp.int32)
    rows = steps - 1
    fractions = sorted_times - rows.astype(sorted_times.dtype)

    positions = jnp.arange(event_ids.size, dtype=jnp.int32)
    same_step = rows[:, None] == rows[None, :]
    preceding = positions[None, :] <= positions[:, None]
    slots = jnp.sum(same_step & preceding, axis=1, dtype=jnp.int32) - 1
    in_time_domain = (rows >= 0) & (rows < POC_N_STEPS)
    in_capacity = (slots >= 0) & (slots < max_slots)
    routable = in_time_domain & in_capacity
    overflow_count = jnp.sum(~routable, dtype=jnp.int32)

    safe_rows = jnp.clip(rows, 0, POC_N_STEPS - 1)
    safe_slots = jnp.clip(slots, 0, max_slots - 1)
    dense_ids = jnp.zeros((POC_N_STEPS, max_slots), dtype=jnp.int32)
    dense_fractions = jnp.ones(
        (POC_N_STEPS, max_slots), dtype=sorted_times.dtype
    )
    dense_valid = jnp.zeros((POC_N_STEPS, max_slots), dtype=bool)
    dense_ids = dense_ids.at[safe_rows, safe_slots].set(sorted_ids)
    dense_fractions = dense_fractions.at[safe_rows, safe_slots].set(
        fractions
    )
    dense_valid = dense_valid.at[safe_rows, safe_slots].set(routable)
    return dense_ids, dense_fractions, dense_valid, overflow_count


def _make_continuous_replay_forward(
    problem,
    target,
    scales,
    max_slots,
):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate_fraction = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    padded = int(stencil.num_padded_sites)
    padded_indices = jnp.arange(padded, dtype=jnp.int32)

    def forward(log_shift, schedule_ids, schedule_fractions, schedule_valid):
        schedule_ids = jnp.asarray(schedule_ids, dtype=jnp.int32)
        schedule_fractions = jnp.asarray(
            schedule_fractions, dtype=initial_eta.dtype
        )
        schedule_valid = jnp.asarray(schedule_valid, dtype=bool)
        expected_shape = (POC_N_STEPS, max_slots)
        if schedule_ids.shape != expected_shape:
            raise ValueError("schedule event IDs have the wrong shape")
        if schedule_fractions.shape != expected_shape:
            raise ValueError("schedule fractions have the wrong shape")
        if schedule_valid.shape != expected_shape:
            raise ValueError("schedule validity mask has the wrong shape")

        process = _locked_process(log_shift)
        initial_temperature = temperature_at_step(0, process)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            initial_eta,
            initial_flat,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            jnp.zeros((padded,), dtype=bool),
            jnp.zeros((padded,), dtype=bool),
        )

        def one_step(value, step_id):
            (
                eta,
                temperature_previous,
                maximum_xz,
                maximum_boundary,
                scheduled_events,
                written_events,
            ) = value
            temperature_next = temperature_at_step(step_id + 1, process)
            temperature_next_flat = jnp.reshape(temperature_next, (-1,))
            ids_at_step = schedule_ids[step_id]
            fractions_at_step = schedule_fractions[step_id]
            valid_at_step = schedule_valid[step_id]

            def one_event(slot, event_carry):
                eta_value, fraction_start, scheduled_value, written_value = (
                    event_carry
                )
                event_id = ids_at_step[slot]
                fraction = fractions_at_step[slot]
                valid = valid_at_step[slot]

                def implant(values):
                    eta_before, start, scheduled_before, written_before = values
                    eta_at_event = integrate_fraction(
                        eta_before,
                        temperature_previous,
                        temperature_next_flat,
                        parameters,
                        start,
                        fraction,
                    )
                    event_hard = (padded_indices == event_id) & valid
                    eta_after, _, implantation = apply_compact_spheres(
                        eta_at_event,
                        event_hard,
                        jnp.zeros((padded,), dtype=initial_eta.dtype),
                        stencil,
                        problem["sphere_config"],
                        fused_scatter=False,
                    )
                    target_indices = stencil.target_cell_indices[event_id]
                    target_valid = stencil.target_valid[event_id]
                    write_any = jnp.any(
                        implantation.write_hard[target_indices] & target_valid
                    )
                    return (
                        eta_after,
                        fraction,
                        scheduled_before.at[event_id].set(True),
                        written_before.at[event_id].set(write_any),
                    )

                return jax.lax.cond(valid, implant, lambda values: values, event_carry)

            event_initial = (
                eta,
                jnp.asarray(0.0, dtype=initial_eta.dtype),
                scheduled_events,
                written_events,
            )
            eta_events, last_fraction, scheduled_next, written_next = (
                jax.lax.fori_loop(0, max_slots, one_event, event_initial)
            )
            eta_next = integrate_fraction(
                eta_events,
                temperature_previous,
                temperature_next_flat,
                parameters,
                last_fraction,
                jnp.asarray(1.0, dtype=initial_eta.dtype),
            )
            return (
                eta_next,
                temperature_next_flat,
                jnp.maximum(
                    maximum_xz, xz_center_slice(temperature_next_flat, shape)
                ),
                jnp.maximum(
                    maximum_boundary,
                    temperature_next_flat[boundary_indices],
                ),
                scheduled_next,
                written_next,
            )

        final = _two_level_remat_scan(
            one_step,
            carry,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        (
            final_eta,
            _,
            maximum_xz,
            maximum_boundary,
            scheduled_events,
            written_events,
        ) = final
        eta_xz = xz_center_slice(final_eta, shape)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        return (
            loss,
            process,
            jnp.sum(scheduled_events[:accepted], dtype=jnp.int32),
            jnp.sum(written_events[:accepted], dtype=jnp.int32),
        )

    return forward


def _make_integrator_validation(problem):
    base = make_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    fractional = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature_at_step = problem["temperature_for_process"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])

    def validate(log_shift):
        process = _locked_process(log_shift)
        previous = temperature_at_step(0, process)
        following = temperature_at_step(1, process)
        reference = base(initial_eta, previous, following, parameters)
        full = fractional(
            initial_eta, previous, following, parameters, 0.0, 1.0
        )
        left = fractional(
            initial_eta, previous, following, parameters, 0.0, 0.5
        )
        split = fractional(left, previous, following, parameters, 0.5, 1.0)
        return (
            jnp.max(jnp.abs(full - reference)),
            jnp.max(jnp.abs(split - reference)),
        )

    return validate


def _run_replay(compiled, log_shift, schedule, name):
    devices = compiled(
        jnp.asarray(log_shift, dtype=jnp.float32),
        jnp.asarray(schedule["event_ids"], dtype=jnp.int32),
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
        "step_min": schedule["step_min"],
        "step_max": schedule["step_max"],
        "maximum_events_in_one_step": schedule[
            "maximum_events_in_one_step"
        ],
    }
    if not np.all(
        np.isfinite((record["loss"], record["P_W"], record["v_mm_per_s"]))
    ):
        raise FloatingPointError(f"{name} continuous replay is non-finite")
    if record["scheduled_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not schedule 201/201 events")
    if record["written_event_count"] != EXPECTED_EVENT_COUNT:
        raise RuntimeError(f"{name} did not write 201/201 events")
    print(json.dumps({"event": "continuous_replay", "name": name, **record}), flush=True)
    return record


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    points = _load_points(arguments.terminal_diagnostic)
    normalization = _load_json(arguments.normalization)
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

    production = {}
    for name in ("current", "candidate"):
        shift = points[name]["q"] - Q13
        result = _event_result(
            event_compiled(jnp.asarray(shift, dtype=jnp.float32), zero_timing),
            accepted,
        )
        _validate_event_result(name, result, points[name])
        production[name] = result

    current_ids = np.flatnonzero(production["current"]["fired"]).astype(
        np.int32
    )
    candidate_ids = np.flatnonzero(production["candidate"]["fired"]).astype(
        np.int32
    )
    if not np.array_equal(current_ids, candidate_ids):
        raise RuntimeError("current and candidate fired IDs differ")
    if current_ids.size != EXPECTED_EVENT_COUNT:
        raise RuntimeError("common fired event count changed")

    current_times = _continuous_times(
        production["current"], current_ids, "current"
    )
    candidate_times = _continuous_times(
        production["candidate"], current_ids, "candidate"
    )
    schedule_specs = [
        ("current", current_times),
        ("candidate", candidate_times),
        *[
            (f"current_offset_{offset:+.1f}", current_times + offset)
            for offset in TIMING_OFFSETS
        ],
    ]
    max_slots = _schedule_slot_count(schedule_specs)
    schedules = {
        name: _build_dense_schedule(current_ids, times, max_slots, name)
        for name, times in schedule_specs
    }

    validate_integrator = jax.jit(_make_integrator_validation(problem)).lower(
        jnp.zeros((2,), dtype=jnp.float32)
    ).compile()
    integrator_devices = validate_integrator(
        jnp.asarray(points["current"]["q"] - Q13, dtype=jnp.float32)
    )
    integrator_devices[0].block_until_ready()
    full_error, split_error = (
        float(np.asarray(value))
        for value in jax.device_get(integrator_devices)
    )
    if not np.all(np.isfinite((full_error, split_error))):
        raise FloatingPointError("fractional integrator validation is non-finite")
    if max(full_error, split_error) > INTEGRATOR_ATOL:
        raise RuntimeError(
            "fractional integrator changed the no-event four-substep result"
        )

    replay_forward = _make_continuous_replay_forward(
        problem, target, scales, max_slots
    )
    sample = schedules["current"]
    replay_compiled = jax.jit(replay_forward).lower(
        zero_q,
        jnp.asarray(sample["event_ids"], dtype=jnp.int32),
        jnp.asarray(sample["fractions"], dtype=jnp.float32),
        jnp.asarray(sample["valid"], dtype=bool),
    ).compile()
    current_shift = points["current"]["q"] - Q13
    candidate_shift = points["candidate"]["q"] - Q13
    current_continuous = _run_replay(
        replay_compiled, current_shift, schedules["current"], "current"
    )
    candidate_continuous = _run_replay(
        replay_compiled,
        candidate_shift,
        schedules["candidate"],
        "candidate",
    )
    offset_records = {}
    for offset in TIMING_OFFSETS:
        name = f"current_offset_{offset:+.1f}"
        offset_records[f"{offset:+.1f}"] = _run_replay(
            replay_compiled, current_shift, schedules[name], name
        )

    a = float(production["current"]["loss"])
    b = float(production["candidate"]["loss"])
    c = float(current_continuous["loss"])
    d = float(candidate_continuous["loss"])
    integer_change = b - a
    continuous_change = d - c
    if integer_change == 0.0:
        raise RuntimeError("integer production loss change is zero")
    change_ratio = abs(continuous_change) / abs(integer_change)
    zero_loss = offset_records["+0.0"]["loss"]
    _assert_loss(zero_loss, c, "zero-offset continuous replay")
    response_tolerance = LOSS_ATOL + LOSS_RTOL * abs(zero_loss)
    offset_deltas = {
        key: float(value["loss"] - zero_loss)
        for key, value in offset_records.items()
    }
    timing_response_distinguishable = bool(
        abs(offset_deltas["-0.1"]) > response_tolerance
        or abs(offset_deltas["+0.1"]) > response_tolerance
    )
    finite = np.asarray(
        (
            a,
            b,
            c,
            d,
            integer_change,
            continuous_change,
            change_ratio,
            *offset_deltas.values(),
        ),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(finite)):
        raise FloatingPointError("continuous replay comparison is non-finite")

    report = {
        "scope": (
            "fixed_201_event_continuous_time_replay_with_hard_q_write_mask"
        ),
        "points": {
            "current": {
                "q": points["current"]["q"].tolist(),
                "P_W": float(production["current"]["process"][0]),
                "v_mm_per_s": float(production["current"]["process"][1]),
                "production_loss_A": a,
                "continuous_replay_loss_C": c,
            },
            "candidate": {
                "q": points["candidate"]["q"].tolist(),
                "P_W": float(production["candidate"]["process"][0]),
                "v_mm_per_s": float(production["candidate"]["process"][1]),
                "production_loss_B": b,
                "continuous_replay_loss_D": d,
            },
        },
        "event_validation": {
            "common_event_count": int(current_ids.size),
            "fired_ids_identical": True,
            "current_continuous_time_min": float(np.min(current_times)),
            "current_continuous_time_max": float(np.max(current_times)),
            "candidate_continuous_time_min": float(np.min(candidate_times)),
            "candidate_continuous_time_max": float(np.max(candidate_times)),
            "compiled_maximum_events_in_one_step": max_slots,
            "all_replays_scheduled_and_wrote_201_events": True,
        },
        "fractional_integrator_validation": {
            "no_event_full_step_max_abs_error": full_error,
            "original_boundary_split_max_abs_error": split_error,
            "tolerance": INTEGRATOR_ATOL,
            "passed": True,
        },
        "comparison": {
            "integer_change_B_minus_A": float(integer_change),
            "continuous_change_D_minus_C": float(continuous_change),
            "absolute_change_ratio": float(change_ratio),
            "continuous_absolute_change_smaller": bool(
                abs(continuous_change) < abs(integer_change)
            ),
        },
        "current_uniform_timing_offsets": {
            "offsets_in_production_timesteps": list(TIMING_OFFSETS),
            "replays": offset_records,
            "loss_deltas_from_zero_offset": offset_deltas,
            "response_tolerance": float(response_tolerance),
            "timing_response_distinguishable": timing_response_distinguishable,
            "monotonicity_not_required": True,
            "gradient_not_estimated": True,
        },
        "interpretation_policy": (
            "report_only_fixed_event_continuous_time_numerical_replay"
        ),
    }
    _write_json(reports / "continuous_time_nucleation_replay.json", report)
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
