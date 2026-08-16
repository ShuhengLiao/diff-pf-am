"""Trace hard blockers for terminal fixed-schedule skipped events at 5 um."""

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
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSpherePFState,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    initialize_lifecycle,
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
    _locked_process,
    _make_loss_snapshot,
    _make_replay_forward,
    _scheduled_hard_event_step,
)


CANDIDATES = (
    ("logP_minus", "logP", "minus"),
    ("logv_plus", "logv", "plus"),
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


def _make_fixed_audit_forward(problem, target, scales):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate_ac = make_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    sphere_config = problem["sphere_config"]
    model_config = problem["config"]
    padded = int(stencil.num_padded_sites)

    def forward(log_shift, schedule_steps, selected_sites):
        process = _locked_process(log_shift)
        schedule_steps = jnp.asarray(schedule_steps, dtype=jnp.int32)
        selected_sites = jnp.asarray(selected_sites, dtype=bool)
        if schedule_steps.shape != (padded,):
            raise ValueError("schedule_steps must match padded sites")
        if selected_sites.shape != (padded,):
            raise ValueError("selected_sites must match padded sites")
        initial_temperature = temperature_at_step(0, process)
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        state = CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=initial_flat,
            hard=hard,
            soft=soft,
        )
        false = jnp.zeros((padded,), dtype=bool)
        minus_one = jnp.full((padded,), -1, dtype=jnp.int32)
        nan = jnp.full((padded,), jnp.nan, dtype=initial_eta.dtype)
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            minus_one,
            minus_one,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            nan,
            false,
        )

        def one_step(value, step_id):
            (
                state_value,
                maximum_xz,
                maximum_boundary,
                first_fire_step,
                first_capture_step,
                due_seen,
                due_molten,
                due_armed,
                due_available,
                due_prior_fired,
                due_prior_captured,
                due_cooling,
                due_q_pass,
                due_event_hard,
                due_q_site,
                fire_write_mask_any,
            ) = value
            temperature = temperature_at_step(step_id + 1, process)
            eta_ac = integrate_ac(
                state_value.eta,
                state_value.temperature_prev,
                temperature,
                parameters,
            )
            current_flat = jnp.reshape(temperature, (-1,))
            step_number = step_id.astype(jnp.int32) + 1
            hard_next, event = _scheduled_hard_event_step(
                eta_ac,
                state_value.temperature_prev,
                temperature,
                state_value.hard,
                schedule_steps,
                selected_sites,
                step_number,
                stencil,
                model_config,
                sphere_config,
            )
            eta_hard, _, implantation = apply_compact_spheres(
                eta_ac,
                event["event_hard"],
                jnp.zeros((padded,), dtype=initial_eta.dtype),
                stencil,
                sphere_config,
                fused_scatter=False,
            )
            transition = (~state_value.hard.fired) & hard_next.fired
            first_transition = transition & (first_fire_step < 0)
            first_fire_step = jnp.where(
                first_transition, step_number, first_fire_step
            )
            first_capture = event["captured_now"] & (first_capture_step < 0)
            first_capture_step = jnp.where(
                first_capture, step_number, first_capture_step
            )
            due_now = selected_sites & event["due"]
            due_seen = due_seen | due_now
            due_molten = jnp.where(due_now, event["molten"], due_molten)
            due_armed = jnp.where(due_now, event["armed"], due_armed)
            due_available = jnp.where(
                due_now, event["available"], due_available
            )
            due_prior_fired = jnp.where(
                due_now, state_value.hard.fired, due_prior_fired
            )
            due_prior_captured = jnp.where(
                due_now, state_value.hard.captured, due_prior_captured
            )
            due_cooling = jnp.where(due_now, event["cooling"], due_cooling)
            due_q_pass = jnp.where(
                due_now, event["q_nucleation_pass"], due_q_pass
            )
            due_event_hard = jnp.where(
                due_now, event["event_hard"], due_event_hard
            )
            due_q_site = jnp.where(due_now, event["q_site"], due_q_site)
            writable = jnp.any(
                implantation.write_hard[stencil.target_cell_indices]
                & stencil.target_valid,
                axis=1,
            )
            fire_write_mask_any = jnp.where(
                first_transition, writable, fire_write_mask_any
            )
            state_next = CompactSpherePFState(
                eta=eta_hard,
                temperature_prev=current_flat,
                hard=hard_next,
                soft=state_value.soft,
            )
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(current_flat, shape)),
                jnp.maximum(maximum_boundary, current_flat[boundary_indices]),
                first_fire_step,
                first_capture_step,
                due_seen,
                due_molten,
                due_armed,
                due_available,
                due_prior_fired,
                due_prior_captured,
                due_cooling,
                due_q_pass,
                due_event_hard,
                due_q_site,
                fire_write_mask_any,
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
            final_state,
            maximum_xz,
            maximum_boundary,
            first_fire_step,
            first_capture_step,
            due_seen,
            due_molten,
            due_armed,
            due_available,
            due_prior_fired,
            due_prior_captured,
            due_cooling,
            due_q_pass,
            due_event_hard,
            due_q_site,
            fire_write_mask_any,
        ) = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        snapshot = {
            "process": process,
            "eta_xz": eta_xz,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(snapshot, target, scales)["L_ref"]
        return {
            "loss": loss,
            "fired": final_state.hard.fired[:accepted],
            "first_fire_step": first_fire_step[:accepted],
            "first_capture_step": first_capture_step[:accepted],
            "due_seen": due_seen[:accepted],
            "due_molten": due_molten[:accepted],
            "due_armed": due_armed[:accepted],
            "due_available": due_available[:accepted],
            "due_prior_fired": due_prior_fired[:accepted],
            "due_prior_captured": due_prior_captured[:accepted],
            "due_cooling": due_cooling[:accepted],
            "due_q_pass": due_q_pass[:accepted],
            "due_event_hard": due_event_hard[:accepted],
            "due_q_site": due_q_site[:accepted],
            "fire_write_mask_any": fire_write_mask_any[:accepted],
        }

    return forward, padded


def _make_production_audit_forward(problem, target, scales):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    initialize, phase_step = make_compact_sphere_stepper(
        problem["config"],
        problem["bank"],
        problem["sphere_config"],
        fused_scatter=False,
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    site_indices = stencil.site_linear_indices[:accepted]
    q_limit = jnp.asarray(
        problem["sphere_config"].q_nucleation_max, dtype=initial_eta.dtype
    )
    melting = jnp.asarray(
        problem["config"].material.melting_temperature,
        dtype=initial_eta.dtype,
    )

    def forward(log_shift):
        process = _locked_process(log_shift)
        initial_temperature = temperature_at_step(0, process)
        state = initialize(initial_eta, initial_temperature)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        false = jnp.zeros((accepted,), dtype=bool)
        minus_one = jnp.full((accepted,), -1, dtype=jnp.int32)
        nan = jnp.full((accepted,), jnp.nan, dtype=initial_eta.dtype)
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            minus_one,
            false,
            false,
            false,
            false,
            false,
            false,
            nan,
            false,
        )

        def one_step(value, step_id):
            (
                state_value,
                maximum_xz,
                maximum_boundary,
                first_fire_step,
                fire_armed,
                fire_not_prior_fired,
                fire_not_prior_captured,
                fire_cooling,
                fire_q_pass,
                fire_threshold_pass,
                fire_q_site,
                fire_write_mask_any,
            ) = value
            temperature = temperature_at_step(step_id + 1, process)
            state_next, diagnostics = phase_step(
                state_value, temperature, parameters
            )
            transition = (
                (~state_value.hard.fired[:accepted])
                & state_next.hard.fired[:accepted]
            )
            first_transition = transition & (first_fire_step < 0)
            step_number = step_id.astype(jnp.int32) + 1
            previous_flat = jnp.reshape(state_value.temperature_prev, (-1,))
            current_flat = jnp.reshape(temperature, (-1,))
            q_site = diagnostics.threshold.q[site_indices]
            cooling = current_flat[site_indices] < previous_flat[site_indices]
            q_pass = q_site < q_limit
            effective_undercooling = melting - current_flat[site_indices]
            threshold_pass = (
                effective_undercooling
                >= diagnostics.threshold.critical_undercooling[:accepted]
            )
            first_fire_step = jnp.where(
                first_transition, step_number, first_fire_step
            )
            fire_armed = jnp.where(
                first_transition,
                state_next.hard.armed[:accepted],
                fire_armed,
            )
            fire_not_prior_fired = jnp.where(
                first_transition,
                ~state_value.hard.fired[:accepted],
                fire_not_prior_fired,
            )
            fire_not_prior_captured = jnp.where(
                first_transition,
                ~state_value.hard.captured[:accepted],
                fire_not_prior_captured,
            )
            fire_cooling = jnp.where(first_transition, cooling, fire_cooling)
            fire_q_pass = jnp.where(first_transition, q_pass, fire_q_pass)
            fire_threshold_pass = jnp.where(
                first_transition, threshold_pass, fire_threshold_pass
            )
            fire_q_site = jnp.where(first_transition, q_site, fire_q_site)
            writable = jnp.any(
                diagnostics.implantation.write_hard[
                    stencil.target_cell_indices[:accepted]
                ]
                & stencil.target_valid[:accepted],
                axis=1,
            )
            fire_write_mask_any = jnp.where(
                first_transition, writable, fire_write_mask_any
            )
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(current_flat, shape)),
                jnp.maximum(maximum_boundary, current_flat[boundary_indices]),
                first_fire_step,
                fire_armed,
                fire_not_prior_fired,
                fire_not_prior_captured,
                fire_cooling,
                fire_q_pass,
                fire_threshold_pass,
                fire_q_site,
                fire_write_mask_any,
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
            final_state,
            maximum_xz,
            maximum_boundary,
            first_fire_step,
            fire_armed,
            fire_not_prior_fired,
            fire_not_prior_captured,
            fire_cooling,
            fire_q_pass,
            fire_threshold_pass,
            fire_q_site,
            fire_write_mask_any,
        ) = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        snapshot = {
            "process": process,
            "eta_xz": eta_xz,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(snapshot, target, scales)["L_ref"]
        return {
            "loss": loss,
            "fired": final_state.hard.fired[:accepted],
            "first_fire_step": first_fire_step,
            "fire_armed": fire_armed,
            "fire_not_prior_fired": fire_not_prior_fired,
            "fire_not_prior_captured": fire_not_prior_captured,
            "fire_cooling": fire_cooling,
            "fire_q_pass": fire_q_pass,
            "fire_threshold_pass": fire_threshold_pass,
            "fire_q_site": fire_q_site,
            "fire_write_mask_any": fire_write_mask_any,
        }

    return forward


def _host_result(result):
    return {
        name: (
            float(np.asarray(value))
            if name == "loss"
            else np.asarray(value)
        )
        for name, value in jax.device_get(result).items()
    }


def _first_blocker(fixed, event_id):
    if not bool(fixed["due_seen"][event_id]):
        raise RuntimeError(f"event {event_id} was not due at its scheduled step")
    if not bool(fixed["due_armed"][event_id]):
        return "not_armed"
    if bool(fixed["due_prior_fired"][event_id]):
        return "already_fired"
    if bool(fixed["due_prior_captured"][event_id]):
        return "already_captured"
    if not bool(fixed["due_cooling"][event_id]):
        return "not_cooling"
    if not bool(fixed["due_q_pass"][event_id]):
        return "q_nucleation_max_blocked"
    if not bool(fixed["due_event_hard"][event_id]):
        return "unexpected_no_blocker"
    raise RuntimeError(f"skipped event {event_id} passed every hard condition")


def _condition_resatisfied(reason, production, event_id):
    checks = {
        "not_armed": bool(production["fire_armed"][event_id]),
        "already_fired": bool(production["fire_not_prior_fired"][event_id]),
        "already_captured": bool(
            production["fire_not_prior_captured"][event_id]
        ),
        "not_cooling": bool(production["fire_cooling"][event_id]),
        "q_nucleation_max_blocked": bool(
            production["fire_q_pass"][event_id]
        ),
        "unexpected_no_blocker": True,
    }
    return checks[reason]


def _event_record(event_id, current_step, reason, fixed, production):
    fixed_checks = {
        "molten": bool(fixed["due_molten"][event_id]),
        "armed": bool(fixed["due_armed"][event_id]),
        "available": bool(fixed["due_available"][event_id]),
        "not_previously_fired": not bool(
            fixed["due_prior_fired"][event_id]
        ),
        "not_previously_captured": not bool(
            fixed["due_prior_captured"][event_id]
        ),
        "cooling": bool(fixed["due_cooling"][event_id]),
        "q_nucleation_pass": bool(fixed["due_q_pass"][event_id]),
        "event_hard": bool(fixed["due_event_hard"][event_id]),
        "q_site": float(fixed["due_q_site"][event_id]),
        "first_capture_step": int(fixed["first_capture_step"][event_id]),
    }
    record = {
        "event_id": int(event_id),
        "current_firing_step": int(current_step),
        "first_blocking_condition": reason,
        "fixed_replay_checks_at_current_step": fixed_checks,
    }
    if not bool(production["fired"][event_id]):
        record["candidate_production"] = {"status": "not_fired_in_candidate"}
        return record
    candidate_step = int(production["first_fire_step"][event_id])
    production_checks = {
        "armed": bool(production["fire_armed"][event_id]),
        "not_previously_fired": bool(
            production["fire_not_prior_fired"][event_id]
        ),
        "not_previously_captured": bool(
            production["fire_not_prior_captured"][event_id]
        ),
        "cooling": bool(production["fire_cooling"][event_id]),
        "q_nucleation_pass": bool(production["fire_q_pass"][event_id]),
        "undercooling_threshold_pass": bool(
            production["fire_threshold_pass"][event_id]
        ),
        "q_site": float(production["fire_q_site"][event_id]),
        "write_mask_any": bool(
            production["fire_write_mask_any"][event_id]
        ),
    }
    record["candidate_production"] = {
        "status": "fired",
        "firing_step": candidate_step,
        "step_shift": int(candidate_step - current_step),
        "original_blocking_condition_resatisfied": _condition_resatisfied(
            reason, production, event_id
        ),
        "checks_at_actual_firing_step": production_checks,
    }
    return record


def _summary(records):
    reasons = {}
    fired_shifts = []
    not_fired_ids = []
    for record in records:
        reason = record["first_blocking_condition"]
        reasons.setdefault(reason, []).append(record["event_id"])
        outcome = record["candidate_production"]
        if outcome["status"] == "fired":
            fired_shifts.append(outcome["step_shift"])
        else:
            not_fired_ids.append(record["event_id"])
    return {
        "skipped_count": len(records),
        "cause_counts": {
            reason: len(event_ids) for reason, event_ids in reasons.items()
        },
        "cause_event_ids": reasons,
        "later_fired_in_candidate_count": len(fired_shifts),
        "later_fired_mean_step_shift": (
            None if not fired_shifts else float(np.mean(fired_shifts))
        ),
        "not_fired_in_candidate_count": len(not_fired_ids),
        "not_fired_in_candidate_ids": not_fired_ids,
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    correction = _load_json(arguments.hard_schedule_correction)
    normalization = _load_json(arguments.normalization)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    audit_stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    accepted_count = int(problem["bank"].accepted_count)
    site_valid = np.asarray(audit_stencil.site_valid, dtype=bool)

    production_forward = _make_production_audit_forward(problem, target, scales)
    fixed_forward, padded = _make_fixed_audit_forward(problem, target, scales)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_schedule = jnp.full((padded,), -1, dtype=jnp.int32)
    zero_selected = jnp.zeros((padded,), dtype=bool)
    production_compiled = jax.jit(production_forward).lower(zero_q).compile()
    fixed_compiled = jax.jit(fixed_forward).lower(
        zero_q, zero_schedule, zero_selected
    ).compile()

    current_q = np.asarray(correction["current"]["q"], dtype=np.float64)
    current = _host_result(production_compiled(current_q - Q13))
    _assert_loss(
        current["loss"],
        float(correction["current"]["production_hard_loss"]),
        "current production audit",
    )
    current_ids = np.flatnonzero(current["fired"]).astype(np.int32)
    if current_ids.size != 201:
        raise RuntimeError("current production audit did not fire 201 events")
    current_steps = current["first_fire_step"][current_ids].astype(np.int32)
    if np.any((current_steps < 1) | (current_steps > POC_N_STEPS)):
        raise RuntimeError("current firing step lies outside the simulation")
    schedule = np.full((padded,), -1, dtype=np.int32)
    selected = np.zeros((padded,), dtype=bool)
    schedule[current_ids] = current_steps
    selected[current_ids] = True

    reference_forward, reference_padded = _make_replay_forward(
        problem, target, scales, current_q - Q13
    )
    if reference_padded != padded:
        raise RuntimeError("reference and audit padded site counts differ")
    reference_compiled = jax.jit(reference_forward).lower(
        zero_schedule, zero_selected
    ).compile()
    reference_loss_device, reference_implanted_device = reference_compiled(
        schedule, selected
    )
    reference_loss, reference_implanted = jax.device_get(
        (reference_loss_device, reference_implanted_device)
    )
    _assert_loss(float(reference_loss), current["loss"], "current replay")
    if int(reference_implanted) != 201:
        raise RuntimeError("shared-helper current replay did not implant 201/201")

    candidate_reports = {}
    skipped_sets = {}
    for name, axis_name, sign_name in CANDIDATES:
        previous = correction["axis_probes"][axis_name][sign_name]
        candidate_q = np.asarray(previous["production"]["q"], dtype=np.float64)
        production = _host_result(production_compiled(candidate_q - Q13))
        fixed = _host_result(
            fixed_compiled(candidate_q - Q13, schedule, selected)
        )
        _assert_loss(
            production["loss"],
            float(previous["production"]["production_hard_loss"]),
            f"{name} production audit",
        )
        _assert_loss(
            fixed["loss"],
            float(previous["current_schedule_replay"]["loss"]),
            f"{name} fixed audit",
        )
        production_count = int(np.count_nonzero(production["fired"]))
        fixed_count = int(np.count_nonzero(fixed["fired"]))
        if production_count != int(previous["production"]["fired_event_count"]):
            raise RuntimeError(f"{name} production fired count changed")
        if fixed_count != int(
            previous["current_schedule_replay"]["implanted_count"]
        ):
            raise RuntimeError(f"{name} fixed fired count changed")
        skipped_ids = current_ids[~fixed["fired"][current_ids]]
        expected_skipped = int(
            previous["current_schedule_replay"]["skipped_count"]
        )
        if skipped_ids.size != expected_skipped:
            raise RuntimeError(f"{name} skipped event count changed")
        records = []
        for event_id in skipped_ids:
            if not (0 <= int(event_id) < accepted_count):
                raise RuntimeError("skipped event ID lies outside accepted sites")
            if not bool(site_valid[event_id]):
                raise RuntimeError(f"event {event_id} is not a valid site")
            reason = _first_blocker(fixed, int(event_id))
            records.append(
                _event_record(
                    int(event_id),
                    int(schedule[event_id]),
                    reason,
                    fixed,
                    production,
                )
            )
        for record in records:
            outcome = record["candidate_production"]
            if outcome["status"] == "fired" and not outcome[
                "original_blocking_condition_resatisfied"
            ]:
                raise RuntimeError(
                    f"{name} event {record['event_id']} blocker did not clear"
                )
        candidate_reports[name] = {
            "q": candidate_q.tolist(),
            "production_loss": production["loss"],
            "fixed_replay_loss": fixed["loss"],
            "production_fired_count": production_count,
            "fixed_replay_fired_count": fixed_count,
            "events": records,
            "summary": _summary(records),
        }
        skipped_sets[name] = skipped_ids
        print(
            json.dumps(
                {
                    "event": "candidate_audit_complete",
                    "candidate": name,
                    "summary": candidate_reports[name]["summary"],
                }
            ),
            flush=True,
        )

    overlap = np.intersect1d(
        skipped_sets["logP_minus"],
        skipped_sets["logv_plus"],
        assume_unique=True,
    )
    unique = np.union1d(
        skipped_sets["logP_minus"], skipped_sets["logv_plus"]
    )
    report = {
        "current": {
            "q": current_q.tolist(),
            "production_hard_loss": current["loss"],
            "fired_event_count": int(current_ids.size),
            "fixed_schedule_implanted_count": int(reference_implanted),
        },
        "candidates": candidate_reports,
        "cross_candidate": {
            "overlap_event_ids": overlap.astype(int).tolist(),
            "overlap_count": int(overlap.size),
            "unique_skipped_event_ids": unique.astype(int).tolist(),
            "unique_skipped_event_count": int(unique.size),
        },
        "write_mask_policy": (
            "write_hard is post-event and is not a fixed-replay fired-count blocker"
        ),
        "verdict": "report_only_no_automatic_dominance",
    }
    _write_json(reports / "terminal_skipped_event_causes.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--hard-schedule-correction", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
