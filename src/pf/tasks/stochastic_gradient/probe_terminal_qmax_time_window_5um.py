"""Audit terminal intrinsic firing times against the fixed-path qmax window."""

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
    truncated_gaussian_undercooling,
)
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    _continuous_crossing,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    build_poc_problem,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import (
    Q13,
)
from src.pf.tasks.stochastic_gradient.probe_event_time_terminal_loss_5um import (
    _locked_process,
    _scheduled_hard_event_step,
)


POINT_NAMES = ("current", "logP_minus", "logv_plus")
EXPECTED_PRODUCTION_COUNTS = {
    "current": 201,
    "logP_minus": 200,
    "logv_plus": 201,
}
EXPECTED_FIXED_COUNTS = {
    "current": 201,
    "logP_minus": 196,
    "logv_plus": 191,
}


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_input(audit):
    cross = audit["cross_candidate"]
    unique_ids = np.asarray(cross["unique_skipped_event_ids"], dtype=np.int32)
    overlap_ids = np.asarray(cross["overlap_event_ids"], dtype=np.int32)
    if unique_ids.size != 10 or np.unique(unique_ids).size != 10:
        raise RuntimeError("skipped-event audit must contain 10 unique event IDs")
    if overlap_ids.size != 5 or np.unique(overlap_ids).size != 5:
        raise RuntimeError("skipped-event audit must contain 5 overlap event IDs")
    if not np.array_equal(np.intersect1d(unique_ids, overlap_ids), overlap_ids):
        raise RuntimeError("overlap event IDs are not a subset of unique IDs")

    skipped_ids = {}
    total_instances = 0
    later_fired_instances = 0
    for name in ("logP_minus", "logv_plus"):
        candidate = audit["candidates"][name]
        records = candidate["events"]
        ids = np.asarray([row["event_id"] for row in records], dtype=np.int32)
        if np.unique(ids).size != ids.size:
            raise RuntimeError(f"{name} contains duplicate skipped event IDs")
        for row in records:
            if row["first_blocking_condition"] != "q_nucleation_max_blocked":
                raise RuntimeError(f"{name} includes a non-qmax blocker")
            if row["candidate_production"]["status"] == "fired":
                later_fired_instances += 1
        skipped_ids[name] = ids
        total_instances += ids.size
    if total_instances != 15:
        raise RuntimeError("skipped-event audit must contain 15 instances")
    if later_fired_instances != 14:
        raise RuntimeError("skipped-event audit must contain 14 later-fired instances")
    if not np.array_equal(
        np.union1d(skipped_ids["logP_minus"], skipped_ids["logv_plus"]),
        unique_ids,
    ):
        raise RuntimeError("candidate skipped sets do not close to the unique set")
    return unique_ids, overlap_ids, skipped_ids


def _make_production_trace(problem):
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
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    site_indices = stencil.site_linear_indices[:accepted]
    q_limit = jnp.asarray(
        problem["sphere_config"].q_nucleation_max, dtype=initial_eta.dtype
    )

    def forward(log_shift):
        process = _locked_process(log_shift)
        initial_temperature = temperature_at_step(0, process)
        state = initialize(initial_eta, initial_temperature)
        first_fire_step = jnp.full((accepted,), -1, dtype=jnp.int32)
        fire_q_pass = jnp.zeros((accepted,), dtype=bool)
        fire_q_site = jnp.full(
            (accepted,), jnp.nan, dtype=initial_eta.dtype
        )

        def one_step(carry, step_id):
            state_value, first_step, q_pass_at_fire, q_site_at_fire = carry
            temperature = temperature_at_step(step_id + 1, process)
            state_next, diagnostics = phase_step(
                state_value, temperature, parameters
            )
            transition = (
                (~state_value.hard.fired[:accepted])
                & state_next.hard.fired[:accepted]
            )
            first_transition = transition & (first_step < 0)
            step_number = step_id.astype(jnp.int32) + 1
            q_site = diagnostics.threshold.q[site_indices]
            q_pass = q_site < q_limit
            first_step = jnp.where(first_transition, step_number, first_step)
            q_pass_at_fire = jnp.where(
                first_transition, q_pass, q_pass_at_fire
            )
            q_site_at_fire = jnp.where(
                first_transition, q_site, q_site_at_fire
            )
            return (
                state_next,
                first_step,
                q_pass_at_fire,
                q_site_at_fire,
            ), None

        final, _ = jax.lax.scan(
            one_step,
            (state, first_fire_step, fire_q_pass, fire_q_site),
            jnp.arange(POC_N_STEPS, dtype=jnp.int32),
        )
        final_state, first_fire_step, fire_q_pass, fire_q_site = final
        return {
            "fired": final_state.hard.fired[:accepted],
            "first_fire_step": first_fire_step,
            "fire_q_pass": fire_q_pass,
            "fire_q_site": fire_q_site,
        }

    return forward


def _make_fixed_window_trace(problem, audit_ids):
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
    parameters = problem["parameters"]
    model_config = problem["config"]
    sphere_config = problem["sphere_config"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    padded = int(stencil.num_padded_sites)
    audit_indices = jnp.asarray(audit_ids, dtype=jnp.int32)
    audit_linear_indices = stencil.site_linear_indices[audit_indices]
    q_limit = jnp.asarray(
        sphere_config.q_nucleation_max, dtype=initial_eta.dtype
    )

    def forward(log_shift, schedule_steps, selected_sites):
        process = _locked_process(log_shift)
        schedule_steps = jnp.asarray(schedule_steps, dtype=jnp.int32)
        selected_sites = jnp.asarray(selected_sites, dtype=bool)
        if schedule_steps.shape != (padded,):
            raise ValueError("schedule_steps must match padded sites")
        if selected_sites.shape != (padded,):
            raise ValueError("selected_sites must match padded sites")
        initial_temperature = temperature_at_step(0, process)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        state = CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=initial_flat,
            hard=hard,
            soft=soft,
        )
        first_fire_step = jnp.full((padded,), -1, dtype=jnp.int32)
        initial_q = jnp.sum(initial_eta**2, axis=1)
        initial_q_margin = q_limit - initial_q[audit_linear_indices]
        initial_temperature_sites = initial_flat[audit_linear_indices]

        def one_step(carry, step_id):
            state_value, first_step = carry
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
            eta_hard, _, _ = apply_compact_spheres(
                eta_ac,
                event["event_hard"],
                jnp.zeros((padded,), dtype=initial_eta.dtype),
                stencil,
                sphere_config,
                fused_scatter=False,
            )
            transition = (~state_value.hard.fired) & hard_next.fired
            first_transition = transition & (first_step < 0)
            first_step = jnp.where(
                first_transition, step_number, first_step
            )
            state_next = CompactSpherePFState(
                eta=eta_hard,
                temperature_prev=current_flat,
                hard=hard_next,
                soft=state_value.soft,
            )
            trace = (
                q_limit - event["q_site"][audit_indices],
                event["armed"][audit_indices],
                current_flat[audit_linear_indices],
            )
            return (state_next, first_step), trace

        final, trace = jax.lax.scan(
            one_step,
            (state, first_fire_step),
            jnp.arange(POC_N_STEPS, dtype=jnp.int32),
        )
        final_state, first_fire_step = final
        q_margin_steps, armed_steps, temperature_steps = trace
        return {
            "fired": final_state.hard.fired[:accepted],
            "first_fire_step": first_fire_step[:accepted],
            "initial_q_margin": initial_q_margin,
            "q_margin_steps": q_margin_steps,
            "initial_temperature_sites": initial_temperature_sites,
            "temperature_steps": temperature_steps,
            "armed_steps": armed_steps,
        }

    return forward, padded


def _host_result(result):
    return {
        name: np.asarray(value)
        for name, value in jax.device_get(result).items()
    }


def _intrinsic_crossing(temperature, armed, critical, melting):
    temperature = np.asarray(temperature, dtype=np.float64)
    armed = np.asarray(armed, dtype=bool)
    if temperature.shape != (POC_N_STEPS + 1,):
        raise RuntimeError("site temperature history has the wrong shape")
    if armed.shape != (POC_N_STEPS + 1,):
        raise RuntimeError("site armed history has the wrong shape")
    guard = float(melting) - temperature - float(critical)
    cooling = temperature[1:] < temperature[:-1]
    crossings = np.flatnonzero(
        armed[1:]
        & cooling
        & (guard[:-1] < 0.0)
        & (guard[1:] >= 0.0)
    ) + 1
    if crossings.size == 0:
        return {
            "status": "unavailable_no_armed_cooling_crossing",
            "s_fire": None,
            "crossing_step": None,
            "guard_before": None,
            "guard_after": None,
        }
    step = int(crossings[0])
    s_fire = float(
        _continuous_crossing(
            np.asarray([step], dtype=np.int32),
            np.asarray([guard[step - 1]], dtype=np.float64),
            np.asarray([guard[step]], dtype=np.float64),
        )[0]
    )
    crossing_step = int(np.ceil(s_fire))
    if crossing_step != step:
        raise RuntimeError("continuous firing coordinate does not map to bracket step")
    return {
        "status": "valid",
        "s_fire": s_fire,
        "crossing_step": step,
        "guard_before": float(guard[step - 1]),
        "guard_after": float(guard[step]),
    }


def _window_close(q_margin, old_step, s_fire, *, skipped):
    q_margin = np.asarray(q_margin, dtype=np.float64)
    if q_margin.shape != (POC_N_STEPS + 1,):
        raise RuntimeError("qmax margin history has the wrong shape")
    if not (1 <= int(old_step) <= POC_N_STEPS):
        raise RuntimeError("old firing step lies outside the simulation")
    old_step = int(old_step)
    old_margin = float(q_margin[old_step])
    old_allowed = bool(old_margin > 0.0)
    if not skipped:
        if not old_allowed:
            raise RuntimeError("non-skipped event is qmax-blocked at its old step")
        return {
            "status": "window_open_at_schedule",
            "old_step_allowed": True,
            "old_step_q_margin": old_margin,
            "last_allowed_step": None,
            "first_blocked_step": None,
            "last_allowed_q_margin": None,
            "first_blocked_q_margin": None,
            "s_close": None,
            "old_step_minus_s_close": None,
            "s_close_minus_s_fire": None,
        }
    if old_allowed:
        raise RuntimeError("skipped event is qmax-allowed at its old step")
    allowed_steps = np.flatnonzero(q_margin[:old_step] > 0.0)
    if allowed_steps.size == 0:
        return {
            "status": "unavailable_no_allowed_step_before_schedule",
            "old_step_allowed": False,
            "old_step_q_margin": old_margin,
            "last_allowed_step": None,
            "first_blocked_step": None,
            "last_allowed_q_margin": None,
            "first_blocked_q_margin": None,
            "s_close": None,
            "old_step_minus_s_close": None,
            "s_close_minus_s_fire": None,
        }
    last_allowed = int(allowed_steps[-1])
    first_blocked = last_allowed + 1
    allowed_margin = float(q_margin[last_allowed])
    blocked_margin = float(q_margin[first_blocked])
    if not (allowed_margin > 0.0 and blocked_margin <= 0.0):
        raise RuntimeError("qmax close bracket does not straddle the strict gate")
    if np.any(q_margin[first_blocked : old_step + 1] > 0.0):
        raise RuntimeError("selected qmax close is not the last close before schedule")
    denominator = allowed_margin - blocked_margin
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise RuntimeError("qmax close interpolation denominator is invalid")
    s_close = float(last_allowed + allowed_margin / denominator)
    return {
        "status": "valid",
        "old_step_allowed": False,
        "old_step_q_margin": old_margin,
        "last_allowed_step": last_allowed,
        "first_blocked_step": first_blocked,
        "last_allowed_q_margin": allowed_margin,
        "first_blocked_q_margin": blocked_margin,
        "s_close": s_close,
        "old_step_minus_s_close": float(old_step - s_close),
        "s_close_minus_s_fire": (
            None if s_fire is None else float(s_close - s_fire)
        ),
    }


def _point_q(audit, name):
    if name == "current":
        return np.asarray(audit["current"]["q"], dtype=np.float64)
    return np.asarray(audit["candidates"][name]["q"], dtype=np.float64)


def _candidate_outcomes(audit, name):
    if name == "current":
        return {}
    return {
        int(row["event_id"]): row["candidate_production"]
        for row in audit["candidates"][name]["events"]
    }


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    logs = output / "logs"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    audit = _load_json(arguments.skipped_event_audit)
    audit_ids, overlap_ids, skipped_ids = _validate_input(audit)
    problem = build_poc_problem(arguments.tesr)
    accepted = int(problem["bank"].accepted_count)
    if np.any((audit_ids < 0) | (audit_ids >= accepted)):
        raise RuntimeError("audit event ID lies outside accepted sites")
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    site_valid = np.asarray(stencil.site_valid, dtype=bool)
    if not np.all(site_valid[audit_ids]):
        raise RuntimeError("audit includes an invalid stencil site")

    production_forward = _make_production_trace(problem)
    fixed_forward, padded = _make_fixed_window_trace(problem, audit_ids)
    zero_q = jnp.zeros((2,), dtype=jnp.float32)
    zero_schedule = jnp.full((padded,), -1, dtype=jnp.int32)
    zero_selected = jnp.zeros((padded,), dtype=bool)
    production_compiled = jax.jit(production_forward).lower(zero_q).compile()
    fixed_compiled = jax.jit(fixed_forward).lower(
        zero_q, zero_schedule, zero_selected
    ).compile()

    current_q = _point_q(audit, "current")
    current_production = _host_result(
        production_compiled(jnp.asarray(current_q - Q13, dtype=jnp.float32))
    )
    current_ids = np.flatnonzero(current_production["fired"]).astype(np.int32)
    if current_ids.size != EXPECTED_PRODUCTION_COUNTS["current"]:
        raise RuntimeError("current production fired count changed")
    current_steps = current_production["first_fire_step"][current_ids].astype(
        np.int32
    )
    if np.any((current_steps < 1) | (current_steps > POC_N_STEPS)):
        raise RuntimeError("current production firing step lies outside simulation")
    schedule = np.full((padded,), -1, dtype=np.int32)
    selected = np.zeros((padded,), dtype=bool)
    schedule[current_ids] = current_steps
    selected[current_ids] = True

    critical_all = np.asarray(
        jax.device_get(
            truncated_gaussian_undercooling(
                problem["bank"].threshold_uniform,
                problem["parameters"].mean_undercooling_K,
                problem["parameters"].std_undercooling_K,
            )
        ),
        dtype=np.float64,
    )
    critical = critical_all[audit_ids]
    melting = float(problem["config"].material.melting_temperature)
    audit_index = {int(event_id): index for index, event_id in enumerate(audit_ids)}

    point_reports = {}
    valid_close_count = 0
    old_step_blocked_count = 0
    later_fired_explained_count = 0
    later_fired_instance_count = 0
    event_3679_logp_explained = False
    event_3679_logp_record = None

    for name in POINT_NAMES:
        q = _point_q(audit, name)
        shift = jnp.asarray(q - Q13, dtype=jnp.float32)
        production = _host_result(production_compiled(shift))
        fixed = _host_result(
            fixed_compiled(
                shift,
                jnp.asarray(schedule, dtype=jnp.int32),
                jnp.asarray(selected, dtype=bool),
            )
        )
        production_count = int(np.count_nonzero(production["fired"]))
        fixed_count = int(np.count_nonzero(fixed["fired"]))
        if production_count != EXPECTED_PRODUCTION_COUNTS[name]:
            raise RuntimeError(f"{name} production fired count changed")
        if fixed_count != EXPECTED_FIXED_COUNTS[name]:
            raise RuntimeError(f"{name} fixed fired count changed")
        fixed_steps = fixed["first_fire_step"]
        q_history = np.concatenate(
            (fixed["initial_q_margin"][None, :], fixed["q_margin_steps"]),
            axis=0,
        )
        temperature_history = np.concatenate(
            (
                fixed["initial_temperature_sites"][None, :],
                fixed["temperature_steps"],
            ),
            axis=0,
        )
        armed_history = np.concatenate(
            (
                np.zeros((1, audit_ids.size), dtype=bool),
                fixed["armed_steps"],
            ),
            axis=0,
        )
        if q_history.shape != (POC_N_STEPS + 1, audit_ids.size):
            raise RuntimeError("qmax trace has the wrong shape")
        outcomes = _candidate_outcomes(audit, name)
        skipped_set = (
            set() if name == "current" else set(skipped_ids[name].tolist())
        )
        event_records = []
        for event_id in audit_ids:
            event_id = int(event_id)
            column = audit_index[event_id]
            old_step = int(schedule[event_id])
            intrinsic = _intrinsic_crossing(
                temperature_history[:, column],
                armed_history[:, column],
                critical[column],
                melting,
            )
            production_fired = bool(production["fired"][event_id])
            production_step = (
                int(production["first_fire_step"][event_id])
                if production_fired
                else None
            )
            production_step_match = None
            if production_fired:
                if intrinsic["status"] != "valid":
                    raise RuntimeError(
                        f"{name} event {event_id} fired without an intrinsic bracket"
                    )
                production_step_match = bool(
                    intrinsic["crossing_step"] == production_step
                )
                if not production_step_match:
                    raise RuntimeError(
                        f"{name} event {event_id} intrinsic crossing differs from production"
                    )
            crossing_step = intrinsic["crossing_step"]
            fixed_allowed_at_crossing = (
                None
                if crossing_step is None
                else bool(q_history[crossing_step, column] > 0.0)
            )
            is_skipped = event_id in skipped_set
            close = _window_close(
                q_history[:, column],
                old_step,
                intrinsic["s_fire"],
                skipped=is_skipped,
            )
            fixed_fired = bool(fixed["fired"][event_id])
            if is_skipped and fixed_fired:
                raise RuntimeError(f"{name} skipped event fired in fixed replay")
            if not is_skipped and not fixed_fired:
                raise RuntimeError(f"{name} non-skipped current event did not fire")
            if fixed_fired and int(fixed_steps[event_id]) != old_step:
                raise RuntimeError(f"{name} fixed firing step changed")

            record = {
                "event_id": event_id,
                "current_schedule_step": old_step,
                "candidate_specific_skipped": is_skipped,
                "production": {
                    "status": "fired" if production_fired else "not_fired",
                    "firing_step": production_step,
                    "qmax_allowed_at_fire": (
                        bool(production["fire_q_pass"][event_id])
                        if production_fired
                        else None
                    ),
                    "q_site_at_fire": (
                        float(production["fire_q_site"][event_id])
                        if production_fired
                        else None
                    ),
                    "intrinsic_step_match": production_step_match,
                },
                "intrinsic_firing": intrinsic,
                "fixed_qmax_allowed_at_intrinsic_step": fixed_allowed_at_crossing,
                "fixed_window": close,
            }
            event_records.append(record)

            if is_skipped:
                if close["status"] == "valid":
                    valid_close_count += 1
                if not close["old_step_allowed"]:
                    old_step_blocked_count += 1
                outcome = outcomes[event_id]
                if outcome["status"] == "fired":
                    later_fired_instance_count += 1
                    explained = bool(
                        close["status"] == "valid"
                        and intrinsic["status"] == "valid"
                        and production_fired
                        and production_step_match
                        and production["fire_q_pass"][event_id]
                        and fixed_allowed_at_crossing
                        and not close["old_step_allowed"]
                    )
                    later_fired_explained_count += int(explained)
                elif name == "logP_minus" and event_id == 3679:
                    event_3679_logp_explained = bool(
                        close["status"] == "valid"
                        and intrinsic["status"] == "valid"
                        and not production_fired
                        and fixed_allowed_at_crossing is False
                        and not close["old_step_allowed"]
                    )
                    event_3679_logp_record = record

        point_reports[name] = {
            "q": q.tolist(),
            "production_fired_count": production_count,
            "fixed_fired_count": fixed_count,
            "events": event_records,
        }
        print(
            json.dumps(
                {
                    "event": "point_complete",
                    "point": name,
                    "production_fired_count": production_count,
                    "fixed_fired_count": fixed_count,
                }
            ),
            flush=True,
        )

    if later_fired_instance_count != 14:
        raise RuntimeError("later-fired instance count changed")
    if event_3679_logp_record is None:
        raise RuntimeError("logP- event 3679 record is missing")
    if valid_close_count < 15:
        verdict = "inconclusive_unavailable_bracket"
    elif (
        old_step_blocked_count == 15
        and later_fired_explained_count == 14
        and event_3679_logp_explained
    ):
        verdict = "time_window_consistent_for_all_audited_instances"
    else:
        verdict = "time_window_relation_not_fully_consistent"

    report = {
        "definition": {
            "strict_discrete_gate": "q_site < q_nucleation_max",
            "s_fire": "intrinsic armed cooling undercooling-threshold crossing",
            "s_close": (
                "linear interpolation of the last fixed-path allowed-to-blocked "
                "bracket before the old schedule"
            ),
            "continuous_ordering_used_for_verdict": False,
            "post_fire_q_site_used_for_close": False,
        },
        "audit_event_ids": audit_ids.astype(int).tolist(),
        "overlap_event_ids": overlap_ids.astype(int).tolist(),
        "points": point_reports,
        "summary": {
            "unique_event_count": int(audit_ids.size),
            "skipped_instance_count": 15,
            "valid_s_close_count": valid_close_count,
            "old_step_blocked_count": old_step_blocked_count,
            "later_fired_instance_count": later_fired_instance_count,
            "later_fired_discrete_explained_count": (
                later_fired_explained_count
            ),
            "event_3679_logP_minus_discrete_explained": (
                event_3679_logp_explained
            ),
            "event_3679_logP_minus": event_3679_logp_record,
        },
        "verdict": verdict,
    }
    finite_values = []
    for point in point_reports.values():
        for row in point["events"]:
            intrinsic = row["intrinsic_firing"]
            close = row["fixed_window"]
            for value in (
                intrinsic["s_fire"],
                intrinsic["guard_before"],
                intrinsic["guard_after"],
                close["old_step_q_margin"],
                close["last_allowed_q_margin"],
                close["first_blocked_q_margin"],
                close["s_close"],
                close["old_step_minus_s_close"],
                close["s_close_minus_s_fire"],
            ):
                if value is not None:
                    finite_values.append(float(value))
    if not np.all(np.isfinite(np.asarray(finite_values, dtype=np.float64))):
        raise FloatingPointError("time-window report contains non-finite values")
    _write_json(reports / "terminal_qmax_time_window.json", report)
    print(json.dumps({"event": "complete", **report}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--skipped-event-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
