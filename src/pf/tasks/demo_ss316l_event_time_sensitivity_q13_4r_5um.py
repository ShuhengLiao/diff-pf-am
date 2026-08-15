"""Test fixed-path firing-time sensitivities from SS316L Recover q13 to 4r."""

from __future__ import annotations

import argparse
import csv
import json
from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_WEIGHT,
    _two_level_remat_scan,
    configure_vgg_target,
    make_differentiable_temperature,
    melt_soft_mask,
    overflow_relu_loss,
    process_from_log_parameters,
    roi_soft_boundary,
    soft_dice_loss,
    xz_center_slice,
)
from src.pf.tasks.audit_ss316l_recover_q13_to_4r_events_5um import (
    EXPECTED_ACCEPTED_SITES,
    EXPECTED_POINTS,
    LOSS_ATOL,
    LOSS_RTOL,
    _load_json,
    _load_landscape,
    _validate_inputs,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.vgg_design import vgg_bridge


DT_S = 2.0e-7
EXPECTED_COMMON_EVENTS = 221
THERMAL_ENDPOINT_ATOL_K = 2.0e-3
DENOMINATOR_EPSILON_K = 1.0e-12

CSV_FIELDS = (
    "site_id",
    "q13_firing_step",
    "r4_firing_step",
    "q13_firing_time_us",
    "r4_firing_time_us",
    "q13_t_star_step",
    "r4_t_star_step",
    "q13_t_star_us",
    "r4_t_star_us",
    "actual_continuous_delta_step",
    "actual_continuous_delta_us",
    "integer_delta_step",
    "integer_delta_us",
    "dt_star_dlogP_step",
    "dt_star_dlogv_step",
    "dt_star_dlogP_us",
    "dt_star_dlogv_us",
    "predicted_delta_step",
    "predicted_delta_us",
    "actual_continuous_sign",
    "predicted_sign",
    "sign_agreement",
    "valid",
    "invalid_reason",
)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_event_audit(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_ACCEPTED_SITES:
        raise RuntimeError("event audit does not contain 4,155 sites")
    parsed = {}
    for row in rows:
        site_id = int(row["site_id"])
        if site_id in parsed:
            raise RuntimeError("event audit contains a duplicate site_id")
        parsed[site_id] = {
            "q13_status": row["q13_status"],
            "4r_status": row["r4_status"],
            "q13_firing_step": (
                int(row["q13_firing_step"])
                if row["q13_firing_step"]
                else -1
            ),
            "4r_firing_step": (
                int(row["r4_firing_step"])
                if row["r4_firing_step"]
                else -1
            ),
        }
    if set(parsed) != set(range(EXPECTED_ACCEPTED_SITES)):
        raise RuntimeError("event audit site IDs are not contiguous")
    common = np.asarray(
        [
            site_id
            for site_id, row in parsed.items()
            if row["q13_status"] == "fired" and row["4r_status"] == "fired"
        ],
        dtype=np.int32,
    )
    if common.size != EXPECTED_COMMON_EVENTS:
        raise RuntimeError("event audit common-fired count changed")
    return parsed, common


def _make_bookkeeping_forward(problem, target, scales):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    accepted = int(problem["bank"].accepted_count)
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
    site_indices = jnp.asarray(problem["bank"].site_linear_indices)
    critical = truncated_gaussian_undercooling(
        jnp.asarray(problem["bank"].threshold_uniform),
        parameters.mean_undercooling_K,
        parameters.std_undercooling_K,
    )
    melting_temperature = jnp.asarray(
        problem["config"].material.melting_temperature,
        dtype=initial_eta.dtype,
    )
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_melt = jnp.asarray(
        target["frozen"]["melt_mask_soft_xz"], dtype=jnp.float32
    )
    vgg_scale = jnp.asarray(scales["vgg"], dtype=jnp.float32)
    mask_scale = jnp.asarray(scales["mask"], dtype=jnp.float32)

    def forward(process):
        process = jnp.asarray(process, dtype=jnp.float32)
        initial_temperature = temperature_at_step(0, process)
        state = initialize(initial_eta, initial_temperature)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            jnp.full((accepted,), -1, dtype=jnp.int32),
            jnp.zeros((accepted,), dtype=bool),
            jnp.zeros((accepted,), dtype=bool),
            jnp.full((accepted,), jnp.nan, dtype=initial_eta.dtype),
            jnp.full((accepted,), jnp.nan, dtype=initial_eta.dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def one_step(value, step_id):
            (
                state_value,
                maximum_xz,
                maximum_boundary,
                first_fire,
                previous_candidate,
                candidate_before_fire,
                guard_before_fire,
                guard_at_fire,
                mismatch_count,
            ) = value
            temperature = temperature_at_step(step_id + 1, process)
            state_next, diagnostics = phase_step(
                state_value, temperature, parameters
            )
            transition = (~state_value.hard.fired) & state_next.hard.fired
            event_hard = diagnostics.threshold.event_hard
            mismatch_count = mismatch_count + jnp.sum(
                transition != event_hard, dtype=jnp.int32
            )
            transition = transition[:accepted]
            first_transition = transition & (first_fire < 0)
            step_number = step_id.astype(jnp.int32) + 1
            previous_flat = jnp.reshape(state_value.temperature_prev, (-1,))
            current_flat = jnp.reshape(temperature, (-1,))
            previous_guard = (
                melting_temperature - previous_flat[site_indices] - critical
            )
            current_guard = (
                melting_temperature - current_flat[site_indices] - critical
            )
            first_fire = jnp.where(
                first_transition, step_number, first_fire
            )
            candidate_before_fire = jnp.where(
                first_transition, previous_candidate, candidate_before_fire
            )
            guard_before_fire = jnp.where(
                first_transition, previous_guard, guard_before_fire
            )
            guard_at_fire = jnp.where(
                first_transition, current_guard, guard_at_fire
            )
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(current_flat, shape)),
                jnp.maximum(maximum_boundary, current_flat[boundary_indices]),
                first_fire,
                diagnostics.threshold.candidate_hard[:accepted],
                candidate_before_fire,
                guard_before_fire,
                guard_at_fire,
                mismatch_count,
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
            first_fire,
            _,
            candidate_before_fire,
            guard_before_fire,
            guard_at_fire,
            mismatch_count,
        ) = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        boundary = roi_soft_boundary(eta_xz, fixed_roi, bounding_box)
        vgg_raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
        mask_raw = soft_dice_loss(melt_soft_mask(maximum_xz), target_melt)
        vgg_normalized = vgg_raw / vgg_scale
        mask_normalized = mask_raw / mask_scale
        overflow_loss = overflow_relu_loss(maximum_boundary)
        total = vgg_normalized + mask_normalized + OVERFLOW_WEIGHT * overflow_loss
        return {
            "process": process,
            "L_ref": total,
            "vgg_roi_loss_normalized": vgg_normalized,
            "mask_loss_normalized": mask_normalized,
            "overflow_loss": overflow_loss,
            "first_fire_step": first_fire,
            "hard_fired": final_state.hard.fired[:accepted],
            "hard_captured": final_state.hard.captured[:accepted],
            "candidate_before_fire": candidate_before_fire,
            "guard_before_fire": guard_before_fire,
            "guard_at_fire": guard_at_fire,
            "event_transition_mismatch_count": mismatch_count,
        }

    return forward


def _host_result(device_result):
    host = jax.device_get(device_result)
    return {
        "process": np.asarray(host["process"], dtype=np.float64),
        "L_ref": float(np.asarray(host["L_ref"])),
        "vgg_roi_loss_normalized": float(
            np.asarray(host["vgg_roi_loss_normalized"])
        ),
        "mask_loss_normalized": float(np.asarray(host["mask_loss_normalized"])),
        "overflow_loss": float(np.asarray(host["overflow_loss"])),
        "first_fire_step": np.asarray(host["first_fire_step"], dtype=np.int32),
        "hard_fired": np.asarray(host["hard_fired"], dtype=bool),
        "hard_captured": np.asarray(host["hard_captured"], dtype=bool),
        "candidate_before_fire": np.asarray(
            host["candidate_before_fire"], dtype=bool
        ),
        "guard_before_fire": np.asarray(
            host["guard_before_fire"], dtype=np.float64
        ),
        "guard_at_fire": np.asarray(host["guard_at_fire"], dtype=np.float64),
        "event_transition_mismatch_count": int(
            np.asarray(host["event_transition_mismatch_count"])
        ),
    }


def _validate_forward_result(name, result, audit):
    expected = EXPECTED_POINTS[name]
    if not np.array_equal(
        result["process"],
        np.asarray((expected["P_W"], expected["v_mm_per_s"])),
    ):
        raise RuntimeError(f"{name} process drifted")
    components = np.asarray(
        [
            result["L_ref"],
            result["vgg_roi_loss_normalized"],
            result["mask_loss_normalized"],
            result["overflow_loss"],
        ]
    )
    if not np.all(np.isfinite(components)):
        raise FloatingPointError(f"{name} objective is non-finite")
    reconstructed = (
        result["vgg_roi_loss_normalized"]
        + result["mask_loss_normalized"]
        + OVERFLOW_WEIGHT * result["overflow_loss"]
    )
    if not np.isclose(result["L_ref"], reconstructed, rtol=LOSS_RTOL, atol=LOSS_ATOL):
        raise RuntimeError(f"{name} objective components do not reconstruct L_ref")
    if not np.isclose(
        result["L_ref"], expected["L_ref"], rtol=LOSS_RTOL, atol=LOSS_ATOL
    ):
        raise RuntimeError(
            f"{name} L_ref drifted: {result['L_ref']} vs {expected['L_ref']}"
        )
    if result["event_transition_mismatch_count"] != 0:
        raise RuntimeError(f"{name} event_hard differs from fired transition")
    fired = result["hard_fired"]
    captured = result["hard_captured"]
    if np.any(fired & captured):
        raise RuntimeError(f"{name} has sites both fired and captured")
    expected_fired = np.asarray(
        [audit[site_id][f"{name}_status"] == "fired" for site_id in range(EXPECTED_ACCEPTED_SITES)]
    )
    expected_steps = np.asarray(
        [audit[site_id][f"{name}_firing_step"] for site_id in range(EXPECTED_ACCEPTED_SITES)],
        dtype=np.int32,
    )
    if not np.array_equal(fired, expected_fired):
        raise RuntimeError(f"{name} fired set differs from the event audit")
    if not np.array_equal(result["first_fire_step"], expected_steps):
        raise RuntimeError(f"{name} firing steps differ from the event audit")
    if not np.all(result["candidate_before_fire"][fired]):
        raise RuntimeError(f"{name} has a fired site without previous candidate")
    if not np.all(result["guard_before_fire"][fired] < 0.0):
        raise RuntimeError(f"{name} firing bracket does not start below threshold")
    if not np.all(result["guard_at_fire"][fired] >= 0.0):
        raise RuntimeError(f"{name} firing bracket does not end at/above threshold")


def _continuous_crossing(steps, guard_before, guard_after):
    denominator = guard_after - guard_before
    return (steps.astype(np.float64) - 1.0) - guard_before / denominator


def _make_fixed_bracket_guard_function(problem, site_ids, q13_steps):
    bank_indices = np.asarray(problem["bank"].site_linear_indices, dtype=np.int32)
    centroids = np.asarray(problem["centroids"])[bank_indices[site_ids]]
    temperature = make_differentiable_temperature(
        centroids,
        problem["thermal_integral_steps"],
        kernel="dense",
    )
    steps = jnp.asarray(q13_steps, dtype=jnp.int32)
    event_indices = jnp.arange(site_ids.size, dtype=jnp.int32)
    critical_all = truncated_gaussian_undercooling(
        jnp.asarray(problem["bank"].threshold_uniform),
        problem["parameters"].mean_undercooling_K,
        problem["parameters"].std_undercooling_K,
    )
    critical = critical_all[jnp.asarray(site_ids)]
    melting_temperature = jnp.asarray(
        problem["config"].material.melting_temperature, dtype=jnp.float32
    )

    def event_temperatures(step_values, process):
        matrix = jax.vmap(
            lambda step: jnp.reshape(temperature(step, process), (-1,))
        )(step_values)
        return matrix[event_indices, event_indices]

    def guards(log_parameters):
        process = process_from_log_parameters(log_parameters)
        before_temperature = event_temperatures(steps - 1, process)
        after_temperature = event_temperatures(steps, process)
        return jnp.stack(
            (
                melting_temperature - before_temperature - critical,
                melting_temperature - after_temperature - critical,
            ),
            axis=1,
        )

    return guards


def _fixed_path_sensitivity_at_q(
    problem,
    site_ids,
    firing_steps,
    exact_guards,
    log_parameters,
):
    guard_function = _make_fixed_bracket_guard_function(
        problem, site_ids, firing_steps
    )
    point = jnp.asarray(log_parameters, dtype=jnp.float32)
    if point.shape != (2,):
        raise ValueError("log_parameters must have shape (2,)")
    modeled_guards = np.asarray(jax.jit(guard_function)(point), dtype=np.float64)
    maximum_endpoint_error = float(np.max(np.abs(modeled_guards - exact_guards)))
    if maximum_endpoint_error > THERMAL_ENDPOINT_ATOL_K:
        raise RuntimeError(
            "selected-site thermal guard differs from production endpoints: "
            f"{maximum_endpoint_error} K"
        )
    guard_jacobian = np.asarray(
        jax.jit(jax.jacfwd(guard_function))(point), dtype=np.float64
    )
    g0 = exact_guards[:, 0]
    g1 = exact_guards[:, 1]
    dg0 = guard_jacobian[:, 0, :]
    dg1 = guard_jacobian[:, 1, :]
    denominator = g1 - g0
    derivative = -(
        dg0 * denominator[:, None]
        - g0[:, None] * (dg1 - dg0)
    ) / denominator[:, None] ** 2
    return derivative, maximum_endpoint_error


def _fixed_path_sensitivity(problem, site_ids, q13_steps, exact_guards):
    return _fixed_path_sensitivity_at_q(
        problem,
        site_ids,
        q13_steps,
        exact_guards,
        EXPECTED_POINTS["q13"]["q"],
    )


def _sign(values):
    return np.sign(np.asarray(values, dtype=np.float64)).astype(np.int8)


def _statistics(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return {
        "min": float(np.min(values)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "q75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run(arguments):
    output = Path(arguments.output_dir).resolve()
    reports = output / "reports"
    if reports.exists() and any(reports.iterdir()):
        raise FileExistsError(f"reports directory is not empty: {reports}")
    reports.mkdir(parents=True, exist_ok=True)

    landscape = _load_landscape(arguments.landscape)
    normalization = _load_json(arguments.normalization)
    metadata = _load_json(arguments.target_metadata)
    recover = _load_json(arguments.recover_final)
    audit, common_ids = _load_event_audit(arguments.event_audit)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    _validate_inputs(problem, target, normalization, metadata, recover, landscape)

    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")
    forward = _make_bookkeeping_forward(
        problem,
        target,
        {"vgg": float(normalization["vgg"]), "mask": float(normalization["mask"])},
    )
    first_process = jnp.asarray(
        (EXPECTED_POINTS["q13"]["P_W"], EXPECTED_POINTS["q13"]["v_mm_per_s"]),
        dtype=jnp.float32,
    )
    compiled = jax.jit(forward).lower(first_process).compile()
    results = {}
    for name in ("q13", "4r"):
        expected = EXPECTED_POINTS[name]
        process = jnp.asarray(
            (expected["P_W"], expected["v_mm_per_s"]), dtype=jnp.float32
        )
        result = _host_result(compiled(process))
        _validate_forward_result(name, result, audit)
        results[name] = result
        print(
            json.dumps(
                {
                    "event": "bookkeeping_forward_complete",
                    "point": name,
                    "L_ref": result["L_ref"],
                    "fired_count": int(np.count_nonzero(result["hard_fired"])),
                    "event_transition_mismatch_count": result[
                        "event_transition_mismatch_count"
                    ],
                }
            ),
            flush=True,
        )

    q13_steps = results["q13"]["first_fire_step"][common_ids]
    r4_steps = results["4r"]["first_fire_step"][common_ids]
    q13_guards = np.stack(
        (
            results["q13"]["guard_before_fire"][common_ids],
            results["q13"]["guard_at_fire"][common_ids],
        ),
        axis=1,
    )
    r4_guards = np.stack(
        (
            results["4r"]["guard_before_fire"][common_ids],
            results["4r"]["guard_at_fire"][common_ids],
        ),
        axis=1,
    )
    q13_t_star = _continuous_crossing(q13_steps, q13_guards[:, 0], q13_guards[:, 1])
    r4_t_star = _continuous_crossing(r4_steps, r4_guards[:, 0], r4_guards[:, 1])
    actual_delta = r4_t_star - q13_t_star
    derivative, endpoint_error = _fixed_path_sensitivity(
        problem, common_ids, q13_steps, q13_guards
    )
    delta_q = np.asarray(EXPECTED_POINTS["4r"]["q"]) - np.asarray(
        EXPECTED_POINTS["q13"]["q"]
    )
    predicted_delta = derivative @ delta_q
    integer_delta = r4_steps - q13_steps

    denominator_valid = (
        np.abs(q13_guards[:, 1] - q13_guards[:, 0]) > DENOMINATOR_EPSILON_K
    ) & (
        np.abs(r4_guards[:, 1] - r4_guards[:, 0]) > DENOMINATOR_EPSILON_K
    )
    bracket_valid = (
        (q13_guards[:, 0] < 0.0)
        & (q13_guards[:, 1] >= 0.0)
        & (r4_guards[:, 0] < 0.0)
        & (r4_guards[:, 1] >= 0.0)
    )
    candidate_valid = (
        results["q13"]["candidate_before_fire"][common_ids]
        & results["4r"]["candidate_before_fire"][common_ids]
    )
    finite = (
        np.all(np.isfinite(derivative), axis=1)
        & np.isfinite(predicted_delta)
        & np.isfinite(actual_delta)
        & np.isfinite(q13_t_star)
        & np.isfinite(r4_t_star)
    )
    valid = candidate_valid & bracket_valid & denominator_valid & finite
    invalid_reason = []
    for index in range(common_ids.size):
        reasons = []
        if not candidate_valid[index]:
            reasons.append("previous_candidate_false")
        if not bracket_valid[index]:
            reasons.append("invalid_crossing_bracket")
        if not denominator_valid[index]:
            reasons.append("zero_crossing_denominator")
        if not finite[index]:
            reasons.append("nonfinite")
        invalid_reason.append(";".join(reasons))

    actual_sign = _sign(actual_delta)
    predicted_sign = _sign(predicted_delta)
    sign_agreement = actual_sign == predicted_sign
    rows = []
    for index, site_id in enumerate(common_ids):
        rows.append(
            {
                "site_id": int(site_id),
                "q13_firing_step": int(q13_steps[index]),
                "r4_firing_step": int(r4_steps[index]),
                "q13_firing_time_us": float(q13_steps[index] * DT_S * 1.0e6),
                "r4_firing_time_us": float(r4_steps[index] * DT_S * 1.0e6),
                "q13_t_star_step": float(q13_t_star[index]),
                "r4_t_star_step": float(r4_t_star[index]),
                "q13_t_star_us": float(q13_t_star[index] * DT_S * 1.0e6),
                "r4_t_star_us": float(r4_t_star[index] * DT_S * 1.0e6),
                "actual_continuous_delta_step": float(actual_delta[index]),
                "actual_continuous_delta_us": float(actual_delta[index] * DT_S * 1.0e6),
                "integer_delta_step": int(integer_delta[index]),
                "integer_delta_us": float(integer_delta[index] * DT_S * 1.0e6),
                "dt_star_dlogP_step": float(derivative[index, 0]),
                "dt_star_dlogv_step": float(derivative[index, 1]),
                "dt_star_dlogP_us": float(derivative[index, 0] * DT_S * 1.0e6),
                "dt_star_dlogv_us": float(derivative[index, 1] * DT_S * 1.0e6),
                "predicted_delta_step": float(predicted_delta[index]),
                "predicted_delta_us": float(predicted_delta[index] * DT_S * 1.0e6),
                "actual_continuous_sign": int(actual_sign[index]),
                "predicted_sign": int(predicted_sign[index]),
                "sign_agreement": bool(sign_agreement[index]),
                "valid": bool(valid[index]),
                "invalid_reason": invalid_reason[index],
            }
        )

    valid_actual = actual_delta[valid]
    valid_predicted = predicted_delta[valid]
    correlation = None
    if valid_actual.size >= 2 and np.std(valid_actual) > 0.0 and np.std(valid_predicted) > 0.0:
        correlation = float(np.corrcoef(valid_predicted, valid_actual)[0, 1])
    valid_agreement = sign_agreement[valid]
    summary = {
        "complete": True,
        "points": {
            name: {
                "P_W": float(results[name]["process"][0]),
                "v_mm_per_s": float(results[name]["process"][1]),
                "q": [float(value) for value in EXPECTED_POINTS[name]["q"]],
                "L_ref": results[name]["L_ref"],
                "expected_L_ref": EXPECTED_POINTS[name]["L_ref"],
                "fired_count": int(np.count_nonzero(results[name]["hard_fired"])),
                "event_transition_mismatch_count": results[name][
                    "event_transition_mismatch_count"
                ],
            }
            for name in ("q13", "4r")
        },
        "fixed_path_contract": {
            "site_identity": "q13_common_fired_sites",
            "bracket": "q13_integer_firing_bracket",
            "differentiated_branches": [],
            "continuous_guard": "melting_temperature-current_temperature-critical_undercooling",
            "maximum_selected_vs_production_guard_endpoint_error_K": endpoint_error,
        },
        "common_event_count": int(common_ids.size),
        "valid_event_count": int(np.count_nonzero(valid)),
        "valid_coverage": float(np.mean(valid)),
        "finite_sensitivity_count": int(np.count_nonzero(finite)),
        "nonfinite_sensitivity_count": int(np.count_nonzero(~finite)),
        "predicted_continuous_delay_count": int(np.count_nonzero(valid_predicted > 0.0)),
        "actual_continuous_delay_count": int(np.count_nonzero(valid_actual > 0.0)),
        "continuous_sign_agreement_count": int(np.count_nonzero(valid_agreement)),
        "continuous_sign_agreement_rate": (
            float(np.mean(valid_agreement)) if valid_agreement.size else None
        ),
        "predicted_actual_continuous_pearson_r": correlation,
        "actual_continuous_delta_step_statistics": _statistics(valid_actual),
        "predicted_delta_step_statistics": _statistics(valid_predicted),
        "integer_step_auxiliary": {
            "actual_delay_count": int(np.count_nonzero(integer_delta[valid] > 0)),
            "actual_delta_step_statistics": _statistics(integer_delta[valid]),
        },
        "minimum_sanity_checks": {
            "coverage_above_half": bool(np.mean(valid) > 0.5),
            "delay_direction_agreement_above_half": bool(
                valid_agreement.size and np.mean(valid_agreement) > 0.5
            ),
            "correlation_available": correlation is not None,
        },
        "final_classification": None,
        "classification_basis": None,
    }
    _write_csv(reports / "event_time_demo.csv", rows)
    _write_json(reports / "summary.json", summary)
    print(json.dumps({"event": "demo_complete", **summary}), flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--landscape", type=Path, required=True)
    parser.add_argument("--event-audit", type=Path, required=True)
    parser.add_argument("--recover-final", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
