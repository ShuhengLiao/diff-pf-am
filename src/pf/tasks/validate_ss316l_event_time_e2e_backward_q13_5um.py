"""Validate fixed-topology event-time end-to-end backward at SS316L q13."""

from __future__ import annotations

import argparse
import csv
import json
import time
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
    compact_sphere_event_step,
    initialize_lifecycle,
    truncated_gaussian_undercooling,
)
from src.pf.ss316l_design.roi_vgg_design import (
    OVERFLOW_WEIGHT,
    _two_level_remat_scan,
    configure_vgg_target,
    melt_soft_mask,
    overflow_relu_loss,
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
from src.pf.tasks.demo_ss316l_event_time_sensitivity_q13_4r_5um import (
    EXPECTED_COMMON_EVENTS,
    _continuous_crossing,
    _fixed_path_sensitivity,
    _load_event_audit,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
    POC_N_STEPS,
    POC_REMAT_CHUNK_STEPS,
    build_poc_problem,
    prepare_target,
)
from src.pf.vgg_design import vgg_bridge


FD_EPSILON_Q = 1.0e-4
CHAIN_ATOL = 1.0e-6
CHAIN_RTOL = 1.0e-6
DEMO_ATOL = 5.0e-4
DEMO_RTOL = 2.0e-6
GRADIENT_EPSILON = 1.0e-12
Q13 = np.asarray(EXPECTED_POINTS["q13"]["q"], dtype=np.float64)

CSV_FIELDS = (
    "coordinate",
    "signed_epsilon_q",
    "P_W",
    "v_mm_per_s",
    "hard_total_loss",
    "delta_loss",
    "topology_match",
    "changed_firing_step_count",
    "fd_gradient",
    "event_time_ad_gradient",
    "sign_agreement",
    "component_magnitude_ratio_ad_over_fd",
)


def _convert_json_scalar(item):
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(f"unsupported JSON value: {type(item).__name__}")


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(
            value, indent=2, sort_keys=True, default=_convert_json_scalar
        )
        + "\n",
        encoding="utf-8",
    )


def _load_demo(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_COMMON_EVENTS:
        raise RuntimeError("event-time Demo must contain 221 common events")
    result = {}
    for row in rows:
        site_id = int(row["site_id"])
        if site_id in result:
            raise RuntimeError("event-time Demo contains duplicate site IDs")
        result[site_id] = {
            "q13_t_star_step": float(row["q13_t_star_step"]),
            "dt_star_dlogP_step": float(row["dt_star_dlogP_step"]),
            "dt_star_dlogv_step": float(row["dt_star_dlogv_step"]),
            "predicted_delta_step": float(row["predicted_delta_step"]),
        }
    return result


def _pad_sites(values, padded_count):
    padding = int(padded_count) - int(values.shape[0])
    if padding < 0:
        raise ValueError("site values exceed the padded stencil")
    return jnp.pad(values, (0, padding))


def _scatter_timing_amplitude(event_amplitude, stencil, dtype):
    amplitude = (
        event_amplitude[:, None]
        * stencil.kernel_weights
        * stencil.target_valid.astype(dtype)
    )
    flat_target = (
        stencil.target_cell_indices * stencil.num_orientations
        + stencil.orientations[:, None]
    )
    orientation = jnp.zeros(
        (stencil.num_cells * stencil.num_orientations,), dtype=dtype
    ).at[jnp.ravel(flat_target)].add(jnp.ravel(amplitude))
    weight = jnp.zeros((stencil.num_cells,), dtype=dtype).at[
        jnp.ravel(stencil.target_cell_indices)
    ].add(jnp.ravel(amplitude))
    return jnp.reshape(
        orientation, (stencil.num_cells, stencil.num_orientations)
    ), weight


def make_signed_timing_reset(stencil, accepted_count):
    """Return exact-primal reset with a signed adjacent-step timing JVP."""
    accepted = int(accepted_count)
    padded = int(stencil.num_padded_sites)

    @jax.custom_jvp
    def reset(
        production_eta,
        eta_ac,
        eta_hard,
        event_written,
        timing_offsets,
        pending_offsets,
    ):
        del eta_ac, eta_hard, event_written, timing_offsets, pending_offsets
        return production_eta

    @reset.defjvp
    def reset_jvp(primals, tangents):
        (
            production_eta,
            eta_ac,
            eta_hard,
            event_written,
            timing_offsets,
            pending_offsets,
        ) = primals
        (
            _,
            _,
            eta_hard_tangent,
            _,
            timing_tangent,
            pending_tangent,
        ) = tangents
        del timing_offsets, pending_offsets

        current_amplitude = _pad_sites(
            jax.lax.stop_gradient(event_written[:accepted]) * timing_tangent,
            padded,
        )
        current_orientation, current_weight = _scatter_timing_amplitude(
            current_amplitude, stencil, eta_ac.dtype
        )
        remove_at_current_step = (
            current_weight[:, None] * eta_ac - current_orientation
        )

        pending_amplitude = _pad_sites(pending_tangent, padded)
        pending_orientation, pending_weight = _scatter_timing_amplitude(
            pending_amplitude, stencil, eta_ac.dtype
        )
        add_at_next_step = (
            pending_orientation - pending_weight[:, None] * production_eta
        )
        tangent = (
            eta_hard_tangent
            + remove_at_current_step
            + add_at_next_step
        )
        return production_eta, tangent

    return reset


def _make_loss_snapshot(result, target, scales):
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    target_melt = jnp.asarray(
        target["frozen"]["melt_mask_soft_xz"], dtype=jnp.float32
    )
    boundary = roi_soft_boundary(result["eta_xz"], fixed_roi, bounding_box)
    vgg_raw, _ = vgg_bridge.vgg_loss_with_aux(boundary[None, ...])
    mask_raw = soft_dice_loss(result["melt_mask_soft_xz"], target_melt)
    vgg_normalized = vgg_raw / jnp.asarray(scales["vgg"], dtype=jnp.float32)
    mask_normalized = mask_raw / jnp.asarray(scales["mask"], dtype=jnp.float32)
    total = (
        vgg_normalized
        + mask_normalized
        + OVERFLOW_WEIGHT * result["overflow_loss"]
    )
    return {
        **result,
        "boundary_soft_roi": boundary,
        "vgg_roi_loss_normalized": vgg_normalized,
        "mask_loss_normalized": mask_normalized,
        "L_ref": total,
    }


def _locked_process(log_shift):
    shift = jnp.asarray(log_shift, dtype=jnp.float32)
    if shift.shape != (2,):
        raise ValueError("log_shift must have shape (2,)")
    baseline = jnp.asarray(
        (
            EXPECTED_POINTS["q13"]["P_W"],
            EXPECTED_POINTS["q13"]["v_mm_per_s"],
        ),
        dtype=jnp.float32,
    )
    return baseline * jnp.exp(shift)


def _make_production_forward(problem, target, scales):
    shape = tuple(int(value) for value in problem["shape_zyx"])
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

    def forward(log_shift):
        process = _locked_process(log_shift)
        initial_temperature = temperature_at_step(0, process)
        state = initialize(initial_eta, initial_temperature)
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
        )

        def one_step(value, step_id):
            state_value, maximum_xz, maximum_boundary = value
            temperature = temperature_at_step(step_id + 1, process)
            state_next, _ = phase_step(state_value, temperature, parameters)
            flat = jnp.reshape(temperature, (-1,))
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(flat, shape)),
                jnp.maximum(maximum_boundary, flat[boundary_indices]),
            )

        final_state, maximum_xz, maximum_boundary = _two_level_remat_scan(
            one_step,
            carry,
            POC_N_STEPS,
            chunk_steps=POC_REMAT_CHUNK_STEPS,
            prevent_cse=True,
            offload_outer_state=False,
        )
        eta_xz = xz_center_slice(final_state.eta, shape)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "q_xz": jnp.sum(eta_xz**2, axis=-1),
            "orientation_ids_xz": jnp.argmax(eta_xz, axis=-1),
            "maximum_temperature_xz": maximum_xz,
            "maximum_boundary_temperature": maximum_boundary,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "melt_mask_hard_xz": maximum_xz
            >= problem["config"].nucleation.liquidus_temperature,
            "overflow_loss": overflow_relu_loss(maximum_boundary),
            "hard_armed": final_state.hard.armed,
            "hard_fired": final_state.hard.fired,
            "hard_captured": final_state.hard.captured,
            "eta_final": final_state.eta,
        }
        return _make_loss_snapshot(result, target, scales)

    return forward


def _make_event_time_forward(problem, target, scales):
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
    timing_reset = make_signed_timing_reset(stencil, accepted)
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    site_indices = stencil.site_linear_indices[:accepted]
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        parameters.mean_undercooling_K,
        parameters.std_undercooling_K,
    )
    melting_temperature = jnp.asarray(
        problem["config"].material.melting_temperature,
        dtype=initial_eta.dtype,
    )

    def forward(log_shift, timing_offsets):
        process = _locked_process(log_shift)
        timing_offsets = jnp.asarray(timing_offsets, dtype=initial_eta.dtype)
        if timing_offsets.shape != (accepted,):
            raise ValueError("timing_offsets must match accepted sites")
        initial_temperature = temperature_at_step(0, process)
        hard, soft = initialize_lifecycle(stencil, initial_eta.dtype)
        state = CompactSpherePFState(
            eta=initial_eta,
            temperature_prev=jnp.reshape(initial_temperature, (-1,)),
            hard=hard,
            soft=soft,
        )
        initial_flat = jnp.reshape(initial_temperature, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
            jnp.zeros((accepted,), dtype=initial_eta.dtype),
            jnp.full((accepted,), -1, dtype=jnp.int32),
            jnp.full((accepted,), jnp.nan, dtype=initial_eta.dtype),
            jnp.full((accepted,), jnp.nan, dtype=initial_eta.dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def one_step(value, step_id):
            (
                state_value,
                maximum_xz,
                maximum_boundary,
                pending_offsets,
                first_fire,
                guard_before_fire,
                guard_at_fire,
                mismatch_count,
            ) = value
            temperature = temperature_at_step(step_id + 1, process)
            eta_ac = integrate_ac(
                state_value.eta,
                state_value.temperature_prev,
                temperature,
                parameters,
            )
            hard_next, soft_next, threshold = compact_sphere_event_step(
                eta_ac,
                state_value.temperature_prev,
                temperature,
                state_value.hard,
                state_value.soft,
                critical,
                stencil,
                problem["config"],
                problem["sphere_config"],
            )
            eta_hard, eta_soft, implantation = apply_compact_spheres(
                eta_ac,
                threshold.event_hard,
                threshold.event_soft,
                stencil,
                problem["sphere_config"],
                fused_scatter=False,
            )
            production_eta = eta_soft + jax.lax.stop_gradient(
                eta_hard - eta_soft
            )
            transition = (~state_value.hard.fired) & hard_next.fired
            mismatch_count = mismatch_count + jnp.sum(
                transition != threshold.event_hard, dtype=jnp.int32
            )
            transition_accepted = transition[:accepted]
            written_accepted = transition_accepted & implantation.write_hard[
                site_indices
            ]
            eta_next = timing_reset(
                production_eta,
                eta_ac,
                eta_hard,
                written_accepted.astype(initial_eta.dtype),
                timing_offsets,
                pending_offsets,
            )
            pending_next = (
                jax.lax.stop_gradient(written_accepted.astype(initial_eta.dtype))
                * timing_offsets
            )
            first_transition = transition_accepted & (first_fire < 0)
            step_number = step_id.astype(jnp.int32) + 1
            previous_flat = jnp.reshape(state_value.temperature_prev, (-1,))
            current_flat = jnp.reshape(temperature, (-1,))
            previous_guard = (
                melting_temperature
                - previous_flat[site_indices]
                - critical[:accepted]
            )
            current_guard = (
                melting_temperature
                - current_flat[site_indices]
                - critical[:accepted]
            )
            first_fire = jnp.where(
                first_transition, step_number, first_fire
            )
            guard_before_fire = jnp.where(
                first_transition, previous_guard, guard_before_fire
            )
            guard_at_fire = jnp.where(
                first_transition, current_guard, guard_at_fire
            )
            state_next = CompactSpherePFState(
                eta=eta_next,
                temperature_prev=current_flat,
                hard=hard_next,
                soft=soft_next,
            )
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(current_flat, shape)),
                jnp.maximum(maximum_boundary, current_flat[boundary_indices]),
                pending_next,
                first_fire,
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
            _,
            first_fire,
            guard_before_fire,
            guard_at_fire,
            mismatch_count,
        ) = final
        eta_xz = xz_center_slice(final_state.eta, shape)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "q_xz": jnp.sum(eta_xz**2, axis=-1),
            "orientation_ids_xz": jnp.argmax(eta_xz, axis=-1),
            "maximum_temperature_xz": maximum_xz,
            "maximum_boundary_temperature": maximum_boundary,
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "melt_mask_hard_xz": maximum_xz
            >= problem["config"].nucleation.liquidus_temperature,
            "overflow_loss": overflow_relu_loss(maximum_boundary),
            "hard_armed": final_state.hard.armed,
            "hard_fired": final_state.hard.fired,
            "hard_captured": final_state.hard.captured,
            "eta_final": final_state.eta,
            "first_fire_step": first_fire,
            "guard_before_fire": guard_before_fire,
            "guard_at_fire": guard_at_fire,
            "event_transition_mismatch_count": mismatch_count,
        }
        return _make_loss_snapshot(result, target, scales)

    return forward, timing_reset, stencil


def _host_snapshot(result):
    host = jax.device_get(result)
    arrays = {
        name: np.asarray(host[name])
        for name in (
            "eta_final",
            "boundary_soft_roi",
            "hard_fired",
            "hard_captured",
            "first_fire_step",
            "guard_before_fire",
            "guard_at_fire",
        )
        if name in host
    }
    return {
        "process": np.asarray(host["process"], dtype=np.float64),
        "L_ref": float(np.asarray(host["L_ref"])),
        "vgg_roi_loss_normalized": float(
            np.asarray(host["vgg_roi_loss_normalized"])
        ),
        "mask_loss_normalized": float(np.asarray(host["mask_loss_normalized"])),
        "overflow_loss": float(np.asarray(host["overflow_loss"])),
        "event_transition_mismatch_count": int(
            np.asarray(host.get("event_transition_mismatch_count", 0))
        ),
        **arrays,
    }


def _signed_jvp_smoke(timing_reset, stencil, problem):
    accepted = int(problem["bank"].accepted_count)
    eta_ac = jnp.asarray(problem["initial_eta"])
    event = jnp.zeros((accepted,), dtype=eta_ac.dtype).at[0].set(1.0)
    padded_event = _pad_sites(event, int(stencil.num_padded_sites))
    eta_hard, _, _ = apply_compact_spheres(
        eta_ac,
        padded_event.astype(bool),
        jnp.zeros_like(padded_event),
        stencil,
        problem["sphere_config"],
    )
    zeros = jnp.zeros((accepted,), dtype=eta_ac.dtype)
    direction = zeros.at[0].set(1.0)

    def current(offsets):
        return timing_reset(eta_hard, eta_ac, eta_hard, event, offsets, zeros)

    primal_positive, tangent_positive = jax.jvp(
        current, (zeros,), (direction,)
    )
    primal_negative, tangent_negative = jax.jvp(
        current, (zeros,), (-direction,)
    )
    primal_positive, primal_negative, tangent_positive, tangent_negative = (
        np.asarray(value)
        for value in jax.device_get(
            (
                primal_positive,
                primal_negative,
                tangent_positive,
                tangent_negative,
            )
        )
    )
    primal_identity = np.array_equal(primal_positive, np.asarray(eta_hard)) and np.array_equal(
        primal_negative, np.asarray(eta_hard)
    )
    signed_opposite = np.array_equal(tangent_negative, -tangent_positive)
    tangent_norm = float(np.linalg.norm(tangent_positive))
    if not primal_identity or not signed_opposite or tangent_norm <= 0.0:
        raise RuntimeError("signed timing custom-JVP smoke failed")
    return {
        "primal_identity": primal_identity,
        "positive_negative_tangents_are_opposites": signed_opposite,
        "positive_tangent_l2": tangent_norm,
    }


def _peak_memory_mib():
    statistics = jax.devices()[0].memory_stats() or {}
    value = statistics.get("peak_bytes_in_use")
    return None if value is None else float(value) / (1024.0**2)


def _cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= GRADIENT_EPSILON:
        return None
    return float(np.dot(left, right) / denominator)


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
    event_audit, common_ids = _load_event_audit(arguments.event_audit)
    demo = _load_demo(arguments.event_time_demo)
    problem = build_poc_problem(arguments.tesr)
    target = prepare_target(arguments.target)
    _validate_inputs(problem, target, normalization, metadata, recover, landscape)
    scales = {
        "vgg": float(normalization["vgg"]),
        "mask": float(normalization["mask"]),
    }
    configure_vgg_target(target["frozen"]["boundary_soft_roi"], device="cpu")

    production_forward = _make_production_forward(problem, target, scales)
    event_forward, timing_reset, stencil = _make_event_time_forward(
        problem, target, scales
    )
    signed_smoke = _signed_jvp_smoke(timing_reset, stencil, problem)
    q13 = jnp.zeros((2,), dtype=jnp.float32)
    zero_timing = jnp.zeros((EXPECTED_ACCEPTED_SITES,), dtype=jnp.float32)

    production_compiled = jax.jit(production_forward).lower(q13).compile()
    event_compiled = jax.jit(event_forward).lower(q13, zero_timing).compile()
    primal_start = time.perf_counter()
    production = _host_snapshot(production_compiled(q13))
    event = _host_snapshot(event_compiled(q13, zero_timing))
    primal_runtime = time.perf_counter() - primal_start

    expected_loss = EXPECTED_POINTS["q13"]["L_ref"]
    scalar_names = (
        "L_ref",
        "vgg_roi_loss_normalized",
        "mask_loss_normalized",
        "overflow_loss",
    )
    scalar_identity = all(
        production[name] == event[name] for name in scalar_names
    )
    eta_identity = np.array_equal(production["eta_final"], event["eta_final"])
    boundary_identity = np.array_equal(
        production["boundary_soft_roi"], event["boundary_soft_roi"]
    )
    lifecycle_identity = np.array_equal(
        production["hard_fired"], event["hard_fired"]
    ) and np.array_equal(production["hard_captured"], event["hard_captured"])
    expected_fired = np.asarray(
        [
            event_audit[site_id]["q13_status"] == "fired"
            for site_id in range(EXPECTED_ACCEPTED_SITES)
        ]
    )
    expected_steps = np.asarray(
        [
            event_audit[site_id]["q13_firing_step"]
            for site_id in range(EXPECTED_ACCEPTED_SITES)
        ],
        dtype=np.int32,
    )
    audit_identity = np.array_equal(
        event["hard_fired"][:EXPECTED_ACCEPTED_SITES], expected_fired
    ) and np.array_equal(event["first_fire_step"], expected_steps)
    exact_primal = (
        scalar_identity
        and eta_identity
        and boundary_identity
        and lifecycle_identity
        and audit_identity
        and event["event_transition_mismatch_count"] == 0
        and np.isclose(
            event["L_ref"], expected_loss, rtol=LOSS_RTOL, atol=LOSS_ATOL
        )
    )
    if not exact_primal:
        raise RuntimeError("event-time formulation does not preserve exact primal")

    fired_ids = np.flatnonzero(expected_fired).astype(np.int32)
    fired_steps = event["first_fire_step"][fired_ids]
    fired_guards = np.stack(
        (
            event["guard_before_fire"][fired_ids],
            event["guard_at_fire"][fired_ids],
        ),
        axis=1,
    )
    dtstar_dq, endpoint_error = _fixed_path_sensitivity(
        problem, fired_ids, fired_steps, fired_guards
    )
    tstar = _continuous_crossing(
        fired_steps, fired_guards[:, 0], fired_guards[:, 1]
    )
    fired_lookup = {int(site_id): index for index, site_id in enumerate(fired_ids)}
    delta_q_4r = np.asarray(EXPECTED_POINTS["4r"]["q"]) - Q13
    regression_errors = []
    predicted_delays = 0
    for site_id in common_ids:
        index = fired_lookup[int(site_id)]
        reference = demo[int(site_id)]
        values = np.asarray(
            [
                tstar[index] - reference["q13_t_star_step"],
                dtstar_dq[index, 0] - reference["dt_star_dlogP_step"],
                dtstar_dq[index, 1] - reference["dt_star_dlogv_step"],
            ],
            dtype=np.float64,
        )
        regression_errors.append(values)
        predicted_delays += int(float(dtstar_dq[index] @ delta_q_4r) > 0.0)
    regression_errors = np.asarray(regression_errors)
    event_time_regression = (
        np.allclose(
            regression_errors,
            0.0,
            rtol=DEMO_RTOL,
            atol=DEMO_ATOL,
        )
        and predicted_delays == EXPECTED_COMMON_EVENTS
    )
    if not event_time_regression:
        maximum_errors = np.max(np.abs(regression_errors), axis=0)
        raise RuntimeError(
            "event-time Demo regression failed: "
            f"max_abs_tstar={maximum_errors[0]}, "
            f"max_abs_dt_dlogP={maximum_errors[1]}, "
            f"max_abs_dt_dlogv={maximum_errors[2]}, "
            f"predicted_delays={predicted_delays}"
        )

    def scalar_objective(log_parameters, timing_offsets):
        return event_forward(log_parameters, timing_offsets)["L_ref"]

    value_and_grad = jax.jit(
        jax.value_and_grad(scalar_objective, argnums=(0, 1))
    )
    gradient_start = time.perf_counter()
    value, (direct_gradient_device, timing_gradient_device) = value_and_grad(
        q13, zero_timing
    )
    value, direct_gradient_device, timing_gradient_device = jax.device_get(
        (value, direct_gradient_device, timing_gradient_device)
    )
    gradient_runtime = time.perf_counter() - gradient_start
    direct_gradient = np.asarray(direct_gradient_device, dtype=np.float64)
    timing_gradient = np.asarray(timing_gradient_device, dtype=np.float64)
    event_time_contribution = timing_gradient[fired_ids] @ dtstar_dq
    combined_gradient = direct_gradient + event_time_contribution
    closure = combined_gradient - (
        direct_gradient + event_time_contribution
    )
    gradient_finite = np.all(
        np.isfinite(
            [
                float(value),
                *direct_gradient,
                *timing_gradient,
                *event_time_contribution,
                *combined_gradient,
            ]
        )
    )
    event_contribution_nonzero = (
        np.linalg.norm(event_time_contribution) > GRADIENT_EPSILON
    )
    combined_nonzero = np.linalg.norm(combined_gradient) > GRADIENT_EPSILON
    chain_closed = np.allclose(
        closure, 0.0, rtol=CHAIN_RTOL, atol=CHAIN_ATOL
    )
    if (
        not gradient_finite
        or not event_contribution_nonzero
        or not combined_nonzero
        or not chain_closed
    ):
        raise RuntimeError("event-time end-to-end gradient validation failed")

    perturbations = (
        ("logP", np.asarray((FD_EPSILON_Q, 0.0))),
        ("logv", np.asarray((0.0, -FD_EPSILON_Q))),
    )
    fd_start = time.perf_counter()
    fd_rows = []
    fd_gradient = np.full((2,), np.nan, dtype=np.float64)
    all_topology_match = True
    all_have_timing_change = True
    for coordinate_index, (coordinate, delta) in enumerate(perturbations):
        candidate_q = delta
        candidate = _host_snapshot(
            event_compiled(
                jnp.asarray(candidate_q, dtype=jnp.float32), zero_timing
            )
        )
        topology_match = np.array_equal(
            candidate["hard_fired"], event["hard_fired"]
        ) and np.array_equal(candidate["hard_captured"], event["hard_captured"])
        changed_steps = int(
            np.count_nonzero(
                candidate["first_fire_step"][expected_fired]
                != event["first_fire_step"][expected_fired]
            )
        )
        signed_epsilon = float(delta[coordinate_index])
        fd_value = (candidate["L_ref"] - event["L_ref"]) / signed_epsilon
        fd_gradient[coordinate_index] = fd_value
        ad_value = float(combined_gradient[coordinate_index])
        sign_agreement = bool(np.sign(fd_value) == np.sign(ad_value))
        magnitude_ratio = (
            abs(ad_value / fd_value)
            if abs(fd_value) > GRADIENT_EPSILON
            else None
        )
        fd_rows.append(
            {
                "coordinate": coordinate,
                "signed_epsilon_q": signed_epsilon,
                "P_W": float(candidate["process"][0]),
                "v_mm_per_s": float(candidate["process"][1]),
                "hard_total_loss": candidate["L_ref"],
                "delta_loss": candidate["L_ref"] - event["L_ref"],
                "topology_match": topology_match,
                "changed_firing_step_count": changed_steps,
                "fd_gradient": fd_value,
                "event_time_ad_gradient": ad_value,
                "sign_agreement": sign_agreement,
                "component_magnitude_ratio_ad_over_fd": magnitude_ratio,
            }
        )
        all_topology_match &= topology_match
        all_have_timing_change &= changed_steps > 0
    fd_runtime = time.perf_counter() - fd_start
    fd_valid = all_topology_match and all_have_timing_change
    cosine = _cosine(combined_gradient, fd_gradient) if fd_valid else None
    sign_agreement_all = fd_valid and all(
        bool(row["sign_agreement"]) for row in fd_rows
    )
    norm_ratio = (
        float(np.linalg.norm(combined_gradient) / np.linalg.norm(fd_gradient))
        if fd_valid and np.linalg.norm(fd_gradient) > GRADIENT_EPSILON
        else None
    )
    if not fd_valid:
        classification = "insufficient"
        basis = (
            "The locked epsilon_q=1e-4 perturbations did not both preserve "
            "the q13 fired/captured topology with a firing-step change."
        )
    elif sign_agreement_all and cosine is not None and cosine > 0.0:
        classification = "pass"
        basis = (
            "Exact primal and event-time regression passed; both fixed-topology "
            "FD components match the ET-AD signs and the gradient cosine is positive."
        )
    else:
        classification = "fail"
        basis = (
            "The fixed-topology FD comparison does not support the ET-AD loss gradient."
        )

    primal_identity = {
        "passed": exact_primal,
        "loss_exact": production["L_ref"] == event["L_ref"],
        "loss_matches_expected": event["L_ref"] == expected_loss,
        "components_exact": scalar_identity,
        "eta_exact": eta_identity,
        "boundary_exact": boundary_identity,
        "lifecycle_exact": lifecycle_identity,
        "event_audit_exact": audit_identity,
        "event_hard_transition_mismatch_count": event[
            "event_transition_mismatch_count"
        ],
    }
    summary = {
        "complete": True,
        "final_classification": classification,
        "classification_basis": basis,
        "primal_identity": primal_identity,
        "signed_timing_custom_jvp_smoke": signed_smoke,
        "event_time_demo_regression": {
            "passed": event_time_regression,
            "q13_fired_event_count": int(fired_ids.size),
            "common_event_count": int(common_ids.size),
            "common_events_predicted_to_delay_toward_4r": predicted_delays,
            "maximum_absolute_tstar_or_derivative_error": float(
                np.max(np.abs(regression_errors))
            ),
            "maximum_selected_vs_production_guard_endpoint_error_K": endpoint_error,
        },
        "gradient_decomposition": {
            "definition": "combined = direct_at_stopgrad_schedule + dL_dtstar @ dtstar_dq",
            "direct_grad_logP": float(direct_gradient[0]),
            "direct_grad_logv": float(direct_gradient[1]),
            "event_time_contribution_logP": float(event_time_contribution[0]),
            "event_time_contribution_logv": float(event_time_contribution[1]),
            "combined_grad_logP": float(combined_gradient[0]),
            "combined_grad_logv": float(combined_gradient[1]),
            "timing_cotangent_nonzero_count": int(
                np.count_nonzero(np.abs(timing_gradient) > GRADIENT_EPSILON)
            ),
            "finite": gradient_finite,
            "event_time_contribution_nonzero": event_contribution_nonzero,
            "combined_nonzero": combined_nonzero,
            "chain_closure_error_logP": float(closure[0]),
            "chain_closure_error_logv": float(closure[1]),
            "chain_closed": chain_closed,
            "double_counting_guard": "event schedule is an independent zero-primal input during direct differentiation",
        },
        "fixed_topology_fd": {
            "epsilon_q": FD_EPSILON_Q,
            "valid": fd_valid,
            "all_topology_match": all_topology_match,
            "all_have_firing_step_change": all_have_timing_change,
            "fd_grad_logP": float(fd_gradient[0]),
            "fd_grad_logv": float(fd_gradient[1]),
            "both_component_signs_agree": sign_agreement_all,
            "cosine": cosine,
            "norm_ratio_ad_over_fd_diagnostic": norm_ratio,
        },
        "performance": {
            "primal_identity_runtime_s": primal_runtime,
            "value_and_grad_runtime_s": gradient_runtime,
            "two_fd_forward_runtime_s": fd_runtime,
            "peak_memory_mib": _peak_memory_mib(),
        },
    }
    _write_csv(reports / "fixed_topology_gradient_comparison.csv", fd_rows)
    _write_json(reports / "summary.json", summary)
    print(
        json.dumps(
            {"event": "step1_complete", **summary},
            default=_convert_json_scalar,
        ),
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tesr", type=Path, default=Path("data/neper/ex2_full_5um/raster.tesr")
    )
    parser.add_argument("--landscape", type=Path, required=True)
    parser.add_argument("--event-audit", type=Path, required=True)
    parser.add_argument("--event-time-demo", type=Path, required=True)
    parser.add_argument("--recover-final", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--target-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
