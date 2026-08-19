"""Experimental dynamic continuous-time hard nucleation forward."""
from math import prod

import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_boundary_neutral_fractional_ac_integrator,
    make_fractional_subcycled_ac_custom_vjp_integrator,
    make_fractional_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.state import CompactSphereHardState
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.ss316l_design.roi_vgg_design import (
    LIQUIDUS_TEMPERATURE_K,
    _three_level_remat_scan,
    _two_level_remat_scan,
    melt_soft_mask,
    overflow_relu_loss,
    xz_center_slice,
)
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import POC_N_STEPS, POC_REMAT_CHUNK_STEPS
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import _locked_process, _make_loss_snapshot


CONTINUOUS_REMAT_INNER_STEPS = 32
CONTINUOUS_REMAT_CHUNKS_PER_BLOCK = 16
CONTINUOUS_REMAT_BLOCK_STEPS = (
    CONTINUOUS_REMAT_INNER_STEPS * CONTINUOUS_REMAT_CHUNKS_PER_BLOCK
)


def _implant_one(
    eta,
    event_id,
    stencil,
    sphere_config,
    *,
    forced_write_mask=None,
    force_write_mask=False,
):
    targets = stencil.target_cell_indices[event_id]
    valid = stencil.target_valid[event_id]
    kernel = stencil.kernel_weights[event_id]
    orientation = stencil.orientations[event_id]

    forced_write_mask = (
        jnp.zeros(targets.shape, dtype=bool)
        if forced_write_mask is None
        else jnp.asarray(forced_write_mask, dtype=bool)
    )
    force_write_mask = jnp.asarray(force_write_mask, dtype=bool)

    def body(index, carry):
        value, wrote, write_mask = carry
        target = targets[index]
        enabled = valid[index] & (kernel[index] > 0.0)

        def update(state):
            field, any_write, mask = state
            row = field[target]
            dynamic_allowed = jnp.sum(row**2) < sphere_config.q_write_max
            allowed = jnp.where(
                force_write_mask,
                forced_write_mask[index],
                dynamic_allowed,
            )
            amplitude = allowed.astype(row.dtype) * kernel[index]
            next_row = (1.0 - amplitude) * row
            next_row = next_row.at[orientation].add(amplitude)
            return (
                field.at[target].set(next_row),
                any_write | allowed,
                mask.at[index].set(allowed),
            )

        return jax.lax.cond(enabled, update, lambda state: state, carry)

    return jax.lax.fori_loop(
        0,
        targets.shape[0],
        body,
        (
            eta,
            jnp.asarray(False),
            jnp.zeros(targets.shape, dtype=bool),
        ),
    )


def _advance_continuous_event(
    eta,
    fraction_start,
    hard,
    written,
    event_id,
    fraction_end,
    temperature_previous,
    temperature_next,
    integrate,
    parameters,
    site_indices,
    stencil,
    sphere_config,
    allowed_to_fire=True,
    forced_write_mask=None,
    force_write_mask=False,
):
    """Advance to one crossing and apply the shared hard event logic."""
    eta_event = integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        fraction_end,
    )
    q_site = jnp.sum(eta_event[site_indices[event_id]] ** 2)
    armed = hard.armed[event_id]
    prior_captured = hard.captured[event_id]
    available = armed & (~hard.fired[event_id]) & (~prior_captured)
    q_nucleation_pass = q_site < sphere_config.q_nucleation_max
    fires = available & q_nucleation_pass & allowed_to_fire
    captures = available & (~fires) & (
        q_site >= sphere_config.q_capture_min
    )
    hard_next = CompactSphereHardState(
        armed=hard.armed,
        fired=hard.fired.at[event_id].set(
            hard.fired[event_id] | fires
        ),
        captured=hard.captured.at[event_id].set(
            prior_captured | captures
        ),
    )

    def implant(state):
        eta_before, writes_before = state
        eta_after, write_any, write_mask = _implant_one(
            eta_before,
            event_id,
            stencil,
            sphere_config,
            forced_write_mask=forced_write_mask,
            force_write_mask=force_write_mask,
        )
        return (
            eta_after,
            writes_before.at[event_id].set(write_any),
            write_mask,
        )

    eta_after, written_after, write_mask = jax.lax.cond(
        fires,
        implant,
        lambda state: (
            state[0],
            state[1],
            jnp.zeros(stencil.target_valid.shape[1:], dtype=bool),
        ),
        (eta_event, written),
    )
    event_diagnostics = (
        armed,
        prior_captured,
        q_nucleation_pass,
        fires,
        write_mask,
    )
    return (
        eta_after,
        fraction_end,
        hard_next,
        written_after,
        event_diagnostics,
    )


def _commit_or_discard_attempt_pf(
    main_eta,
    main_fraction,
    attempted_eta,
    attempted_fraction,
    hard_after_attempt,
    written_after_attempt,
    commit_pf,
):
    """Keep hard lifecycle updates while optionally discarding trial PF/time."""
    eta_next, fraction_next = jax.lax.cond(
        commit_pf,
        lambda _: (attempted_eta, attempted_fraction),
        lambda _: (main_eta, main_fraction),
        operand=None,
    )
    return (
        eta_next,
        fraction_next,
        hard_after_attempt,
        written_after_attempt,
    )


def _commit_base_substeps_before_attempt(
    eta,
    fraction_start,
    attempt_fraction,
    temperature_previous,
    temperature_next,
    integrate,
    parameters,
    substeps,
):
    """Commit fixed-grid evolution before locally probing one attempt."""
    substeps_value = jnp.asarray(substeps, dtype=eta.dtype)
    base_fraction = (
        jnp.floor(attempt_fraction * substeps_value) / substeps_value
    )
    base_fraction = jnp.clip(base_fraction, 0.0, 1.0)
    committed_fraction = jnp.maximum(fraction_start, base_fraction)
    committed_eta = integrate(
        eta,
        temperature_previous,
        temperature_next,
        parameters,
        fraction_start,
        committed_fraction,
    )
    return committed_eta, committed_fraction


def _step_end_lifecycle(
    eta,
    temperature_next,
    hard,
    stencil,
    config,
    sphere,
):
    """Evaluate the legacy boundary lifecycle from one boundary snapshot."""
    q_site = jnp.sum(eta**2, axis=1)[stencil.site_linear_indices]
    molten = (
        stencil.site_valid
        & (
            temperature_next[stencil.site_linear_indices]
            > config.nucleation.liquidus_temperature
        )
        & (q_site < sphere.q_arm_max)
    )
    armed = hard.armed | molten
    available = (
        stencil.site_valid
        & armed
        & (~hard.fired)
        & (~hard.captured)
    )
    capture_add = available & (q_site >= sphere.q_capture_min)
    next_hard = CompactSphereHardState(
        armed=armed,
        fired=hard.fired,
        captured=hard.captured | capture_add,
    )
    return next_hard, q_site, molten, capture_add


def make_crossing_preflight(problem):
    accepted = int(problem["bank"].accepted_count)
    site_indices = jnp.asarray(problem["bank"].site_linear_indices[:accepted])
    critical = truncated_gaussian_undercooling(
        problem["bank"].threshold_uniform,
        problem["parameters"].mean_undercooling_K,
        problem["parameters"].std_undercooling_K,
    )[:accepted]
    melting = jnp.asarray(problem["config"].material.melting_temperature, dtype=jnp.float32)
    temperature = problem["temperature_for_process"]

    def evaluate(q):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        previous = jnp.reshape(temperature(0, process), (-1,))[site_indices]

        def step(carry, step_id):
            prior, maximum = carry
            current = jnp.reshape(temperature(step_id + 1, process), (-1,))[site_indices]
            g0 = melting - prior - critical
            g1 = melting - current - critical
            count = jnp.sum((current < prior) & (g0 < 0.0) & (g1 >= 0.0), dtype=jnp.int32)
            return (current, jnp.maximum(maximum, count)), None

        (unused, maximum), _ = jax.lax.scan(step, (previous, jnp.asarray(0, jnp.int32)), jnp.arange(POC_N_STEPS))
        del unused
        return maximum

    return evaluate


def make_continuous_hard_forward(
    problem,
    target,
    scales,
    capacity,
    *,
    remat_mode="three_level",
    remat_chunk_steps=POC_REMAT_CHUNK_STEPS,
    pf_integrator="custom_vjp",
    loss_snapshot_fn=None,
    return_loss_components=False,
    return_event_diagnostics=False,
    return_attempt_stream=False,
    return_write_masks=False,
    return_final_fields=False,
    replay_attempt_stream=False,
    neutralize_rejected_attempt_segmentation=False,
    force_write_masks=False,
    legacy_rejected_attempt_segmentation=False,
    boundary_neutral_steps=(),
    snapshot_steps=(),
    snapshot_event_ids=(),
    pf_input_snapshot_event_id=None,
):
    if remat_mode not in ("three_level", "nested", "chunk_only"):
        raise ValueError(
            "remat_mode must be 'three_level', 'nested', or 'chunk_only'"
        )
    remat_chunk_steps = int(remat_chunk_steps)
    if remat_chunk_steps <= 0:
        raise ValueError("remat_chunk_steps must be positive")
    if pf_integrator not in ("baseline", "custom_vjp"):
        raise ValueError("pf_integrator must be 'baseline' or 'custom_vjp'")
    shape = tuple(int(x) for x in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape mismatch")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(problem["config"], problem["bank"], problem["sphere_config"])
    if return_attempt_stream and not return_event_diagnostics:
        raise ValueError("attempt-stream output requires event diagnostics")
    if return_write_masks and not return_event_diagnostics:
        raise ValueError("write-mask output requires event diagnostics")
    if return_final_fields and not return_event_diagnostics:
        raise ValueError("final-field output requires event diagnostics")
    boundary_neutral_steps = tuple(
        int(value) for value in boundary_neutral_steps
    )
    snapshot_steps = tuple(int(value) for value in snapshot_steps)
    snapshot_event_ids = tuple(int(value) for value in snapshot_event_ids)
    pf_input_snapshot_event_id = (
        None
        if pf_input_snapshot_event_id is None
        else int(pf_input_snapshot_event_id)
    )
    if neutralize_rejected_attempt_segmentation and not replay_attempt_stream:
        raise ValueError("rejected-attempt neutralization requires attempt replay")
    if force_write_masks and not neutralize_rejected_attempt_segmentation:
        raise ValueError("forced write masks require fixed-label attempt replay")
    if legacy_rejected_attempt_segmentation and replay_attempt_stream:
        raise ValueError("legacy segmentation is only defined for dynamic forward")
    if any(value <= 0 or value >= POC_N_STEPS for value in boundary_neutral_steps):
        raise ValueError("boundary-neutral step lies outside the simulation")
    if snapshot_steps and not return_event_diagnostics:
        raise ValueError("snapshots require event diagnostics")
    if len(set(snapshot_steps)) != len(snapshot_steps):
        raise ValueError("snapshot steps must be unique")
    if any(value <= 0 or value > POC_N_STEPS for value in snapshot_steps):
        raise ValueError("snapshot step lies outside the simulation")
    if len(set(snapshot_event_ids)) != len(snapshot_event_ids):
        raise ValueError("snapshot event IDs must be unique")
    if any(value < 0 or value >= accepted for value in snapshot_event_ids):
        raise ValueError("snapshot event ID lies outside the accepted bank")
    if pf_input_snapshot_event_id is not None:
        if not return_event_diagnostics:
            raise ValueError("PF-input snapshot requires event diagnostics")
        if not 0 <= pf_input_snapshot_event_id < accepted:
            raise ValueError("PF-input snapshot event ID lies outside the bank")
    if pf_integrator == "custom_vjp" and boundary_neutral_steps:
        raise ValueError("C1 custom VJP does not cover boundary-neutral integration")
    integrate = (
        make_fractional_subcycled_ac_integrator(
            problem["config"], problem["sphere_config"]
        )
        if pf_integrator == "baseline"
        else make_fractional_subcycled_ac_custom_vjp_integrator(
            problem["config"],
            problem["sphere_config"],
            problem["parameters"],
        )
    )
    integrate_boundary_neutral = (
        make_boundary_neutral_fractional_ac_integrator(
            problem["config"], problem["sphere_config"]
        )
        if boundary_neutral_steps
        else None
    )
    boundary_neutral_steps_array = jnp.asarray(
        boundary_neutral_steps, dtype=jnp.int32
    )
    snapshot_steps_array = jnp.asarray(snapshot_steps, dtype=jnp.int32)
    snapshot_event_ids_array = jnp.asarray(
        snapshot_event_ids, dtype=jnp.int32
    )
    evaluate_loss_snapshot = (
        _make_loss_snapshot if loss_snapshot_fn is None else loss_snapshot_fn
    )
    temperature = problem["temperature_for_process"]
    parameters = problem["parameters"]
    config = problem["config"]
    sphere = problem["sphere_config"]
    ac_substeps = int(sphere.ac_substeps)
    initial_eta = jnp.asarray(problem["initial_eta"])
    initial_eta_xz = xz_center_slice(initial_eta, shape)
    site_indices = stencil.site_linear_indices[:accepted]
    event_ids = jnp.arange(accepted, dtype=jnp.int32)
    critical = truncated_gaussian_undercooling(stencil.threshold_uniform, parameters.mean_undercooling_K, parameters.std_undercooling_K)[:accepted]
    melting = jnp.asarray(config.material.melting_temperature, dtype=initial_eta.dtype)
    boundary = problem["artificial_boundary_indices"]

    def forward(
        q,
        replay_event_ids=None,
        replay_fractions=None,
        replay_valid=None,
        replay_allowed_fired=None,
        replay_attempt_fired=None,
        forced_write_masks=None,
        forced_write_events=None,
    ):
        if replay_attempt_stream:
            if any(
                value is None
                for value in (
                    replay_event_ids,
                    replay_fractions,
                    replay_valid,
                    replay_allowed_fired,
                )
            ):
                raise ValueError("attempt replay inputs are required")
            replay_event_ids = jnp.asarray(
                replay_event_ids, dtype=jnp.int32
            )
            replay_fractions = jnp.asarray(
                replay_fractions, dtype=initial_eta.dtype
            )
            replay_valid = jnp.asarray(replay_valid, dtype=bool)
            replay_allowed_fired = jnp.asarray(
                replay_allowed_fired, dtype=bool
            )
            if replay_event_ids.shape != (POC_N_STEPS, capacity):
                raise ValueError("replay event IDs have the wrong shape")
            if replay_fractions.shape != (POC_N_STEPS, capacity):
                raise ValueError("replay fractions have the wrong shape")
            if replay_valid.shape != (POC_N_STEPS, capacity):
                raise ValueError("replay validity has the wrong shape")
            if replay_allowed_fired.shape != (accepted,):
                raise ValueError("replay allowed-fired mask has the wrong shape")
            if neutralize_rejected_attempt_segmentation:
                if replay_attempt_fired is None:
                    raise ValueError("per-attempt fired labels are required")
                replay_attempt_fired = jnp.asarray(
                    replay_attempt_fired, dtype=bool
                )
                if replay_attempt_fired.shape != (POC_N_STEPS, capacity):
                    raise ValueError("per-attempt fired labels have the wrong shape")
            if force_write_masks:
                if forced_write_masks is None or forced_write_events is None:
                    raise ValueError("forced write-mask inputs are required")
                forced_write_masks = jnp.asarray(
                    forced_write_masks, dtype=bool
                )
                forced_write_events = jnp.asarray(
                    forced_write_events, dtype=bool
                )
                expected_mask_shape = (accepted, stencil.num_offsets)
                if forced_write_masks.shape != expected_mask_shape:
                    raise ValueError("forced write masks have the wrong shape")
                if forced_write_events.shape != (accepted,):
                    raise ValueError("forced write event mask has the wrong shape")
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        t0 = temperature(0, process)
        flat0 = jnp.reshape(t0, (-1,))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        if return_event_diagnostics:
            diagnostics = {
                "intrinsic_crossing_count": jnp.zeros(
                    (accepted,), dtype=jnp.int32
                ),
                "first_crossing_interval": jnp.full(
                    (accepted,), -1, dtype=jnp.int32
                ),
                "first_crossing_fraction": jnp.full(
                    (accepted,), jnp.nan, dtype=initial_eta.dtype
                ),
                "first_crossing_armed": jnp.zeros(
                    (accepted,), dtype=bool
                ),
                "first_crossing_prior_captured": jnp.zeros(
                    (accepted,), dtype=bool
                ),
                "first_crossing_qpass_known": jnp.zeros(
                    (accepted,), dtype=bool
                ),
                "first_crossing_qpass": jnp.zeros(
                    (accepted,), dtype=bool
                ),
                "fire_interval": jnp.full(
                    (accepted,), -1, dtype=jnp.int32
                ),
                "fire_fraction": jnp.full(
                    (accepted,), jnp.nan, dtype=initial_eta.dtype
                ),
                "fire_rank": jnp.full(
                    (accepted,), -1, dtype=jnp.int32
                ),
                "fire_armed": jnp.zeros((accepted,), dtype=bool),
                "fire_prior_captured": jnp.zeros(
                    (accepted,), dtype=bool
                ),
                "fire_qpass": jnp.zeros((accepted,), dtype=bool),
                "next_fire_rank": jnp.asarray(0, dtype=jnp.int32),
                "processed_attempt_count": jnp.asarray(0, dtype=jnp.int32),
            }
            if return_attempt_stream:
                diagnostics = {
                    **diagnostics,
                    "attempt_event_ids": jnp.full(
                        (POC_N_STEPS, capacity), -1, dtype=jnp.int32
                    ),
                    "attempt_fractions": jnp.full(
                        (POC_N_STEPS, capacity),
                        jnp.nan,
                        dtype=initial_eta.dtype,
                    ),
                    "attempt_valid": jnp.zeros(
                        (POC_N_STEPS, capacity), dtype=bool
                    ),
                }
            if return_write_masks:
                diagnostics = {
                    **diagnostics,
                    "implantation_write_masks": jnp.zeros(
                        (accepted, stencil.num_offsets), dtype=bool
                    ),
                }
            if snapshot_steps:
                diagnostics = {
                    **diagnostics,
                    "snapshot_written": jnp.zeros(
                        (len(snapshot_steps),), dtype=bool
                    ),
                    "eta_xz_snapshots": jnp.zeros(
                        (len(snapshot_steps),) + initial_eta_xz.shape,
                        dtype=initial_eta.dtype,
                    ),
                    "event_stencil_snapshots": jnp.zeros(
                        (
                            len(snapshot_steps),
                            len(snapshot_event_ids),
                            stencil.num_offsets,
                            stencil.num_orientations,
                        ),
                        dtype=initial_eta.dtype,
                    ),
                }
            if pf_input_snapshot_event_id is not None:
                diagnostics = {
                    **diagnostics,
                    "pf_input_snapshot_written": jnp.asarray(False),
                    "pf_input_snapshot_event_id": jnp.asarray(
                        -1, dtype=jnp.int32
                    ),
                    "pf_input_snapshot_interval": jnp.asarray(
                        -1, dtype=jnp.int32
                    ),
                    "pf_input_snapshot_eta": jnp.zeros_like(initial_eta),
                    "pf_input_snapshot_temperature_previous": (
                        jnp.zeros_like(flat0)
                    ),
                    "pf_input_snapshot_temperature_next": (
                        jnp.zeros_like(flat0)
                    ),
                    "pf_input_snapshot_fraction_start": jnp.asarray(
                        jnp.nan, dtype=initial_eta.dtype
                    ),
                    "pf_input_snapshot_fraction_end": jnp.asarray(
                        jnp.nan, dtype=initial_eta.dtype
                    ),
                }
            if neutralize_rejected_attempt_segmentation:
                diagnostics = {
                    **diagnostics,
                    "baseline_fired_eligibility_failures": jnp.asarray(
                        0, dtype=jnp.int32
                    ),
                    "baseline_rejected_became_eligible": jnp.asarray(
                        0, dtype=jnp.int32
                    ),
                }
        else:
            diagnostics = ()
        carry = (
            initial_eta,
            flat0,
            CompactSphereHardState(false, false, false),
            xz_center_slice(flat0, shape),
            flat0[boundary],
            false,
            jnp.asarray(0, jnp.int32),
            jnp.asarray(0, jnp.int32),
            jnp.asarray(0, jnp.int32),
            jnp.asarray(0, jnp.int32),
            diagnostics,
        )

        def one_step(value, step_id):
            (
                eta,
                tprev,
                hard,
                max_xz,
                max_boundary,
                written,
                overflow,
                max_cross,
                invalid_times,
                ordering_errors,
                diagnostics_value,
            ) = value
            tnext = jnp.reshape(temperature(step_id + 1, process), (-1,))
            prev_site = tprev[site_indices]
            next_site = tnext[site_indices]
            g0 = melting - prev_site - critical
            g1 = melting - next_site - critical
            intrinsic_crossing = (
                (next_site < prev_site) & (g0 < 0.0) & (g1 >= 0.0)
            )
            denominator = g1 - g0
            if replay_attempt_stream:
                crossing = jnp.zeros((accepted,), dtype=bool)
                count = jnp.sum(replay_valid[step_id], dtype=jnp.int32)
                sorted_ids = replay_event_ids[step_id]
                sorted_fraction = replay_fractions[step_id]
                sorted_valid = replay_valid[step_id]
            else:
                crossing = (
                    intrinsic_crossing
                    & (~hard.fired[:accepted])
                    & (~hard.captured[:accepted])
                )
                count = jnp.sum(crossing, dtype=jnp.int32)
                safe_denominator = jnp.where(crossing, denominator, 1.0)
                crossing_fraction = -g0 / safe_denominator
                fraction = jnp.where(crossing, crossing_fraction, 2.0)
                _, sorted_fraction, sorted_ids = jax.lax.sort(
                    (
                        (~crossing).astype(jnp.int32),
                        fraction,
                        event_ids,
                    ),
                    num_keys=3,
                    is_stable=True,
                )
                sorted_valid = jnp.arange(capacity, dtype=jnp.int32) < count
            if return_event_diagnostics:
                intrinsic_safe_denominator = jnp.where(
                    intrinsic_crossing, denominator, 1.0
                )
                intrinsic_fraction = jnp.where(
                    intrinsic_crossing,
                    -g0 / intrinsic_safe_denominator,
                    2.0,
                )
                first_intrinsic = (
                    intrinsic_crossing
                    & (
                        diagnostics_value["intrinsic_crossing_count"]
                        == 0
                    )
                )
                diagnostics_value = {
                    **diagnostics_value,
                    "intrinsic_crossing_count": diagnostics_value[
                        "intrinsic_crossing_count"
                    ]
                    + intrinsic_crossing.astype(jnp.int32),
                    "first_crossing_interval": jnp.where(
                        first_intrinsic,
                        step_id,
                        diagnostics_value["first_crossing_interval"],
                    ),
                    "first_crossing_fraction": jnp.where(
                        first_intrinsic,
                        intrinsic_fraction,
                        diagnostics_value["first_crossing_fraction"],
                    ),
                    "first_crossing_armed": jnp.where(
                        first_intrinsic,
                        hard.armed[:accepted],
                        diagnostics_value["first_crossing_armed"],
                    ),
                    "first_crossing_prior_captured": jnp.where(
                        first_intrinsic,
                        hard.captured[:accepted],
                        diagnostics_value[
                            "first_crossing_prior_captured"
                        ],
                    ),
                }
            if replay_attempt_stream:
                crossing_time_invalid = jnp.any(
                    sorted_valid
                    & (
                        (~jnp.isfinite(sorted_fraction))
                        | (sorted_fraction < 0.0)
                        | (sorted_fraction > 1.0)
                        | (sorted_ids < 0)
                        | (sorted_ids >= accepted)
                    )
                )
            else:
                crossing_time_invalid = jnp.any(
                    crossing
                    & (
                        (~jnp.isfinite(fraction))
                        | (fraction < 0.0)
                        | (fraction > 1.0)
                    )
                )
            leading_fraction = sorted_fraction[:capacity]
            leading_ids = sorted_ids[:capacity]
            pair_valid = sorted_valid[1:]
            pair_out_of_order = pair_valid & (
                (leading_fraction[1:] < leading_fraction[:-1])
                | (
                    (leading_fraction[1:] == leading_fraction[:-1])
                    & (leading_ids[1:] < leading_ids[:-1])
                )
            )
            if return_event_diagnostics:
                diagnostics_value = {
                    **diagnostics_value,
                    "processed_attempt_count": diagnostics_value[
                        "processed_attempt_count"
                    ]
                    + count,
                }
                if return_attempt_stream:
                    valid_slots = (
                        jnp.arange(capacity, dtype=jnp.int32) < count
                    )
                    diagnostics_value = {
                        **diagnostics_value,
                        "attempt_event_ids": diagnostics_value[
                            "attempt_event_ids"
                        ].at[step_id].set(
                            jnp.where(valid_slots, leading_ids, -1)
                        ),
                        "attempt_fractions": diagnostics_value[
                            "attempt_fractions"
                        ].at[step_id].set(
                            jnp.where(valid_slots, leading_fraction, jnp.nan)
                        ),
                        "attempt_valid": diagnostics_value[
                            "attempt_valid"
                        ].at[step_id].set(valid_slots),
                    }

            if boundary_neutral_steps:
                refine_first_quarter = jnp.any(
                    step_id == boundary_neutral_steps_array
                )
                refine_last_quarter = jnp.any(
                    step_id == (boundary_neutral_steps_array - 1)
                )

                def integrate_current(
                    field,
                    temperature_start,
                    temperature_end,
                    model_parameters,
                    fraction_start,
                    fraction_end,
                ):
                    return integrate_boundary_neutral(
                        field,
                        temperature_start,
                        temperature_end,
                        model_parameters,
                        fraction_start,
                        fraction_end,
                        refine_first_quarter,
                        refine_last_quarter,
                    )

            else:
                integrate_current = integrate

            def event_body(slot, event_value):
                (
                    field,
                    start,
                    hard_value,
                    written_value,
                    event_diagnostic_value,
                ) = event_value
                event_id = sorted_ids[slot]
                end = sorted_fraction[slot]
                valid_event = sorted_valid[slot]

                def process_event(state):
                    (
                        current_eta,
                        current_start,
                        current_hard,
                        current_written,
                        current_diagnostics,
                    ) = state
                    corrected_dynamic = (
                        (not replay_attempt_stream)
                        and (not legacy_rejected_attempt_segmentation)
                    )
                    if corrected_dynamic:
                        probe_eta, probe_start = (
                            _commit_base_substeps_before_attempt(
                                current_eta,
                                current_start,
                                end,
                                tprev,
                                tnext,
                                integrate_current,
                                parameters,
                                ac_substeps,
                            )
                        )
                    else:
                        probe_eta = current_eta
                        probe_start = current_start
                    (
                        attempted_eta,
                        attempted_fraction,
                        hard_after_attempt,
                        written_after_attempt,
                        event_diagnostics,
                    ) = _advance_continuous_event(
                        probe_eta,
                        probe_start,
                        current_hard,
                        current_written,
                        event_id,
                        end,
                        tprev,
                        tnext,
                        integrate_current,
                        parameters,
                        site_indices,
                        stencil,
                        sphere,
                        (
                            replay_attempt_fired[step_id, slot]
                            if neutralize_rejected_attempt_segmentation
                            else (
                                replay_allowed_fired[event_id]
                                if replay_attempt_stream
                                else True
                            )
                        ),
                        (
                            forced_write_masks[event_id]
                            if force_write_masks
                            else None
                        ),
                        (
                            forced_write_events[event_id]
                            if force_write_masks
                            else False
                        ),
                    )
                    (
                        armed,
                        prior_captured,
                        qpass,
                        fires,
                        implantation_write_mask,
                    ) = event_diagnostics
                    if neutralize_rejected_attempt_segmentation:
                        fired_label = replay_attempt_fired[step_id, slot]
                        eligible_without_label = (
                            armed
                            & (~current_hard.fired[event_id])
                            & (~prior_captured)
                            & qpass
                        )
                        (
                            eta_after,
                            next_start,
                            next_hard,
                            written_after,
                        ) = _commit_or_discard_attempt_pf(
                            current_eta,
                            current_start,
                            attempted_eta,
                            attempted_fraction,
                            hard_after_attempt,
                            written_after_attempt,
                            fired_label & fires,
                        )
                    elif corrected_dynamic:
                        fired_label = jnp.asarray(False)
                        eligible_without_label = jnp.asarray(False)
                        (
                            eta_after,
                            next_start,
                            next_hard,
                            written_after,
                        ) = _commit_or_discard_attempt_pf(
                            probe_eta,
                            probe_start,
                            attempted_eta,
                            attempted_fraction,
                            hard_after_attempt,
                            written_after_attempt,
                            fires,
                        )
                    else:
                        fired_label = jnp.asarray(False)
                        eligible_without_label = jnp.asarray(False)
                        eta_after = attempted_eta
                        next_start = attempted_fraction
                        next_hard = hard_after_attempt
                        written_after = written_after_attempt
                    if return_event_diagnostics:
                        is_first_crossing = (
                            current_diagnostics["first_crossing_interval"][
                                event_id
                            ]
                            == step_id
                        ) & (
                            ~current_diagnostics[
                                "first_crossing_qpass_known"
                            ][event_id]
                        )
                        current_diagnostics = {
                            **current_diagnostics,
                            "first_crossing_qpass_known": current_diagnostics[
                                "first_crossing_qpass_known"
                            ].at[event_id].set(
                                current_diagnostics[
                                    "first_crossing_qpass_known"
                                ][event_id]
                                | is_first_crossing
                            ),
                            "first_crossing_qpass": current_diagnostics[
                                "first_crossing_qpass"
                            ].at[event_id].set(
                                jnp.where(
                                    is_first_crossing,
                                    qpass,
                                    current_diagnostics[
                                        "first_crossing_qpass"
                                    ][event_id],
                                )
                            ),
                            "fire_interval": current_diagnostics[
                                "fire_interval"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    step_id,
                                    current_diagnostics["fire_interval"][
                                        event_id
                                    ],
                                )
                            ),
                            "fire_fraction": current_diagnostics[
                                "fire_fraction"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    end,
                                    current_diagnostics["fire_fraction"][
                                        event_id
                                    ],
                                )
                            ),
                            "fire_rank": current_diagnostics[
                                "fire_rank"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    current_diagnostics["next_fire_rank"],
                                    current_diagnostics["fire_rank"][
                                        event_id
                                    ],
                                )
                            ),
                            "fire_armed": current_diagnostics[
                                "fire_armed"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    armed,
                                    current_diagnostics["fire_armed"][
                                        event_id
                                    ],
                                )
                            ),
                            "fire_prior_captured": current_diagnostics[
                                "fire_prior_captured"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    prior_captured,
                                    current_diagnostics[
                                        "fire_prior_captured"
                                    ][event_id],
                                )
                            ),
                            "fire_qpass": current_diagnostics[
                                "fire_qpass"
                            ].at[event_id].set(
                                jnp.where(
                                    fires,
                                    qpass,
                                    current_diagnostics["fire_qpass"][
                                        event_id
                                    ],
                                )
                            ),
                            "next_fire_rank": current_diagnostics[
                                "next_fire_rank"
                            ]
                            + fires.astype(jnp.int32),
                        }
                        if return_write_masks:
                            current_diagnostics = {
                                **current_diagnostics,
                                "implantation_write_masks": (
                                    current_diagnostics[
                                        "implantation_write_masks"
                                    ]
                                    .at[event_id]
                                    .set(
                                        jnp.where(
                                            fires,
                                            implantation_write_mask,
                                            current_diagnostics[
                                                "implantation_write_masks"
                                            ][event_id],
                                        )
                                    )
                                ),
                            }
                        if neutralize_rejected_attempt_segmentation:
                            current_diagnostics = {
                                **current_diagnostics,
                                "baseline_fired_eligibility_failures": (
                                    current_diagnostics[
                                        "baseline_fired_eligibility_failures"
                                    ]
                                    + (fired_label & (~fires)).astype(jnp.int32)
                                ),
                                "baseline_rejected_became_eligible": (
                                    current_diagnostics[
                                        "baseline_rejected_became_eligible"
                                    ]
                                    + (
                                        (~fired_label)
                                        & eligible_without_label
                                    ).astype(jnp.int32)
                                ),
                            }
                        if pf_input_snapshot_event_id is not None:
                            snapshot_match = (
                                fires
                                & (event_id == pf_input_snapshot_event_id)
                                & (
                                    ~current_diagnostics[
                                        "pf_input_snapshot_written"
                                    ]
                                )
                            )

                            def store_pf_input(value):
                                return {
                                    **value,
                                    "pf_input_snapshot_written": jnp.asarray(
                                        True
                                    ),
                                    "pf_input_snapshot_event_id": event_id,
                                    "pf_input_snapshot_interval": step_id,
                                    "pf_input_snapshot_eta": probe_eta,
                                    "pf_input_snapshot_temperature_previous": (
                                        tprev
                                    ),
                                    "pf_input_snapshot_temperature_next": tnext,
                                    "pf_input_snapshot_fraction_start": (
                                        probe_start
                                    ),
                                    "pf_input_snapshot_fraction_end": end,
                                }

                            current_diagnostics = jax.lax.cond(
                                snapshot_match,
                                store_pf_input,
                                lambda value: value,
                                current_diagnostics,
                            )
                    return (
                        eta_after,
                        next_start,
                        next_hard,
                        written_after,
                        current_diagnostics,
                    )

                return jax.lax.cond(valid_event, process_event, lambda x: x, event_value)

            (
                eta_events,
                last,
                hard_events,
                written_events,
                diagnostics_events,
            ) = jax.lax.fori_loop(
                0,
                capacity,
                event_body,
                (
                    eta,
                    jnp.asarray(0.0, initial_eta.dtype),
                    hard,
                    written,
                    diagnostics_value,
                ),
            )
            eta_end = integrate_current(
                eta_events,
                tprev,
                tnext,
                parameters,
                last,
                jnp.asarray(1.0, initial_eta.dtype),
            )
            hard_end, _, _, _ = _step_end_lifecycle(
                eta_end,
                tnext,
                hard_events,
                stencil,
                config,
                sphere,
            )
            if snapshot_steps:
                snapshot_matches = (
                    snapshot_steps_array
                    == (step_id.astype(jnp.int32) + 1)
                )

                def store_snapshot(value):
                    snapshot_index = jnp.argmax(snapshot_matches)
                    return {
                        **value,
                        "snapshot_written": value["snapshot_written"]
                        .at[snapshot_index]
                        .set(True),
                        "eta_xz_snapshots": value["eta_xz_snapshots"]
                        .at[snapshot_index]
                        .set(xz_center_slice(eta_end, shape)),
                        "event_stencil_snapshots": value[
                            "event_stencil_snapshots"
                        ]
                        .at[snapshot_index]
                        .set(
                            eta_end[
                                stencil.target_cell_indices[
                                    snapshot_event_ids_array
                                ]
                            ]
                        ),
                    }

                diagnostics_events = jax.lax.cond(
                    jnp.any(snapshot_matches),
                    store_snapshot,
                    lambda value: value,
                    diagnostics_events,
                )
            return (
                eta_end,
                tnext,
                hard_end,
                jnp.maximum(max_xz, xz_center_slice(tnext, shape)),
                jnp.maximum(max_boundary, tnext[boundary]),
                written_events,
                overflow + (count > capacity).astype(jnp.int32),
                jnp.maximum(max_cross, count),
                invalid_times + crossing_time_invalid.astype(jnp.int32),
                ordering_errors + jnp.any(pair_out_of_order).astype(jnp.int32),
                diagnostics_events,
            )

        if remat_mode == "three_level":
            final = _three_level_remat_scan(
                one_step,
                carry,
                POC_N_STEPS,
                inner_steps=CONTINUOUS_REMAT_INNER_STEPS,
                chunks_per_block=CONTINUOUS_REMAT_CHUNKS_PER_BLOCK,
                prevent_cse=True,
            )
        else:
            final = _two_level_remat_scan(
                one_step,
                carry,
                POC_N_STEPS,
                chunk_steps=remat_chunk_steps,
                checkpoint_step=(remat_mode == "nested"),
                prevent_cse=True,
                offload_outer_state=False,
            )
        (
            eta,
            _,
            hard,
            maximum_xz,
            maximum_boundary,
            written,
            overflow,
            max_cross,
            invalid_times,
            ordering_errors,
            diagnostics,
        ) = final
        eta_xz = xz_center_slice(eta, shape)
        result = {"process": process, "eta_xz": eta_xz, "melt_mask_soft_xz": melt_soft_mask(maximum_xz), "overflow_loss": overflow_relu_loss(maximum_boundary)}
        loss_snapshot = evaluate_loss_snapshot(result, target, scales)
        loss = loss_snapshot["L_ref"]
        aux_base = (
            process,
            hard.fired[:accepted],
            written[:accepted],
            overflow,
            max_cross,
            invalid_times,
            ordering_errors,
        )
        if return_loss_components:
            aux_base = aux_base + (
                {
                    "vgg_loss": loss_snapshot["vgg_roi_loss_normalized"],
                    "melt_loss": loss_snapshot["mask_loss_normalized"],
                    "overflow_loss": loss_snapshot["overflow_loss"],
                    "overflow_weighted_contribution": (
                        loss_snapshot["L_ref"]
                        - loss_snapshot["vgg_roi_loss_normalized"]
                        - loss_snapshot["mask_loss_normalized"]
                    ),
                },
            )
        if return_event_diagnostics:
            diagnostics = {
                **diagnostics,
                "final_armed": hard.armed[:accepted],
                "final_captured": hard.captured[:accepted],
            }
            if return_final_fields:
                diagnostics = {
                    **diagnostics,
                    "final_eta_xz": eta_xz,
                    "final_q_xz": jnp.sum(eta_xz**2, axis=-1),
                    "maximum_temperature_xz": maximum_xz,
                    "maximum_boundary_temperature": maximum_boundary,
                    "melt_mask_soft_xz": result["melt_mask_soft_xz"],
                    "melt_mask_hard_xz": (
                        maximum_xz >= LIQUIDUS_TEMPERATURE_K
                    ),
                }
                if "boundary_soft_roi" in loss_snapshot:
                    diagnostics = {
                        **diagnostics,
                        "boundary_soft_roi": loss_snapshot[
                            "boundary_soft_roi"
                        ],
                        "vgg_roi_loss_normalized": loss_snapshot[
                            "vgg_roi_loss_normalized"
                        ],
                        "mask_loss_normalized": loss_snapshot[
                            "mask_loss_normalized"
                        ],
                        "overflow_loss": loss_snapshot["overflow_loss"],
                        "overflow_weighted_contribution": (
                            loss_snapshot["L_ref"]
                            - loss_snapshot["vgg_roi_loss_normalized"]
                            - loss_snapshot["mask_loss_normalized"]
                        ),
                    }
            aux = aux_base + (diagnostics,)
        else:
            aux = aux_base
        return loss, aux

    return forward


def make_boundary_lifecycle_replay_forward(
    problem,
    target,
    scales,
    capacity,
    boundary_steps,
    boundary_event_ids,
):
    """Replay dynamic crossings while locking which events may hard-fire."""
    shape = tuple(int(x) for x in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape mismatch")
    boundary_steps = tuple(int(value) for value in boundary_steps)
    boundary_event_ids = tuple(int(value) for value in boundary_event_ids)
    if len(boundary_steps) != len(boundary_event_ids):
        raise ValueError("boundary steps and event IDs differ in length")
    if not boundary_steps:
        raise ValueError("at least one boundary is required")
    if any(value <= 0 or value >= POC_N_STEPS for value in boundary_steps):
        raise ValueError("delayed boundary lies outside the simulation")

    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    temperature = problem["temperature_for_process"]
    parameters = problem["parameters"]
    config = problem["config"]
    sphere = problem["sphere_config"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    site_indices = stencil.site_linear_indices[:accepted]
    event_ids = jnp.arange(accepted, dtype=jnp.int32)
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform,
        parameters.mean_undercooling_K,
        parameters.std_undercooling_K,
    )[:accepted]
    melting = jnp.asarray(
        config.material.melting_temperature, dtype=initial_eta.dtype
    )
    artificial_boundary = problem["artificial_boundary_indices"]
    false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
    boundary_count = len(boundary_steps)
    boundary_index_by_end_step = jnp.full(
        (POC_N_STEPS,), -1, dtype=jnp.int32
    ).at[jnp.asarray(boundary_steps, dtype=jnp.int32) - 1].set(
        jnp.arange(boundary_count, dtype=jnp.int32)
    )
    target_by_boundary = jnp.asarray(
        boundary_event_ids, dtype=jnp.int32
    )

    def forward(
        q,
        allowed_fired,
        delay_flags,
    ):
        process = _locked_process(q - jnp.asarray(Q13, dtype=q.dtype))
        t0 = jnp.reshape(temperature(0, process), (-1,))
        diagnostics = {
            "pre_armed": jnp.zeros((boundary_count,), dtype=bool),
            "pre_captured": jnp.zeros((boundary_count,), dtype=bool),
            "pre_fired": jnp.zeros((boundary_count,), dtype=bool),
            "post_armed": jnp.zeros((boundary_count,), dtype=bool),
            "post_captured": jnp.zeros((boundary_count,), dtype=bool),
            "post_fired": jnp.zeros((boundary_count,), dtype=bool),
            "q_site": jnp.full(
                (boundary_count,), jnp.nan, dtype=initial_eta.dtype
            ),
            "q_nucleation_pass": jnp.zeros(
                (boundary_count,), dtype=bool
            ),
            "armed_changed": jnp.zeros(
                (boundary_count, accepted), dtype=bool
            ),
            "captured_changed": jnp.zeros(
                (boundary_count, accepted), dtype=bool
            ),
            "recorded": jnp.zeros((boundary_count,), dtype=bool),
            "fire_interval": jnp.full(
                (accepted,), -1, dtype=jnp.int32
            ),
            "fire_fraction": jnp.full(
                (accepted,), jnp.nan, dtype=initial_eta.dtype
            ),
            "fire_rank": jnp.full((accepted,), -1, dtype=jnp.int32),
            "next_fire_rank": jnp.asarray(0, dtype=jnp.int32),
        }
        carry = (
            initial_eta,
            t0,
            CompactSphereHardState(false, false, false),
            xz_center_slice(t0, shape),
            t0[artificial_boundary],
            false,
            false,
            false,
            false,
            jnp.asarray(False),
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            diagnostics,
        )

        def one_step(value, step_id):
            (
                eta,
                tprev,
                hard,
                maximum_xz,
                maximum_boundary,
                written,
                scheduled,
                pending_armed,
                pending_capture,
                pending_active,
                pending_target,
                delayed_target_failures,
                invalid_times,
                ordering_errors,
                maximum_events,
                diagnostics_value,
            ) = value
            tnext = jnp.reshape(temperature(step_id + 1, process), (-1,))
            previous_site = tprev[site_indices]
            next_site = tnext[site_indices]
            g0 = melting - previous_site - critical
            g1 = melting - next_site - critical
            crossing = (
                (next_site < previous_site)
                & (g0 < 0.0)
                & (g1 >= 0.0)
                & (~hard.fired[:accepted])
                & (~hard.captured[:accepted])
            )
            count = jnp.sum(crossing, dtype=jnp.int32)
            denominator = g1 - g0
            safe_denominator = jnp.where(crossing, denominator, 1.0)
            crossing_fraction = -g0 / safe_denominator
            fraction = jnp.where(crossing, crossing_fraction, 2.0)
            _, sorted_fractions, sorted_ids = jax.lax.sort(
                (
                    (~crossing).astype(jnp.int32),
                    fraction,
                    event_ids,
                ),
                num_keys=3,
                is_stable=True,
            )
            time_invalid = jnp.any(
                crossing
                & (
                    (~jnp.isfinite(fraction))
                    | (fraction < 0.0)
                    | (fraction > 1.0)
                )
            )
            leading_ids = sorted_ids[:capacity]
            leading_fractions = sorted_fractions[:capacity]
            pair_valid = jnp.arange(1, capacity, dtype=jnp.int32) < count
            order_invalid = jnp.any(
                pair_valid
                & (
                    (leading_fractions[1:] < leading_fractions[:-1])
                    | (
                        (leading_fractions[1:] == leading_fractions[:-1])
                        & (leading_ids[1:] < leading_ids[:-1])
                    )
                )
            )

            def event_body(slot, event_value):
                event_id = sorted_ids[slot]
                valid_event = slot < count

                def process_event(state):
                    (
                        current_eta,
                        current_start,
                        current_hard,
                        current_written,
                        current_scheduled,
                        current_diagnostics,
                    ) = state
                    (
                        eta_after,
                        next_start,
                        next_hard,
                        written_after,
                        event_diagnostics,
                    ) = _advance_continuous_event(
                        current_eta,
                        current_start,
                        current_hard,
                        current_written,
                        event_id,
                        sorted_fractions[slot],
                        tprev,
                        tnext,
                        integrate,
                        parameters,
                        site_indices,
                        stencil,
                        sphere,
                        allowed_fired[event_id],
                    )
                    _, _, _, fires, _ = event_diagnostics
                    diagnostics_after = current_diagnostics
                    diagnostics_after = {
                        **diagnostics_after,
                        "fire_interval": diagnostics_after[
                            "fire_interval"
                        ].at[event_id].set(
                            jnp.where(
                                fires,
                                step_id,
                                diagnostics_after["fire_interval"][event_id],
                            )
                        ),
                        "fire_fraction": diagnostics_after[
                            "fire_fraction"
                        ].at[event_id].set(
                            jnp.where(
                                fires,
                                sorted_fractions[slot],
                                diagnostics_after["fire_fraction"][event_id],
                            )
                        ),
                        "fire_rank": diagnostics_after["fire_rank"].at[
                            event_id
                        ].set(
                            jnp.where(
                                fires,
                                diagnostics_after["next_fire_rank"],
                                diagnostics_after["fire_rank"][event_id],
                            )
                        ),
                        "next_fire_rank": diagnostics_after[
                            "next_fire_rank"
                        ]
                        + fires.astype(jnp.int32),
                    }
                    return (
                        eta_after,
                        next_start,
                        next_hard,
                        written_after,
                        current_scheduled.at[event_id].set(True),
                        diagnostics_after,
                    )

                return jax.lax.cond(
                    valid_event, process_event, lambda state: state, event_value
                )

            (
                eta_events,
                last_fraction,
                hard_events,
                written_events,
                scheduled_events,
                event_diagnostics_value,
            ) = jax.lax.fori_loop(
                0,
                capacity,
                event_body,
                (
                    eta,
                    jnp.asarray(0.0, dtype=initial_eta.dtype),
                    hard,
                    written,
                    scheduled,
                    diagnostics_value,
                ),
            )

            safe_pending_target = jnp.clip(
                pending_target, 0, stencil.num_padded_sites - 1
            )
            target_fired_now = (
                (~hard.fired[safe_pending_target])
                & hard_events.fired[safe_pending_target]
            )
            target_written_now = written_events[safe_pending_target]
            delayed_target_failures = delayed_target_failures + (
                pending_active
                & (~(target_fired_now & target_written_now))
            ).astype(jnp.int32)
            hard_after_pending = CompactSphereHardState(
                armed=jnp.where(
                    pending_active,
                    hard_events.armed | pending_armed,
                    hard_events.armed,
                ),
                fired=hard_events.fired,
                captured=jnp.where(
                    pending_active,
                    hard_events.captured
                    | (pending_capture & (~hard_events.fired)),
                    hard_events.captured,
                ),
            )
            eta_end = integrate(
                eta_events,
                tprev,
                tnext,
                parameters,
                last_fraction,
                jnp.asarray(1.0, dtype=initial_eta.dtype),
            )
            candidate_hard, q_site, molten, capture_add = (
                _step_end_lifecycle(
                    eta_end,
                    tnext,
                    hard_after_pending,
                    stencil,
                    config,
                    sphere,
                )
            )
            boundary_index = boundary_index_by_end_step[step_id]
            has_boundary = boundary_index >= 0
            safe_boundary_index = jnp.clip(
                boundary_index, 0, boundary_count - 1
            )
            target_event = target_by_boundary[safe_boundary_index]

            def record_boundary(current):
                index = safe_boundary_index
                return {
                    **current,
                    "pre_armed": current["pre_armed"].at[index].set(
                        hard_after_pending.armed[target_event]
                    ),
                    "pre_captured": current["pre_captured"].at[index].set(
                        hard_after_pending.captured[target_event]
                    ),
                    "pre_fired": current["pre_fired"].at[index].set(
                        hard_after_pending.fired[target_event]
                    ),
                    "post_armed": current["post_armed"].at[index].set(
                        candidate_hard.armed[target_event]
                    ),
                    "post_captured": current["post_captured"].at[index].set(
                        candidate_hard.captured[target_event]
                    ),
                    "post_fired": current["post_fired"].at[index].set(
                        candidate_hard.fired[target_event]
                    ),
                    "q_site": current["q_site"].at[index].set(
                        q_site[target_event]
                    ),
                    "q_nucleation_pass": current[
                        "q_nucleation_pass"
                    ].at[index].set(
                        q_site[target_event] < sphere.q_nucleation_max
                    ),
                    "armed_changed": current["armed_changed"].at[index].set(
                        candidate_hard.armed[:accepted]
                        != hard_after_pending.armed[:accepted]
                    ),
                    "captured_changed": current["captured_changed"].at[
                        index
                    ].set(
                        candidate_hard.captured[:accepted]
                        != hard_after_pending.captured[:accepted]
                    ),
                    "recorded": current["recorded"].at[index].set(True),
                }

            diagnostics_next = jax.lax.cond(
                has_boundary,
                record_boundary,
                lambda current: current,
                event_diagnostics_value,
            )
            delay_current = has_boundary & delay_flags[safe_boundary_index]
            hard_end = CompactSphereHardState(
                armed=jnp.where(
                    delay_current,
                    hard_after_pending.armed,
                    candidate_hard.armed,
                ),
                fired=hard_after_pending.fired,
                captured=jnp.where(
                    delay_current,
                    hard_after_pending.captured,
                    candidate_hard.captured,
                ),
            )
            pending_armed_next = jnp.where(
                delay_current,
                candidate_hard.armed & (~hard_after_pending.armed),
                false,
            )
            pending_capture_next = jnp.where(
                delay_current,
                candidate_hard.captured & (~hard_after_pending.captured),
                false,
            )
            pending_target_next = jnp.where(
                delay_current, target_event, jnp.asarray(-1, jnp.int32)
            )
            return (
                eta_end,
                tnext,
                hard_end,
                jnp.maximum(maximum_xz, xz_center_slice(tnext, shape)),
                jnp.maximum(maximum_boundary, tnext[artificial_boundary]),
                written_events,
                scheduled_events,
                pending_armed_next,
                pending_capture_next,
                delay_current,
                pending_target_next,
                delayed_target_failures,
                invalid_times + time_invalid.astype(jnp.int32),
                ordering_errors + order_invalid.astype(jnp.int32),
                jnp.maximum(maximum_events, count),
                diagnostics_next,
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
            eta,
            _,
            hard,
            maximum_xz,
            maximum_boundary,
            written,
            scheduled,
            _,
            _,
            pending_active,
            _,
            delayed_target_failures,
            invalid_times,
            ordering_errors,
            maximum_events,
            diagnostics,
        ) = final
        result = {
            "process": process,
            "eta_xz": xz_center_slice(eta, shape),
            "melt_mask_soft_xz": melt_soft_mask(maximum_xz),
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        return loss, (
            process,
            hard.fired[:accepted],
            written[:accepted],
            scheduled[:accepted],
            delayed_target_failures,
            pending_active,
            invalid_times,
            ordering_errors,
            maximum_events,
            diagnostics,
        )

    return forward
