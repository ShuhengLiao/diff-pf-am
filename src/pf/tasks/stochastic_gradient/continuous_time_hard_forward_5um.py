"""Experimental dynamic continuous-time hard nucleation forward."""
from math import prod

import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.compact_sphere.integrator import make_fractional_subcycled_ac_integrator
from src.pf.gaussian_nucleation.compact_sphere.state import CompactSphereHardState
from src.pf.gaussian_nucleation.compact_sphere.stencil import build_compact_sphere_stencil
from src.pf.gaussian_nucleation.compact_sphere.threshold import truncated_gaussian_undercooling
from src.pf.ss316l_design.roi_vgg_design import _two_level_remat_scan, melt_soft_mask, overflow_relu_loss, xz_center_slice
from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import POC_N_STEPS, POC_REMAT_CHUNK_STEPS
from src.pf.tasks.stochastic_gradient.probe_event_time_gradient_5um import Q13
from src.pf.tasks.validate_ss316l_event_time_e2e_backward_q13_5um import _locked_process, _make_loss_snapshot


def _implant_one(eta, event_id, stencil, sphere_config):
    targets = stencil.target_cell_indices[event_id]
    valid = stencil.target_valid[event_id]
    kernel = stencil.kernel_weights[event_id]
    orientation = stencil.orientations[event_id]

    def body(index, carry):
        value, wrote = carry
        target = targets[index]
        enabled = valid[index] & (kernel[index] > 0.0)

        def update(state):
            field, any_write = state
            row = field[target]
            allowed = jnp.sum(row**2) < sphere_config.q_write_max
            amplitude = allowed.astype(row.dtype) * kernel[index]
            next_row = (1.0 - amplitude) * row
            next_row = next_row.at[orientation].add(amplitude)
            return field.at[target].set(next_row), any_write | allowed

        return jax.lax.cond(enabled, update, lambda state: state, carry)

    return jax.lax.fori_loop(0, targets.shape[0], body, (eta, jnp.asarray(False)))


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
    fires = available & q_nucleation_pass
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
        eta_after, write_any = _implant_one(
            eta_before, event_id, stencil, sphere_config
        )
        return eta_after, writes_before.at[event_id].set(write_any)

    eta_after, written_after = jax.lax.cond(
        fires, implant, lambda state: state, (eta_event, written)
    )
    event_diagnostics = (
        armed,
        prior_captured,
        q_nucleation_pass,
        fires,
    )
    return (
        eta_after,
        fraction_end,
        hard_next,
        written_after,
        event_diagnostics,
    )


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
    return_event_diagnostics=False,
):
    shape = tuple(int(x) for x in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape mismatch")
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(problem["config"], problem["bank"], problem["sphere_config"])
    integrate = make_fractional_subcycled_ac_integrator(problem["config"], problem["sphere_config"])
    temperature = problem["temperature_for_process"]
    parameters = problem["parameters"]
    config = problem["config"]
    sphere = problem["sphere_config"]
    initial_eta = jnp.asarray(problem["initial_eta"])
    site_indices = stencil.site_linear_indices[:accepted]
    event_ids = jnp.arange(accepted, dtype=jnp.int32)
    critical = truncated_gaussian_undercooling(stencil.threshold_uniform, parameters.mean_undercooling_K, parameters.std_undercooling_K)[:accepted]
    melting = jnp.asarray(config.material.melting_temperature, dtype=initial_eta.dtype)
    boundary = problem["artificial_boundary_indices"]

    def forward(q):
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
            crossing = (
                intrinsic_crossing
                & (~hard.fired[:accepted])
                & (~hard.captured[:accepted])
            )
            count = jnp.sum(crossing, dtype=jnp.int32)
            denominator = g1 - g0
            safe_denominator = jnp.where(crossing, denominator, 1.0)
            crossing_fraction = -g0 / safe_denominator
            fraction = jnp.where(crossing, crossing_fraction, 2.0)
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
            invalid, sorted_fraction, sorted_ids = jax.lax.sort(((~crossing).astype(jnp.int32), fraction, event_ids), num_keys=3, is_stable=True)
            del invalid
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
            pair_valid = jnp.arange(1, capacity, dtype=jnp.int32) < count
            pair_out_of_order = pair_valid & (
                (leading_fraction[1:] < leading_fraction[:-1])
                | (
                    (leading_fraction[1:] == leading_fraction[:-1])
                    & (leading_ids[1:] < leading_ids[:-1])
                )
            )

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
                valid_event = slot < count

                def process_event(state):
                    (
                        current_eta,
                        current_start,
                        current_hard,
                        current_written,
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
                        end,
                        tprev,
                        tnext,
                        integrate,
                        parameters,
                        site_indices,
                        stencil,
                        sphere,
                    )
                    if return_event_diagnostics:
                        armed, prior_captured, qpass, fires = (
                            event_diagnostics
                        )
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
            eta_end = integrate(eta_events, tprev, tnext, parameters, last, jnp.asarray(1.0, initial_eta.dtype))
            q_site_end = jnp.sum(eta_end**2, axis=1)[stencil.site_linear_indices]
            molten = stencil.site_valid & (tnext[stencil.site_linear_indices] > config.nucleation.liquidus_temperature) & (q_site_end < sphere.q_arm_max)
            armed_end = hard_events.armed | molten
            available_end = stencil.site_valid & armed_end & (~hard_events.fired) & (~hard_events.captured)
            captured_end = hard_events.captured | (available_end & (q_site_end >= sphere.q_capture_min))
            hard_end = CompactSphereHardState(armed_end, hard_events.fired, captured_end)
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

        final = _two_level_remat_scan(one_step, carry, POC_N_STEPS, chunk_steps=POC_REMAT_CHUNK_STEPS, prevent_cse=True, offload_outer_state=False)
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
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        aux_base = (
            process,
            hard.fired[:accepted],
            written[:accepted],
            overflow,
            max_cross,
            invalid_times,
            ordering_errors,
        )
        if return_event_diagnostics:
            aux = aux_base + (diagnostics,)
        else:
            aux = aux_base
        return loss, aux

    return forward
