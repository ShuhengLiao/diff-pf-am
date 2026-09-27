"""Hard nucleation events and checkpointed phase-field forward calculation."""

from math import prod

import jax
import jax.numpy as jnp

from diffpf.common.integrator import (
    make_fractional_subcycled_ac_custom_vjp_integrator,
    make_fractional_subcycled_ac_integrator,
)
from diffpf.common.nucleation.stencil import (
    build_compact_sphere_stencil,
)
from diffpf.common.nucleation.threshold import (
    truncated_gaussian_undercooling,
)
from diffpf.common.nucleation.backward import (
    LOCAL_FD_EPS,
    embed_hypothetical_event,
    hard_fire_local_fd_amplitude,
    hard_fire_st_amplitude,
    hard_fire_time_only_amplitude,
    hard_fire_triangular_joint_amplitude,
)
from diffpf.common.nucleation.event import (
    exact_crossing,
    exact_crossing_fraction,
    full_support_q,
    implant_nucleus,
    should_resolve_raw,
)
from diffpf.common.nucleation.state import (
    HardNucleationState,
    initialize_hard_state,
)


def _rematerialized_scan(
    step,
    initial,
    n_steps,
    chunk_steps,
    *,
    checkpoint_step=True,
):
    """Run a chunk checkpoint with optional nested step checkpoints."""
    total_steps = int(n_steps)
    chunk_size = int(chunk_steps)
    if total_steps <= 0 or chunk_size <= 0:
        raise ValueError("n_steps and remat chunk size must be positive")
    covered_steps = (total_steps // chunk_size) * chunk_size

    def one(carry, step_id):
        return step(carry, step_id), None

    if checkpoint_step:
        one = jax.checkpoint(one, prevent_cse=True)

    @jax.checkpoint
    def chunk(carry, first_step):
        return jax.lax.scan(
            one,
            carry,
            first_step + jnp.arange(chunk_size, dtype=jnp.int32),
        )

    result = initial
    if covered_steps:
        result, _ = jax.lax.scan(
            chunk,
            result,
            jnp.arange(0, covered_steps, chunk_size, dtype=jnp.int32),
        )
    if covered_steps < total_steps:
        result, _ = jax.lax.scan(
            one,
            result,
            jnp.arange(covered_steps, total_steps, dtype=jnp.int32),
        )
    return result


def _three_level_rematerialized_scan(
    step,
    initial,
    n_steps,
    *,
    inner_steps,
    chunks_per_block,
):
    """Run three nested checkpoint scans with the supplied block sizes."""
    total_steps = int(n_steps)
    inner_size = int(inner_steps)
    chunk_count = int(chunks_per_block)
    if total_steps <= 0 or inner_size <= 0 or chunk_count <= 0:
        raise ValueError("rematerialization sizes must be positive")
    block_size = inner_size * chunk_count
    block_steps = (total_steps // block_size) * block_size
    remaining = total_steps - block_steps
    chunk_steps = (remaining // inner_size) * inner_size

    def one(carry, step_id):
        return step(carry, step_id), None

    one = jax.checkpoint(one, prevent_cse=True)

    @jax.checkpoint
    def inner_chunk(carry, first_step):
        return jax.lax.scan(
            one,
            carry,
            first_step + jnp.arange(inner_size, dtype=jnp.int32),
            unroll=1,
        )

    @jax.checkpoint
    def block(carry, first_step):
        return jax.lax.scan(
            inner_chunk,
            carry,
            first_step
            + jnp.arange(0, block_size, inner_size, dtype=jnp.int32),
        )

    result = initial
    if block_steps:
        result, _ = jax.lax.scan(
            block,
            result,
            jnp.arange(0, block_steps, block_size, dtype=jnp.int32),
        )
    if chunk_steps:
        result, _ = jax.lax.scan(
            inner_chunk,
            result,
            jnp.arange(
                block_steps,
                block_steps + chunk_steps,
                inner_size,
                dtype=jnp.int32,
            ),
        )
    if block_steps + chunk_steps < total_steps:
        result, _ = jax.lax.scan(
            one,
            result,
            jnp.arange(
                block_steps + chunk_steps, total_steps, dtype=jnp.int32
            ),
        )
    return result


def _guard_tau_anchor(g0_K, g1_K):
    denominator = g1_K - g0_K
    safe_denominator = jnp.where(
        jnp.abs(denominator) > jnp.asarray(1.0e-12, dtype=denominator.dtype),
        denominator,
        jnp.asarray(1.0, dtype=denominator.dtype),
    )
    return jax.lax.stop_gradient(
        jnp.clip(-g0_K / safe_denominator, 0.0, 1.0)
    )


def _diagnostic_timing_tau(tau, event_id, timing_offsets):
    """Keep the selected event primal and expose only its timing offset."""
    return jax.lax.stop_gradient(tau) + timing_offsets[event_id]


def make_hard_v2_backward_forward(
    problem,
    *,
    n_steps,
    capacity,
    backward_kind,
    q_occ_max=0.1,
    remat_chunk_steps=236,
    remat_mode="two_level",
    remat_inner_steps=32,
    remat_chunks_per_block=16,
    pf_integrator="baseline",
    fixed_pf_parameters=None,
    timing_diagnostic=False,
    stop_pf_temperature_gradient=False,
    triangular_delta=None,
    observe_step=None,
    integrator_factory=None,
    crossing_fraction=None,
    skip_empty_steps=True,
):
    """Build the exact hard primal with the selected fire sensitivity.

    Exact event time remains on the ordinary AD path. Only the scalar fire
    amplitude changes backward rule between the variants.
    """
    shape = tuple(int(value) for value in problem["shape_zyx"])
    initial_eta = jnp.asarray(problem["initial_eta"])
    if int(prod(shape)) != int(initial_eta.shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    n_steps = int(n_steps)
    capacity = int(capacity)
    accepted = int(problem["bank"].accepted_count)
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if capacity <= 0 or capacity > accepted:
        raise ValueError("capacity must lie in [1, accepted candidates]")
    if pf_integrator not in ("baseline", "custom_vjp"):
        raise ValueError("pf_integrator must be 'baseline' or 'custom_vjp'")
    if remat_mode not in ("one_level", "two_level", "three_level"):
        raise ValueError(
            "remat_mode must be 'one_level', 'two_level', or 'three_level'"
        )
    if int(remat_inner_steps) <= 0 or int(remat_chunks_per_block) <= 0:
        raise ValueError("three-level rematerialization sizes must be positive")
    if pf_integrator == "custom_vjp" and fixed_pf_parameters is None:
        raise ValueError("custom_vjp requires fixed_pf_parameters")
    timing_diagnostic = bool(timing_diagnostic)
    stop_pf_temperature_gradient = bool(stop_pf_temperature_gradient)
    triangular_joint = backward_kind == "triangular_joint"
    if triangular_joint:
        if triangular_delta is None or float(triangular_delta) <= 0.0:
            raise ValueError("triangular_delta must be positive")
        triangular_delta = float(triangular_delta)
    if backward_kind == "st":
        fire_amplitude = hard_fire_st_amplitude
    elif backward_kind == "local_fd":
        fire_amplitude = lambda x, resolved, q_max: (
            hard_fire_local_fd_amplitude(
                x,
                resolved,
                q_max,
                jnp.asarray(LOCAL_FD_EPS, dtype=x.dtype),
            )
        )
    elif backward_kind == "time_only":
        fire_amplitude = hard_fire_time_only_amplitude
    elif triangular_joint:
        fire_amplitude = hard_fire_time_only_amplitude
    else:
        raise ValueError(
            "backward_kind must be 'st', 'local_fd', 'time_only', or "
            "'triangular_joint'"
        )

    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate = (
        make_fractional_subcycled_ac_integrator(
            problem["config"], problem["sphere_config"]
        )
        if pf_integrator == "baseline"
        else make_fractional_subcycled_ac_custom_vjp_integrator(
            problem["config"],
            problem["sphere_config"],
            fixed_pf_parameters,
        )
    )
    if integrator_factory is not None:
        integrate = integrator_factory(problem["config"], problem["sphere_config"], fixed_pf_parameters)
    crossing_fraction = exact_crossing_fraction if crossing_fraction is None else crossing_fraction
    temperature = problem["temperature_for_process"]
    site_indices = stencil.site_linear_indices[:accepted]
    event_ids = jnp.arange(accepted, dtype=jnp.int32)
    liquidus = jnp.asarray(
        problem["config"].nucleation.liquidus_temperature,
        dtype=initial_eta.dtype,
    )
    melting = jnp.asarray(
        problem["config"].material.melting_temperature,
        dtype=initial_eta.dtype,
    )
    q_occ = jnp.asarray(q_occ_max, dtype=initial_eta.dtype)
    ac_substeps = int(problem["sphere_config"].ac_substeps)
    thermal_guard = jnp.asarray(1.0, dtype=initial_eta.dtype)

    def forward(process, parameters, timing_offsets=None):
        if timing_diagnostic:
            timing_offsets = jnp.asarray(
                timing_offsets, dtype=initial_eta.dtype
            )
            if timing_offsets.shape != (accepted,):
                raise ValueError(
                    "timing_offsets must match the accepted candidate count"
                )
        elif timing_offsets is not None:
            raise ValueError(
                "timing_offsets require timing_diagnostic=True"
            )
        critical = truncated_gaussian_undercooling(
            stencil.threshold_uniform[:accepted],
            parameters.mean_undercooling_K,
            parameters.std_undercooling_K,
        )
        initial_temperature = jnp.asarray(
            jnp.reshape(temperature(0, process), (-1,)),
            dtype=initial_eta.dtype,
        )
        state = initialize_hard_state(
            initial_temperature[site_indices], liquidus
        )
        carry = (
            initial_eta,
            initial_temperature,
            state,
            jnp.zeros((accepted,), dtype=bool),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def one_step(value, step_id):
            (
                eta,
                temperature_previous,
                hard_state,
                blocked,
                exact_opportunity_count,
                guard_only_opportunity_count,
                overflow_count,
                invalid_time_count,
                ordering_error_count,
                maximum_opportunities,
            ) = value
            temperature_next = jnp.asarray(
                jnp.reshape(temperature(step_id + 1, process), (-1,)),
                dtype=initial_eta.dtype,
            )
            pf_temperature_previous = (
                jax.lax.stop_gradient(temperature_previous)
                if stop_pf_temperature_gradient
                else temperature_previous
            )
            pf_temperature_next = (
                jax.lax.stop_gradient(temperature_next)
                if stop_pf_temperature_gradient
                else temperature_next
            )
            previous_site = temperature_previous[site_indices]
            next_site = temperature_next[site_indices]
            melt_peak = jnp.maximum(
                hard_state.melt_peak_margin_K,
                next_site - liquidus,
            )
            hard_state = HardNucleationState(
                melt_peak_margin_K=melt_peak,
                resolved=hard_state.resolved,
                fired=hard_state.fired,
            )
            g0_K = melting - previous_site - critical
            g1_K = melting - next_site - critical
            crossing = exact_crossing(g0_K, g1_K)
            near_crossing = (
                (g0_K < thermal_guard)
                & (g1_K >= -thermal_guard)
                & ((g1_K - g0_K) > -2.0 * thermal_guard)
            )
            potential = (
                (~hard_state.resolved)
                & stencil.site_valid[:accepted]
                & near_crossing
                & (melt_peak >= -thermal_guard)
            )
            exact_opportunity = potential & crossing
            guard_only_opportunity = potential & (~crossing)
            count = jnp.sum(potential, dtype=jnp.int32)
            exact_count = jnp.sum(exact_opportunity, dtype=jnp.int32)
            guard_count = jnp.sum(guard_only_opportunity, dtype=jnp.int32)

            safe_g1 = jnp.where(crossing, g1_K, g0_K + 1.0)
            exact_tau = crossing_fraction(g0_K, safe_g1)
            guard_tau = jax.vmap(_guard_tau_anchor)(g0_K, g1_K)
            tau_anchor = jnp.where(crossing, exact_tau, guard_tau)
            sortable_tau = jnp.where(
                potential,
                tau_anchor,
                jnp.asarray(2.0, dtype=initial_eta.dtype),
            )
            _, sorted_tau, sorted_ids = jax.lax.sort(
                (
                    (~potential).astype(jnp.int32),
                    sortable_tau,
                    event_ids,
                ),
                num_keys=3,
                is_stable=True,
            )
            leading_tau = sorted_tau[:capacity]
            leading_ids = sorted_ids[:capacity]
            leading_valid = jnp.arange(capacity, dtype=jnp.int32) < count
            invalid_time = leading_valid & (
                (~jnp.isfinite(leading_tau))
                | (leading_tau < 0.0)
                | (leading_tau > 1.0)
            )
            pair_valid = leading_valid[1:] & leading_valid[:-1]
            pair_out_of_order = pair_valid & (
                (leading_tau[1:] < leading_tau[:-1])
                | (
                    (leading_tau[1:] == leading_tau[:-1])
                    & (leading_ids[1:] < leading_ids[:-1])
                )
            )

            def event_body(slot, event_value):
                event_eta, fraction_start, event_state, event_blocked = event_value
                event_id = leading_ids[slot]
                tau = leading_tau[slot]
                if timing_diagnostic:
                    tau = _diagnostic_timing_tau(
                        tau, event_id, timing_offsets
                    )

                def process_event(current):
                    current_eta, current_fraction, current_state, current_blocked = (
                        current
                    )
                    substeps = jnp.asarray(ac_substeps, dtype=current_eta.dtype)
                    base_fraction = jnp.floor(tau * substeps) / substeps
                    base_fraction = jnp.clip(base_fraction, 0.0, 1.0)
                    committed_fraction = jnp.maximum(
                        current_fraction, base_fraction
                    )
                    committed_eta = integrate(
                        current_eta,
                        pf_temperature_previous,
                        pf_temperature_next,
                        parameters,
                        current_fraction,
                        committed_fraction,
                    )
                    probe_eta = integrate(
                        committed_eta,
                        pf_temperature_previous,
                        pf_temperature_next,
                        parameters,
                        committed_fraction,
                        tau,
                    )
                    q_support = full_support_q(probe_eta, event_id, stencil)
                    prior_resolved = current_state.resolved[event_id]
                    local_input = jnp.stack(
                        (
                            current_state.melt_peak_margin_K[event_id],
                            g0_K[event_id],
                            g1_K[event_id],
                            q_support,
                        )
                    )
                    resolve = should_resolve_raw(
                        current_state.melt_peak_margin_K[event_id],
                        g0_K[event_id],
                        g1_K[event_id],
                        already_resolved=prior_resolved,
                    )
                    if triangular_joint:
                        amplitude = hard_fire_triangular_joint_amplitude(
                            (q_support < q_occ).astype(initial_eta.dtype),
                            q_occ - q_support,
                            jnp.asarray(
                                triangular_delta, dtype=initial_eta.dtype
                            ),
                            resolve,
                        )
                    else:
                        amplitude = fire_amplitude(
                            local_input, prior_resolved, q_occ
                        )
                    fire = amplitude > 0.5
                    hypothetical_eta = implant_nucleus(
                        probe_eta, event_id, stencil, problem["sphere_config"].insertion_alpha
                    )
                    next_eta, next_fraction = embed_hypothetical_event(
                        committed_eta,
                        hypothetical_eta,
                        committed_fraction,
                        tau,
                        amplitude,
                    )
                    next_state = HardNucleationState(
                        melt_peak_margin_K=current_state.melt_peak_margin_K,
                        resolved=current_state.resolved.at[event_id].set(
                            prior_resolved | resolve
                        ),
                        fired=current_state.fired.at[event_id].set(
                            current_state.fired[event_id] | fire
                        ),
                    )
                    next_blocked = current_blocked.at[event_id].set(
                        current_blocked[event_id] | (resolve & (~fire))
                    )
                    return next_eta, next_fraction, next_state, next_blocked

                return jax.lax.cond(
                    leading_valid[slot],
                    process_event,
                    lambda current: current,
                    event_value,
                )

            event_initial = (
                eta,
                jnp.asarray(0.0, dtype=initial_eta.dtype),
                hard_state,
                blocked,
            )
            # Empty steps have no active event slot; bypass the loop and its transpose.
            if skip_empty_steps:
                event_result = jax.lax.cond(
                    count > 0,
                    lambda values: jax.lax.fori_loop(0, capacity, event_body, values),
                    lambda values: values,
                    event_initial,
                )
            else:
                event_result = jax.lax.fori_loop(0, capacity, event_body, event_initial)
            eta_events, last_fraction, state_events, blocked_events = event_result
            eta_next = integrate(
                eta_events,
                pf_temperature_previous,
                pf_temperature_next,
                parameters,
                last_fraction,
                jnp.asarray(1.0, dtype=initial_eta.dtype),
            )
            return (
                eta_next,
                temperature_next,
                state_events,
                blocked_events,
                exact_opportunity_count + exact_count,
                guard_only_opportunity_count + guard_count,
                overflow_count + (count > capacity).astype(jnp.int32),
                invalid_time_count + jnp.sum(invalid_time, dtype=jnp.int32),
                ordering_error_count
                + jnp.any(pair_out_of_order).astype(jnp.int32),
                jnp.maximum(maximum_opportunities, count),
            )

        with jax.named_scope("pf_checkpoint_scan"):
            if observe_step is not None:
                # Read-only diagnostics of the same primal, without retaining full states.
                def observed_step(value, step_id):
                    updated = one_step(value, step_id)
                    return updated, observe_step(updated[0], updated[2])
                final, observations = jax.lax.scan(
                    observed_step, carry, jnp.arange(n_steps, dtype=jnp.int32))
            elif remat_mode == "three_level":
                final = _three_level_rematerialized_scan(
                    one_step,
                    carry,
                    n_steps,
                    inner_steps=remat_inner_steps,
                    chunks_per_block=remat_chunks_per_block,
                )
            else:
                final = _rematerialized_scan(
                    one_step,
                    carry,
                    n_steps,
                    remat_chunk_steps,
                    checkpoint_step=(remat_mode == "two_level"),
                )
        (
            final_eta,
            final_temperature,
            final_state,
            blocked,
            exact_opportunity_count,
            guard_only_opportunity_count,
            overflow_count,
            invalid_time_count,
            ordering_error_count,
            maximum_opportunities,
        ) = final
        return {
            **({"observations": observations} if observe_step is not None else {}),
            "eta": final_eta,
            "temperature": final_temperature,
            "state": final_state,
            "blocked": blocked,
            "exact_opportunity_count": exact_opportunity_count,
            "guard_only_opportunity_count": guard_only_opportunity_count,
            "overflow_count": overflow_count,
            "invalid_time_count": invalid_time_count,
            "ordering_error_count": ordering_error_count,
            "maximum_opportunities": maximum_opportunities,
            "finite": (
                jnp.all(jnp.isfinite(final_eta))
                & jnp.all(jnp.isfinite(final_temperature))
                & jnp.all(jnp.isfinite(final_state.melt_peak_margin_K))
            ),
        }

    return forward
