"""Continuous-time orchestration for the simplified hard V2 forward."""
from math import prod

import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_fractional_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.hard_v2.event import (
    advance_continuous_event,
    exact_crossing,
    exact_crossing_fraction,
)
from src.pf.gaussian_nucleation.hard_v2.state import (
    HardNucleationState,
    initialize_hard_state,
)


def _validated_shape(problem):
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    return shape


def make_crossing_capacity_preflight(problem, *, n_steps):
    """Return a thermal-only function computing maximum exact crossings/step."""
    _validated_shape(problem)
    accepted = int(problem["bank"].accepted_count)
    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    site_indices = stencil.site_linear_indices[:accepted]
    temperature = problem["temperature_for_process"]
    melting = jnp.asarray(
        problem["config"].material.melting_temperature,
        dtype=jnp.asarray(problem["initial_eta"]).dtype,
    )

    def preflight(process, parameters):
        critical = truncated_gaussian_undercooling(
            stencil.threshold_uniform[:accepted],
            parameters.mean_undercooling_K,
            parameters.std_undercooling_K,
        )
        previous = jnp.reshape(temperature(0, process), (-1,))[site_indices]

        def one_step(carry, step_id):
            prior, maximum = carry
            current = jnp.reshape(
                temperature(step_id + 1, process), (-1,)
            )[site_indices]
            g0_K = melting - prior - critical
            g1_K = melting - current - critical
            count = jnp.sum(exact_crossing(g0_K, g1_K), dtype=jnp.int32)
            return (current, jnp.maximum(maximum, count)), None

        (_, maximum), _ = jax.lax.scan(
            one_step,
            (previous, jnp.asarray(0, dtype=jnp.int32)),
            jnp.arange(int(n_steps), dtype=jnp.int32),
        )
        return maximum

    return preflight


def make_hard_v2_forward(
    problem,
    *,
    n_steps,
    capacity,
    q_occ_max=0.1,
):
    """Build a hard 0/1 continuous nucleation forward without an objective."""
    _validated_shape(problem)
    n_steps = int(n_steps)
    capacity = int(capacity)
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    accepted = int(problem["bank"].accepted_count)
    if capacity <= 0 or capacity > accepted:
        raise ValueError("capacity must lie in [1, accepted candidates]")
    q_occ_max = float(q_occ_max)
    if not 0.0 < q_occ_max <= 1.0:
        raise ValueError("q_occ_max must lie in (0, 1]")

    stencil = build_compact_sphere_stencil(
        problem["config"], problem["bank"], problem["sphere_config"]
    )
    integrate = make_fractional_subcycled_ac_integrator(
        problem["config"], problem["sphere_config"]
    )
    initial_eta = jnp.asarray(problem["initial_eta"])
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

    def forward(process, parameters):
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
        false = jnp.zeros((accepted,), dtype=bool)
        event_step = jnp.full((accepted,), -1, dtype=jnp.int32)
        event_fraction = jnp.full(
            (accepted,), jnp.nan, dtype=initial_eta.dtype
        )
        event_q_support = jnp.full(
            (accepted,), jnp.nan, dtype=initial_eta.dtype
        )
        carry = (
            initial_eta,
            initial_temperature,
            jnp.asarray(initial_temperature, dtype=initial_eta.dtype),
            state,
            false,
            event_step,
            event_fraction,
            event_q_support,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def one_step(value, step_id):
            (
                eta,
                temperature_previous,
                maximum_temperature,
                hard_state,
                blocked,
                resolution_step,
                resolution_fraction,
                resolution_q_support,
                overflow_count,
                invalid_time_count,
                ordering_error_count,
                maximum_crossings,
            ) = value
            temperature_next = jnp.asarray(
                jnp.reshape(temperature(step_id + 1, process), (-1,)),
                dtype=initial_eta.dtype,
            )
            previous_site = temperature_previous[site_indices]
            next_site = temperature_next[site_indices]
            melt_peak = jnp.maximum(
                hard_state.melt_peak_margin_K,
                jnp.asarray(next_site, dtype=initial_eta.dtype) - liquidus,
            )
            hard_state = HardNucleationState(
                melt_peak_margin_K=melt_peak,
                resolved=hard_state.resolved,
                fired=hard_state.fired,
            )
            g0_K = melting - previous_site - critical
            g1_K = melting - next_site - critical
            crossing = (
                exact_crossing(g0_K, g1_K)
                & (~hard_state.resolved)
                & stencil.site_valid[:accepted]
            )
            count = jnp.sum(crossing, dtype=jnp.int32)
            safe_g1 = jnp.where(crossing, g1_K, g0_K + 1.0)
            fraction = jnp.where(
                crossing,
                exact_crossing_fraction(g0_K, safe_g1),
                jnp.asarray(2.0, dtype=initial_eta.dtype),
            )
            _, sorted_fraction, sorted_ids = jax.lax.sort(
                (
                    (~crossing).astype(jnp.int32),
                    fraction,
                    event_ids,
                ),
                num_keys=3,
                is_stable=True,
            )
            leading_fraction = sorted_fraction[:capacity]
            leading_ids = sorted_ids[:capacity]
            leading_valid = jnp.arange(capacity, dtype=jnp.int32) < count
            invalid_time = leading_valid & (
                (~jnp.isfinite(leading_fraction))
                | (leading_fraction < 0.0)
                | (leading_fraction > 1.0)
            )
            pair_valid = leading_valid[1:] & leading_valid[:-1]
            pair_out_of_order = pair_valid & (
                (leading_fraction[1:] < leading_fraction[:-1])
                | (
                    (leading_fraction[1:] == leading_fraction[:-1])
                    & (leading_ids[1:] < leading_ids[:-1])
                )
            )

            def event_body(slot, event_value):
                (
                    event_eta,
                    fraction_start,
                    event_state,
                    event_blocked,
                    event_resolution_step,
                    event_resolution_fraction,
                    event_resolution_q,
                ) = event_value
                event_id = leading_ids[slot]
                tau = leading_fraction[slot]

                def process_event(current):
                    (
                        current_eta,
                        current_fraction,
                        current_state,
                        current_blocked,
                        current_resolution_step,
                        current_resolution_fraction,
                        current_resolution_q,
                    ) = current
                    (
                        next_eta,
                        next_fraction,
                        next_state,
                        next_blocked,
                        resolved_now,
                        _,
                        q_support,
                    ) = advance_continuous_event(
                        current_eta,
                        current_fraction,
                        current_state,
                        current_blocked,
                        event_id,
                        tau,
                        g0_K[event_id],
                        g1_K[event_id],
                        temperature_previous,
                        temperature_next,
                        integrate,
                        parameters,
                        stencil,
                        q_occ_max=q_occ,
                        ac_substeps=ac_substeps,
                        insertion_alpha=problem["sphere_config"].insertion_alpha,
                    )
                    next_resolution_step = current_resolution_step.at[
                        event_id
                    ].set(
                        jnp.where(
                            resolved_now,
                            step_id,
                            current_resolution_step[event_id],
                        )
                    )
                    next_resolution_fraction = current_resolution_fraction.at[
                        event_id
                    ].set(
                        jnp.where(
                            resolved_now,
                            tau,
                            current_resolution_fraction[event_id],
                        )
                    )
                    next_resolution_q = current_resolution_q.at[event_id].set(
                        jnp.where(
                            resolved_now,
                            q_support,
                            current_resolution_q[event_id],
                        )
                    )
                    return (
                        next_eta,
                        next_fraction,
                        next_state,
                        next_blocked,
                        next_resolution_step,
                        next_resolution_fraction,
                        next_resolution_q,
                    )

                return jax.lax.cond(
                    leading_valid[slot],
                    process_event,
                    lambda current: current,
                    event_value,
                )

            (
                eta_events,
                last_fraction,
                state_events,
                blocked_events,
                resolution_step_events,
                resolution_fraction_events,
                resolution_q_events,
            ) = jax.lax.fori_loop(
                0,
                capacity,
                event_body,
                (
                    eta,
                    jnp.asarray(0.0, dtype=initial_eta.dtype),
                    hard_state,
                    blocked,
                    resolution_step,
                    resolution_fraction,
                    resolution_q_support,
                ),
            )
            eta_next = integrate(
                eta_events,
                temperature_previous,
                temperature_next,
                parameters,
                last_fraction,
                jnp.asarray(1.0, dtype=initial_eta.dtype),
            )
            return (
                eta_next,
                temperature_next,
                jnp.maximum(
                    maximum_temperature,
                    jnp.asarray(temperature_next, dtype=initial_eta.dtype),
                ),
                state_events,
                blocked_events,
                resolution_step_events,
                resolution_fraction_events,
                resolution_q_events,
                overflow_count + (count > capacity).astype(jnp.int32),
                invalid_time_count + jnp.sum(invalid_time, dtype=jnp.int32),
                ordering_error_count
                + jnp.any(pair_out_of_order).astype(jnp.int32),
                jnp.maximum(maximum_crossings, count),
            ), None

        final, _ = jax.lax.scan(
            one_step,
            carry,
            jnp.arange(n_steps, dtype=jnp.int32),
        )
        (
            final_eta,
            final_temperature,
            maximum_temperature,
            final_state,
            blocked,
            resolution_step,
            resolution_fraction,
            resolution_q_support,
            overflow_count,
            invalid_time_count,
            ordering_error_count,
            maximum_crossings,
        ) = final
        return {
            "eta": final_eta,
            "temperature": final_temperature,
            "maximum_temperature": maximum_temperature,
            "state": final_state,
            "blocked": blocked,
            "resolution_step": resolution_step,
            "resolution_fraction": resolution_fraction,
            "resolution_q_support": resolution_q_support,
            "overflow_count": overflow_count,
            "invalid_time_count": invalid_time_count,
            "ordering_error_count": ordering_error_count,
            "maximum_crossings": maximum_crossings,
            "finite": (
                jnp.all(jnp.isfinite(final_eta))
                & jnp.all(jnp.isfinite(final_temperature))
                & jnp.all(jnp.isfinite(maximum_temperature))
                & jnp.all(jnp.isfinite(final_state.melt_peak_margin_K))
            ),
        }

    return forward
