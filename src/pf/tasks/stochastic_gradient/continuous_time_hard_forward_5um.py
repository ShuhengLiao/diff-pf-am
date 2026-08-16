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


def make_continuous_hard_forward(problem, target, scales, capacity):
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
            ) = value
            tnext = jnp.reshape(temperature(step_id + 1, process), (-1,))
            prev_site = tprev[site_indices]
            next_site = tnext[site_indices]
            g0 = melting - prev_site - critical
            g1 = melting - next_site - critical
            crossing = (next_site < prev_site) & (g0 < 0.0) & (g1 >= 0.0) & (~hard.fired[:accepted]) & (~hard.captured[:accepted])
            count = jnp.sum(crossing, dtype=jnp.int32)
            denominator = g1 - g0
            safe_denominator = jnp.where(crossing, denominator, 1.0)
            crossing_fraction = -g0 / safe_denominator
            fraction = jnp.where(crossing, crossing_fraction, 2.0)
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
                field, start, hard_value, written_value = event_value
                event_id = sorted_ids[slot]
                end = sorted_fraction[slot]
                valid_event = slot < count

                def process_event(state):
                    current_eta, current_start, current_hard, current_written = state
                    eta_event = integrate(current_eta, tprev, tnext, parameters, current_start, end)
                    q_site = jnp.sum(eta_event[site_indices[event_id]] ** 2)
                    armed = current_hard.armed[event_id]
                    available = armed & (~current_hard.fired[event_id]) & (~current_hard.captured[event_id])
                    fires = available & (q_site < sphere.q_nucleation_max)
                    captures = available & (~fires) & (q_site >= sphere.q_capture_min)
                    next_hard = CompactSphereHardState(
                        armed=current_hard.armed,
                        fired=current_hard.fired.at[event_id].set(current_hard.fired[event_id] | fires),
                        captured=current_hard.captured.at[event_id].set(current_hard.captured[event_id] | captures),
                    )

                    def implant(state2):
                        eta_before, writes_before = state2
                        eta_after, write_any = _implant_one(eta_before, event_id, stencil, sphere)
                        return eta_after, writes_before.at[event_id].set(write_any)

                    eta_after, written_after = jax.lax.cond(fires, implant, lambda x: x, (eta_event, current_written))
                    return eta_after, end, next_hard, written_after

                return jax.lax.cond(valid_event, process_event, lambda x: x, event_value)

            eta_events, last, hard_events, written_events = jax.lax.fori_loop(0, capacity, event_body, (eta, jnp.asarray(0.0, initial_eta.dtype), hard, written))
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
        ) = final
        eta_xz = xz_center_slice(eta, shape)
        result = {"process": process, "eta_xz": eta_xz, "melt_mask_soft_xz": melt_soft_mask(maximum_xz), "overflow_loss": overflow_relu_loss(maximum_boundary)}
        loss = _make_loss_snapshot(result, target, scales)["L_ref"]
        aux = (
            process,
            hard.fired[:accepted],
            written[:accepted],
            overflow,
            max_cross,
            invalid_times,
            ordering_errors,
        )
        return loss, aux

    return forward
