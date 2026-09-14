"""Exact crossing, occupancy, and implantation operations for hard V2."""
import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.hard_v2.state import HardNucleationState


def exact_crossing(g0_K, g1_K):
    return (g0_K < 0.0) & (g1_K >= 0.0) & (g1_K > g0_K)


def exact_crossing_fraction(g0_K, g1_K):
    tau = -g0_K / (g1_K - g0_K)
    # GPU FP32 reciprocal multiplication can put a/a one ULP above 1.
    # A finite crossing ending at g1=0 is exactly at the step endpoint.
    # Correct only its primal rounding; retain the original timing derivative.
    endpoint = jnp.isfinite(g0_K) & (g0_K < 0.0) & (g1_K == 0.0)
    exact_endpoint = tau + jax.lax.stop_gradient(jnp.ones_like(tau) - tau)
    return jnp.where(endpoint, exact_endpoint, tau)


def _eligible(melt_peak_margin_K, g0_K, g1_K, already_resolved):
    return (
        (~jnp.asarray(already_resolved, dtype=bool))
        & (melt_peak_margin_K >= 0.0)
        & exact_crossing(g0_K, g1_K)
    )


def should_resolve_raw(
    melt_peak_margin_K,
    g0_K,
    g1_K,
    *,
    already_resolved,
):
    """Return whether this exact crossing consumes the one-shot candidate."""
    return _eligible(
        melt_peak_margin_K,
        g0_K,
        g1_K,
        already_resolved,
    )


def hard_fire_raw(
    melt_peak_margin_K,
    g0_K,
    g1_K,
    q_support,
    *,
    already_resolved,
    q_occ_max,
):
    """Return an exact numeric 0/1 scalar for the local hard event."""
    eligible = _eligible(
        melt_peak_margin_K,
        g0_K,
        g1_K,
        already_resolved,
    )
    fire = eligible & (q_support < q_occ_max)
    return fire.astype(jnp.result_type(melt_peak_margin_K, q_support))


def full_support_q(eta, event_id, stencil):
    targets = stencil.target_cell_indices[event_id]
    valid = stencil.target_valid[event_id]
    rows = eta[targets]
    q_rows = jnp.sum(rows * rows, axis=-1)
    q_rows = jnp.where(valid, q_rows, -jnp.inf)
    return jnp.max(q_rows)


def implant_nucleus(eta, event_id, stencil, insertion_alpha=1.0):
    """Blend with alpha*w; JAX differentiates this same state map in reverse."""
    targets = stencil.target_cell_indices[event_id]
    valid = stencil.target_valid[event_id]
    kernel = stencil.kernel_weights[event_id]
    orientation = stencil.orientations[event_id]

    def body(index, field):
        target = targets[index]
        weight = jnp.asarray(insertion_alpha, eta.dtype) * kernel[index]
        enabled = valid[index] & (weight > 0.0)

        def update(values):
            row = values[target]
            next_row = (1.0 - weight) * row
            next_row = next_row.at[orientation].add(weight)
            return values.at[target].set(next_row)

        return jax.lax.cond(enabled, update, lambda values: values, field)

    return jax.lax.fori_loop(0, targets.shape[0], body, eta)


def advance_continuous_event(
    eta,
    fraction_start,
    state,
    blocked,
    event_id,
    event_fraction,
    g0_K,
    g1_K,
    temperature_previous,
    temperature_next,
    integrate,
    parameters,
    stencil,
    *,
    q_occ_max,
    ac_substeps,
    insertion_alpha=1.0,
):
    """Probe one exact crossing and commit PF only when the event fires."""
    substeps = jnp.asarray(ac_substeps, dtype=eta.dtype)
    base_fraction = jnp.floor(event_fraction * substeps) / substeps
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
    probe_eta = integrate(
        committed_eta,
        temperature_previous,
        temperature_next,
        parameters,
        committed_fraction,
        event_fraction,
    )
    q_support = full_support_q(probe_eta, event_id, stencil)
    prior_resolved = state.resolved[event_id]
    resolve = should_resolve_raw(
        state.melt_peak_margin_K[event_id],
        g0_K,
        g1_K,
        already_resolved=prior_resolved,
    )
    fire_amplitude = hard_fire_raw(
        state.melt_peak_margin_K[event_id],
        g0_K,
        g1_K,
        q_support,
        already_resolved=prior_resolved,
        q_occ_max=q_occ_max,
    )
    fire = fire_amplitude > 0.5
    blocked_now = resolve & (~fire)

    eta_next, fraction_next = jax.lax.cond(
        fire,
        lambda _: (
            implant_nucleus(probe_eta, event_id, stencil, insertion_alpha),
            event_fraction,
        ),
        lambda _: (committed_eta, committed_fraction),
        operand=None,
    )
    state_next = HardNucleationState(
        melt_peak_margin_K=state.melt_peak_margin_K,
        resolved=state.resolved.at[event_id].set(prior_resolved | resolve),
        fired=state.fired.at[event_id].set(state.fired[event_id] | fire),
    )
    blocked_next = blocked.at[event_id].set(
        blocked[event_id] | blocked_now
    )
    return (
        eta_next,
        fraction_next,
        state_next,
        blocked_next,
        resolve,
        fire,
        q_support,
    )
