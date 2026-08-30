"""Exact-primal backward rules for the scalar hard-V2 fire decision."""

import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.hard_v2.event import hard_fire_raw


LOCAL_FD_EPS = jnp.asarray((1.0, 1.0, 1.0, 0.01), dtype=jnp.float32)


def hard_fire_from_local_input(x, already_resolved, q_occ_max):
    """Evaluate the Stage-1 hard rule on ``[melt_peak, g0, g1, q]``."""
    values = jnp.asarray(x)
    if values.shape != (4,):
        raise ValueError("local hard-fire input must have shape (4,)")
    return hard_fire_raw(
        values[0],
        values[1],
        values[2],
        values[3],
        already_resolved=already_resolved,
        q_occ_max=q_occ_max,
    )


def hard_fire_time_only_amplitude(x, already_resolved, q_occ_max):
    """Return the exact hard primal with no fire-decision derivative."""
    return jax.lax.stop_gradient(
        hard_fire_from_local_input(x, already_resolved, q_occ_max)
    )


@jax.custom_vjp
def hard_fire_triangular_amplitude(
    hard_value, margin, delta, fire_probe, eligible
):
    """Return an eligible exact hard value with a triangular margin VJP."""
    hard = jnp.asarray(hard_value)
    eligibility = jax.lax.stop_gradient(
        jnp.asarray(eligible, dtype=hard.dtype)
    )
    return eligibility * (
        hard + jnp.asarray(fire_probe, dtype=hard.dtype)
    )


def _hard_fire_triangular_fwd(
    hard_value, margin, delta, fire_probe, eligible
):
    hard = jnp.asarray(hard_value)
    eligibility = jax.lax.stop_gradient(
        jnp.asarray(eligible, dtype=hard.dtype)
    )
    probe = jnp.asarray(fire_probe, dtype=hard.dtype)
    return eligibility * (hard + probe), (
        margin,
        delta,
        probe,
        eligibility.astype(bool),
    )


def _hard_fire_triangular_bwd(residual, fire_bar):
    margin, delta, fire_probe, eligible = residual
    margin = jnp.asarray(margin)
    delta = jnp.asarray(delta, dtype=margin.dtype)
    active = (
        eligible
        & jnp.isfinite(margin)
        & (jnp.abs(margin) < delta)
    )

    def active_branch(_):
        psi = (
            jnp.asarray(1.0, dtype=margin.dtype)
            - jnp.abs(margin) / delta
        )
        return fire_bar * psi, jnp.asarray(fire_bar, dtype=fire_probe.dtype)

    def inactive_branch(_):
        return jnp.zeros_like(margin), jnp.zeros_like(fire_probe)

    margin_bar, fire_probe_bar = jax.lax.cond(
        active,
        active_branch,
        inactive_branch,
        operand=None,
    )
    return None, margin_bar, None, fire_probe_bar, None


hard_fire_triangular_amplitude.defvjp(
    _hard_fire_triangular_fwd,
    _hard_fire_triangular_bwd,
)


def hard_fire_triangular_joint_amplitude(
    hard_value, margin, delta, eligible
):
    """Apply the local triangular ST only to an eligible hard-fire decision."""
    hard = jnp.asarray(hard_value)
    return hard_fire_triangular_amplitude(
        hard,
        margin,
        delta,
        jnp.asarray(0.0, dtype=hard.dtype),
        eligible,
    )


def soft_fire_amplitude(x, already_resolved, q_occ_max):
    """Return the single fixed smooth-min ST backward amplitude."""
    values = jnp.asarray(x)
    q_max = jnp.asarray(q_occ_max, dtype=values.dtype)
    margins = jnp.stack(
        (
            values[0],
            -values[1],
            values[2],
            (q_max - values[3]) / jnp.asarray(0.01, dtype=values.dtype),
        )
    )
    smooth_min = -jax.scipy.special.logsumexp(-margins)
    amplitude = jax.nn.sigmoid(smooth_min)
    return jnp.where(
        jnp.asarray(already_resolved, dtype=bool),
        jnp.asarray(0.0, dtype=values.dtype),
        amplitude,
    )


@jax.custom_jvp
def hard_fire_st_amplitude(x, already_resolved, q_occ_max):
    """Return the exact hard primal with the fixed smooth-min ST tangent."""
    return hard_fire_from_local_input(x, already_resolved, q_occ_max)


@hard_fire_st_amplitude.defjvp
def _hard_fire_st_amplitude_jvp(primals, tangents):
    x, already_resolved, q_occ_max = primals
    x_dot, _, q_occ_max_dot = tangents
    hard = hard_fire_from_local_input(x, already_resolved, q_occ_max)

    def soft(values, q_max):
        return soft_fire_amplitude(values, already_resolved, q_max)

    _, soft_dot = jax.jvp(
        soft,
        (x, q_occ_max),
        (x_dot, q_occ_max_dot),
    )
    return hard, soft_dot


@jax.custom_vjp
def hard_fire_local_fd_amplitude(
    x,
    already_resolved,
    q_occ_max,
    fd_eps,
):
    """Return the exact hard primal with a four-coordinate local-FD VJP."""
    return hard_fire_from_local_input(x, already_resolved, q_occ_max)


def _hard_fire_local_fd_fwd(x, already_resolved, q_occ_max, fd_eps):
    fire = hard_fire_from_local_input(x, already_resolved, q_occ_max)
    return fire, (x, already_resolved, q_occ_max, fd_eps)


def _hard_fire_local_fd_bwd(residual, fire_bar):
    x, already_resolved, q_occ_max, fd_eps = residual
    values = jnp.asarray(x)
    epsilon = jnp.asarray(fd_eps, dtype=values.dtype)
    if values.shape != (4,) or epsilon.shape != (4,):
        raise ValueError("local-FD x and epsilon must both have shape (4,)")
    perturbations = jnp.eye(4, dtype=values.dtype) * epsilon[None, :]
    fire_plus = jax.vmap(
        lambda perturbed: hard_fire_from_local_input(
            perturbed, already_resolved, q_occ_max
        )
    )(values[None, :] + perturbations)
    fire_minus = jax.vmap(
        lambda perturbed: hard_fire_from_local_input(
            perturbed, already_resolved, q_occ_max
        )
    )(values[None, :] - perturbations)
    secant = (fire_plus - fire_minus) / (2.0 * epsilon)
    return fire_bar * secant, None, None, None


hard_fire_local_fd_amplitude.defvjp(
    _hard_fire_local_fd_fwd,
    _hard_fire_local_fd_bwd,
)


def embed_hypothetical_event(
    eta_base,
    eta_hypothetical,
    fraction_base,
    tau_anchor,
    fire_amplitude,
):
    """Commit an exact 0/1 event without removing the hypothetical AD path."""
    amplitude = jnp.asarray(fire_amplitude, dtype=eta_base.dtype)
    eta_after = eta_base + amplitude * (eta_hypothetical - eta_base)
    fraction_after = fraction_base + amplitude * (
        jnp.asarray(tau_anchor, dtype=eta_base.dtype) - fraction_base
    )
    return eta_after, fraction_after
