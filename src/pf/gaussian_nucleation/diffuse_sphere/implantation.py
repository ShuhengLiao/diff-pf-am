"""Continuous additive diffuse-sphere implantation."""
import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.common import straight_through
from src.pf.gaussian_nucleation.diffuse_sphere.state import (
    DiffuseSphereImplantationDiagnostics,
)
from src.pf.gaussian_nucleation.diffuse_sphere.threshold import (
    compact_decreasing_gate,
)


def scatter_event_contributions(
    event_amplitude,
    soft_activity,
    stencil,
    dtype,
):
    """Scatter site amplitudes into orientation fields and coverage."""
    flat_contribution = jnp.zeros(
        (stencil.num_cells * stencil.num_orientations,), dtype=dtype
    )
    coverage = jnp.zeros((stencil.num_cells,), dtype=dtype)
    chunk_size = stencil.site_chunk_size
    num_chunks = stencil.num_padded_sites // chunk_size

    def scatter_chunk(chunk_id, carry):
        contribution_flat, coverage_dense = carry
        start = chunk_id * chunk_size
        event = jax.lax.dynamic_slice_in_dim(
            event_amplitude, start, chunk_size
        )
        soft = jax.lax.dynamic_slice_in_dim(
            soft_activity, start, chunk_size
        )
        target = jax.lax.dynamic_slice_in_dim(
            stencil.target_cell_indices, start, chunk_size
        )
        weight = jax.lax.dynamic_slice_in_dim(
            stencil.kernel_weights, start, chunk_size
        )
        valid = jax.lax.dynamic_slice_in_dim(
            stencil.target_valid, start, chunk_size
        )
        orientation = jax.lax.dynamic_slice_in_dim(
            stencil.orientations, start, chunk_size
        )
        execute = jnp.any(event != 0.0) | jnp.any(soft != 0.0)

        def do_scatter(values):
            contribution_value, coverage_value = values
            flat_target = (
                target * stencil.num_orientations
                + orientation[:, None]
            )
            additions = event[:, None] * weight * valid.astype(dtype)
            coverage_additions = (
                event[:, None] * valid.astype(dtype)
            )
            contribution_value = contribution_value.at[
                jnp.reshape(flat_target, (-1,))
            ].add(jnp.reshape(additions, (-1,)))
            coverage_value = coverage_value.at[
                jnp.reshape(target, (-1,))
            ].add(jnp.reshape(coverage_additions, (-1,)))
            return contribution_value, coverage_value

        return jax.lax.cond(
            execute,
            do_scatter,
            lambda values: values,
            (contribution_flat, coverage_dense),
        )

    flat_contribution, coverage = jax.lax.fori_loop(
        0,
        num_chunks,
        scatter_chunk,
        (flat_contribution, coverage),
    )
    return jnp.reshape(
        flat_contribution,
        (stencil.num_cells, stencil.num_orientations),
    ), coverage


def smooth_norm_cap(contribution, sphere_config):
    candidate_mass = jnp.sum(contribution, axis=1)
    squared_norm = jnp.sum(contribution**2, axis=1)
    candidate_norm = jnp.sqrt(
        squared_norm + sphere_config.normalization_epsilon**2
    )
    tau = sphere_config.normalization_tau

    def denominator(value):
        return 1.0 + tau * jax.nn.softplus((value - 1.0) / tau)

    capped_mass = candidate_mass / denominator(candidate_mass)
    capped_field = contribution / denominator(candidate_norm)[:, None]
    return capped_mass, capped_field, candidate_mass, candidate_norm


def apply_diffuse_sphere(
    eta_ac,
    event_hard,
    event_soft,
    stencil,
    sphere_config,
):
    """Apply the shared continuous sphere operator with hard-forward events."""
    event_st = straight_through(
        event_hard.astype(eta_ac.dtype), event_soft
    )
    contribution, coverage = scatter_event_contributions(
        event_st,
        event_soft,
        stencil,
        eta_ac.dtype,
    )
    capped_mass, capped_field, candidate_mass, candidate_norm = (
        smooth_norm_cap(contribution, sphere_config)
    )
    q_before = jnp.sum(eta_ac**2, axis=1)
    occupancy_hard = q_before < sphere_config.q_nucleation_max
    occupancy_soft = compact_decreasing_gate(
        q_before,
        sphere_config.q_nucleation_max,
        sphere_config.q_tau,
    )
    occupancy_st = straight_through(
        occupancy_hard.astype(eta_ac.dtype), occupancy_soft
    )
    eta_next = (
        (1.0 - occupancy_st * capped_mass)[:, None] * eta_ac
        + occupancy_st[:, None] * capped_field
    )
    q_after = jnp.sum(eta_next**2, axis=1)
    diagnostics = DiffuseSphereImplantationDiagnostics(
        contribution=contribution,
        coverage=coverage,
        candidate_mass=candidate_mass,
        candidate_norm=candidate_norm,
        occupancy_hard=occupancy_hard,
        occupancy_soft=occupancy_soft,
        implantation_support_hard=(
            (candidate_mass > 0.0) & occupancy_hard
        ),
        overlap_hard=coverage > 1.0,
        q_after=q_after,
    )
    return eta_next, diagnostics
