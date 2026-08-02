"""Separate hard and soft compact-sphere implantation operators."""
import jax
import jax.numpy as jnp

from src.pf.gaussian_nucleation.compact_sphere.state import (
    CompactSphereImplantationDiagnostics,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    compact_decreasing_gate,
)


def scatter_compact_spheres(event_amplitude, stencil, dtype):
    flat_orientation = jnp.zeros(
        (stencil.num_cells * stencil.num_orientations,), dtype=dtype
    )
    event_weight = jnp.zeros((stencil.num_cells,), dtype=dtype)
    chunk_size = stencil.site_chunk_size
    num_chunks = stencil.num_padded_sites // chunk_size

    def scatter_chunk(chunk_id, carry):
        orientation_flat, weight_dense = carry
        start = chunk_id * chunk_size
        event = jax.lax.dynamic_slice_in_dim(
            event_amplitude, start, chunk_size
        )
        target = jax.lax.dynamic_slice_in_dim(
            stencil.target_cell_indices, start, chunk_size
        )
        kernel = jax.lax.dynamic_slice_in_dim(
            stencil.kernel_weights, start, chunk_size
        )
        valid = jax.lax.dynamic_slice_in_dim(
            stencil.target_valid, start, chunk_size
        )
        orientation = jax.lax.dynamic_slice_in_dim(
            stencil.orientations, start, chunk_size
        )
        amplitude = event[:, None] * kernel * valid.astype(dtype)
        flat_target = target * stencil.num_orientations + orientation[:, None]
        orientation_flat = orientation_flat.at[jnp.ravel(flat_target)].add(
            jnp.ravel(amplitude)
        )
        weight_dense = weight_dense.at[jnp.ravel(target)].add(
            jnp.ravel(amplitude)
        )
        return orientation_flat, weight_dense

    flat_orientation, event_weight = jax.lax.fori_loop(
        0,
        num_chunks,
        scatter_chunk,
        (flat_orientation, event_weight),
    )
    return (
        jnp.reshape(
            flat_orientation,
            (stencil.num_cells, stencil.num_orientations),
        ),
        event_weight,
    )


def apply_compact_spheres(
    eta_ac,
    event_hard,
    event_soft,
    stencil,
    sphere_config,
):
    event_hard_value = event_hard.astype(eta_ac.dtype)
    oriented_hard, event_weight_hard = scatter_compact_spheres(
        event_hard_value, stencil, eta_ac.dtype
    )
    oriented_soft, event_weight_soft = scatter_compact_spheres(
        event_soft, stencil, eta_ac.dtype
    )
    q_before = jnp.sum(eta_ac**2, axis=1)
    write_hard = q_before < sphere_config.q_write_max
    write_soft = compact_decreasing_gate(
        q_before,
        sphere_config.q_write_max,
        sphere_config.q_tau,
    )
    write_hard_value = write_hard.astype(eta_ac.dtype)
    eta_hard = (
        (1.0 - write_hard_value * event_weight_hard)[:, None] * eta_ac
        + write_hard_value[:, None] * oriented_hard
    )
    eta_soft = (
        (1.0 - write_soft * event_weight_soft)[:, None] * eta_ac
        + write_soft[:, None] * oriented_soft
    )
    diagnostics = CompactSphereImplantationDiagnostics(
        write_hard=write_hard,
        write_soft=write_soft,
        event_weight=event_weight_hard,
        event_weight_soft=event_weight_soft,
        q_after=jnp.sum(eta_hard**2, axis=1),
        q_after_soft=jnp.sum(eta_soft**2, axis=1),
    )
    return eta_hard, eta_soft, diagnostics
