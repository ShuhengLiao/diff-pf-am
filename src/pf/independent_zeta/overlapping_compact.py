"""Experimental overlap-permitting compact-embryo bank and implantation."""
from math import ceil, prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import cell_volume_m3
from src.pf.gaussian_nucleation.compact_sphere.bank import (
    CompactSphereBank,
    _interior_mask,
    proposal_probability,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    validate_compact_sphere_config,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    CompactSphereStencil,
    compact_sphere_offsets,
)
from src.pf.gaussian_nucleation.config import validate_gaussian_config


NORMALIZATION_TAU = 0.01
NORMALIZATION_EPSILON = 1.0e-6


class OverlappingCompactDiagnostics(NamedTuple):
    write_hard: jax.Array
    event_weight: jax.Array
    coverage: jax.Array
    overlap_hard: jax.Array
    candidate_norm: jax.Array
    q_after: jax.Array


def build_overlap_permitting_bank(
    model_config,
    sphere_config,
    initial_orientation_indices,
    proposal_density_m3,
    seed,
    dtype=jnp.float32,
):
    """Keep every boundary-safe CRN proposal; do not hard-core filter sites."""
    validate_gaussian_config(model_config)
    validate_compact_sphere_config(sphere_config)
    cells = int(prod(int(value) for value in model_config.grid_shape))
    initial_orientation_indices = np.asarray(
        initial_orientation_indices, dtype=np.int32
    ).reshape(-1)
    if initial_orientation_indices.shape != (cells,):
        raise ValueError(
            f"initial_orientation_indices must have shape ({cells},)"
        )

    streams = np.random.SeedSequence(int(seed)).spawn(4)
    site_rng, threshold_rng, orientation_rng, priority_rng = (
        np.random.default_rng(stream) for stream in streams
    )
    site_uniform = site_rng.random(cells)
    threshold_uniform = threshold_rng.random(cells)
    raw_orientation = orientation_rng.integers(
        0,
        int(model_config.num_orientations) - 1,
        size=cells,
        dtype=np.int32,
    )
    priority = priority_rng.random(cells)
    density = float(proposal_density_m3)
    proposals = (
        site_uniform < proposal_probability(model_config, density)
    ) & _interior_mask(model_config, sphere_config)
    accepted = np.flatnonzero(proposals).astype(np.int32)
    initial = initial_orientation_indices[accepted]
    orientation = raw_orientation[accepted]
    orientation = orientation + (orientation >= initial).astype(np.int32)
    domain_volume = cells * cell_volume_m3(model_config)
    accepted_count = int(accepted.size)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(accepted),
        threshold_uniform=jnp.asarray(threshold_uniform[accepted], dtype=dtype),
        orientations=jnp.asarray(orientation),
        priority=jnp.asarray(priority[accepted], dtype=dtype),
        proposal_count=accepted_count,
        accepted_count=accepted_count,
        proposal_density_m3=density,
        reference_proposal_density_m3=density,
        effective_density_m3=(
            float(accepted_count / domain_volume) if domain_volume else 0.0
        ),
        minimum_center_spacing_um=0.0,
    )


def build_overlap_permitting_stencil(
    model_config,
    bank,
    sphere_config,
    dtype=jnp.float32,
):
    """Build the compact stencil without rejecting shared support cells."""
    validate_compact_sphere_config(sphere_config)
    shape = tuple(int(value) for value in model_config.grid_shape)
    cells = int(prod(shape))
    num_sites = int(bank.accepted_count)
    if bank.site_linear_indices.shape != (num_sites,):
        raise ValueError("bank site array does not match accepted_count")
    chunk_size = int(sphere_config.site_chunk_size)
    num_padded = int(ceil(max(num_sites, 1) / chunk_size)) * chunk_size
    offsets = compact_sphere_offsets(model_config, sphere_config)
    if not offsets:
        raise ValueError("compact sphere stencil has no supported offsets")
    num_offsets = len(offsets)

    linear = np.zeros((num_padded,), dtype=np.int32)
    uniforms = np.full((num_padded,), 0.5, dtype=np.float64)
    orientations = np.zeros((num_padded,), dtype=np.int32)
    site_valid = np.zeros((num_padded,), dtype=bool)
    targets = np.zeros((num_padded, num_offsets), dtype=np.int32)
    weights = np.zeros((num_padded, num_offsets), dtype=np.float64)
    target_valid = np.zeros((num_padded, num_offsets), dtype=bool)
    if num_sites:
        site_indices = np.asarray(bank.site_linear_indices, dtype=np.int32)
        linear[:num_sites] = site_indices
        uniforms[:num_sites] = np.asarray(bank.threshold_uniform)
        orientations[:num_sites] = np.asarray(bank.orientations)
        site_valid[:num_sites] = True
        coordinates = np.stack(np.unravel_index(site_indices, shape), axis=1)
        for offset_id, (dz, dy, dx, weight) in enumerate(offsets):
            shifted = coordinates + np.asarray((dz, dy, dx), dtype=np.int32)
            inside = np.all(
                (shifted >= 0)
                & (shifted < np.asarray(shape, dtype=np.int32)),
                axis=1,
            )
            if not np.all(inside):
                raise ValueError("accepted compact sphere crosses a domain boundary")
            targets[:num_sites, offset_id] = np.ravel_multi_index(
                shifted.T, shape
            )
            weights[:num_sites, offset_id] = weight
            target_valid[:num_sites, offset_id] = True
    return CompactSphereStencil(
        site_linear_indices=jnp.asarray(linear),
        threshold_uniform=jnp.asarray(uniforms, dtype=dtype),
        orientations=jnp.asarray(orientations),
        site_valid=jnp.asarray(site_valid),
        target_cell_indices=jnp.asarray(targets),
        kernel_weights=jnp.asarray(weights, dtype=dtype),
        target_valid=jnp.asarray(target_valid),
        num_sites=num_sites,
        num_padded_sites=num_padded,
        num_offsets=num_offsets,
        num_cells=cells,
        num_orientations=int(model_config.num_orientations),
        site_chunk_size=chunk_size,
    )


def _scatter_event_contributions(event_hard, stencil, dtype):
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
            event_hard, start, chunk_size
        ).astype(dtype)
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

        def do_scatter(values):
            contribution_value, coverage_value = values
            flat_target = (
                target * stencil.num_orientations + orientation[:, None]
            )
            additions = event[:, None] * weight * valid.astype(dtype)
            coverage_additions = event[:, None] * valid.astype(dtype)
            contribution_value = contribution_value.at[
                jnp.reshape(flat_target, (-1,))
            ].add(jnp.reshape(additions, (-1,)))
            coverage_value = coverage_value.at[
                jnp.reshape(target, (-1,))
            ].add(jnp.reshape(coverage_additions, (-1,)))
            return contribution_value, coverage_value

        return jax.lax.cond(
            jnp.any(event != 0.0),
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


def _smooth_norm_cap(contribution):
    candidate_mass = jnp.sum(contribution, axis=1)
    candidate_norm = jnp.sqrt(
        jnp.sum(contribution**2, axis=1) + NORMALIZATION_EPSILON**2
    )
    mass_denominator = 1.0 + NORMALIZATION_TAU * jax.nn.softplus(
        (candidate_mass - 1.0) / NORMALIZATION_TAU
    )
    norm_denominator = 1.0 + NORMALIZATION_TAU * jax.nn.softplus(
        (candidate_norm - 1.0) / NORMALIZATION_TAU
    )
    return (
        candidate_mass / mass_denominator,
        contribution / norm_denominator[:, None],
        candidate_norm,
    )


def apply_overlapping_compact_spheres(
    eta_ac,
    event_hard,
    stencil,
    sphere_config,
):
    """Normalize simultaneous overlap, then let eta evolve continuously."""
    contribution, coverage = _scatter_event_contributions(
        event_hard, stencil, eta_ac.dtype
    )
    capped_mass, capped_field, candidate_norm = _smooth_norm_cap(contribution)
    q_before = jnp.sum(eta_ac**2, axis=1)
    write_hard = q_before < sphere_config.q_write_max
    write_value = write_hard.astype(eta_ac.dtype)
    eta_next = (
        (1.0 - write_value * capped_mass)[:, None] * eta_ac
        + write_value[:, None] * capped_field
    )
    return eta_next, OverlappingCompactDiagnostics(
        write_hard=write_hard,
        event_weight=capped_mass,
        coverage=coverage,
        overlap_hard=coverage > 1.0,
        candidate_norm=candidate_norm,
        q_after=jnp.sum(eta_next**2, axis=1),
    )


def overlapping_nucleus_owner_seed(
    event_hard,
    stencil,
    write_hard,
    dominant_orientation,
    site_owner_ids,
):
    """Label written cells by their strongest matching nucleus contribution.

    This is diagnostic only.  It does not change the continuously mixed eta
    field.  Equal kernel weights are resolved by the smaller owner id.
    """
    event_hard = jnp.asarray(event_hard, dtype=bool)
    write_hard = jnp.asarray(write_hard, dtype=bool)
    dominant_orientation = jnp.asarray(dominant_orientation, dtype=jnp.int32)
    site_owner_ids = jnp.asarray(site_owner_ids, dtype=jnp.int32)

    def assign(_):
        target = jnp.reshape(stencil.target_cell_indices, (-1,))
        valid = jnp.reshape(stencil.target_valid, (-1,))
        weight = jnp.reshape(stencil.kernel_weights, (-1,))
        event = jnp.reshape(
            jnp.broadcast_to(
                event_hard[:, None], stencil.target_cell_indices.shape
            ),
            (-1,),
        )
        orientation = jnp.reshape(
            jnp.broadcast_to(
                stencil.orientations[:, None],
                stencil.target_cell_indices.shape,
            ),
            (-1,),
        )
        owner = jnp.reshape(
            jnp.broadcast_to(
                site_owner_ids[:, None], stencil.target_cell_indices.shape
            ),
            (-1,),
        )
        eligible = (
            valid
            & event
            & write_hard[target]
            & (orientation == dominant_orientation[target])
            & (weight > 0.0)
        )
        score = jnp.where(eligible, weight, 0.0)
        best = jnp.zeros((stencil.num_cells,), dtype=weight.dtype).at[
            target
        ].max(score)
        winner = eligible & (score == best[target]) & (best[target] > 0.0)
        sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
        candidates = jnp.where(winner, owner, sentinel)
        selected = jnp.full(
            (stencil.num_cells,), sentinel, dtype=jnp.int32
        ).at[target].min(candidates)
        return jnp.where(selected == sentinel, 0, selected)

    return jax.lax.cond(
        jnp.any(event_hard),
        assign,
        lambda _: jnp.zeros((stencil.num_cells,), dtype=jnp.int32),
        operand=None,
    )
