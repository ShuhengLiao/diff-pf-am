"""Fixed common-random-number sites with static hard-core filtering."""
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import cell_volume_m3
from src.pf.gaussian_nucleation.compact_sphere.config import (
    validate_compact_sphere_config,
)
from src.pf.gaussian_nucleation.config import validate_gaussian_config


class CompactSphereBank(NamedTuple):
    site_linear_indices: jax.Array
    threshold_uniform: jax.Array
    orientations: jax.Array
    priority: jax.Array
    proposal_count: int
    accepted_count: int
    proposal_density_m3: float
    reference_proposal_density_m3: float
    effective_density_m3: float
    minimum_center_spacing_um: float


def proposal_probability(model_config, proposal_density_m3):
    density = float(proposal_density_m3)
    if density < 0.0:
        raise ValueError("proposal_density_m3 must be nonnegative")
    return float(-np.expm1(-density * cell_volume_m3(model_config)))


def minimum_center_spacing_um(model_config, sphere_config):
    support = (
        float(sphere_config.radius_um)
        + 0.5 * float(sphere_config.interface_width_um)
    )
    safety = 1000.0 * max(float(value) for value in model_config.spacing)
    return 2.0 * support + safety


def _interior_mask(model_config, sphere_config):
    nz, ny, nx = (int(value) for value in model_config.grid_shape)
    hx, hy, hz = (1000.0 * float(value) for value in model_config.spacing)
    support = (
        float(sphere_config.radius_um)
        + 0.5 * float(sphere_config.interface_width_um)
    )
    margins = np.ceil(
        support / np.asarray((hz, hy, hx), dtype=np.float64)
    ).astype(np.int32)
    zz, yy, xx = np.indices((nz, ny, nx))
    return (
        (zz >= margins[0])
        & (zz < nz - margins[0])
        & (yy >= margins[1])
        & (yy < ny - margins[1])
        & (xx >= margins[2])
        & (xx < nx - margins[2])
    ).reshape(-1)


def _physical_zyx_um(linear_indices, model_config):
    shape = tuple(int(value) for value in model_config.grid_shape)
    coordinates = np.stack(np.unravel_index(linear_indices, shape), axis=1)
    hx, hy, hz = (1000.0 * float(value) for value in model_config.spacing)
    return coordinates * np.asarray((hz, hy, hx), dtype=np.float64)


def _hard_core_filter(indices, priorities, model_config, separation_um):
    if indices.size == 0:
        return np.empty((0,), dtype=np.int32)
    coordinates = _physical_zyx_um(indices, model_config)
    order = np.lexsort((indices, priorities))
    accepted_rows = []
    minimum_squared = float(separation_um) ** 2
    for row in order:
        point = coordinates[row]
        if accepted_rows:
            accepted = coordinates[np.asarray(accepted_rows, dtype=np.int32)]
            if np.any(np.sum((accepted - point) ** 2, axis=1) < minimum_squared):
                continue
        accepted_rows.append(int(row))
    return np.asarray(accepted_rows, dtype=np.int32)


def build_compact_sphere_bank(
    model_config,
    sphere_config,
    initial_orientation_indices,
    proposal_density_m3,
    seed,
    reference_proposal_density_m3=1.0e14,
    dtype=jnp.float32,
):
    """Build one deterministic, boundary-safe, non-overlapping CRN bank."""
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
    proposal_density_m3 = float(proposal_density_m3)
    reference_proposal_density_m3 = float(reference_proposal_density_m3)
    if proposal_density_m3 > reference_proposal_density_m3:
        raise ValueError(
            "proposal_density_m3 cannot exceed reference_proposal_density_m3"
        )
    interior = _interior_mask(model_config, sphere_config)
    proposals = (
        site_uniform < proposal_probability(model_config, proposal_density_m3)
    ) & interior
    reference_proposals = (
        site_uniform
        < proposal_probability(model_config, reference_proposal_density_m3)
    ) & interior
    proposal_indices = np.flatnonzero(proposals).astype(np.int32)
    reference_indices = np.flatnonzero(reference_proposals).astype(np.int32)
    separation = minimum_center_spacing_um(model_config, sphere_config)
    selected_rows = _hard_core_filter(
        reference_indices,
        priority[reference_indices],
        model_config,
        separation,
    )
    reference_accepted = reference_indices[selected_rows]
    accepted = reference_accepted[proposals[reference_accepted]]
    accepted.sort()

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
        proposal_count=int(proposal_indices.size),
        accepted_count=accepted_count,
        proposal_density_m3=float(proposal_density_m3),
        reference_proposal_density_m3=reference_proposal_density_m3,
        effective_density_m3=(
            float(accepted_count / domain_volume) if domain_volume > 0.0 else 0.0
        ),
        minimum_center_spacing_um=float(separation),
    )


def summarize_compact_sphere_bank(bank):
    return {
        "proposal_count": int(bank.proposal_count),
        "accepted_count": int(bank.accepted_count),
        "proposal_density_m3": float(bank.proposal_density_m3),
        "reference_proposal_density_m3": float(
            bank.reference_proposal_density_m3
        ),
        "effective_density_m3": float(bank.effective_density_m3),
        "minimum_center_spacing_um": float(bank.minimum_center_spacing_um),
    }
