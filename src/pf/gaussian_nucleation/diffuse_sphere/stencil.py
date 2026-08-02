"""Precomputed sparse finite-support sphere stencils."""
from math import ceil, prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import critical_undercooling
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    validate_diffuse_sphere_config,
)


class DiffuseSphereStencil(NamedTuple):
    site_linear_indices: jax.Array
    raw_thresholds: jax.Array
    orientations: jax.Array
    site_valid: jax.Array
    target_cell_indices: jax.Array
    kernel_weights: jax.Array
    target_valid: jax.Array
    num_sites: int
    num_padded_sites: int
    num_offsets: int
    num_cells: int
    num_orientations: int
    site_chunk_size: int


def _kernel_weight(distance_um, radius_um, width_um):
    core = radius_um - 0.5 * width_um
    support = radius_um + 0.5 * width_um
    if distance_um <= core:
        return 1.0
    if distance_um >= support:
        return 0.0
    scaled = (distance_um - core) / width_um
    return 1.0 - 3.0 * scaled**2 + 2.0 * scaled**3


def _sphere_offsets(spacing_mm, radius_um, width_um):
    hx_um, hy_um, hz_um = (1000.0 * float(value) for value in spacing_mm)
    support_um = float(radius_um) + 0.5 * float(width_um)
    limits = (
        int(ceil(support_um / hz_um)),
        int(ceil(support_um / hy_um)),
        int(ceil(support_um / hx_um)),
    )
    rows = []
    for dz in range(-limits[0], limits[0] + 1):
        for dy in range(-limits[1], limits[1] + 1):
            for dx in range(-limits[2], limits[2] + 1):
                distance_um = float(
                    np.sqrt(
                        (dz * hz_um) ** 2
                        + (dy * hy_um) ** 2
                        + (dx * hx_um) ** 2
                    )
                )
                weight = _kernel_weight(
                    distance_um, radius_um, width_um
                )
                if weight > 0.0:
                    rows.append((dz, dy, dx, weight))
    return tuple(rows)


def build_diffuse_sphere_stencil(config, bank, sphere_config, dtype=jnp.float32):
    """Build a canonical compact stencil without consulting priority draws."""
    validate_diffuse_sphere_config(sphere_config)
    grid_shape = tuple(int(value) for value in config.grid_shape)
    cells = int(prod(grid_shape))
    if bank.site_mask.shape != (cells,):
        raise ValueError(f"bank.site_mask must have shape ({cells},)")

    site_indices = np.flatnonzero(np.asarray(bank.site_mask))
    site_indices.sort()
    num_sites = int(site_indices.size)
    chunk_size = int(sphere_config.site_chunk_size)
    num_padded = (
        int(ceil(max(num_sites, 1) / chunk_size)) * chunk_size
    )
    offsets = _sphere_offsets(
        config.spacing,
        sphere_config.radius_um,
        sphere_config.interface_width_um,
    )
    if not offsets:
        raise ValueError("diffuse sphere stencil has no supported offsets")
    num_offsets = len(offsets)

    linear = np.zeros((num_padded,), dtype=np.int32)
    thresholds = np.zeros((num_padded,), dtype=np.float64)
    orientations = np.zeros((num_padded,), dtype=np.int32)
    site_valid = np.zeros((num_padded,), dtype=bool)
    target = np.zeros((num_padded, num_offsets), dtype=np.int32)
    weights = np.zeros((num_padded, num_offsets), dtype=np.float64)
    valid = np.zeros((num_padded, num_offsets), dtype=bool)

    if num_sites:
        linear[:num_sites] = site_indices
        all_thresholds = np.asarray(critical_undercooling(bank, config))
        thresholds[:num_sites] = all_thresholds[site_indices]
        orientations[:num_sites] = np.asarray(
            bank.orientation_draw
        )[site_indices]
        site_valid[:num_sites] = True
        coords = np.stack(
            np.unravel_index(site_indices, grid_shape), axis=1
        )
        for offset_index, (dz, dy, dx, weight) in enumerate(offsets):
            shifted = coords + np.asarray((dz, dy, dx), dtype=np.int32)
            inside = np.all(
                (shifted >= 0)
                & (shifted < np.asarray(grid_shape, dtype=np.int32)),
                axis=1,
            )
            safe = np.where(inside[:, None], shifted, 0)
            target[:num_sites, offset_index] = np.ravel_multi_index(
                safe.T, grid_shape
            )
            weights[:num_sites, offset_index] = np.where(
                inside, weight, 0.0
            )
            valid[:num_sites, offset_index] = inside

    return DiffuseSphereStencil(
        site_linear_indices=jnp.asarray(linear),
        raw_thresholds=jnp.asarray(thresholds, dtype=dtype),
        orientations=jnp.asarray(orientations),
        site_valid=jnp.asarray(site_valid),
        target_cell_indices=jnp.asarray(target),
        kernel_weights=jnp.asarray(weights, dtype=dtype),
        target_valid=jnp.asarray(valid),
        num_sites=num_sites,
        num_padded_sites=num_padded,
        num_offsets=num_offsets,
        num_cells=cells,
        num_orientations=int(config.num_orientations),
        site_chunk_size=chunk_size,
    )
