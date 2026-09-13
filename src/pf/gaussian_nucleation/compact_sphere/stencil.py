"""Sparse finite-support kernels for accepted compact-sphere sites."""
from math import ceil, prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import (
    validate_compact_sphere_config,
)


class CompactSphereStencil(NamedTuple):
    site_linear_indices: jax.Array
    threshold_uniform: jax.Array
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


def compact_kernel_weight(distance_um, radius_um, interface_width_um):
    core = float(radius_um) - 0.5 * float(interface_width_um)
    support = float(radius_um) + 0.5 * float(interface_width_um)
    if distance_um <= core:
        return 1.0
    if distance_um >= support:
        return 0.0
    coordinate = (distance_um - core) / float(interface_width_um)
    return 1.0 - 3.0 * coordinate**2 + 2.0 * coordinate**3


def compact_sphere_offsets(model_config, sphere_config):
    if sphere_config.single_cell:
        return ((0, 0, 0, 1.0),)
    hx, hy, hz = (1000.0 * float(value) for value in model_config.spacing)
    support = (
        float(sphere_config.radius_um)
        + 0.5 * float(sphere_config.interface_width_um)
    )
    limits = (
        int(ceil(support / hz)),
        int(ceil(support / hy)),
        int(ceil(support / hx)),
    )
    rows = []
    for dz in range(-limits[0], limits[0] + 1):
        for dy in range(-limits[1], limits[1] + 1):
            for dx in range(-limits[2], limits[2] + 1):
                distance = float(
                    np.sqrt(
                        (dz * hz) ** 2
                        + (dy * hy) ** 2
                        + (dx * hx) ** 2
                    )
                )
                weight = compact_kernel_weight(
                    distance,
                    sphere_config.radius_um,
                    sphere_config.interface_width_um,
                )
                if weight > 0.0:
                    rows.append((dz, dy, dx, weight))
    return tuple(rows)


def build_compact_sphere_stencil(
    model_config, bank, sphere_config, dtype=jnp.float32
):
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

    occupied = targets[:num_sites][target_valid[:num_sites]]
    if occupied.size and np.unique(occupied).size != occupied.size:
        raise ValueError("compact sphere support overlap survived bank filtering")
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
