"""Differentiable SHSH descriptors for parallel x-z sections."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.shsh_design.config import (
    CORRELATION_RADIUS,
    LOSS_WEIGHT_GAMMA3,
    LOSS_WEIGHT_S,
    LOSS_WEIGHT_VARIATION,
    VARIOGRAM_LIMIT,
)
from src.pf.shsh_design.shsh import eta_to_shsh


class Descriptor(NamedTuple):
    correlations: jax.Array
    variogram: jax.Array
    variation: jax.Array


class LossTerms(NamedTuple):
    total: jax.Array
    correlations: jax.Array
    variogram: jax.Array
    variation: jax.Array


def fft_correlations(field, radius=CORRELATION_RADIUS):
    """Return 9 auto and 36 cross periodic correlations in a centered window."""
    modes = jnp.moveaxis(field, -1, 0)
    fourier = jnp.fft.fft2(modes, axes=(-2, -1))
    area = field.shape[0] * field.shape[1]
    rows = []
    for mode_from in range(field.shape[-1]):
        for mode_to in range(mode_from + 1):
            coefficients = (
                fourier[mode_from] * jnp.conj(fourier[mode_to]) / area
            )
            correlation = jnp.real(jnp.fft.ifft2(coefficients))
            correlation = jnp.fft.fftshift(correlation)
            center_z = field.shape[0] // 2
            center_x = field.shape[1] // 2
            rows.append(
                correlation[
                    center_z - radius : center_z + radius + 1,
                    center_x - radius : center_x + radius + 1,
                ]
            )
    return jnp.stack(rows)


def hybrid_three_point_variogram(field, limit=VARIOGRAM_LIMIT):
    """Periodic absolute-increment Gram descriptor from MCRpy Eq. 21."""
    lagged_increments = []
    for dz in range(limit):
        for dx in range(limit):
            shifted = jnp.roll(field, shift=(-dz, -dx), axis=(0, 1))
            lagged_increments.append(jnp.abs(shifted - field))
    for dz in range(1, limit):
        for minus_dx in range(1, limit):
            shifted = jnp.roll(field, shift=(-dz, minus_dx), axis=(0, 1))
            lagged_increments.append(jnp.abs(shifted - field))

    increments = jnp.stack(lagged_increments, axis=-1)
    by_mode = jnp.moveaxis(increments, 2, 0)
    flattened = by_mode.reshape(
        field.shape[-1], field.shape[0] * field.shape[1], -1
    )
    return 0.5 * jnp.einsum("mri,mrj->mij", flattened, flattened) / (
        field.shape[0] * field.shape[1]
    )


def mean_variation(field):
    """Periodic mean variation of every SHSH mode."""
    dz = jnp.abs(jnp.roll(field, shift=-1, axis=0) - field)
    dx = jnp.abs(jnp.roll(field, shift=-1, axis=1) - field)
    return jnp.mean(dz + dx, axis=(0, 1))


def describe_slice(field):
    """Evaluate all three descriptors for one x-z SHSH section."""
    return Descriptor(
        correlations=fft_correlations(field),
        variogram=hybrid_three_point_variogram(field),
        variation=mean_variation(field),
    )


def aggregate_xz_descriptors(eta, basis, shape, roi):
    """Average descriptors over all parallel x-z sections along y."""
    nz, ny, nx, num_orientations = shape
    eta_grid = eta.reshape(nz, ny, nx, num_orientations)
    shsh_field = eta_to_shsh(eta_grid, basis)
    z_start, z_stop, x_start, x_stop = roi
    sections = jnp.moveaxis(
        shsh_field[z_start:z_stop, :, x_start:x_stop, :], 1, 0
    )
    per_section = jax.lax.map(describe_slice, sections)
    return Descriptor(
        correlations=jnp.mean(per_section.correlations, axis=0),
        variogram=jnp.mean(per_section.variogram, axis=0),
        variation=jnp.mean(per_section.variation, axis=0),
    )


def descriptor_loss(candidate, target):
    """Weighted MSE with independently normalized descriptor components."""
    loss_s = jnp.mean((candidate.correlations - target.correlations) ** 2)
    loss_gamma = jnp.mean((candidate.variogram - target.variogram) ** 2)
    loss_variation = jnp.mean((candidate.variation - target.variation) ** 2)
    total = (
        LOSS_WEIGHT_S * loss_s
        + LOSS_WEIGHT_GAMMA3 * loss_gamma
        + LOSS_WEIGHT_VARIATION * loss_variation
    )
    return LossTerms(
        total=total,
        correlations=loss_s,
        variogram=loss_gamma,
        variation=loss_variation,
    )
