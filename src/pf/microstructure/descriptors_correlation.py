"""Non-periodic mask-normalized spatial descriptors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.render import EdgeRender


class CorrelationDescriptor(NamedTuple):
    values: jax.Array
    channel_pairs: jax.Array
    overlap: jax.Array


class SpatialDescriptors(NamedTuple):
    correlations: CorrelationDescriptor
    variogram: jax.Array
    variation: jax.Array
    normalized_field: jax.Array


def boundary_channel_field(render: EdgeRender):
    return jnp.stack((render.vertical, render.horizontal, render.union), axis=-1)


def normalize_channels(field, mask, *, epsilon=1.0e-8):
    field = jnp.asarray(field)
    if field.ndim == 2:
        field = field[..., None]
    mask = jnp.asarray(mask, dtype=field.dtype)
    if field.shape[:2] != mask.shape:
        raise ValueError("field and mask spatial shapes must match")
    denominator = jnp.sum(mask) + epsilon
    rms = jnp.sqrt(
        jnp.sum(mask[..., None] * field * field, axis=(0, 1)) / denominator
        + epsilon
    )
    return field / rms


def _fft_cross(left, right, fft_shape):
    left_fft = jnp.fft.fft2(left, s=fft_shape)
    right_fft = jnp.fft.fft2(right, s=fft_shape)
    return jnp.real(jnp.fft.ifft2(left_fft * jnp.conj(right_fft)))


def masked_fft_correlations(
    field,
    mask,
    *,
    radius=None,
    normalize=False,
    epsilon=1.0e-8,
):
    """Return non-periodic auto/cross correlations divided by valid overlap."""
    field = jnp.asarray(field)
    if field.ndim == 2:
        field = field[..., None]
    if field.ndim != 3:
        raise ValueError("field must have shape (axis0, axis1, channels)")
    mask = jnp.asarray(mask, dtype=field.dtype)
    if mask.shape != field.shape[:2]:
        raise ValueError("field and mask spatial shapes must match")
    if normalize:
        field = normalize_channels(field, mask, epsilon=epsilon)
    height, width, channels = field.shape
    fft_shape = (2 * height - 1, 2 * width - 1)
    overlap = jnp.fft.fftshift(_fft_cross(mask, mask, fft_shape))
    rows = []
    pairs = []
    masked = field * mask[..., None]
    for channel_from in range(channels):
        for channel_to in range(channel_from + 1):
            numerator = jnp.fft.fftshift(
                _fft_cross(
                    masked[..., channel_from],
                    masked[..., channel_to],
                    fft_shape,
                )
            )
            rows.append(jnp.where(overlap > epsilon, numerator / overlap, 0.0))
            pairs.append((channel_from, channel_to))
    values = jnp.stack(rows)
    if radius is not None:
        radius = int(radius)
        if radius < 0 or radius >= min(height, width):
            raise ValueError("radius must be nonnegative and smaller than both axes")
        center0, center1 = height - 1, width - 1
        window = (
            slice(center0 - radius, center0 + radius + 1),
            slice(center1 - radius, center1 + radius + 1),
        )
        values = values[(slice(None), *window)]
        overlap = overlap[window]
    return CorrelationDescriptor(
        values=values,
        channel_pairs=jnp.asarray(pairs, dtype=jnp.int32),
        overlap=overlap,
    )


def variogram_offsets(limit=9):
    limit = int(limit)
    if limit < 1:
        raise ValueError("limit must be positive")
    offsets = [(d0, d1) for d0 in range(limit) for d1 in range(limit)]
    offsets.extend(
        (d0, -d1) for d0 in range(1, limit) for d1 in range(1, limit)
    )
    return tuple(offsets)


def _shift_with_valid(values, mask, offset):
    d0, d1 = offset
    height, width = mask.shape
    source0 = slice(max(0, d0), min(height, height + d0))
    target0 = slice(max(0, -d0), min(height, height - d0))
    source1 = slice(max(0, d1), min(width, width + d1))
    target1 = slice(max(0, -d1), min(width, width - d1))
    shifted = jnp.zeros_like(values).at[target0, target1].set(
        values[source0, source1]
    )
    shifted_mask = jnp.zeros_like(mask).at[target0, target1].set(
        mask[source0, source1]
    )
    valid = mask * shifted_mask
    return shifted, valid


def masked_three_point_variogram(
    field,
    mask,
    *,
    offsets=None,
    limit=9,
    normalize=False,
    epsilon=1.0e-8,
):
    field = jnp.asarray(field)
    if field.ndim == 2:
        field = field[..., None]
    mask = jnp.asarray(mask, dtype=field.dtype)
    if field.shape[:2] != mask.shape:
        raise ValueError("field and mask spatial shapes must match")
    if normalize:
        field = normalize_channels(field, mask, epsilon=epsilon)
    if offsets is None:
        offsets = variogram_offsets(limit)
    increments = []
    validity = []
    for offset in offsets:
        shifted, valid = _shift_with_valid(field, mask, tuple(offset))
        increments.append(jnp.abs(shifted - field) * valid[..., None])
        validity.append(valid)
    increments = jnp.stack(increments, axis=-1)
    validity = jnp.stack(validity, axis=-1)
    flattened = jnp.moveaxis(increments, 2, 0).reshape(
        field.shape[-1], field.shape[0] * field.shape[1], -1
    )
    valid_flat = validity.reshape(field.shape[0] * field.shape[1], -1)
    numerator = jnp.einsum("cri,crj->cij", flattened, flattened)
    denominator = jnp.einsum("ri,rj->ij", valid_flat, valid_flat)
    return 0.5 * numerator / (denominator[None] + epsilon)


def masked_mean_variation(field, mask, *, normalize=False, epsilon=1.0e-8):
    field = jnp.asarray(field)
    if field.ndim == 2:
        field = field[..., None]
    mask = jnp.asarray(mask, dtype=field.dtype)
    if field.shape[:2] != mask.shape:
        raise ValueError("field and mask spatial shapes must match")
    if normalize:
        field = normalize_channels(field, mask, epsilon=epsilon)
    valid0 = mask[1:] * mask[:-1]
    valid1 = mask[:, 1:] * mask[:, :-1]
    diff0 = jnp.abs(field[1:] - field[:-1])
    diff1 = jnp.abs(field[:, 1:] - field[:, :-1])
    numerator = jnp.sum(diff0 * valid0[..., None], axis=(0, 1)) + jnp.sum(
        diff1 * valid1[..., None], axis=(0, 1)
    )
    denominator = jnp.sum(valid0) + jnp.sum(valid1)
    return numerator / (denominator + epsilon)


def describe_field(
    field,
    mask,
    *,
    correlation_radius=8,
    variogram_limit=9,
    normalize=True,
    epsilon=1.0e-8,
):
    normalized = (
        normalize_channels(field, mask, epsilon=epsilon)
        if normalize
        else jnp.asarray(field)
    )
    return SpatialDescriptors(
        correlations=masked_fft_correlations(
            normalized,
            mask,
            radius=correlation_radius,
            normalize=False,
            epsilon=epsilon,
        ),
        variogram=masked_three_point_variogram(
            normalized,
            mask,
            limit=variogram_limit,
            normalize=False,
            epsilon=epsilon,
        ),
        variation=masked_mean_variation(
            normalized,
            mask,
            normalize=False,
            epsilon=epsilon,
        ),
        normalized_field=normalized,
    )
