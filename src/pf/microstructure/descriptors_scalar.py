"""Scalar and local differentiable descriptors from shared face fields."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.edge_fields import EdgeFields2D


class CoverageStatistics(NamedTuple):
    solid_fraction: jax.Array
    low_q_fraction: jax.Array
    unresolved_interior_entropy: jax.Array
    normalized_entropy: jax.Array
    boundary_likelihood: jax.Array


class InterceptStatistics(NamedTuple):
    count_axis0: jax.Array
    count_axis1: jax.Array
    length_axis0: jax.Array
    length_axis1: jax.Array
    density: jax.Array
    agi_axis0: jax.Array
    agi_axis1: jax.Array
    valid_axis0: jax.Array
    valid_axis1: jax.Array


class PooledAGIProfiles(NamedTuple):
    length_axis0: jax.Array
    count_axis0: jax.Array
    agi_axis0: jax.Array
    valid_axis0: jax.Array
    length_axis1: jax.Array
    count_axis1: jax.Array
    agi_axis1: jax.Array
    valid_axis1: jax.Array


class LocalAGIMaps(NamedTuple):
    length_axis0: jax.Array
    count_axis0: jax.Array
    agi_axis0: jax.Array
    length_axis1: jax.Array
    count_axis1: jax.Array
    agi_axis1: jax.Array
    valid: jax.Array


class LocalMorphologyProxies(NamedTuple):
    log_aspect_ratio_proxy: jax.Array
    columnarity_proxy: jax.Array
    equiaxedness_proxy: jax.Array
    equiaxed_probability_proxy: jax.Array
    valid: jax.Array


def _validate_spacing(spacing):
    if len(spacing) != 2 or any(float(value) <= 0.0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    return spacing


def cell_boundary_likelihood(fields: EdgeFields2D):
    """Union the four incident face probabilities at every cell."""
    n0, n1 = fields.cell_weight.shape
    zero = jnp.zeros((n0, 1), fields.edge_axis1.dtype)
    left = jnp.concatenate((fields.edge_axis1, zero), axis=1)
    right = jnp.concatenate((zero, fields.edge_axis1), axis=1)
    zero = jnp.zeros((1, n1), fields.edge_axis0.dtype)
    up = jnp.concatenate((fields.edge_axis0, zero), axis=0)
    down = jnp.concatenate((zero, fields.edge_axis0), axis=0)
    return 1.0 - (1.0 - left) * (1.0 - right) * (1.0 - up) * (1.0 - down)


def coverage_statistics(
    fields: EdgeFields2D,
    *,
    q_bad=1.0e-3,
    q_tau=2.5e-4,
    epsilon=1.0e-8,
):
    if float(q_tau) <= 0.0:
        raise ValueError("q_tau must be positive")
    roi_total = jnp.sum(fields.roi)
    eps = jnp.asarray(epsilon, fields.q.dtype)
    solid_fraction = jnp.sum(fields.roi * fields.solid) / (roi_total + eps)
    low_q = jax.nn.sigmoid(
        (jnp.asarray(q_bad, fields.q.dtype) - fields.q)
        / jnp.asarray(q_tau, fields.q.dtype)
    )
    low_q_fraction = jnp.sum(fields.roi * low_q) / (roi_total + eps)
    num_orientations = fields.probabilities.shape[-1]
    if num_orientations < 2:
        entropy = jnp.zeros_like(fields.q)
    else:
        p = fields.probabilities
        entropy = -jnp.sum(p * jnp.log(p + eps), axis=-1) / jnp.log(
            jnp.asarray(num_orientations, dtype=p.dtype)
        )
    boundary = cell_boundary_likelihood(fields)
    interior_weight = fields.cell_weight * (1.0 - boundary)
    unresolved = jnp.sum(interior_weight * entropy) / (
        jnp.sum(interior_weight) + eps
    )
    return CoverageStatistics(
        solid_fraction=solid_fraction,
        low_q_fraction=low_q_fraction,
        unresolved_interior_entropy=unresolved,
        normalized_entropy=entropy,
        boundary_likelihood=boundary,
    )


def intercept_statistics(fields: EdgeFields2D, spacing, *, epsilon=1.0e-8):
    spacing0, spacing1 = _validate_spacing(spacing)
    count0 = jnp.sum(fields.edge_axis0)
    count1 = jnp.sum(fields.edge_axis1)
    cells = jnp.sum(fields.cell_weight)
    length0 = cells * jnp.asarray(spacing0, fields.q.dtype)
    length1 = cells * jnp.asarray(spacing1, fields.q.dtype)
    eps = jnp.asarray(epsilon, fields.q.dtype)
    return InterceptStatistics(
        count_axis0=count0,
        count_axis1=count1,
        length_axis0=length0,
        length_axis1=length1,
        density=(count0 + count1) / (length0 + length1 + eps),
        agi_axis0=length0 / (count0 + eps),
        agi_axis1=length1 / (count1 + eps),
        valid_axis0=count0 > eps,
        valid_axis1=count1 > eps,
    )


def _window_sum_1d(values, window):
    radius = window // 2
    padded = jnp.pad(values, (radius, radius))
    result = jnp.zeros_like(values)
    for offset in range(window):
        result = result + padded[offset : offset + values.shape[0]]
    return result


def _validate_window(window):
    if not isinstance(window, int) or window <= 0 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    return window


def pooled_agi_profiles(
    fields: EdgeFields2D,
    spacing,
    *,
    window=5,
    epsilon=1.0e-8,
):
    spacing0, spacing1 = _validate_spacing(spacing)
    window = _validate_window(window)
    length0 = _window_sum_1d(
        jnp.sum(fields.cell_weight, axis=0) * spacing0, window
    )
    count0 = _window_sum_1d(jnp.sum(fields.edge_axis0, axis=0), window)
    length1 = _window_sum_1d(
        jnp.sum(fields.cell_weight, axis=1) * spacing1, window
    )
    count1 = _window_sum_1d(jnp.sum(fields.edge_axis1, axis=1), window)
    eps = jnp.asarray(epsilon, fields.q.dtype)
    return PooledAGIProfiles(
        length_axis0=length0,
        count_axis0=count0,
        agi_axis0=length0 / (count0 + eps),
        valid_axis0=count0 > eps,
        length_axis1=length1,
        count_axis1=count1,
        agi_axis1=length1 / (count1 + eps),
        valid_axis1=count1 > eps,
    )


def _face_mass_on_cells(fields: EdgeFields2D):
    n0, n1 = fields.cell_weight.shape
    zero1 = jnp.zeros((n0, 1), fields.edge_axis1.dtype)
    mass1 = 0.5 * (
        jnp.concatenate((fields.edge_axis1, zero1), axis=1)
        + jnp.concatenate((zero1, fields.edge_axis1), axis=1)
    )
    zero0 = jnp.zeros((1, n1), fields.edge_axis0.dtype)
    mass0 = 0.5 * (
        jnp.concatenate((fields.edge_axis0, zero0), axis=0)
        + jnp.concatenate((zero0, fields.edge_axis0), axis=0)
    )
    return mass0, mass1


def _window_sum_2d(values, window):
    radius = window // 2
    padded = jnp.pad(values, ((radius, radius), (radius, radius)))
    result = jnp.zeros_like(values)
    for offset0 in range(window):
        for offset1 in range(window):
            result = result + padded[
                offset0 : offset0 + values.shape[0],
                offset1 : offset1 + values.shape[1],
            ]
    return result


def local_agi_maps(
    fields: EdgeFields2D,
    spacing,
    *,
    window=5,
    epsilon=1.0e-8,
):
    spacing0, spacing1 = _validate_spacing(spacing)
    window = _validate_window(window)
    mass0, mass1 = _face_mass_on_cells(fields)
    cells = _window_sum_2d(fields.cell_weight, window)
    count0 = _window_sum_2d(mass0, window)
    count1 = _window_sum_2d(mass1, window)
    length0 = cells * spacing0
    length1 = cells * spacing1
    eps = jnp.asarray(epsilon, fields.q.dtype)
    return LocalAGIMaps(
        length_axis0=length0,
        count_axis0=count0,
        agi_axis0=length0 / (count0 + eps),
        length_axis1=length1,
        count_axis1=count1,
        agi_axis1=length1 / (count1 + eps),
        valid=(count0 > eps) & (count1 > eps),
    )


def local_morphology_proxies(
    local: LocalAGIMaps,
    *,
    build_axis,
    a0,
    rcrit,
    tau,
    epsilon=1.0e-8,
):
    if build_axis not in (0, 1):
        raise ValueError("build_axis must be 0 or 1")
    if float(a0) <= 0.0 or float(rcrit) <= 1.0 or float(tau) <= 0.0:
        raise ValueError("a0 and tau must be positive and rcrit must exceed one")
    build = local.agi_axis0 if build_axis == 0 else local.agi_axis1
    transverse = local.agi_axis1 if build_axis == 0 else local.agi_axis0
    eps = jnp.asarray(epsilon, build.dtype)
    log_ratio = jnp.log((build + eps) / (transverse + eps))
    columnarity = jnp.tanh(log_ratio / jnp.asarray(a0, build.dtype))
    equiaxedness = jnp.exp(-jnp.square(log_ratio / jnp.asarray(a0, build.dtype)))
    equiaxed_probability = jax.nn.sigmoid(
        (
            jnp.log(jnp.asarray(rcrit, build.dtype))
            - jnp.sqrt(log_ratio * log_ratio + eps * eps)
        )
        / jnp.asarray(tau, build.dtype)
    )
    valid = local.valid
    zero = jnp.asarray(0.0, build.dtype)
    return LocalMorphologyProxies(
        log_aspect_ratio_proxy=jnp.where(valid, log_ratio, zero),
        columnarity_proxy=jnp.where(valid, columnarity, zero),
        equiaxedness_proxy=jnp.where(valid, equiaxedness, zero),
        equiaxed_probability_proxy=jnp.where(valid, equiaxed_probability, zero),
        valid=valid,
    )
