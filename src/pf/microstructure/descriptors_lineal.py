"""Differentiable directional chord and lineal-path descriptors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.ndimage as jndi
import numpy as onp

from src.pf.microstructure.edge_fields import EdgeFields2D


DEFAULT_ANGLE_CENTERS_DEG = (0, 30, 60, 90, 120, 150)
DEFAULT_ANGLE_OFFSETS_DEG = (-2, -1, 0, 1, 2)


class LineGeometry(NamedTuple):
    coordinates_axis0: jax.Array
    coordinates_axis1: jax.Array
    lengths: jax.Array
    angles_degrees: jax.Array
    group_indices: jax.Array
    group_centers_degrees: jax.Array
    sample_spacing: jax.Array


class DirectionalCLD(NamedTuple):
    bin_centers: jax.Array
    angle_count_pdf: jax.Array
    angle_length_pdf: jax.Array
    grouped_count_pdf: jax.Array
    grouped_length_pdf: jax.Array
    grouped_count_cdf: jax.Array
    grouped_length_cdf: jax.Array


class DirectionalLinealPath(NamedTuple):
    distances: jax.Array
    angle_values: jax.Array
    grouped_values: jax.Array


class DirectionalSizeTensor(NamedTuple):
    correlation_lengths: jax.Array
    tensor: jax.Array
    eigenvalues: jax.Array
    aspect_ratio_proxy: jax.Array


class AxisDescriptors(NamedTuple):
    axis0: object
    axis1: object


def _line_extent(height, width, direction, normal, offset):
    d0, d1 = direction
    n0, n1 = normal
    extents = []
    if abs(d0) > 1.0e-12:
        for row in (0.0, float(height - 1)):
            t = (row - n0 * offset) / d0
            column = n1 * offset + d1 * t
            if -1.0e-7 <= column <= width - 1 + 1.0e-7:
                extents.append(t)
    if abs(d1) > 1.0e-12:
        for column in (0.0, float(width - 1)):
            t = (column - n1 * offset) / d1
            row = n0 * offset + d0 * t
            if -1.0e-7 <= row <= height - 1 + 1.0e-7:
                extents.append(t)
    if len(extents) < 2:
        return None
    return min(extents), max(extents)


def _segments_for_angle(roi, angle_degrees, spacing):
    height, width = roi.shape
    theta = onp.deg2rad(float(angle_degrees) % 180.0)
    physical_direction = onp.asarray((onp.sin(theta), onp.cos(theta)))
    index_direction = physical_direction / onp.asarray(spacing, dtype=float)
    index_norm = onp.linalg.norm(index_direction)
    index_direction /= index_norm
    sample_spacing = 1.0 / index_norm
    normal = onp.asarray((-index_direction[1], index_direction[0]))
    corners = onp.asarray(
        ((0, 0), (0, width - 1), (height - 1, 0), (height - 1, width - 1)),
        dtype=float,
    )
    offsets = corners @ normal
    segments = []
    for offset in onp.arange(
        onp.floor(offsets.min()) - 1, onp.ceil(offsets.max()) + 2
    ):
        extent = _line_extent(
            height, width, index_direction, normal, float(offset)
        )
        if extent is None:
            continue
        first, last = extent
        positions = onp.arange(onp.ceil(first), onp.floor(last) + 1)
        if positions.size < 2:
            continue
        coordinates = (
            normal[None] * float(offset)
            + positions[:, None] * index_direction[None]
        )
        rows = onp.clip(onp.rint(coordinates[:, 0]).astype(int), 0, height - 1)
        columns = onp.clip(onp.rint(coordinates[:, 1]).astype(int), 0, width - 1)
        unique = onp.r_[
            True,
            (rows[1:] != rows[:-1]) | (columns[1:] != columns[:-1]),
        ]
        coordinates = coordinates[unique]
        rows = rows[unique]
        columns = columns[unique]
        inside = roi[rows, columns]
        start = None
        for index, value in enumerate(onp.r_[inside, False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                if index - start >= 2:
                    segments.append(coordinates[start:index].astype(onp.float32))
                start = None
    return segments, sample_spacing


def make_line_geometry(
    roi_mask,
    spacing,
    *,
    angle_centers_degrees=DEFAULT_ANGLE_CENTERS_DEG,
    angle_offsets_degrees=DEFAULT_ANGLE_OFFSETS_DEG,
):
    """Precompute padded static line coordinates from a hard geometric ROI."""
    roi = onp.asarray(roi_mask, dtype=bool)
    if roi.ndim != 2:
        raise ValueError("roi_mask must be two-dimensional")
    if len(spacing) != 2 or any(float(value) <= 0.0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    groups = [
        [int((center + offset) % 180) for offset in angle_offsets_degrees]
        for center in angle_centers_degrees
    ]
    flat_angles = [angle for group in groups for angle in group]
    all_segments = []
    sample_spacings = []
    for angle in flat_angles:
        segments, step = _segments_for_angle(roi, angle, spacing)
        all_segments.append(segments)
        sample_spacings.append(step)
    max_lines = max((len(segments) for segments in all_segments), default=0)
    max_samples = max(
        (len(segment) for segments in all_segments for segment in segments),
        default=0,
    )
    if max_lines == 0 or max_samples < 2:
        max_lines, max_samples = 1, 2
    coords0 = onp.zeros((len(flat_angles), max_lines, max_samples), onp.float32)
    coords1 = onp.zeros_like(coords0)
    lengths = onp.zeros((len(flat_angles), max_lines), onp.int32)
    for angle_index, segments in enumerate(all_segments):
        for line_index, segment in enumerate(segments):
            count = segment.shape[0]
            lengths[angle_index, line_index] = count
            coords0[angle_index, line_index, :count] = segment[:, 0]
            coords1[angle_index, line_index, :count] = segment[:, 1]
    group_width = len(angle_offsets_degrees)
    group_indices = onp.arange(len(flat_angles), dtype=onp.int32).reshape(
        len(groups), group_width
    )
    return LineGeometry(
        coordinates_axis0=jnp.asarray(coords0),
        coordinates_axis1=jnp.asarray(coords1),
        lengths=jnp.asarray(lengths),
        angles_degrees=jnp.asarray(flat_angles, dtype=jnp.float32),
        group_indices=jnp.asarray(group_indices),
        group_centers_degrees=jnp.asarray(angle_centers_degrees, jnp.float32),
        sample_spacing=jnp.asarray(sample_spacings, jnp.float32),
    )


def sample_lines(field, geometry: LineGeometry, *, order=1):
    field = jnp.asarray(field)
    if field.ndim != 2:
        raise ValueError("field must be two-dimensional")
    coordinates0 = geometry.coordinates_axis0.reshape(-1)
    coordinates1 = geometry.coordinates_axis1.reshape(-1)
    samples = jndi.map_coordinates(
        field,
        (coordinates0, coordinates1),
        order=int(order),
        mode="nearest",
    )
    return samples.reshape(geometry.coordinates_axis0.shape)


def _boundary_probability(values, epsilon):
    eps = jnp.asarray(epsilon, values.dtype)
    return eps + (1.0 - 2.0 * eps) * values


def _support_probability(values, epsilon):
    eps = jnp.asarray(epsilon, values.dtype)
    return eps + (1.0 - eps) * values


def _bin_kernel(length, centers, bandwidth):
    weights = jnp.exp(-0.5 * jnp.square((length - centers) / bandwidth))
    weights = weights / jnp.maximum(jnp.sum(weights), 1.0e-30)
    overflow = jax.nn.one_hot(centers.size - 1, centers.size, dtype=centers.dtype)
    return jnp.where(length >= centers[-1], overflow, weights)


def _cld_for_angle(samples, support, lengths, step, centers, bandwidth, epsilon):
    boundary = _boundary_probability(samples, epsilon)
    solid = _support_probability(support, epsilon)
    line_count, max_samples = samples.shape
    position = jnp.arange(max_samples)[None]
    valid = position < lengths[:, None]
    endpoints = (position == 0) | (position == lengths[:, None] - 1)
    endpoint_boundary = jnp.where(endpoints & valid, 1.0, boundary)
    log_survival = jnp.where(valid, jnp.log1p(-boundary), 0.0)
    log_solid = jnp.where(valid, jnp.log(solid), 0.0)
    survival_prefix = jnp.concatenate(
        (jnp.zeros((line_count, 1), samples.dtype), jnp.cumsum(log_survival, 1)),
        axis=1,
    )
    solid_prefix = jnp.concatenate(
        (jnp.zeros((line_count, 1), samples.dtype), jnp.cumsum(log_solid, 1)),
        axis=1,
    )
    count_hist = jnp.zeros_like(centers)
    length_hist = jnp.zeros_like(centers)
    for distance_index in range(1, max_samples):
        starts = jnp.arange(max_samples - distance_index)[None]
        pair_valid = starts + distance_index < lengths[:, None]
        left = endpoint_boundary[:, : max_samples - distance_index]
        right = endpoint_boundary[:, distance_index:]
        interior = (
            survival_prefix[:, distance_index:max_samples]
            - survival_prefix[:, 1 : max_samples - distance_index + 1]
        )
        solid_segment = (
            solid_prefix[:, distance_index + 1 : max_samples + 1]
            - solid_prefix[:, : max_samples - distance_index]
        )
        log_weight = jnp.log(left) + jnp.log(right) + interior + solid_segment
        total = jnp.sum(jnp.exp(log_weight) * pair_valid.astype(samples.dtype))
        physical_length = step * distance_index
        kernel = _bin_kernel(physical_length, centers, bandwidth)
        count_hist = count_hist + total * kernel
        length_hist = length_hist + total * physical_length * kernel
    eps = jnp.asarray(epsilon, samples.dtype)
    return (
        count_hist / (jnp.sum(count_hist) + eps),
        length_hist / (jnp.sum(length_hist) + eps),
    )


def _group_normalized(values, group_indices, epsilon):
    grouped = jnp.mean(values[group_indices], axis=1)
    return grouped / (jnp.sum(grouped, axis=-1, keepdims=True) + epsilon)


def directional_cld(
    boundary,
    support,
    geometry: LineGeometry,
    *,
    bin_centers=None,
    bandwidth=1.0,
    epsilon=1.0e-6,
):
    if bin_centers is None:
        bin_centers = jnp.arange(1, 81, dtype=jnp.float32)
    centers = jnp.asarray(bin_centers)
    if centers.ndim != 1 or centers.size < 1:
        raise ValueError("bin_centers must be a nonempty one-dimensional array")
    if float(bandwidth) <= 0.0:
        raise ValueError("bandwidth must be positive")
    samples = sample_lines(boundary, geometry, order=1)
    solid = sample_lines(support, geometry, order=1)
    count_pdf, length_pdf = jax.vmap(
        lambda b, s, lengths, step: _cld_for_angle(
            b, s, lengths, step, centers, bandwidth, epsilon
        )
    )(samples, solid, geometry.lengths, geometry.sample_spacing)
    grouped_count = _group_normalized(count_pdf, geometry.group_indices, epsilon)
    grouped_length = _group_normalized(length_pdf, geometry.group_indices, epsilon)
    return DirectionalCLD(
        bin_centers=centers,
        angle_count_pdf=count_pdf,
        angle_length_pdf=length_pdf,
        grouped_count_pdf=grouped_count,
        grouped_length_pdf=grouped_length,
        grouped_count_cdf=jnp.cumsum(grouped_count, axis=-1),
        grouped_length_cdf=jnp.cumsum(grouped_length, axis=-1),
    )


def _lineal_for_angle(samples, support, lengths, step, distances, epsilon):
    boundary = _boundary_probability(samples, epsilon)
    solid = _support_probability(support, epsilon)
    line_count, max_samples = samples.shape
    position = jnp.arange(max_samples)[None]
    valid = position < lengths[:, None]
    log_survival = jnp.where(valid, jnp.log1p(-boundary), 0.0)
    log_solid = jnp.where(valid, jnp.log(solid), 0.0)
    survival_prefix = jnp.concatenate(
        (jnp.zeros((line_count, 1), samples.dtype), jnp.cumsum(log_survival, 1)),
        axis=1,
    )
    solid_prefix = jnp.concatenate(
        (jnp.zeros((line_count, 1), samples.dtype), jnp.cumsum(log_solid, 1)),
        axis=1,
    )
    discrete = []
    for lag in range(1, max_samples):
        starts = jnp.arange(max_samples - lag)[None]
        window_valid = starts + lag < lengths[:, None]
        log_eligible = (
            solid_prefix[:, lag + 1 : max_samples + 1]
            - solid_prefix[:, : max_samples - lag]
        )
        log_free = (
            survival_prefix[:, lag + 1 : max_samples + 1]
            - survival_prefix[:, : max_samples - lag]
        )
        eligible = jnp.exp(log_eligible) * window_valid.astype(samples.dtype)
        discrete.append(
            jnp.sum(eligible * jnp.exp(log_free))
            / (jnp.sum(eligible) + epsilon)
        )
    if not discrete:
        return jnp.zeros_like(distances)
    values = jnp.stack(discrete)
    lag_distances = step * jnp.arange(1, max_samples, dtype=samples.dtype)
    return jnp.interp(distances, lag_distances, values, left=values[0], right=0.0)


def directional_lineal_path(
    boundary,
    support,
    geometry: LineGeometry,
    *,
    distances=None,
    epsilon=1.0e-6,
):
    if distances is None:
        distances = jnp.arange(1, 81, dtype=jnp.float32)
    distances = jnp.asarray(distances)
    samples = sample_lines(boundary, geometry, order=1)
    solid = sample_lines(support, geometry, order=1)
    values = jax.vmap(
        lambda b, s, lengths, step: _lineal_for_angle(
            b, s, lengths, step, distances, epsilon
        )
    )(samples, solid, geometry.lengths, geometry.sample_spacing)
    grouped = jnp.mean(values[geometry.group_indices], axis=1)
    return DirectionalLinealPath(
        distances=distances,
        angle_values=values,
        grouped_values=grouped,
    )


def lineal_correlation_length(lineal_values, distances):
    values = jnp.asarray(lineal_values)
    distances = jnp.asarray(distances, dtype=values.dtype)
    if distances.size == 1:
        widths = distances
    else:
        widths = jnp.concatenate(
            (distances[1:] - distances[:-1], distances[-1:] - distances[-2:-1])
        )
    return jnp.sum(values * widths, axis=-1)


def directional_size_tensor(
    grouped_lineal_values,
    distances,
    group_centers_degrees,
    *,
    epsilon=1.0e-8,
):
    xi = lineal_correlation_length(grouped_lineal_values, distances)
    theta = jnp.deg2rad(jnp.asarray(group_centers_degrees, dtype=xi.dtype))
    directions = jnp.stack((jnp.sin(theta), jnp.cos(theta)), axis=-1)
    dyads = jnp.einsum("ai,aj->aij", directions, directions)
    tensor = jnp.einsum("a,aij->ij", xi, dyads) / (jnp.sum(xi) + epsilon)
    eigenvalues = jnp.linalg.eigvalsh(tensor)
    aspect = jnp.sqrt((eigenvalues[-1] + epsilon) / (eigenvalues[0] + epsilon))
    return DirectionalSizeTensor(
        correlation_lengths=xi,
        tensor=tensor,
        eigenvalues=eigenvalues,
        aspect_ratio_proxy=aspect,
    )


def _axis_point_fields(fields: EdgeFields2D, axis):
    if axis == 1:
        edges = fields.edge_axis1
        cells = fields.cell_weight
        valid = fields.valid_axis1
    elif axis == 0:
        edges = fields.edge_axis0.T
        cells = fields.cell_weight.T
        valid = fields.valid_axis0.T
    else:
        raise ValueError("axis must be 0 or 1")
    support_internal = jnp.sqrt(jnp.maximum(valid, 0.0))
    boundary = jnp.concatenate(
        (jnp.ones_like(cells[:, :1]), edges, jnp.ones_like(cells[:, :1])),
        axis=1,
    )
    support = jnp.concatenate(
        (cells[:, :1], support_internal, cells[:, -1:]), axis=1
    )
    lengths = jnp.full((cells.shape[0],), boundary.shape[1], jnp.int32)
    return boundary, support, lengths


def axis_cld(
    fields: EdgeFields2D,
    spacing,
    *,
    bin_centers=None,
    bandwidth=1.0,
    epsilon=1.0e-6,
):
    if len(spacing) != 2:
        raise ValueError("spacing must contain two values")
    if bin_centers is None:
        bin_centers = jnp.arange(1, 81, dtype=jnp.float32)
    centers = jnp.asarray(bin_centers)
    outputs = []
    for axis in (0, 1):
        boundary, support, lengths = _axis_point_fields(fields, axis)
        outputs.append(
            _cld_for_angle(
                boundary,
                support,
                lengths,
                jnp.asarray(spacing[axis], fields.q.dtype),
                centers,
                bandwidth,
                epsilon,
            )
        )
    return AxisDescriptors(axis0=outputs[0], axis1=outputs[1])


def axis_lineal_path(
    fields: EdgeFields2D,
    spacing,
    *,
    distances=None,
    epsilon=1.0e-6,
):
    if distances is None:
        distances = jnp.arange(1, 81, dtype=jnp.float32)
    distances = jnp.asarray(distances)
    outputs = []
    for axis in (0, 1):
        boundary, support, lengths = _axis_point_fields(fields, axis)
        outputs.append(
            _lineal_for_angle(
                boundary,
                support,
                lengths,
                jnp.asarray(spacing[axis], fields.q.dtype),
                distances,
                epsilon,
            )
        )
    return AxisDescriptors(axis0=outputs[0], axis1=outputs[1])
