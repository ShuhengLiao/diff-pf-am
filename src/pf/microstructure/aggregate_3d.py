"""Orthogonal section extraction and differentiable descriptor aggregation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.microstructure.descriptors_lineal import (
    DEFAULT_ANGLE_CENTERS_DEG,
    DEFAULT_ANGLE_OFFSETS_DEG,
    LineGeometry,
    directional_cld,
    directional_lineal_path,
    make_line_geometry,
)


PLANE_NAMES = ("xz", "yz", "xy")


class PlaneSections(NamedTuple):
    values: jax.Array
    masks: jax.Array
    indices: jax.Array
    spacing: tuple


class SectionAggregate(NamedTuple):
    per_section: object
    equal_mean: object
    equal_variance: object
    support_weighted_mean: object
    support_weighted_variance: object
    support: jax.Array


class OrthogonalAggregates(NamedTuple):
    xz: object
    yz: object
    xy: object


class BatchedLineGeometry(NamedTuple):
    coordinates_axis0: jax.Array
    coordinates_axis1: jax.Array
    lengths: jax.Array
    angles_degrees: jax.Array
    group_indices: jax.Array
    group_centers_degrees: jax.Array
    sample_spacing: jax.Array


def plane_spacing(spacing_3d, plane):
    if len(spacing_3d) != 3 or any(float(value) <= 0.0 for value in spacing_3d):
        raise ValueError("spacing_3d must contain positive (dz, dy, dx)")
    dz, dy, dx = spacing_3d
    if plane == "xz":
        return (dz, dx)
    if plane == "yz":
        return (dz, dy)
    if plane == "xy":
        return (dy, dx)
    raise ValueError(f"unknown plane {plane!r}; expected {PLANE_NAMES}")


def _all_indices(values, plane):
    return {
        "xz": jnp.arange(values.shape[1]),
        "yz": jnp.arange(values.shape[2]),
        "xy": jnp.arange(values.shape[0]),
    }[plane]


def extract_plane_sections(values, masks, plane, spacing_3d, *, indices=None):
    """Extract physical image-axis sections from ``values[z,y,x,...]``."""
    values = jnp.asarray(values)
    masks = jnp.asarray(masks, dtype=values.dtype)
    if values.ndim not in (3, 4):
        raise ValueError("values must have shape (z,y,x) or (z,y,x,channels)")
    if masks.shape != values.shape[:3]:
        raise ValueError("masks must have shape (z,y,x)")
    if plane not in PLANE_NAMES:
        raise ValueError(f"unknown plane {plane!r}; expected {PLANE_NAMES}")
    if indices is None:
        indices = _all_indices(values, plane)
    indices = jnp.asarray(indices, dtype=jnp.int32)
    if plane == "xz":
        sections = jnp.moveaxis(values, 1, 0)
        section_masks = jnp.moveaxis(masks, 1, 0)
    elif plane == "yz":
        sections = jnp.moveaxis(values, 2, 0)
        section_masks = jnp.moveaxis(masks, 2, 0)
    else:
        sections = values
        section_masks = masks
    return PlaneSections(
        values=sections[indices],
        masks=section_masks[indices],
        indices=indices,
        spacing=plane_spacing(spacing_3d, plane),
    )


def _weighted_mean(values, weights, epsilon):
    shape = (weights.shape[0],) + (1,) * (values.ndim - 1)
    expanded = weights.reshape(shape)
    return jnp.sum(values * expanded, axis=0) / (jnp.sum(weights) + epsilon)


def aggregate_section_values(per_section, support, *, epsilon=1.0e-8):
    support = jnp.asarray(support)
    equal_mean = jax.tree_util.tree_map(lambda values: jnp.mean(values, axis=0), per_section)
    equal_variance = jax.tree_util.tree_map(
        lambda values, mean: jnp.mean(jnp.square(values - mean), axis=0),
        per_section,
        equal_mean,
    )
    weighted_mean = jax.tree_util.tree_map(
        lambda values: _weighted_mean(values, support, epsilon), per_section
    )
    weighted_variance = jax.tree_util.tree_map(
        lambda values, mean: _weighted_mean(
            jnp.square(values - mean), support, epsilon
        ),
        per_section,
        weighted_mean,
    )
    return SectionAggregate(
        per_section=per_section,
        equal_mean=equal_mean,
        equal_variance=equal_variance,
        support_weighted_mean=weighted_mean,
        support_weighted_variance=weighted_variance,
        support=support,
    )


def aggregate_plane_descriptors(
    values,
    masks,
    plane,
    spacing_3d,
    descriptor,
    *,
    indices=None,
    epsilon=1.0e-8,
):
    """Map ``descriptor(section, mask, spacing)`` and aggregate its pytree."""
    sections = extract_plane_sections(
        values, masks, plane, spacing_3d, indices=indices
    )
    per_section = jax.lax.map(
        lambda inputs: descriptor(inputs[0], inputs[1], sections.spacing),
        (sections.values, sections.masks),
    )
    support = jnp.sum(sections.masks, axis=(1, 2))
    return aggregate_section_values(per_section, support, epsilon=epsilon)


def aggregate_orthogonal_descriptors(
    values,
    masks,
    spacing_3d,
    descriptor,
    *,
    indices=None,
    epsilon=1.0e-8,
):
    if indices is None:
        indices = {}
    return OrthogonalAggregates(
        **{
            plane: aggregate_plane_descriptors(
                values,
                masks,
                plane,
                spacing_3d,
                descriptor,
                indices=indices.get(plane),
                epsilon=epsilon,
            )
            for plane in PLANE_NAMES
        }
    )


def make_batched_line_geometry(
    roi_masks,
    spacing,
    *,
    angle_centers_degrees=DEFAULT_ANGLE_CENTERS_DEG,
    angle_offsets_degrees=DEFAULT_ANGLE_OFFSETS_DEG,
):
    """Build one padded line-geometry batch for different section masks."""
    roi_masks = onp.asarray(roi_masks, dtype=bool)
    if roi_masks.ndim != 3:
        raise ValueError("roi_masks must have shape (sections, axis0, axis1)")
    geometries = [
        make_line_geometry(
            mask,
            spacing,
            angle_centers_degrees=angle_centers_degrees,
            angle_offsets_degrees=angle_offsets_degrees,
        )
        for mask in roi_masks
    ]
    max_lines = max(geometry.lengths.shape[1] for geometry in geometries)
    max_samples = max(geometry.coordinates_axis0.shape[2] for geometry in geometries)
    coordinate_shape = (
        len(geometries),
        geometries[0].coordinates_axis0.shape[0],
        max_lines,
        max_samples,
    )
    coordinates0 = onp.zeros(coordinate_shape, onp.float32)
    coordinates1 = onp.zeros_like(coordinates0)
    lengths = onp.zeros(coordinate_shape[:-1], onp.int32)
    for index, geometry in enumerate(geometries):
        source0 = onp.asarray(geometry.coordinates_axis0)
        source1 = onp.asarray(geometry.coordinates_axis1)
        source_lengths = onp.asarray(geometry.lengths)
        coordinates0[index, :, : source0.shape[1], : source0.shape[2]] = source0
        coordinates1[index, :, : source1.shape[1], : source1.shape[2]] = source1
        lengths[index, :, : source_lengths.shape[1]] = source_lengths
    return BatchedLineGeometry(
        coordinates_axis0=jnp.asarray(coordinates0),
        coordinates_axis1=jnp.asarray(coordinates1),
        lengths=jnp.asarray(lengths),
        angles_degrees=jnp.stack([g.angles_degrees for g in geometries]),
        group_indices=jnp.stack([g.group_indices for g in geometries]),
        group_centers_degrees=jnp.stack(
            [g.group_centers_degrees for g in geometries]
        ),
        sample_spacing=jnp.stack([g.sample_spacing for g in geometries]),
    )


def _line_geometry_from_batched(arguments):
    return LineGeometry(*arguments)


def batched_directional_cld(boundaries, supports, geometry, **kwargs):
    return jax.vmap(
        lambda boundary, support, *parts: directional_cld(
            boundary, support, _line_geometry_from_batched(parts), **kwargs
        )
    )(boundaries, supports, *geometry)


def batched_directional_lineal_path(boundaries, supports, geometry, **kwargs):
    return jax.vmap(
        lambda boundary, support, *parts: directional_lineal_path(
            boundary, support, _line_geometry_from_batched(parts), **kwargs
        )
    )(boundaries, supports, *geometry)
