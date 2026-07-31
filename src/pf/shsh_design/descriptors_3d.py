"""SHSH descriptors aggregated over three orthogonal section families."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.shsh_design.descriptors import describe_slice, descriptor_loss
from src.pf.shsh_design.shsh import eta_to_shsh


PLANE_NAMES = ("xz", "yz", "xy")
COMPONENT_NAMES = ("correlations", "variogram", "variation")


class SliceIndices(NamedTuple):
    xz: tuple
    yz: tuple
    xy: tuple


class OrthogonalDescriptors(NamedTuple):
    xz: object
    yz: object
    xy: object


def _evenly_spaced_indices(length, count):
    if length < 1:
        raise ValueError("slice-axis length must be positive")
    count = min(int(count), length)
    if count < 1:
        raise ValueError("slice count must be positive")
    if count == 1:
        return (length // 2,)
    return tuple(
        round(index * (length - 1) / (count - 1))
        for index in range(count)
    )


def make_slice_indices(shape, roi, full=False):
    """Return fixed local indices for xz, yz, and xy section families."""
    nz, ny, nx, _ = shape
    z_start, z_stop, x_start, x_stop = roi
    if not (0 <= z_start < z_stop <= nz):
        raise ValueError(f"invalid z ROI {roi}")
    if not (0 <= x_start < x_stop <= nx):
        raise ValueError(f"invalid x ROI {roi}")
    z_count = z_stop - z_start
    x_count = x_stop - x_start
    if full:
        return SliceIndices(
            xz=tuple(range(ny)),
            yz=tuple(range(x_count)),
            xy=tuple(range(z_count)),
        )
    return SliceIndices(
        xz=tuple(range(ny)),
        yz=_evenly_spaced_indices(x_count, 16),
        xy=_evenly_spaced_indices(z_count, 12),
    )


def plane_sections(shsh_field, roi, plane, slice_indices):
    """Extract one static family of 2D sections from a 3D SHSH field."""
    z_start, z_stop, x_start, x_stop = roi
    cropped = shsh_field[z_start:z_stop, :, x_start:x_stop, :]
    if plane == "xz":
        sections = jnp.moveaxis(cropped, 1, 0)
    elif plane == "yz":
        sections = jnp.moveaxis(cropped, 2, 0)
    elif plane == "xy":
        sections = cropped
    else:
        raise ValueError(f"unknown plane {plane!r}; expected {PLANE_NAMES}")
    return sections[jnp.asarray(slice_indices, dtype=jnp.int32)]


def aggregate_plane_descriptors_from_shsh(
    shsh_field,
    roi,
    plane,
    slice_indices,
):
    """Average one 2D descriptor over parallel sections of one plane."""
    sections = plane_sections(shsh_field, roi, plane, slice_indices)
    per_section = jax.lax.map(describe_slice, sections)
    return jax.tree_util.tree_map(
        lambda values: jnp.mean(values, axis=0),
        per_section,
    )


def aggregate_orthogonal_descriptors(
    eta,
    basis,
    shape,
    roi,
    slice_indices,
):
    """Evaluate xz, yz, and xy descriptors from one continuous 3D field."""
    eta_grid = eta.reshape(shape)
    shsh_field = eta_to_shsh(eta_grid, basis)
    return OrthogonalDescriptors(
        xz=aggregate_plane_descriptors_from_shsh(
            shsh_field,
            roi,
            "xz",
            slice_indices.xz,
        ),
        yz=aggregate_plane_descriptors_from_shsh(
            shsh_field,
            roi,
            "yz",
            slice_indices.yz,
        ),
        xy=aggregate_plane_descriptors_from_shsh(
            shsh_field,
            roi,
            "xy",
            slice_indices.xy,
        ),
    )


def orthogonal_raw_components(candidate, target):
    """Return raw MSEs with shape (plane=3, component=3)."""
    rows = []
    for plane in PLANE_NAMES:
        terms = descriptor_loss(
            getattr(candidate, plane),
            getattr(target, plane),
        )
        rows.append(
            jnp.stack(
                (
                    terms.correlations,
                    terms.variogram,
                    terms.variation,
                )
            )
        )
    return jnp.stack(rows)
