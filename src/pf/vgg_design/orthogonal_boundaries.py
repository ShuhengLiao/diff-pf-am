"""Edge-centered grain boundaries on selected XZ, YZ, and XY sections."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.calibration import boundary
from src.pf.shsh_design import config as problem_config
from src.pf.shsh_design.descriptors_3d import (
    PLANE_NAMES,
    SliceIndices,
    make_slice_indices,
)
from src.pf.vgg_design import config


DEFAULT_SHAPE = (
    problem_config.NZ,
    problem_config.NY,
    problem_config.NX,
    problem_config.NUM_ORIENTATIONS,
)
VGG_INPUT_SHAPES = {
    "xz": (128, 880),
    "yz": (128, 293),
    "xy": (293, 880),
}


class PlaneBoundaries(NamedTuple):
    xz: object
    yz: object
    xy: object


def selected_slice_indices(roi, *, full=False):
    """Reuse the SHSH orthogonal selection on the fixed target ROI."""
    return make_slice_indices(DEFAULT_SHAPE, roi, full=full)


def plane_eta_sections(eta, roi, plane, slice_indices, *, shape=DEFAULT_SHAPE):
    """Extract selected eta sections with physical axes in image order."""
    z_start, z_stop, x_start, x_stop = (int(value) for value in roi)
    values = jnp.asarray(eta).reshape(shape)
    cropped = values[z_start:z_stop, :, x_start:x_stop, :]
    if plane == "xz":
        sections = jnp.moveaxis(cropped, 1, 0)
    elif plane == "yz":
        sections = jnp.moveaxis(cropped, 2, 0)
    elif plane == "xy":
        sections = cropped
    else:
        raise ValueError(f"unknown plane {plane!r}; expected {PLANE_NAMES}")
    return sections[jnp.asarray(slice_indices, dtype=jnp.int32)]


def _soft_plane(eta, roi, plane, slice_indices, beta, shape, epsilon):
    sections = plane_eta_sections(
        eta,
        roi,
        plane,
        slice_indices,
        shape=shape,
    )
    norms = jnp.maximum(
        jnp.linalg.norm(sections, axis=-1, keepdims=True),
        jnp.asarray(epsilon, dtype=sections.dtype),
    )
    probabilities = jax.nn.softmax(
        jnp.asarray(beta, dtype=sections.dtype) * sections / norms,
        axis=-1,
    )
    return jax.vmap(
        lambda values: boundary.soft_boundary_from_probs(
            values,
            boundary_renderer=boundary.EDGE_CENTERED_RENDERER,
        )
    )(probabilities)


def _hard_plane(eta, roi, plane, slice_indices, shape):
    sections = plane_eta_sections(
        eta,
        roi,
        plane,
        slice_indices,
        shape=shape,
    )
    orientation_ids = jnp.argmax(sections, axis=-1)
    return jax.vmap(
        lambda values: boundary.hard_boundary_from_ids(
            values,
            boundary_renderer=boundary.EDGE_CENTERED_RENDERER,
        )
    )(orientation_ids)


def soft_orthogonal_boundaries(
    eta,
    roi,
    slice_indices,
    beta,
    *,
    shape=DEFAULT_SHAPE,
    epsilon=config.BOUNDARY_EPSILON,
):
    """Render differentiable boundaries for three orthogonal plane families."""
    return PlaneBoundaries(
        **{
            plane: _soft_plane(
                eta,
                roi,
                plane,
                getattr(slice_indices, plane),
                beta,
                shape,
                epsilon,
            )
            for plane in PLANE_NAMES
        }
    )


def hard_orthogonal_boundaries(
    eta,
    roi,
    slice_indices,
    *,
    shape=DEFAULT_SHAPE,
):
    """Render argmax-ID boundaries for three orthogonal plane families."""
    return PlaneBoundaries(
        **{
            plane: _hard_plane(
                eta,
                roi,
                plane,
                getattr(slice_indices, plane),
                shape,
            )
            for plane in PLANE_NAMES
        }
    )


def expected_boundary_shapes(roi, slice_indices):
    """Return batch and native edge-grid shapes for each plane."""
    z_start, z_stop, x_start, x_stop = (int(value) for value in roi)
    z_count = z_stop - z_start
    x_count = x_stop - x_start
    dimensions = {
        "xz": (z_count, x_count),
        "yz": (z_count, problem_config.NY),
        "xy": (problem_config.NY, x_count),
    }
    return {
        plane: (
            len(getattr(slice_indices, plane)),
            2 * dimensions[plane][0] + 1,
            2 * dimensions[plane][1] + 1,
        )
        for plane in PLANE_NAMES
    }

