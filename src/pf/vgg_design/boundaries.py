"""XZ edge-centered grain-boundary observations for every y section."""

import jax
import jax.numpy as jnp

from src.pf.calibration import boundary
from src.pf.shsh_design import config as problem_config
from src.pf.vgg_design import config


DEFAULT_SHAPE = (
    problem_config.NZ,
    problem_config.NY,
    problem_config.NX,
    problem_config.NUM_ORIENTATIONS,
)


def edge_centered_roi_slices(roi):
    """Map a cell-centered ``(z0, z1, x0, x1)`` ROI to edge-grid slices."""
    z_start, z_stop, x_start, x_stop = (int(value) for value in roi)
    if not (0 <= z_start < z_stop <= problem_config.NZ):
        raise ValueError(f"invalid z ROI {roi}")
    if not (0 <= x_start < x_stop <= problem_config.NX):
        raise ValueError(f"invalid x ROI {roi}")
    return (
        slice(2 * z_start, 2 * z_stop + 1),
        slice(2 * x_start, 2 * x_stop + 1),
    )


def edge_centered_roi_shape(roi):
    """Return the native edge-centered image shape for one ROI section."""
    z_slice, x_slice = edge_centered_roi_slices(roi)
    return (
        z_slice.stop - z_slice.start,
        x_slice.stop - x_slice.start,
    )


def _xz_eta_sections(eta, shape):
    eta_grid = jnp.asarray(eta).reshape(shape)
    return jnp.moveaxis(eta_grid, 1, 0)


def soft_xz_boundaries(
    eta,
    roi,
    beta,
    *,
    shape=DEFAULT_SHAPE,
    epsilon=config.BOUNDARY_EPSILON,
):
    """Render all y-indexed XZ sections from differentiable eta values."""
    sections = _xz_eta_sections(eta, shape)
    norms = jnp.maximum(
        jnp.linalg.norm(sections, axis=-1, keepdims=True),
        jnp.asarray(epsilon, dtype=sections.dtype),
    )
    probabilities = jax.nn.softmax(
        jnp.asarray(beta, dtype=sections.dtype) * sections / norms,
        axis=-1,
    )
    rendered = jax.vmap(
        lambda values: boundary.soft_boundary_from_probs(
            values,
            boundary_renderer=boundary.EDGE_CENTERED_RENDERER,
        )
    )(probabilities)
    z_slice, x_slice = edge_centered_roi_slices(roi)
    return rendered[:, z_slice, x_slice]


def hard_xz_boundaries(eta, roi, *, shape=DEFAULT_SHAPE):
    """Render argmax-ID edge-centered boundaries for every XZ section."""
    sections = _xz_eta_sections(eta, shape)
    orientation_ids = jnp.argmax(sections, axis=-1)
    rendered = jax.vmap(
        lambda ids: boundary.hard_boundary_from_ids(
            ids,
            boundary_renderer=boundary.EDGE_CENTERED_RENDERER,
        )
    )(orientation_ids)
    z_slice, x_slice = edge_centered_roi_slices(roi)
    return rendered[:, z_slice, x_slice]
