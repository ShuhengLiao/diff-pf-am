"""Shared differentiable cell and face fields for 2-D microstructure statistics."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class EdgeFields2D(NamedTuple):
    probabilities: jax.Array
    q: jax.Array
    solid: jax.Array
    roi: jax.Array
    cell_weight: jax.Array
    edge_axis1: jax.Array
    edge_axis0: jax.Array
    valid_axis1: jax.Array
    valid_axis0: jax.Array


def smooth_abs(values, epsilon=0.0):
    """Return exact absolute value or its zero-centered smooth approximation."""
    values = jnp.asarray(values)
    if float(epsilon) <= 0.0:
        return jnp.abs(values)
    eps = jnp.asarray(epsilon, dtype=values.dtype)
    return jnp.sqrt(values * values + eps * eps) - eps


def _validated_roi(roi_mask, shape, dtype):
    if roi_mask is None:
        return jnp.ones(shape, dtype=dtype)
    roi = jnp.asarray(roi_mask, dtype=dtype)
    if roi.shape != shape:
        raise ValueError(f"roi_mask shape {roi.shape} != section shape {shape}")
    return roi


def edge_fields_from_probabilities(
    probabilities,
    roi_mask=None,
    *,
    q=None,
    solid=None,
    abs_epsilon=0.0,
):
    """Build face TV fields from orientation probabilities.

    Probability differences are evaluated before the two adjacent cell weights
    are applied, so neither the ROI perimeter nor a solid/liquid interface is
    interpreted as a grain boundary.
    """
    probabilities = jnp.asarray(probabilities)
    if probabilities.ndim != 3:
        raise ValueError(
            "probabilities must have shape (axis0, axis1, orientations)"
        )
    if probabilities.shape[-1] < 1:
        raise ValueError("probabilities must contain at least one orientation")
    cell_shape = probabilities.shape[:2]
    dtype = probabilities.dtype
    roi = _validated_roi(roi_mask, cell_shape, dtype)
    if q is None:
        q_values = jnp.ones(cell_shape, dtype=dtype)
    else:
        q_values = jnp.asarray(q, dtype=dtype)
        if q_values.shape != cell_shape:
            raise ValueError(f"q shape {q_values.shape} != section shape {cell_shape}")
    if solid is None:
        solid_values = jnp.ones(cell_shape, dtype=dtype)
    else:
        solid_values = jnp.asarray(solid, dtype=dtype)
        if solid_values.shape != cell_shape:
            raise ValueError(
                f"solid shape {solid_values.shape} != section shape {cell_shape}"
            )

    cell_weight = roi * solid_values
    valid_axis1 = cell_weight[:, 1:] * cell_weight[:, :-1]
    valid_axis0 = cell_weight[1:, :] * cell_weight[:-1, :]
    delta_axis1 = probabilities[:, 1:, :] - probabilities[:, :-1, :]
    delta_axis0 = probabilities[1:, :, :] - probabilities[:-1, :, :]
    raw_axis1 = 0.5 * jnp.sum(
        smooth_abs(delta_axis1, abs_epsilon), axis=-1
    )
    raw_axis0 = 0.5 * jnp.sum(
        smooth_abs(delta_axis0, abs_epsilon), axis=-1
    )
    return EdgeFields2D(
        probabilities=probabilities,
        q=q_values,
        solid=solid_values,
        roi=roi,
        cell_weight=cell_weight,
        edge_axis1=raw_axis1 * valid_axis1,
        edge_axis0=raw_axis0 * valid_axis0,
        valid_axis1=valid_axis1,
        valid_axis0=valid_axis0,
    )


def edge_fields_from_eta_section(
    eta,
    roi_mask=None,
    *,
    beta,
    norm_epsilon=1.0e-3,
    liquid_q_max=1.0e-3,
    solid_tau=2.5e-4,
    abs_epsilon=0.0,
):
    """Convert ``eta[axis0, axis1, orientation]`` to shared edge fields."""
    eta = jnp.asarray(eta)
    if eta.ndim != 3:
        raise ValueError("eta must have shape (axis0, axis1, orientations)")
    if float(beta) <= 0.0:
        raise ValueError("beta must be positive")
    if float(norm_epsilon) <= 0.0 or float(solid_tau) <= 0.0:
        raise ValueError("norm_epsilon and solid_tau must be positive")
    q = jnp.sum(eta * eta, axis=-1)
    norm = jnp.maximum(
        jnp.linalg.norm(eta, axis=-1, keepdims=True),
        jnp.asarray(norm_epsilon, dtype=eta.dtype),
    )
    probabilities = jax.nn.softmax(
        jnp.asarray(beta, dtype=eta.dtype) * eta / norm,
        axis=-1,
    )
    solid = jax.nn.sigmoid(
        (q - jnp.asarray(liquid_q_max, dtype=eta.dtype))
        / jnp.asarray(solid_tau, dtype=eta.dtype)
    )
    return edge_fields_from_probabilities(
        probabilities,
        roi_mask,
        q=q,
        solid=solid,
        abs_epsilon=abs_epsilon,
    )


def edge_fields_from_orientation_ids(
    orientation_ids,
    roi_mask=None,
    *,
    num_orientations=None,
):
    """Build hard 0/1 reference edge fields from an orientation-ID image."""
    orientation_ids = jnp.asarray(orientation_ids)
    if orientation_ids.ndim != 2:
        raise ValueError("orientation_ids must be two-dimensional")
    if num_orientations is None:
        num_orientations = int(jnp.max(orientation_ids)) + 1
    if int(num_orientations) < 1:
        raise ValueError("num_orientations must be positive")
    probabilities = jax.nn.one_hot(
        orientation_ids,
        int(num_orientations),
        dtype=jnp.float32,
    )
    return edge_fields_from_probabilities(probabilities, roi_mask)
