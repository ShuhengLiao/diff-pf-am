"""Differentiable orientation-fraction and SHSH texture descriptors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.descriptors_correlation import (
    CorrelationDescriptor,
    masked_fft_correlations,
)
from src.pf.microstructure.edge_fields import EdgeFields2D


class TextureDescriptors(NamedTuple):
    orientation_fractions: jax.Array
    texture_field: jax.Array
    global_texture: jax.Array
    correlations: CorrelationDescriptor


def orientation_fractions(probabilities, cell_weight, *, epsilon=1.0e-8):
    probabilities = jnp.asarray(probabilities)
    cell_weight = jnp.asarray(cell_weight, dtype=probabilities.dtype)
    if probabilities.shape[:2] != cell_weight.shape:
        raise ValueError("probabilities and cell_weight spatial shapes must match")
    fractions = jnp.sum(
        probabilities * cell_weight[..., None], axis=(0, 1)
    ) / (jnp.sum(cell_weight) + epsilon)
    return fractions / (jnp.sum(fractions) + epsilon)


def texture_field(probabilities, basis):
    probabilities = jnp.asarray(probabilities)
    basis = jnp.asarray(basis, dtype=probabilities.dtype)
    if basis.ndim != 2 or basis.shape[0] != probabilities.shape[-1]:
        raise ValueError("basis must have shape (orientations, texture_modes)")
    return probabilities @ basis


def global_texture(texture, cell_weight, *, epsilon=1.0e-8):
    texture = jnp.asarray(texture)
    cell_weight = jnp.asarray(cell_weight, dtype=texture.dtype)
    return jnp.sum(texture * cell_weight[..., None], axis=(0, 1)) / (
        jnp.sum(cell_weight) + epsilon
    )


def describe_texture(
    fields: EdgeFields2D,
    basis,
    *,
    correlation_radius=8,
    epsilon=1.0e-8,
):
    texture = texture_field(fields.probabilities, basis)
    return TextureDescriptors(
        orientation_fractions=orientation_fractions(
            fields.probabilities, fields.cell_weight, epsilon=epsilon
        ),
        texture_field=texture,
        global_texture=global_texture(texture, fields.cell_weight, epsilon=epsilon),
        correlations=masked_fft_correlations(
            texture,
            fields.cell_weight,
            radius=correlation_radius,
            normalize=False,
            epsilon=epsilon,
        ),
    )
