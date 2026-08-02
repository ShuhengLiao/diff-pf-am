"""Shared XZ/YZ statistical descriptor bundle for both design stages."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.descriptors_lineal import axis_cld
from src.pf.microstructure.descriptors_scalar import (
    coverage_statistics,
    intercept_statistics,
    local_agi_maps,
)
from src.pf.microstructure.edge_fields import edge_fields_from_eta_section
from src.pf.statistical_design.config import DescriptorConfig


class StatisticalDescriptor(NamedTuple):
    aspect_xz_by_x: jax.Array
    aspect_yz_by_x: jax.Array
    equiaxedness_xz_by_x: jax.Array
    equiaxedness_yz_by_x: jax.Array
    scale_cdf: jax.Array
    cdf_z: jax.Array
    cdf_x: jax.Array
    cdf_y: jax.Array
    density: jax.Array
    agi_zxy: jax.Array
    validity_xz_by_x: jax.Array
    validity_yz_by_x: jax.Array
    quality: jax.Array
    melt_coverage_by_x: jax.Array
    melt_coverage: jax.Array
    solid_support: jax.Array


class _SectionDescriptor(NamedTuple):
    aspect: jax.Array
    validity: jax.Array
    count_pdf_axis0: jax.Array
    count_pdf_axis1: jax.Array
    density: jax.Array
    agi_axis0: jax.Array
    agi_axis1: jax.Array
    quality: jax.Array
    support: jax.Array


class XYHoldoutDescriptor(NamedTuple):
    density_by_z: jax.Array
    density: jax.Array
    agi_yx: jax.Array
    cdf_y: jax.Array
    cdf_x: jax.Array
    solid_support: jax.Array


def _bin_profile(values, weights, number_of_bins, epsilon=1.0e-8):
    """Support-weighted static pooling along the final array axis."""
    length = values.shape[-1]
    indices = jnp.minimum(
        jnp.arange(length) * number_of_bins // length,
        number_of_bins - 1,
    )
    membership = jax.nn.one_hot(indices, number_of_bins, dtype=values.dtype)
    numerator = jnp.einsum("...x,...x,xb->...b", values, weights, membership)
    denominator = jnp.einsum("...x,xb->...b", weights, membership)
    return numerator / (denominator + epsilon), denominator


def _normalize_pdf(pdf, epsilon=1.0e-8):
    return pdf / (jnp.sum(pdf, axis=-1, keepdims=True) + epsilon)


def _describe_section(eta, spacing, config: DescriptorConfig):
    fields = edge_fields_from_eta_section(
        eta,
        beta=config.beta,
        abs_epsilon=config.abs_epsilon,
    )
    local = local_agi_maps(fields, spacing, window=config.window)
    eps = jnp.asarray(1.0e-8, eta.dtype)
    aspect = jnp.log(
        (local.agi_axis0 + eps) / (local.agi_axis1 + eps)
    )
    validity = (1.0 - jnp.exp(-local.count_axis0)) * (
        1.0 - jnp.exp(-local.count_axis1)
    )
    cld = axis_cld(
        fields,
        spacing,
        bin_centers=jnp.asarray(config.cld_bin_centers_um, eta.dtype),
        bandwidth=config.cld_bandwidth_um,
    )
    intercepts = intercept_statistics(fields, spacing)
    coverage = coverage_statistics(fields)
    return _SectionDescriptor(
        aspect=aspect,
        validity=validity,
        count_pdf_axis0=cld.axis0[0],
        count_pdf_axis1=cld.axis1[0],
        density=intercepts.density,
        agi_axis0=intercepts.agi_axis0,
        agi_axis1=intercepts.agi_axis1,
        quality=jnp.stack(
            (
                coverage.solid_fraction,
                coverage.low_q_fraction,
                coverage.unresolved_interior_entropy,
            )
        ),
        support=jnp.sum(fields.cell_weight),
    )


def _support_mean(values, support, axis=0, epsilon=1.0e-8):
    support = jnp.asarray(support, values.dtype)
    shape = support.shape + (1,) * (values.ndim - support.ndim)
    expanded = support.reshape(shape)
    return jnp.sum(values * expanded, axis=axis) / (
        jnp.sum(expanded, axis=axis) + epsilon
    )


def describe_statistical_volume(
    eta,
    config: DescriptorConfig,
    *,
    melt_coverage_by_x=None,
    melt_coverage=None,
):
    """Describe one ``eta[z,y,x,K]`` volume using shared XZ/YZ statistics."""
    eta = jnp.asarray(eta)
    if eta.ndim != 4:
        raise ValueError("eta must have shape (z, y, x, orientations)")
    z_start, z_stop, x_start, x_stop = config.roi
    cropped = eta[z_start:z_stop, :, x_start:x_stop, :]
    dz, dy, dx = config.spacing_um
    yz_local_indices = tuple(index - x_start for index in config.yz_x_indices)
    if any(index < 0 or index >= cropped.shape[2] for index in yz_local_indices):
        raise ValueError("yz_x_indices must lie inside roi")

    xz_sections = jnp.moveaxis(cropped, 1, 0)
    xz = jax.vmap(lambda section: _describe_section(section, (dz, dx), config))(
        xz_sections
    )
    yz_sections = jnp.stack(
        tuple(cropped[:, :, index, :] for index in yz_local_indices), axis=0
    )
    yz = jax.vmap(lambda section: _describe_section(section, (dz, dy), config))(
        yz_sections
    )

    xz_weights = xz.validity
    aspect_xz_cells = jnp.sum(xz.aspect * xz_weights, axis=(0, 1)) / (
        jnp.sum(xz_weights, axis=(0, 1)) + 1.0e-8
    )
    validity_xz_cells = jnp.mean(xz.validity, axis=(0, 1))
    aspect_xz, _ = _bin_profile(
        aspect_xz_cells,
        validity_xz_cells,
        config.x_bins,
    )
    validity_xz, _ = _bin_profile(
        validity_xz_cells,
        jnp.ones_like(validity_xz_cells),
        config.x_bins,
    )

    yz_numerator = jnp.sum(yz.aspect * yz.validity, axis=(1, 2))
    yz_denominator = jnp.sum(yz.validity, axis=(1, 2))
    aspect_yz = yz_numerator / (yz_denominator + 1.0e-8)
    validity_yz = jnp.mean(yz.validity, axis=(1, 2))

    xz_pdf0 = _support_mean(xz.count_pdf_axis0, xz.support)
    xz_pdf1 = _support_mean(xz.count_pdf_axis1, xz.support)
    yz_pdf0 = _support_mean(yz.count_pdf_axis0, yz.support)
    yz_pdf1 = _support_mean(yz.count_pdf_axis1, yz.support)
    cdf_z = jnp.cumsum(_normalize_pdf(0.5 * (xz_pdf0 + yz_pdf0)))
    cdf_x = jnp.cumsum(_normalize_pdf(xz_pdf1))
    cdf_y = jnp.cumsum(_normalize_pdf(yz_pdf1))
    scale_cdf = (cdf_z + cdf_x + cdf_y) / 3.0

    density_values = jnp.concatenate((xz.density, yz.density))
    density_support = jnp.concatenate((xz.support, yz.support))
    density = jnp.sum(density_values * density_support) / (
        jnp.sum(density_support) + 1.0e-8
    )
    agi_z = 0.5 * (
        _support_mean(xz.agi_axis0, xz.support)
        + _support_mean(yz.agi_axis0, yz.support)
    )
    agi_x = _support_mean(xz.agi_axis1, xz.support)
    agi_y = _support_mean(yz.agi_axis1, yz.support)
    quality = _support_mean(xz.quality, xz.support)
    solid_support = jnp.sum(xz.support)

    if melt_coverage_by_x is None:
        melt_coverage_by_x = jnp.zeros((config.x_bins,), eta.dtype)
    if melt_coverage is None:
        melt_coverage = jnp.asarray(0.0, eta.dtype)
    log_two = jnp.log(jnp.asarray(2.0, eta.dtype))
    return StatisticalDescriptor(
        aspect_xz_by_x=aspect_xz,
        aspect_yz_by_x=aspect_yz,
        equiaxedness_xz_by_x=jnp.exp(-jnp.square(aspect_xz / log_two)),
        equiaxedness_yz_by_x=jnp.exp(-jnp.square(aspect_yz / log_two)),
        scale_cdf=scale_cdf,
        cdf_z=cdf_z,
        cdf_x=cdf_x,
        cdf_y=cdf_y,
        density=density,
        agi_zxy=jnp.stack((agi_z, agi_x, agi_y)),
        validity_xz_by_x=validity_xz,
        validity_yz_by_x=validity_yz,
        quality=quality,
        melt_coverage_by_x=jnp.asarray(melt_coverage_by_x, eta.dtype),
        melt_coverage=jnp.asarray(melt_coverage, eta.dtype),
        solid_support=solid_support,
    )


def describe_statistical_batch(
    eta_batch,
    config: DescriptorConfig,
    *,
    melt_coverage_by_x=None,
    melt_coverage=None,
):
    eta_batch = jnp.asarray(eta_batch)
    if eta_batch.ndim != 5:
        raise ValueError("eta_batch must have shape (seed, z, y, x, orientations)")
    if melt_coverage_by_x is None:
        melt_coverage_by_x = jnp.zeros((config.x_bins,), eta_batch.dtype)
    if melt_coverage is None:
        melt_coverage = jnp.asarray(0.0, eta_batch.dtype)
    return jax.vmap(
        lambda eta: describe_statistical_volume(
            eta,
            config,
            melt_coverage_by_x=melt_coverage_by_x,
            melt_coverage=melt_coverage,
        )
    )(eta_batch)


def describe_xy_holdout(eta, config: DescriptorConfig):
    """Return XY statistics for validation only; these never enter training loss."""
    eta = jnp.asarray(eta)
    if eta.ndim != 4:
        raise ValueError("eta must have shape (z, y, x, orientations)")
    z_start, z_stop, x_start, x_stop = config.roi
    cropped = eta[z_start:z_stop, :, x_start:x_stop, :]
    _, dy, dx = config.spacing_um
    sections = jax.vmap(
        lambda section: _describe_section(section, (dy, dx), config)
    )(cropped)
    pdf_y = _support_mean(sections.count_pdf_axis0, sections.support)
    pdf_x = _support_mean(sections.count_pdf_axis1, sections.support)
    return XYHoldoutDescriptor(
        density_by_z=sections.density,
        density=_support_mean(sections.density, sections.support),
        agi_yx=jnp.stack(
            (
                _support_mean(sections.agi_axis0, sections.support),
                _support_mean(sections.agi_axis1, sections.support),
            )
        ),
        cdf_y=jnp.cumsum(_normalize_pdf(pdf_y)),
        cdf_x=jnp.cumsum(_normalize_pdf(pdf_x)),
        solid_support=jnp.sum(sections.support),
    )
