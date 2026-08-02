"""Local statistical features for power-history identifiability probes."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.descriptors_lineal import axis_cld
from src.pf.microstructure.descriptors_scalar import local_agi_maps
from src.pf.microstructure.edge_fields import edge_fields_from_eta_section
from src.pf.statistical_design.config import DescriptorConfig
from src.pf.statistical_design.descriptors import StatisticalDescriptor


class IdentifiabilityProfiles(NamedTuple):
    local_log_mean_scale_by_x: jax.Array
    local_log_density_by_x: jax.Array
    local_cld_cdf_by_x: jax.Array


class IdentifiabilityFeatureGroups(NamedTuple):
    current: jax.Array
    local_scale: jax.Array
    local_density: jax.Array
    local_cld: jax.Array


class _LocalSectionFields(NamedTuple):
    log_scale_axis0: jax.Array
    log_scale_axis1: jax.Array
    count: jax.Array
    length: jax.Array
    weight: jax.Array


class _SectionCLD(NamedTuple):
    pdf_axis0: jax.Array
    pdf_axis1: jax.Array
    support: jax.Array


def _membership(length, number_of_bins, dtype):
    indices = jnp.minimum(
        jnp.arange(length) * number_of_bins // length,
        number_of_bins - 1,
    )
    return jax.nn.one_hot(indices, number_of_bins, dtype=dtype)


def _sample_membership(indices, length, number_of_bins, dtype):
    bins = jnp.minimum(indices * number_of_bins // length, number_of_bins - 1)
    return jax.nn.one_hot(bins, number_of_bins, dtype=dtype)


def _normalize_pdf(pdf, epsilon=1.0e-8):
    return pdf / (jnp.sum(pdf, axis=-1, keepdims=True) + epsilon)


def _local_section_fields(eta, spacing, config):
    fields = edge_fields_from_eta_section(
        eta,
        beta=config.beta,
        abs_epsilon=config.abs_epsilon,
    )
    local = local_agi_maps(fields, spacing, window=config.window)
    eps = jnp.asarray(1.0e-8, eta.dtype)
    weight = (1.0 - jnp.exp(-local.count_axis0)) * (
        1.0 - jnp.exp(-local.count_axis1)
    )
    return _LocalSectionFields(
        log_scale_axis0=jnp.log(local.agi_axis0 + eps),
        log_scale_axis1=jnp.log(local.agi_axis1 + eps),
        count=local.count_axis0 + local.count_axis1,
        length=local.length_axis0 + local.length_axis1,
        weight=weight,
    )


def _section_cld(eta, spacing, config):
    fields = edge_fields_from_eta_section(
        eta,
        beta=config.beta,
        abs_epsilon=config.abs_epsilon,
    )
    cld = axis_cld(
        fields,
        spacing,
        bin_centers=jnp.asarray(config.cld_bin_centers_um, eta.dtype),
        bandwidth=config.cld_bandwidth_um,
    )
    return _SectionCLD(
        pdf_axis0=cld.axis0[0],
        pdf_axis1=cld.axis1[0],
        support=jnp.sum(fields.cell_weight),
    )


def _xz_weighted_bins(values, weights, number_of_bins):
    membership = _membership(values.shape[-1], number_of_bins, values.dtype)
    numerator = jnp.einsum(
        "yzx,yzx,xb->b", values, weights, membership
    )
    denominator = jnp.einsum("yzx,xb->b", weights, membership)
    return numerator / (denominator + 1.0e-8), denominator


def _xz_sum_bins(values, number_of_bins):
    membership = _membership(values.shape[-1], number_of_bins, values.dtype)
    return jnp.einsum("yzx,xb->b", values, membership)


def _yz_weighted_bins(values, weights, local_indices, x_length, number_of_bins):
    membership = _sample_membership(
        jnp.asarray(local_indices), x_length, number_of_bins, values.dtype
    )
    numerator = jnp.einsum("s,s,sb->b", values, weights, membership)
    denominator = jnp.einsum("s,sb->b", weights, membership)
    return numerator / (denominator + 1.0e-8), denominator


def _yz_sum_bins(values, local_indices, x_length, number_of_bins):
    membership = _sample_membership(
        jnp.asarray(local_indices), x_length, number_of_bins, values.dtype
    )
    return jnp.einsum("s,sb->b", values, membership)


def describe_identifiability_profiles(
    eta,
    config: DescriptorConfig,
    *,
    x_bins=8,
):
    """Return control-aligned absolute scale, density, and directional CLD."""
    eta = jnp.asarray(eta)
    if eta.ndim != 4:
        raise ValueError("eta must have shape (z, y, x, orientations)")
    if int(x_bins) < 1:
        raise ValueError("x_bins must be positive")
    z_start, z_stop, x_start, x_stop = config.roi
    cropped = eta[z_start:z_stop, :, x_start:x_stop, :]
    if cropped.shape[2] < 2 * int(x_bins):
        raise ValueError("each identifiability x bin needs at least two cells")
    dz, dy, dx = config.spacing_um
    yz_local_indices = tuple(index - x_start for index in config.yz_x_indices)

    xz_sections = jnp.moveaxis(cropped, 1, 0)
    xz = jax.vmap(
        lambda section: _local_section_fields(section, (dz, dx), config)
    )(xz_sections)
    yz_sections = jnp.stack(
        tuple(cropped[:, :, index, :] for index in yz_local_indices), axis=0
    )
    yz = jax.vmap(
        lambda section: _local_section_fields(section, (dz, dy), config)
    )(yz_sections)

    xz_log_z, xz_weight = _xz_weighted_bins(
        xz.log_scale_axis0, xz.weight, int(x_bins)
    )
    xz_log_x, _ = _xz_weighted_bins(
        xz.log_scale_axis1, xz.weight, int(x_bins)
    )
    yz_weight = jnp.sum(yz.weight, axis=(1, 2))
    yz_log_z_section = jnp.sum(yz.log_scale_axis0 * yz.weight, axis=(1, 2)) / (
        yz_weight + 1.0e-8
    )
    yz_log_y_section = jnp.sum(yz.log_scale_axis1 * yz.weight, axis=(1, 2)) / (
        yz_weight + 1.0e-8
    )
    yz_log_z, yz_bin_weight = _yz_weighted_bins(
        yz_log_z_section,
        yz_weight,
        yz_local_indices,
        cropped.shape[2],
        int(x_bins),
    )
    yz_log_y, _ = _yz_weighted_bins(
        yz_log_y_section,
        yz_weight,
        yz_local_indices,
        cropped.shape[2],
        int(x_bins),
    )
    log_z = (xz_log_z * xz_weight + yz_log_z * yz_bin_weight) / (
        xz_weight + yz_bin_weight + 1.0e-8
    )
    local_log_mean_scale = (log_z + xz_log_x + yz_log_y) / 3.0

    xz_count = _xz_sum_bins(xz.count, int(x_bins))
    xz_length = _xz_sum_bins(xz.length, int(x_bins))
    yz_count_section = jnp.sum(yz.count, axis=(1, 2))
    yz_length_section = jnp.sum(yz.length, axis=(1, 2))
    yz_count = _yz_sum_bins(
        yz_count_section,
        yz_local_indices,
        cropped.shape[2],
        int(x_bins),
    )
    yz_length = _yz_sum_bins(
        yz_length_section,
        yz_local_indices,
        cropped.shape[2],
        int(x_bins),
    )
    rho_xz = xz_count / (xz_length + 1.0e-8)
    rho_yz = yz_count / (yz_length + 1.0e-8)
    local_log_density = 0.5 * (
        jnp.log(rho_xz + 1.0e-8) + jnp.log(rho_yz + 1.0e-8)
    )

    xz_pdf0 = []
    xz_pdf1 = []
    for index in range(int(x_bins)):
        first = index * cropped.shape[2] // int(x_bins)
        last = (index + 1) * cropped.shape[2] // int(x_bins)
        sections = jax.vmap(
            lambda section: _section_cld(section, (dz, dx), config)
        )(jnp.moveaxis(cropped[:, :, first:last, :], 1, 0))
        weight = sections.support[:, None]
        xz_pdf0.append(
            jnp.sum(sections.pdf_axis0 * weight, axis=0)
            / (jnp.sum(weight, axis=0) + 1.0e-8)
        )
        xz_pdf1.append(
            jnp.sum(sections.pdf_axis1 * weight, axis=0)
            / (jnp.sum(weight, axis=0) + 1.0e-8)
        )
    xz_pdf0 = _normalize_pdf(jnp.stack(xz_pdf0))
    xz_pdf1 = _normalize_pdf(jnp.stack(xz_pdf1))

    yz_cld = jax.vmap(lambda section: _section_cld(section, (dz, dy), config))(
        yz_sections
    )
    membership = _sample_membership(
        jnp.asarray(yz_local_indices),
        cropped.shape[2],
        int(x_bins),
        yz_cld.pdf_axis0.dtype,
    )
    weighted_support = yz_cld.support[:, None] * membership
    denominator = jnp.sum(weighted_support, axis=0)[:, None]
    yz_pdf0 = jnp.einsum(
        "sk,sb->bk", yz_cld.pdf_axis0 * yz_cld.support[:, None], membership
    ) / (denominator + 1.0e-8)
    yz_pdf1 = jnp.einsum(
        "sk,sb->bk", yz_cld.pdf_axis1 * yz_cld.support[:, None], membership
    ) / (denominator + 1.0e-8)
    yz_pdf0 = _normalize_pdf(yz_pdf0)
    yz_pdf1 = _normalize_pdf(yz_pdf1)
    pdf_z = _normalize_pdf(0.5 * (xz_pdf0 + yz_pdf0))
    local_cld_cdf = jnp.stack(
        (
            jnp.cumsum(pdf_z, axis=-1),
            jnp.cumsum(xz_pdf1, axis=-1),
            jnp.cumsum(yz_pdf1, axis=-1),
        ),
        axis=1,
    )
    return IdentifiabilityProfiles(
        local_log_mean_scale_by_x=local_log_mean_scale,
        local_log_density_by_x=local_log_density,
        local_cld_cdf_by_x=local_cld_cdf,
    )


def _balanced_group(value, scale=1.0):
    flattened = jnp.ravel(value) / jnp.asarray(scale, value.dtype)
    return flattened / jnp.sqrt(jnp.asarray(flattened.size, value.dtype))


def identifiability_feature_groups(
    descriptor: StatisticalDescriptor,
    profiles: IdentifiabilityProfiles,
    *,
    target_validity_xz,
    target_validity_yz,
):
    """Build group-balanced features matching the current loss plus ablations."""
    log_two = jnp.log(jnp.asarray(2.0, descriptor.density.dtype))
    aspect = jnp.concatenate(
        (
            descriptor.aspect_xz_by_x
            * jnp.sqrt(jnp.maximum(target_validity_xz, 0.0)),
            descriptor.aspect_yz_by_x
            * jnp.sqrt(jnp.maximum(target_validity_yz, 0.0)),
        )
    )
    validity = jnp.concatenate(
        (descriptor.validity_xz_by_x, descriptor.validity_yz_by_x)
    )
    current = jnp.concatenate(
        (
            _balanced_group(aspect, log_two),
            _balanced_group(descriptor.scale_cdf),
            _balanced_group(jnp.log(descriptor.density + 1.0e-8)),
            _balanced_group(descriptor.melt_coverage_by_x),
            _balanced_group(validity),
            _balanced_group(descriptor.quality),
        )
    )
    return IdentifiabilityFeatureGroups(
        current=current,
        local_scale=_balanced_group(
            profiles.local_log_mean_scale_by_x, log_two
        ),
        local_density=_balanced_group(profiles.local_log_density_by_x),
        local_cld=_balanced_group(profiles.local_cld_cdf_by_x),
    )
