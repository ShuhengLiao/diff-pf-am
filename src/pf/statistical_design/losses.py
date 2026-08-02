"""One statistical morphology loss shared by same- and different-init."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.microstructure.losses import smooth_wasserstein1, validity_weighted_mse
from src.pf.statistical_design.descriptors import StatisticalDescriptor


class StatisticalReference(NamedTuple):
    descriptor: StatisticalDescriptor
    allowed_variance: StatisticalDescriptor
    mode: jax.Array


class StatisticalLossComponents(NamedTuple):
    total: jax.Array
    base: jax.Array
    aspect: jax.Array
    scale: jax.Array
    density: jax.Array
    melt: jax.Array
    validity: jax.Array
    quality: jax.Array
    seed_variance: jax.Array


def _tree_mean(tree):
    return jax.tree_util.tree_map(lambda value: jnp.mean(value, axis=0), tree)


def _tree_variance(tree):
    return jax.tree_util.tree_map(lambda value: jnp.var(value, axis=0), tree)


def _zero_descriptor_like(descriptor):
    return jax.tree_util.tree_map(jnp.zeros_like, descriptor)


def make_same_init_reference(target: StatisticalDescriptor):
    return StatisticalReference(
        descriptor=target,
        allowed_variance=_zero_descriptor_like(target),
        mode=jnp.asarray(0, jnp.int32),
    )


def make_equiaxed_design_reference(baseline_ensemble: StatisticalDescriptor):
    mean = _tree_mean(baseline_ensemble)
    variance = _tree_variance(baseline_ensemble)
    mean = mean._replace(
        aspect_xz_by_x=jnp.zeros_like(mean.aspect_xz_by_x),
        aspect_yz_by_x=jnp.zeros_like(mean.aspect_yz_by_x),
        equiaxedness_xz_by_x=jnp.ones_like(mean.equiaxedness_xz_by_x),
        equiaxedness_yz_by_x=jnp.ones_like(mean.equiaxedness_yz_by_x),
    )
    return StatisticalReference(
        descriptor=mean,
        allowed_variance=variance,
        mode=jnp.asarray(1, jnp.int32),
    )


def _variance_excess(candidate, allowed, epsilon):
    variance = jnp.var(candidate, axis=0)
    ratio = variance / (jax.lax.stop_gradient(allowed) + epsilon)
    return jnp.mean(jnp.square(jax.nn.relu(ratio - 1.0)))


def _single_seed_components(candidate, target):
    log_two = jnp.log(jnp.asarray(2.0, candidate.aspect_xz_by_x.dtype))
    aspect_xz = validity_weighted_mse(
        candidate.aspect_xz_by_x / log_two,
        target.aspect_xz_by_x / log_two,
        target.validity_xz_by_x,
    )
    aspect_yz = validity_weighted_mse(
        candidate.aspect_yz_by_x / log_two,
        target.aspect_yz_by_x / log_two,
        target.validity_yz_by_x,
    )
    aspect = 0.5 * (aspect_xz + aspect_yz)
    centers = jnp.arange(2.0, 162.0, 2.0, dtype=candidate.scale_cdf.dtype)
    scale = smooth_wasserstein1(candidate.scale_cdf, target.scale_cdf, centers) / 160.0
    density = jnp.square(
        jnp.log((candidate.density + 1.0e-8) / (target.density + 1.0e-8))
    )
    melt = jnp.mean(
        jnp.square(candidate.melt_coverage_by_x - target.melt_coverage_by_x)
    )
    validity = 0.5 * (
        jnp.mean(jnp.square(candidate.validity_xz_by_x - target.validity_xz_by_x))
        + jnp.mean(jnp.square(candidate.validity_yz_by_x - target.validity_yz_by_x))
    )
    quality = jnp.mean(jnp.square(candidate.quality - target.quality))
    guards = jnp.mean(jnp.stack((scale, density, melt, validity, quality)))
    base = aspect + 0.5 * guards
    return jnp.stack((base, aspect, scale, density, melt, validity, quality))


def statistical_morphology_loss(
    candidate: StatisticalDescriptor,
    reference: StatisticalReference,
    *,
    include_seed_variance,
    variance_epsilon=1.0e-6,
):
    """Evaluate the common objective; candidate always has a leading seed axis."""
    per_seed = jax.vmap(
        lambda descriptor: _single_seed_components(
            descriptor, reference.descriptor
        )
    )(candidate)
    base, aspect, scale, density, melt, validity, quality = jnp.mean(
        per_seed, axis=0
    )

    variance_terms = jnp.stack(
        (
            _variance_excess(
                candidate.aspect_xz_by_x,
                reference.allowed_variance.aspect_xz_by_x,
                variance_epsilon,
            ),
            _variance_excess(
                candidate.aspect_yz_by_x,
                reference.allowed_variance.aspect_yz_by_x,
                variance_epsilon,
            ),
            _variance_excess(
                candidate.scale_cdf,
                reference.allowed_variance.scale_cdf,
                variance_epsilon,
            ),
            _variance_excess(
                candidate.density,
                reference.allowed_variance.density,
                variance_epsilon,
            ),
        )
    )
    seed_variance = jnp.mean(variance_terms)
    include = jnp.asarray(include_seed_variance, base.dtype)
    total = base + include * 0.25 * seed_variance
    return StatisticalLossComponents(
        total=total,
        base=base,
        aspect=aspect,
        scale=scale,
        density=density,
        melt=melt,
        validity=validity,
        quality=quality,
        seed_variance=seed_variance,
    )
