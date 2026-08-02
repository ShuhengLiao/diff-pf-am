"""Composable differentiable loss primitives for microstructure descriptors."""

import jax
import jax.numpy as jnp


def squared_error(candidate, target):
    difference = jnp.asarray(candidate) - jnp.asarray(target)
    return jnp.mean(difference * difference)


def log_ratio_loss(candidate, target, *, epsilon=1.0e-8):
    candidate = jnp.asarray(candidate)
    target = jnp.asarray(target, dtype=candidate.dtype)
    difference = jnp.log((candidate + epsilon) / (target + epsilon))
    return jnp.mean(difference * difference)


def validity_weighted_mse(candidate, target, validity, *, epsilon=1.0e-8):
    candidate = jnp.asarray(candidate)
    target = jnp.asarray(target, dtype=candidate.dtype)
    validity = jnp.asarray(validity, dtype=candidate.dtype)
    return jnp.sum(validity * jnp.square(candidate - target)) / (
        jnp.sum(validity) + epsilon
    )


def smooth_wasserstein1(
    candidate_cdf,
    target_cdf,
    bin_centers,
    *,
    smooth_epsilon=1.0e-6,
):
    candidate = jnp.asarray(candidate_cdf)
    target = jnp.asarray(target_cdf, dtype=candidate.dtype)
    centers = jnp.asarray(bin_centers, dtype=candidate.dtype)
    if centers.ndim != 1 or centers.size != candidate.shape[-1]:
        raise ValueError("bin_centers must match the final CDF dimension")
    if centers.size == 1:
        widths = jnp.ones_like(centers)
    else:
        widths = jnp.concatenate(
            (centers[1:] - centers[:-1], centers[-1:] - centers[-2:-1])
        )
    difference = candidate - target
    absolute = (
        jnp.sqrt(difference * difference + smooth_epsilon**2)
        - smooth_epsilon
    )
    return jnp.mean(jnp.sum(absolute * widths, axis=-1))


def normalized_mse(
    candidate,
    target,
    *,
    scale=None,
    initial=None,
    epsilon=1.0e-8,
):
    candidate = jnp.asarray(candidate)
    target = jnp.asarray(target, dtype=candidate.dtype)
    if scale is None:
        reference = target if initial is None else jnp.asarray(initial) - target
        scale = jnp.sqrt(jnp.mean(reference * reference))
    scale = jax.lax.stop_gradient(jnp.asarray(scale, dtype=candidate.dtype))
    return jnp.mean(jnp.square((candidate - target) / (scale + epsilon)))


def ensemble_variance(values, *, weights=None, epsilon=1.0e-8):
    values = jnp.asarray(values)
    if weights is None:
        mean = jnp.mean(values, axis=0)
        return jnp.mean(jnp.square(values - mean))
    weights = jnp.asarray(weights, dtype=values.dtype)
    shape = (weights.shape[0],) + (1,) * (values.ndim - 1)
    expanded = weights.reshape(shape)
    total = jnp.sum(weights) + epsilon
    mean = jnp.sum(values * expanded, axis=0) / total
    return jnp.sum(jnp.square(values - mean) * expanded) / (
        total * values[0].size
    )


def tree_ensemble_variance(tree, *, weights=None, epsilon=1.0e-8):
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0)
    terms = [
        ensemble_variance(leaf, weights=weights, epsilon=epsilon)
        for leaf in leaves
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.inexact)
    ]
    return jnp.mean(jnp.stack(terms)) if terms else jnp.asarray(0.0)
