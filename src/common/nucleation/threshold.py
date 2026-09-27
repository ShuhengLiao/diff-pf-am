"""Frozen Gaussian thresholds, using the production truncated-normal transform."""
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri

def truncated_gaussian_undercooling(
    threshold_uniform, mean_undercooling_K, std_undercooling_K
):
    """Map fixed uniforms to a normal distribution truncated at zero."""
    dtype = threshold_uniform.dtype
    mean = jnp.asarray(mean_undercooling_K, dtype=dtype)
    std = jnp.asarray(std_undercooling_K, dtype=dtype)
    lower_cdf = ndtr(-mean / std)
    probability = lower_cdf + threshold_uniform * (1.0 - lower_cdf)
    epsilon = jnp.finfo(dtype).eps
    probability = jnp.clip(probability, epsilon, 1.0 - epsilon)
    return mean + std * ndtri(probability)
