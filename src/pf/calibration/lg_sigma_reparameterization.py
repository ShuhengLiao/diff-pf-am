"""Length/energy reparameterization for pure Allen--Cahn calibration."""

import jax.numpy as jnp


LG_OVER_DX_MIN = 4.0
LG_OVER_DX_MAX = 8.0
SIGMA_SCALE_MIN = 0.7
SIGMA_SCALE_MAX = 1.5


def decode_lg_sigma(
    u_lg,
    u_sigma,
    *,
    dx,
    lg_ref,
    m_g_ref,
    kappa_g_ref,
    L0_ref,
):
    """Decode logarithmic interface-length and energy-scale coordinates."""
    lg = jnp.asarray(dx) * jnp.exp(jnp.asarray(u_lg))
    sigma_scale = jnp.exp(jnp.asarray(u_sigma))
    lg_scale = lg / jnp.asarray(lg_ref)
    return {
        "lg": lg,
        "lg_over_dx": lg / jnp.asarray(dx),
        "lg_scale": lg_scale,
        "sigma_scale": sigma_scale,
        "m_g": jnp.asarray(m_g_ref) * sigma_scale / lg_scale,
        "kappa_g": jnp.asarray(kappa_g_ref) * sigma_scale * lg_scale,
        "L0_eff": jnp.asarray(L0_ref) / lg_scale,
    }


def normalized_squared_hinge(value, lower, upper):
    """Return a zero-inside, width-normalized squared hinge penalty."""
    value = jnp.asarray(value)
    lower = jnp.asarray(lower, dtype=value.dtype)
    upper = jnp.asarray(upper, dtype=value.dtype)
    width = upper - lower
    return (
        jnp.square(jax_relu(lower - value) / width)
        + jnp.square(jax_relu(value - upper) / width)
    )


def jax_relu(value):
    """Small local ReLU helper that remains inside JAX tracing."""
    return jnp.maximum(value, jnp.asarray(0.0, dtype=value.dtype))


def normalized_oob_loss(
    u_lg,
    u_sigma,
    *,
    lg_over_dx_min=LG_OVER_DX_MIN,
    lg_over_dx_max=LG_OVER_DX_MAX,
    sigma_scale_min=SIGMA_SCALE_MIN,
    sigma_scale_max=SIGMA_SCALE_MAX,
):
    """Penalize only logarithmic coordinates outside their allowed ranges."""
    return normalized_squared_hinge(
        u_lg,
        jnp.log(jnp.asarray(lg_over_dx_min)),
        jnp.log(jnp.asarray(lg_over_dx_max)),
    ) + normalized_squared_hinge(
        u_sigma,
        jnp.log(jnp.asarray(sigma_scale_min)),
        jnp.log(jnp.asarray(sigma_scale_max)),
    )
