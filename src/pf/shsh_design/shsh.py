"""Cubic symmetrized hyperspherical harmonics in pure JAX.

The coefficient table and normalization follow MCRpy ``origin/ps`` at commit
58cffe08a353447694957fd52be084ce8dc2a871.
"""

import math

import jax.numpy as jnp


N8_CUBIC_COEFFICIENTS = (
    (
        (0.333333333333, 0, 0, False),
        (0.308516766453, 4, 4, False),
        (0.365041960952, 4, 0, False),
        (-0.594588390011, 6, 4, False),
        (0.224733287488, 6, 0, False),
        (0.294627825494, 8, 8, False),
        (0.193373117038, 8, 4, False),
        (0.363609046177, 8, 0, False),
    ),
    (
        (0.333333333333, 1, 0, False),
        (-0.287213478952, 3, 0, False),
        (0.238976059700, 4, 4, True),
        (0.423659272868, 5, 4, False),
        (0.119352479007, 5, 0, False),
        (-0.460566186472, 6, 4, True),
        (-0.334932063529, 7, 4, False),
        (-0.022036911889, 7, 0, False),
        (0.456435464588, 8, 8, True),
        (0.149786172379, 8, 4, True),
    ),
    (
        (0.333333333333, 1, 1, False),
        (-0.227062192047, 3, 3, False),
        (0.175881617670, 3, 1, False),
        (-0.084490796177, 4, 3, True),
        (-0.223541634759, 4, 1, True),
        (0.167466031764, 5, 5, False),
        (0.274607982695, 5, 3, False),
        (0.300462606289, 5, 1, False),
        (0.270030862434, 6, 5, True),
        (0.315328111943, 6, 3, True),
        (-0.199431008804, 6, 1, True),
        (-0.114108866147, 7, 7, False),
        (-0.251199047646, 7, 5, False),
        (0.025246454204, 7, 3, False),
        (0.189488612701, 7, 1, False),
        (-0.114108866147, 8, 7, True),
        (-0.135015431217, 8, 5, True),
        (-0.145029837779, 8, 3, True),
        (-0.422475534112, 8, 1, True),
    ),
    (
        (0.333333333333, 1, 1, True),
        (0.227062192047, 3, 3, True),
        (0.175881617670, 3, 1, True),
        (-0.084490796177, 4, 3, False),
        (0.223541634759, 4, 1, False),
        (0.167466031764, 5, 5, True),
        (-0.274607982695, 5, 3, True),
        (0.300462606289, 5, 1, True),
        (-0.270030862434, 6, 5, False),
        (0.315328111943, 6, 3, False),
        (0.199431008804, 6, 1, False),
        (0.114108866147, 7, 7, True),
        (-0.251199047646, 7, 5, True),
        (-0.025246454204, 7, 3, True),
        (0.189488612701, 7, 1, True),
        (-0.114108866147, 8, 7, False),
        (0.135015431217, 8, 5, False),
        (-0.145029837779, 8, 3, False),
        (0.422475534112, 8, 1, False),
    ),
    (
        (0.449466574975, 2, 0, False),
        (-0.052148851565, 4, 4, False),
        (0.044073823779, 4, 0, False),
        (0.554700196225, 5, 4, True),
        (0.100503781526, 6, 4, False),
        (0.265908011739, 6, 0, False),
        (-0.438529009654, 7, 4, True),
        (-0.348608344389, 8, 8, False),
        (-0.032686022523, 8, 4, False),
        (0.299855896496, 8, 0, False),
    ),
    (
        (0.224733287488, 2, 1, False),
        (-0.257464325272, 3, 3, True),
        (0.332385014674, 3, 1, True),
        (-0.415148750267, 4, 3, False),
        (-0.156911478615, 4, 1, False),
        (0.063296210443, 5, 5, True),
        (-0.028306925854, 5, 3, True),
        (-0.061149948809, 5, 1, True),
        (-0.102062072616, 6, 5, False),
        (-0.198638039426, 6, 3, False),
        (0.175881617670, 6, 1, False),
        (-0.301903682212, 7, 7, True),
        (-0.094944315664, 7, 5, True),
        (0.448486349656, 7, 3, True),
        (0.115693787420, 7, 1, True),
        (0.301903682212, 8, 7, False),
        (0.051031036308, 8, 5, False),
        (0.237536546896, 8, 3, False),
        (0.146777248258, 8, 1, False),
    ),
    (
        (0.224733287488, 2, 1, True),
        (-0.257464325272, 3, 3, False),
        (-0.332385014674, 3, 1, False),
        (0.415148750267, 4, 3, True),
        (-0.156911478615, 4, 1, True),
        (-0.063296210443, 5, 5, False),
        (-0.028306925854, 5, 3, False),
        (0.061149948809, 5, 1, False),
        (-0.102062072616, 6, 5, True),
        (0.198638039426, 6, 3, True),
        (0.175881617670, 6, 1, True),
        (-0.301903682212, 7, 7, False),
        (0.094944315664, 7, 5, False),
        (0.448486349656, 7, 3, False),
        (-0.115693787420, 7, 1, False),
        (-0.301903682212, 8, 7, True),
        (0.051031036308, 8, 5, True),
        (-0.237536546896, 8, 3, True),
        (0.146777248258, 8, 1, True),
    ),
    (
        (0.449466574975, 2, 2, False),
        (-0.068278874200, 4, 2, False),
        (-0.554700196225, 5, 2, True),
        (0.235702260396, 6, 6, False),
        (0.158910431541, 6, 2, False),
        (0.322748612184, 7, 6, True),
        (-0.296885542998, 7, 2, True),
        (-0.220479275922, 8, 6, False),
        (-0.404843922270, 8, 2, False),
    ),
    (
        (0.224733287488, 2, 2, True),
        (0.420437482591, 3, 2, False),
        (0.443812682299, 4, 2, True),
        (0.092450032704, 5, 2, False),
        (0.235702260396, 6, 6, True),
        (-0.158910431541, 6, 2, True),
        (-0.322748612184, 7, 6, False),
        (0.458823111906, 7, 2, False),
        (-0.220479275922, 8, 6, True),
        (-0.350864732634, 8, 2, True),
    ),
)


def _gegenbauer(degree, alpha, x):
    if degree == 0:
        return jnp.ones_like(x)
    c_nm2 = jnp.ones_like(x)
    c_nm1 = 2.0 * alpha * x
    if degree == 1:
        return c_nm1
    for k in range(2, degree + 1):
        c_n = (
            2.0 * (k + alpha - 1.0) * x * c_nm1
            - (k + 2.0 * alpha - 2.0) * c_nm2
        ) / k
        c_nm2, c_nm1 = c_nm1, c_n
    return c_nm1


def _associated_legendre(l, m, x):
    p_mm = jnp.ones_like(x)
    if m:
        root = jnp.sqrt(jnp.maximum(0.0, 1.0 - x * x))
        for k in range(1, m + 1):
            p_mm = -(2 * k - 1) * root * p_mm
    if l == m:
        return p_mm
    p_m1m = (2 * m + 1) * x * p_mm
    if l == m + 1:
        return p_m1m
    p_lm2, p_lm1 = p_mm, p_m1m
    for degree in range(m + 2, l + 1):
        p_lm = (
            (2 * degree - 1) * x * p_lm1
            - (degree + m - 1) * p_lm2
        ) / (degree - m)
        p_lm2, p_lm1 = p_lm1, p_lm
    return p_lm1


def _order_factor(n, l, m):
    return (
        (-1.0) ** m
        * (2.0**l * math.factorial(l))
        / math.pi
        * math.sqrt(
            (2 * l + 1)
            * math.factorial(l - m)
            * (n + 1)
            * math.factorial(n - l)
            / (math.factorial(l + m) * math.factorial(n + l + 1))
        )
    )


def _z_unsymmetrized(quaternions, n, l, m, imaginary):
    q = quaternions / jnp.maximum(
        jnp.linalg.norm(quaternions, axis=-1, keepdims=True),
        jnp.asarray(1.0e-15, dtype=quaternions.dtype),
    )
    q0 = jnp.clip(q[..., 0], -1.0, 1.0)
    q_vec_norm = jnp.linalg.norm(q[..., 1:], axis=-1)
    cos_theta = jnp.where(
        q_vec_norm > 1.0e-15,
        jnp.clip(q[..., 3] / jnp.maximum(q_vec_norm, 1.0e-15), -1.0, 1.0),
        jnp.ones_like(q_vec_norm),
    )
    phi = jnp.mod(jnp.arctan2(q[..., 2], q[..., 1]), 2.0 * jnp.pi)
    sin_half_omega = q_vec_norm
    cos_half_omega = q0

    omega_term = sin_half_omega**l * _gegenbauer(
        n - l, l + 1, cos_half_omega
    )
    theta_term = _associated_legendre(l, m, cos_theta)
    if imaginary:
        phi_term = jnp.sin(m * phi)
    elif m == 0:
        phi_term = jnp.ones_like(phi) / jnp.sqrt(
            jnp.asarray(2.0, dtype=quaternions.dtype)
        )
    else:
        phi_term = jnp.cos(m * phi)
    return _order_factor(n, l, m) * omega_term * theta_term * phi_term


def shsh_n8(quaternions):
    """Evaluate the first nine cubic SHSH modes for scalar-first quaternions."""
    quaternions = jnp.asarray(quaternions)
    modes = []
    for coefficient_list in N8_CUBIC_COEFFICIENTS:
        mode = jnp.zeros(quaternions.shape[:-1], dtype=quaternions.dtype)
        for coefficient, l, m, imaginary in coefficient_list:
            mode = mode + coefficient * _z_unsymmetrized(
                quaternions, 8, l, m, imaginary
            )
        modes.append(mode)
    return jnp.stack(modes, axis=-1)


def orientation_basis(quaternions, dtype=jnp.float32):
    """Precompute the orientation-bank matrix H with shape (n_orientations, 9)."""
    return shsh_n8(jnp.asarray(quaternions, dtype=dtype))


def eta_to_shsh(eta, basis, epsilon=1.0e-8):
    """Map continuous phase fields to a continuous SHSH field without argmax."""
    eta_squared = eta * eta
    probabilities = eta_squared / (
        jnp.sum(eta_squared, axis=-1, keepdims=True) + epsilon
    )
    return probabilities @ basis
