"""Converged transient Goldak temperature for compact-sphere Case 0."""
import jax.numpy as jnp
import numpy as np


def make_gauss_legendre_temperature(
    centroids,
    power,
    velocity,
    *,
    alpha,
    rho,
    cp,
    total_time,
    t_off,
    dt,
    z_surface,
    quadrature_order=32,
    y_track=0.1,
    x_start=-0.1,
    ambient_temperature=300.0,
    temperature_cap=2000.0,
):
    """Return the Goldak history integral using fixed Gauss-Legendre nodes."""
    order = int(quadrature_order)
    if order <= 0:
        raise ValueError("quadrature_order must be positive")
    nodes_host, weights_host = np.polynomial.legendre.leggauss(order)
    nodes = jnp.asarray(nodes_host)
    weights = jnp.asarray(weights_host)
    points = jnp.asarray(centroids)
    x = points[:, [0]]
    y = points[:, [1]]
    z = points[:, [2]]
    coefficient = 2.0 / (rho * cp * (jnp.pi / 3.0) ** 1.5)

    def temperature(time_s, efficiency, phi1, phi2):
        lower = jnp.maximum(time_s - total_time, 0.0)
        upper = jnp.maximum(jnp.minimum(time_s, t_off), lower)
        interval = upper - lower
        emission_time = lower + 0.5 * (nodes + 1.0) * interval
        lag = time_s - emission_time
        laser_x = x_start + (emission_time + dt / 2.0) * velocity
        axis_x = power / velocity * phi1
        axis_y = axis_x
        axis_z = power / velocity * phi2
        psi_x = 12.0 * alpha * lag + axis_x**2
        psi_y = 12.0 * alpha * lag + axis_y**2
        psi_z = 12.0 * alpha * lag + axis_z**2
        integrand = (
            efficiency
            * power
            * jnp.exp(
                -3.0
                * (
                    (laser_x[None, :] - x) ** 2 / psi_x[None, :]
                    + (y_track - y) ** 2 / psi_y[None, :]
                    + (z_surface - z) ** 2 / psi_z[None, :]
                )
            )
            / jnp.sqrt(psi_x * psi_y * psi_z)[None, :]
        )
        values = (
            ambient_temperature
            + coefficient * 0.5 * interval * (integrand @ weights)
        )
        return jnp.minimum(values, temperature_cap)[:, None]

    return temperature
