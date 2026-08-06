"""Stable fixed-emission Goldak temperature for extended SS316L cooling."""
import jax.numpy as jnp

from src.pf.ss316l_design.parameters import (
    ABSORBED_POWER_FRACTION,
    AMBIENT_TEMPERATURE_K,
    DENSITY_KG_PER_MM3,
    DT_S,
    HEAT_AXES_MM,
    HEAT_CAPACITY_J_PER_KG_K,
    LASER_OFF_TIME_S,
    LASER_START_X_MM,
    LIQUIDUS_TEMPERATURE_K,
    THERMAL_DIFFUSIVITY_MM2_PER_S,
    THERMAL_INTEGRAL_STEPS,
)


def make_temperature_at_step(
    centroids,
    scan_velocity_mm_per_s,
    *,
    laser_on_time_s=LASER_OFF_TIME_S,
    integral_steps=THERMAL_INTEGRAL_STEPS,
):
    """Return T(step, power) using one fixed quadrature over laser-on time.

    The shared legacy helper integrates over a window tied to the requested
    total simulation time.  A fixed emission grid preserves the complete
    0--0.5 ms heat-input history when the cooling tail is extended to 2 ms.
    """
    points = jnp.asarray(centroids)
    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    laser_on_time_s = float(laser_on_time_s)
    if laser_on_time_s <= 0.0:
        raise ValueError("laser_on_time_s must be positive")
    count = int(integral_steps)
    if count <= 0:
        raise ValueError("integral_steps must be positive")
    emission_dt = laser_on_time_s / count
    emission = (jnp.arange(count, dtype=points.dtype) + 0.5) * emission_dt
    source_x = LASER_START_X_MM + emission * float(scan_velocity_mm_per_s)
    axis_x, axis_y, axis_z = HEAT_AXES_MM
    coefficient = 2.0 / (
        DENSITY_KG_PER_MM3
        * HEAT_CAPACITY_J_PER_KG_K
        * (jnp.pi / 3.0) ** 1.5
    )

    def temperature_at_step(step, power_W):
        time_s = jnp.asarray(step, dtype=points.dtype) * DT_S
        lag = jnp.maximum(time_s - emission, 0.0)
        active = emission <= time_s
        psi_x = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_x**2
        psi_y = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_y**2
        psi_z = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_z**2
        exponent = -3.0 * (
            (source_x[None, :] - x) ** 2 / psi_x[None, :]
            + (0.1 - y) ** 2 / psi_y[None, :]
            + (0.1 - z) ** 2 / psi_z[None, :]
        )
        integrand = (
            ABSORBED_POWER_FRACTION
            * power_W
            * active[None, :]
            * jnp.exp(exponent)
            / jnp.sqrt(psi_x * psi_y * psi_z)[None, :]
        )
        temperature = (
            AMBIENT_TEMPERATURE_K
            + coefficient * jnp.sum(integrand, axis=1) * emission_dt
        )
        return jnp.minimum(temperature, 2000.0)[:, None]

    return temperature_at_step


def melt_envelope_metrics(ever_liquid, shape_zyx, spacing_xyz_mm):
    """Return axis-aligned melt-envelope dimensions from a hard liquid mask."""
    mask = jnp.reshape(ever_liquid, shape_zyx)
    occupied_z = jnp.any(mask, axis=(1, 2))
    occupied_y = jnp.any(mask, axis=(0, 2))
    occupied_x = jnp.any(mask, axis=(0, 1))
    hx, hy, hz = spacing_xyz_mm
    return {
        "length_um": 1000.0 * hx * jnp.sum(occupied_x),
        "width_um": 1000.0 * hy * jnp.sum(occupied_y),
        "depth_um": 1000.0 * hz * jnp.sum(occupied_z),
        "liquid_cell_count": jnp.sum(mask),
        "through_thickness": jnp.all(occupied_z),
    }


def hard_liquid(temperature):
    return jnp.reshape(temperature, (-1,)) >= LIQUIDUS_TEMPERATURE_K
