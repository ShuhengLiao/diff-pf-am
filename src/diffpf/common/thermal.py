"""The constant-power and scheduled-power Goldak calculations used in the paper."""
import jax
import jax.numpy as jnp
import jax.numpy as np
from diffpf.common.materials import (DENSITY_KG_PER_MM3, HEAT_CAPACITY_J_PER_KG_K,
    THERMAL_DIFFUSIVITY_MM2_PER_S, AMBIENT_TEMPERATURE_K, ABSORBED_POWER_FRACTION,
    HEAT_AXES_MM, LASER_START_X_MM, TRACK_LENGTH_MM, DT_S)

def make_get_T(centroids, P, V, *, alpha, rho, cp, total_time, t_off, dt, integral_steps,
               z_surface, y_track=0.1, x_start=-0.1, T0=300., T_cap=2000., axes=None):
    '''Transient Goldak semi-analytic temperature (Nguyen 1999) for a single-track moving source at
    speed V, analytically integrated over emission time with `integral_steps` sub-steps. Returns
    get_T(t, eff, phi1, phi2, P_sched=None) -> T (Ncells,1) at time t, heat input Q=eff*Pe.
    Semi-axes: by default power-dependent a=b=(Pe/V)*phi1, c=(Pe/V)*phi2 with the calibrated
    (eff,phi1,phi2) (Example 1a/1b); or, when `axes=(a,b,c)` is given, FIXED semi-axes independent of
    power (Example 2 design — decouples pool shape from power, phi1/phi2 then unused).
    Pe is the FIXED power P by default, or -- when a per-step power schedule P_sched (len n_steps+1)
    is passed -- the schedule sampled at each emission time (T is then differentiable in P_sched).'''
    x = np.array(centroids[:, [0]]); y = np.array(centroids[:, [1]]); z = np.array(centroids[:, [2]])
    coef = 2. / (rho * cp * (np.pi / 3) ** 1.5)

    def get_T(t, eff, phi1, phi2, P_sched=None):
        ts = np.linspace(t - total_time, t, integral_steps, False)
        dt_int = ts[1] - ts[0]
        tsr = np.repeat(ts[None, :], centroids.shape[0], axis=0)
        xl = x_start + (tsr + dt / 2.) * V
        laser_on = ((tsr + dt / 2.) > 0) * ((tsr + dt / 2.) <= t_off)
        # emission power: fixed P, or a per-step schedule sampled (interp) at the emission times ts
        Pe = P if P_sched is None else np.interp(ts / dt, np.arange(P_sched.shape[0]), P_sched)[None, :]
        if axes is None:
            a = Pe / V * phi1; b = a; c = Pe / V * phi2          # power-dependent pool (Example 1)
        else:
            a, b, c = axes                                       # fixed pool shape (Example 2 design)
        Q = eff * Pe * laser_on
        psix = 12 * alpha * (t - tsr) + a**2
        psiy = 12 * alpha * (t - tsr) + b**2
        psiz = 12 * alpha * (t - tsr) + c**2
        integ = Q * np.exp(-3 * ((xl - x)**2 / psix + (y_track - y)**2 / psiy + (z_surface - z)**2 / psiz)) \
            / (psix * psiy * psiz) ** 0.5
        T = T0 + coef * integ.sum(axis=1) * dt_int
        return np.where(T > T_cap, T_cap, T)[:, None]
    return get_T

THERMAL_INTEGRAL_STEPS = 134

def emission_schedule_from_process(
    process_inputs,
    integral_steps=THERMAL_INTEGRAL_STEPS,
    *,
    dtype=jnp.float32,
    fixed_velocity_mm_per_s=None,
):
    """Return power, emission time, and source position for one process.

    A two-value input preserves the established constant-process quadrature.
    A one-dimensional power schedule uses that same constant-velocity
    quadrature when ``fixed_velocity_mm_per_s`` is supplied.
    A ``(integral_steps, 2)`` input supplies midpoint power and velocity on a
    uniform time grid.  The variable-velocity source position is the midpoint
    cumulative integral of velocity, normalized so the scan still spans the
    fixed track length.
    """
    count = int(integral_steps)
    if count <= 0:
        raise ValueError("integral_steps must be positive")
    process = jnp.asarray(process_inputs, dtype=dtype)
    fractions = (jnp.arange(count, dtype=dtype) + 0.5) / count
    if process.shape == (2,):
        power_W = jnp.broadcast_to(process[0], (count,))
        velocity_mm_per_s = process[1]
    elif process.shape == (count,):
        if fixed_velocity_mm_per_s is None:
            raise ValueError(
                "a power schedule requires fixed_velocity_mm_per_s"
            )
        power_W = process
        velocity_mm_per_s = jnp.asarray(
            fixed_velocity_mm_per_s, dtype=dtype
        )
    else:
        power_W = None
        velocity_mm_per_s = None
    if power_W is not None:
        laser_on_time_s = TRACK_LENGTH_MM / velocity_mm_per_s
        emission_dt = laser_on_time_s / count
        emission = fractions * laser_on_time_s
        source_x = LASER_START_X_MM + fractions * TRACK_LENGTH_MM
        return power_W, emission, source_x, emission_dt
    if process.shape != (count, 2):
        raise ValueError(
            "process must have shape (2,), (integral_steps,), or "
            "(integral_steps, 2)"
        )
    power_W = process[:, 0]
    velocity = process[:, 1]
    velocity_sum = jnp.sum(velocity)
    emission_dt = TRACK_LENGTH_MM / velocity_sum
    emission = (jnp.arange(count, dtype=dtype) + 0.5) * emission_dt
    midpoint_distance = (
        jnp.cumsum(velocity) - jnp.asarray(0.5, dtype=dtype) * velocity
    ) * emission_dt
    source_x = LASER_START_X_MM + midpoint_distance
    return power_W, emission, source_x, emission_dt

def make_differentiable_temperature(
    centroids,
    integral_steps=THERMAL_INTEGRAL_STEPS,
    *,
    kernel="dense",
    shape_zyx=None,
    fixed_velocity_mm_per_s=None,
):
    """Return production Goldak temperature for scalar or scheduled controls.

    ``kernel="separable"`` is an algebraic reordering of the same fixed
    emission quadrature.  It evaluates the Cartesian x/y/z factors separately
    and contracts them with a matrix multiplication instead of materializing
    one dense ``(cells, emissions)`` exponential.
    """
    points = jnp.asarray(centroids)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("centroids must have shape (cells, 3)")
    count = int(integral_steps)
    if count <= 0:
        raise ValueError("integral_steps must be positive")
    if kernel not in ("dense", "separable"):
        raise ValueError("kernel must be 'dense' or 'separable'")
    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    axis_x, axis_y, axis_z = HEAT_AXES_MM
    coefficient = 2.0 / (
        DENSITY_KG_PER_MM3
        * HEAT_CAPACITY_J_PER_KG_K
        * (jnp.pi / 3.0) ** 1.5
    )

    if kernel == "separable":
        if shape_zyx is None:
            raise ValueError("shape_zyx is required for the separable kernel")
        nz, ny, nx = (int(value) for value in shape_zyx)
        if nz * ny * nx != points.shape[0]:
            raise ValueError("shape_zyx does not match the centroid count")
        structured = points.reshape((nz, ny, nx, 3))
        x_coordinates = structured[0, 0, :, 0]
        y_coordinates = structured[0, :, 0, 1]
        z_coordinates = structured[:, 0, 0, 2]

    def temperature_at_step(step, process_inputs):
        power_W, emission, source_x, emission_dt = (
            emission_schedule_from_process(
                process_inputs,
                count,
                dtype=points.dtype,
                fixed_velocity_mm_per_s=fixed_velocity_mm_per_s,
            )
        )
        time_s = jnp.asarray(step, dtype=points.dtype) * DT_S
        lag = jnp.maximum(time_s - emission, 0.0)
        active = emission <= time_s
        psi_x = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_x**2
        psi_y = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_y**2
        psi_z = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_z**2
        denominator = jnp.sqrt(psi_x * psi_y * psi_z)
        if kernel == "dense":
            exponent = -3.0 * (
                (source_x[None, :] - x) ** 2 / psi_x[None, :]
                + (0.1 - y) ** 2 / psi_y[None, :]
                + (0.1 - z) ** 2 / psi_z[None, :]
            )
            integrand = (
                ABSORBED_POWER_FRACTION
                * power_W[None, :]
                * active[None, :]
                * jnp.exp(exponent)
                / denominator[None, :]
            )
            integral = jnp.sum(integrand, axis=1)
        else:
            x_kernel = jnp.exp(
                -3.0
                * (source_x[None, :] - x_coordinates[:, None]) ** 2
                / psi_x[None, :]
            )
            y_kernel = jnp.exp(
                -3.0
                * (0.1 - y_coordinates[:, None]) ** 2
                / psi_y[None, :]
            )
            z_kernel = jnp.exp(
                -3.0
                * (0.1 - z_coordinates[:, None]) ** 2
                / psi_z[None, :]
            )
            zy_kernel = (
                z_kernel[:, None, :]
                * y_kernel[None, :, :]
                / denominator[None, None, :]
            ).reshape((nz * ny, count))
            weighted_x = (
                x_kernel
                * (
                    ABSORBED_POWER_FRACTION
                    * power_W
                    * active
                )[None, :]
            )
            integral = jnp.matmul(
                zy_kernel,
                weighted_x.T,
                precision=jax.lax.Precision.HIGHEST,
            ).reshape((-1,))
        temperature = AMBIENT_TEMPERATURE_K + coefficient * integral * emission_dt
        return jnp.minimum(temperature, 2000.0)[:, None]

    return temperature_at_step
