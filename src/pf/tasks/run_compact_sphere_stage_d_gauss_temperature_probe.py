"""Trace the fixed Stage-D sphere with converged Goldak time quadrature."""
import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.ambbench_case0 import (
    DT,
    L,
    POWER,
    T_AMBIENT,
    THERMAL_PARAMETERS,
    TOTAL_TIME,
    VELOCITY,
)
from src.pf.tasks.run_compact_sphere_stage_d_probe import run


FIXED_SITE = {
    "linear_index": 954904,
    "coordinate_zyx": [95, 49, 4],
    "orientation": 3,
    "source": "legacy Stage-D deterministic site",
}


def make_gauss_legendre_temperature_at_step(centroids, order=32):
    nodes_numpy, weights_numpy = np.polynomial.legendre.leggauss(int(order))
    nodes = jnp.asarray(nodes_numpy)
    weights = jnp.asarray(weights_numpy)
    x = jnp.asarray(centroids[:, [0]])
    y = jnp.asarray(centroids[:, [1]])
    z = jnp.asarray(centroids[:, [2]])
    efficiency, phi1, phi2 = THERMAL_PARAMETERS
    alpha = 3.2
    rho = 8.19e-6
    cp = 435.0
    x_start = -0.1
    y_track = 0.1
    z_surface = L
    a = POWER / VELOCITY * phi1
    b = a
    c = POWER / VELOCITY * phi2
    coefficient = 2.0 / (rho * cp * (jnp.pi / 3.0) ** 1.5)

    def temperature_at_step(step, thermal_parameters):
        del thermal_parameters
        time_s = step * DT
        lower = jnp.maximum(time_s - TOTAL_TIME, 0.0)
        upper = jnp.minimum(time_s, TOTAL_TIME)
        emission_time = lower + 0.5 * (nodes + 1.0) * (upper - lower)
        lag = time_s - emission_time
        laser_x = x_start + (emission_time + DT / 2.0) * VELOCITY
        psi_x = 12.0 * alpha * lag + a**2
        psi_y = 12.0 * alpha * lag + b**2
        psi_z = 12.0 * alpha * lag + c**2
        integrand = (
            efficiency
            * POWER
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
        temperature = (
            T_AMBIENT
            + coefficient
            * 0.5
            * (upper - lower)
            * (integrand @ weights)
        )
        return jnp.minimum(temperature, 2000.0)[:, None]

    return temperature_at_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gauss-order", type=int, default=32)
    parser.add_argument("--kinetic-scale", type=float, default=4.0)
    parser.add_argument("--radius-um", type=float, default=5.0)
    parser.add_argument("--interface-width-um", type=float, default=4.0)
    parser.add_argument("--ac-substeps", type=int, default=4)
    parser.add_argument(
        "--site-linear-index",
        type=int,
        default=FIXED_SITE["linear_index"],
    )
    parser.add_argument(
        "--site-orientation",
        type=int,
        default=FIXED_SITE["orientation"],
    )
    arguments = parser.parse_args()

    def factory(centroids):
        return make_gauss_legendre_temperature_at_step(
            centroids, arguments.gauss_order
        )

    fixed_site = {
        "linear_index": arguments.site_linear_index,
        "coordinate_zyx": list(
            np.unravel_index(arguments.site_linear_index, (100, 100, 100))
        ),
        "orientation": arguments.site_orientation,
        "source": "fixed Stage-D radius-feasibility site",
    }
    fixed_site["coordinate_zyx"] = [
        int(value) for value in fixed_site["coordinate_zyx"]
    ]

    run(
        arguments.out_dir,
        kinetic_scale=arguments.kinetic_scale,
        radius_um=arguments.radius_um,
        interface_width_um=arguments.interface_width_um,
        ac_substeps=arguments.ac_substeps,
        temperature_at_step_factory=factory,
        fixed_site=fixed_site,
        thermal_probe_label=(
            f"active_interval_gauss_legendre_{arguments.gauss_order}"
        ),
    )


if __name__ == "__main__":
    main()
