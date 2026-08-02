"""Probe temporal-quadrature aliasing in the Case-0 Goldak temperature."""
import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.allen_cahn import make_get_T
from src.pf.gaussian_nucleation.ambbench_case0 import (
    DT,
    L,
    NX,
    NY,
    NZ,
    POWER,
    T_AMBIENT,
    THERMAL_PARAMETERS,
    TOTAL_TIME,
    VELOCITY,
)


DEFAULT_INTEGRAL_STEPS = (50, 100, 250, 500, 1000, 2500, 7500, 15000)
DEFAULT_GAUSS_ORDERS = (16, 32, 50, 128)
DEFAULT_SITE_ZYX = (95, 49, 4)


def _cell_center(site_zyx):
    z_index, y_index, x_index = site_zyx
    spacing = np.asarray((L / NX, L / NY, L / NZ), dtype=np.float64)
    return np.asarray(
        (
            (x_index + 0.5) * spacing[0],
            (y_index + 0.5) * spacing[1],
            (z_index + 0.5) * spacing[2],
        ),
        dtype=np.float64,
    )


def _temperature_series(centroid, steps, integral_steps):
    model = make_get_T(
        centroid[None, :],
        POWER,
        VELOCITY,
        alpha=3.2,
        rho=8.19e-6,
        cp=435.0,
        total_time=TOTAL_TIME,
        t_off=TOTAL_TIME,
        dt=DT,
        integral_steps=integral_steps,
        z_surface=L,
        T0=T_AMBIENT,
    )
    efficiency, phi1, phi2 = THERMAL_PARAMETERS

    @jax.jit
    def evaluate(step_values):
        return jax.vmap(
            lambda step: model(
                step * DT, efficiency, phi1, phi2
            )[0, 0]
        )(step_values)

    return np.asarray(jax.device_get(evaluate(jnp.asarray(steps))))


def _gauss_legendre_temperature_series(centroid, steps, order):
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    efficiency, phi1, phi2 = THERMAL_PARAMETERS
    alpha = 3.2
    rho = 8.19e-6
    cp = 435.0
    x_start = -0.1
    y_track = 0.1
    z_surface = L
    x, y, z = centroid
    a = POWER / VELOCITY * phi1
    b = a
    c = POWER / VELOCITY * phi2
    coefficient = 2.0 / (rho * cp * (np.pi / 3.0) ** 1.5)
    values = []
    for step in steps:
        time_s = float(step * DT)
        lower = max(time_s - TOTAL_TIME, 0.0)
        upper = min(time_s, TOTAL_TIME)
        emission_time = lower + 0.5 * (nodes + 1.0) * (upper - lower)
        lag = time_s - emission_time
        laser_x = x_start + (emission_time + DT / 2.0) * VELOCITY
        psi_x = 12.0 * alpha * lag + a**2
        psi_y = 12.0 * alpha * lag + b**2
        psi_z = 12.0 * alpha * lag + c**2
        integrand = (
            efficiency
            * POWER
            * np.exp(
                -3.0
                * (
                    (laser_x - x) ** 2 / psi_x
                    + (y_track - y) ** 2 / psi_y
                    + (z_surface - z) ** 2 / psi_z
                )
            )
            / np.sqrt(psi_x * psi_y * psi_z)
        )
        values.append(
            T_AMBIENT
            + coefficient
            * 0.5
            * (upper - lower)
            * np.dot(weights, integrand)
        )
    return np.asarray(values, dtype=np.float64)


def run(
    out_dir,
    step_start=5250,
    step_end=5550,
    site_zyx=DEFAULT_SITE_ZYX,
    integral_steps_values=DEFAULT_INTEGRAL_STEPS,
    gauss_orders=DEFAULT_GAUSS_ORDERS,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    steps = np.arange(int(step_start), int(step_end) + 1, dtype=np.int32)
    centroid = _cell_center(tuple(int(value) for value in site_zyx))
    integral_steps_values = tuple(
        int(value) for value in integral_steps_values
    )
    temperatures = {
        value: _temperature_series(centroid, steps, value)
        for value in integral_steps_values
    }
    gauss_orders = tuple(int(value) for value in gauss_orders)
    gauss_temperatures = {
        value: _gauss_legendre_temperature_series(
            centroid, steps, value
        )
        for value in gauss_orders
    }
    reference_order = max(gauss_orders)
    reference = gauss_temperatures[reference_order]

    rows = []
    for index, step in enumerate(steps):
        row = {
            "step": int(step),
            "time_s": float(step * DT),
        }
        for value in integral_steps_values:
            temperature = temperatures[value]
            row[f"temperature_K_m{value}"] = float(temperature[index])
            row[f"error_K_vs_gl{reference_order}_m{value}"] = float(
                temperature[index] - reference[index]
            )
            row[f"delta_K_m{value}"] = (
                0.0
                if index == 0
                else float(temperature[index] - temperature[index - 1])
            )
        for value in gauss_orders:
            temperature = gauss_temperatures[value]
            row[f"temperature_K_gl{value}"] = float(temperature[index])
            row[f"error_K_vs_gl{reference_order}_gl{value}"] = float(
                temperature[index] - reference[index]
            )
            row[f"delta_K_gl{value}"] = (
                0.0
                if index == 0
                else float(temperature[index] - temperature[index - 1])
            )
        rows.append(row)

    summaries = []
    for value in integral_steps_values:
        temperature = temperatures[value]
        deltas = np.diff(temperature)
        maximum_index = int(np.argmax(np.abs(deltas)))
        interval_s = TOTAL_TIME / value
        summaries.append(
            {
                "integral_steps": value,
                "quadrature_interval_s": interval_s,
                "quadrature_interval_thermal_steps": interval_s / DT,
                "maximum_absolute_step_delta_K": float(
                    np.max(np.abs(deltas))
                ),
                "maximum_delta_from_step": int(steps[maximum_index]),
                "maximum_delta_to_step": int(steps[maximum_index + 1]),
                f"rmse_K_vs_gl{reference_order}": float(
                    np.sqrt(np.mean((temperature - reference) ** 2))
                ),
                f"maximum_absolute_error_K_vs_gl{reference_order}": float(
                    np.max(np.abs(temperature - reference))
                ),
            }
        )
    gauss_summaries = []
    for value in gauss_orders:
        temperature = gauss_temperatures[value]
        deltas = np.diff(temperature)
        maximum_index = int(np.argmax(np.abs(deltas)))
        gauss_summaries.append(
            {
                "gauss_legendre_order": value,
                "maximum_absolute_step_delta_K": float(
                    np.max(np.abs(deltas))
                ),
                "maximum_delta_from_step": int(steps[maximum_index]),
                "maximum_delta_to_step": int(steps[maximum_index + 1]),
                f"rmse_K_vs_gl{reference_order}": float(
                    np.sqrt(np.mean((temperature - reference) ** 2))
                ),
                f"maximum_absolute_error_K_vs_gl{reference_order}": float(
                    np.max(np.abs(temperature - reference))
                ),
            }
        )

    report = {
        "probe": "Case-0 Goldak temporal quadrature",
        "site_zyx": [int(value) for value in site_zyx],
        "centroid_xyz_mm": centroid.tolist(),
        "step_start": int(step_start),
        "step_end": int(step_end),
        "thermal_dt_s": DT,
        "total_time_s": TOTAL_TIME,
        "reference_gauss_legendre_order": reference_order,
        "rectangular_summaries": summaries,
        "gauss_legendre_summaries": gauss_summaries,
        "jax_version": jax.__version__,
        "jax_enable_x64": bool(jax.config.x64_enabled),
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (reports / "temperature_timeline.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--step-start", type=int, default=5250)
    parser.add_argument("--step-end", type=int, default=5550)
    parser.add_argument(
        "--site-zyx", type=int, nargs=3, default=DEFAULT_SITE_ZYX
    )
    parser.add_argument(
        "--integral-steps",
        type=int,
        nargs="+",
        default=DEFAULT_INTEGRAL_STEPS,
    )
    parser.add_argument(
        "--gauss-orders",
        type=int,
        nargs="+",
        default=DEFAULT_GAUSS_ORDERS,
    )
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.step_start,
        arguments.step_end,
        arguments.site_zyx,
        arguments.integral_steps,
        arguments.gauss_orders,
    )


if __name__ == "__main__":
    main()
