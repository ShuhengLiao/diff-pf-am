"""Report anisotropy coefficients and run a small forward stability check."""
import argparse
import json

import jax
import jax.numpy as np
import numpy as onp

from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.anisotropy import (
    anisotropy_shape_factors,
    normalized_anisotropy_coefficients,
)
from src.pf.config import MaterialConfig, ModelConfig, ModelParameters
from src.pf.orientations import build_orientation_bank


def run(
    num_orientations=8,
    grid_shape=(3, 3, 3),
    spacing=(2e-3, 2e-3, 2e-3),
    dt=1e-7,
    epsilon=1.0,
    temperature=1600.0,
    steps=20,
    max_abs_limit=10.0,
):
    config = ModelConfig(
        grid_shape=tuple(grid_shape),
        spacing=tuple(spacing),
        dt=float(dt),
        num_orientations=int(num_orientations),
        material=MaterialConfig(),
        anisotropy_epsilon=float(epsilon),
    )
    parameters = ModelParameters()
    bank = build_orientation_bank(config.num_orientations, seed=1)
    shape_factors = anisotropy_shape_factors(bank.euler_angles)
    coefficients = normalized_anisotropy_coefficients(
        shape_factors, config.anisotropy_epsilon
    )
    coefficients_host = onp.asarray(coefficients)

    material = config.material
    max_mobility = material.L0 * onp.exp(
        -material.Qg / (float(temperature) * material.gas_const)
    )
    inverse_spacing_sum = sum(1.0 / value**2 for value in config.spacing)
    stability_indicator = (
        config.dt
        * max_mobility
        * parameters.kappa_g
        * float(coefficients_host.max())
        * inverse_spacing_sum
    )

    cells = onp.prod(config.grid_shape)
    orientation_indices = np.arange(cells, dtype=np.int32) % config.num_orientations
    eta = jax.nn.one_hot(
        orientation_indices, config.num_orientations, dtype=np.float32
    )
    temperature_field = np.full((cells,), temperature, dtype=eta.dtype)
    rhs = make_allen_cahn_rhs(config, eta.dtype)
    max_abs = float(onp.max(onp.abs(onp.asarray(eta))))
    all_finite = True
    completed_steps = 0
    for step in range(int(steps)):
        eta = allen_cahn_step(
            eta, temperature_field, parameters, config, rhs=rhs
        )
        eta_host = onp.asarray(eta)
        completed_steps = step + 1
        all_finite = bool(onp.all(onp.isfinite(eta_host)))
        max_abs = float(onp.max(onp.abs(eta_host)))
        if not all_finite or max_abs > max_abs_limit:
            break

    report = {
        "epsilon": float(config.anisotropy_epsilon),
        "num_orientations": config.num_orientations,
        "grid_shape": list(config.grid_shape),
        "spacing": list(config.spacing),
        "dt": config.dt,
        "temperature": float(temperature),
        "coefficient_min": float(coefficients_host.min()),
        "coefficient_mean": float(coefficients_host.mean()),
        "coefficient_max": float(coefficients_host.max()),
        "effective_kappa_min": float(parameters.kappa_g * coefficients_host.min()),
        "effective_kappa_max": float(parameters.kappa_g * coefficients_host.max()),
        "max_mobility": float(max_mobility),
        "stability_indicator": float(stability_indicator),
        "requested_steps": int(steps),
        "completed_steps": completed_steps,
        "forward_all_finite": all_finite,
        "forward_max_abs": max_abs,
        "max_abs_limit": float(max_abs_limit),
        "forward_within_amplitude_limit": bool(max_abs <= max_abs_limit),
    }
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-orientations", type=int, default=8)
    parser.add_argument("--grid-shape", type=int, nargs=3, default=(3, 3, 3))
    parser.add_argument("--spacing", type=float, nargs=3, default=(2e-3, 2e-3, 2e-3))
    parser.add_argument("--dt", type=float, default=1e-7)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1600.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-abs-limit", type=float, default=10.0)
    namespace = parser.parse_args()
    run(
        num_orientations=namespace.num_orientations,
        grid_shape=namespace.grid_shape,
        spacing=namespace.spacing,
        dt=namespace.dt,
        epsilon=namespace.epsilon,
        temperature=namespace.temperature,
        steps=namespace.steps,
        max_abs_limit=namespace.max_abs_limit,
    )


if __name__ == "__main__":
    main()
