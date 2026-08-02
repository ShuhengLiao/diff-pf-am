"""Run isotropic Allen–Cahn operator and planar-front probes."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import make_allen_cahn_rhs
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianModelParameters,
    GaussianNucleationConfig,
)
from src.pf.tasks.benchmark_component_ablations import (
    make_isotropic_allen_cahn_rhs,
)


DT = 2e-7
MELTING_TEMPERATURE = 1533.0
UNDERCOOLINGS_K = (5.0, 10.0, 20.0, 40.0, 60.0)
SPACINGS_UM = (1.0, 2.0)
DOMAIN_LENGTH_UM = 192.0
INITIAL_INTERFACE_UM = 64.0
BLOCK_STEPS = 200
BLOCK_COUNT = 10
PARAMETERS = GaussianModelParameters()


def _config(grid_shape, spacing_um):
    spacing_mm = float(spacing_um) * 1e-3
    return GaussianModelConfig(
        grid_shape=tuple(int(value) for value in grid_shape),
        spacing=(spacing_mm, spacing_mm, spacing_mm),
        dt=DT,
        num_orientations=3,
        material=GaussianMaterialConfig(
            melting_temperature=MELTING_TEMPERATURE
        ),
        nucleation=GaussianNucleationConfig(),
        anisotropy_epsilon=0.0,
    )


def _operator_probe():
    config = _config((9, 5, 4), 1.0)
    cells = int(np.prod(config.grid_shape))
    eta = jax.nn.softmax(
        jnp.linspace(-2.0, 2.0, cells * 3).reshape((cells, 3)),
        axis=1,
    )
    temperature = jnp.linspace(1450.0, 1600.0, cells)
    shared = make_allen_cahn_rhs(config)(
        eta, temperature, PARAMETERS
    )
    direct = make_isotropic_allen_cahn_rhs(config)(
        eta, temperature, PARAMETERS
    )
    shared_np, direct_np = jax.device_get((shared, direct))
    max_abs = float(np.max(np.abs(shared_np - direct_np)))

    cubic = _config((6, 6, 6), 1.0)
    cubic_cells = int(np.prod(cubic.grid_shape))
    field = jax.nn.softmax(
        jnp.linspace(-1.0, 1.0, cubic_cells * 3).reshape(
            cubic.grid_shape + (3,)
        ),
        axis=-1,
    )
    temperature_field = jnp.linspace(
        1480.0, 1580.0, cubic_cells
    ).reshape(cubic.grid_shape)
    rhs = make_isotropic_allen_cahn_rhs(cubic)
    original = rhs(
        field.reshape((-1, 3)),
        temperature_field.reshape(-1),
        PARAMETERS,
    ).reshape(cubic.grid_shape + (3,))
    permuted_field = jnp.transpose(field, (2, 1, 0, 3))
    permuted_temperature = jnp.transpose(
        temperature_field, (2, 1, 0)
    )
    permuted = rhs(
        permuted_field.reshape((-1, 3)),
        permuted_temperature.reshape(-1),
        PARAMETERS,
    ).reshape(cubic.grid_shape + (3,))
    restored = jnp.transpose(permuted, (2, 1, 0, 3))
    axis_max_abs = float(
        np.max(np.abs(np.asarray(original - restored)))
    )
    passed = bool(
        max_abs <= 1e-6
        and axis_max_abs <= 1e-6
        and np.all(np.isfinite(shared_np))
    )
    return {
        "epsilon": 0.0,
        "normalized_coefficient": 1.0,
        "shared_vs_direct_max_abs": max_abs,
        "axis_permutation_max_abs": axis_max_abs,
        "finite": bool(np.all(np.isfinite(shared_np))),
        "pass": passed,
    }


def _front_position_um(eta, nz, ny, nx, spacing_um):
    q = np.sum(np.asarray(eta) ** 2, axis=1).reshape(
        (nz, ny, nx)
    )
    profile = np.mean(q, axis=(1, 2))
    solid = np.flatnonzero(profile >= 0.5)
    if solid.size == 0:
        return 0.0, float(np.max(q)), bool(np.all(np.isfinite(q)))
    position = (float(solid[-1]) + 0.5) * spacing_um
    return position, float(np.max(q)), bool(np.all(np.isfinite(q)))


def _planar_run(spacing_um, undercooling_K):
    nz = int(round(DOMAIN_LENGTH_UM / spacing_um))
    ny = nx = 3
    config = _config((nz, ny, nx), spacing_um)
    interface_index = int(round(INITIAL_INTERFACE_UM / spacing_um))
    eta = jnp.zeros((nz, ny, nx, 3), dtype=jnp.float32)
    eta = eta.at[:interface_index, :, :, 0].set(1.0)
    eta = eta.reshape((-1, 3))
    temperature = jnp.full(
        (nz * ny * nx,),
        MELTING_TEMPERATURE - float(undercooling_K),
        dtype=jnp.float32,
    )
    rhs = make_isotropic_allen_cahn_rhs(config)

    @jax.jit
    def run_block(values):
        def body(_, current):
            return current + DT * rhs(
                current, temperature, PARAMETERS
            )

        return jax.lax.fori_loop(0, BLOCK_STEPS, body, values)

    positions = []
    q_max = 0.0
    finite = True
    position, block_q_max, block_finite = _front_position_um(
        eta, nz, ny, nx, spacing_um
    )
    positions.append(position)
    q_max = max(q_max, block_q_max)
    finite &= block_finite
    for _ in range(BLOCK_COUNT):
        eta = run_block(eta)
        jax.block_until_ready(eta)
        position, block_q_max, block_finite = _front_position_um(
            eta, nz, ny, nx, spacing_um
        )
        positions.append(position)
        q_max = max(q_max, block_q_max)
        finite &= block_finite
    positions = np.asarray(positions)
    times_us = (
        np.arange(BLOCK_COUNT + 1) * BLOCK_STEPS * DT * 1e6
    )
    slope = float(
        np.polyfit(times_us[2:], positions[2:], deg=1)[0]
    )
    monotone = bool(
        np.all(np.diff(positions[2:]) >= -0.51 * spacing_um)
    )
    advance = float(positions[-1] - positions[0])
    return {
        "spacing_um": float(spacing_um),
        "undercooling_K": float(undercooling_K),
        "steps": BLOCK_STEPS * BLOCK_COUNT,
        "time_us": float(times_us[-1]),
        "initial_front_um": float(positions[0]),
        "final_front_um": float(positions[-1]),
        "front_advance_um": advance,
        "fitted_velocity_um_per_us": slope,
        "monotone": monotone,
        "monotonicity_window": (
            "after two 40-us interface-relaxation blocks"
        ),
        "finite": bool(finite),
        "q_max": q_max,
        "positions_um": positions.tolist(),
        "times_us": times_us.tolist(),
        "pass": bool(
            finite
            and monotone
            and q_max <= 1.0 + 1e-5
            and (
                undercooling_K < 20.0
                or advance >= 0.5 * spacing_um
            )
        ),
    }


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    operator = _operator_probe()
    planar = [
        _planar_run(spacing, undercooling)
        for spacing in SPACINGS_UM
        for undercooling in UNDERCOOLINGS_K
    ]
    convergence = []
    for undercooling in UNDERCOOLINGS_K:
        fine = next(
            row
            for row in planar
            if row["spacing_um"] == 1.0
            and row["undercooling_K"] == undercooling
        )
        coarse = next(
            row
            for row in planar
            if row["spacing_um"] == 2.0
            and row["undercooling_K"] == undercooling
        )
        denominator = max(
            abs(fine["fitted_velocity_um_per_us"]), 1e-12
        )
        convergence.append(
            {
                "undercooling_K": undercooling,
                "relative_velocity_difference": float(
                    abs(
                        coarse["fitted_velocity_um_per_us"]
                        - fine["fitted_velocity_um_per_us"]
                    )
                    / denominator
                ),
            }
        )
    report = {
        "model": "isotropic multi-order-parameter Allen-Cahn",
        "operator": operator,
        "planar_runs": planar,
        "grid_convergence": convergence,
        "operator_pass": operator["pass"],
        "planar_pass": bool(all(row["pass"] for row in planar)),
    }
    with (
        reports_dir / "isotropic_operator_planar_report.json"
    ).open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
