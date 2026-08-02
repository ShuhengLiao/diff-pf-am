"""Record event-resolved G-R data without changing compact-sphere physics."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)


DOMAIN_LENGTH_MM = 0.4
DOMAIN_WIDTH_MM = 0.2
DOMAIN_HEIGHT_MM = 0.2
NX = 200
NY = 100
NZ = 100
N_GRAINS = 128000
N_STEPS = 15000
CHUNK = 50
THRESHOLD_DISTRIBUTIONS_K = ((12.0, 6.0), (8.0, 4.0), (6.0, 3.0), (4.0, 2.0))
PROPOSAL_DENSITY_M3 = 1.0e14

# Yuan et al., Mater. Sci. Eng. 861 (2020) 012007, Eq. (2).
# These IN625 reference kinetics define the literature overlay only; they are
# not treated as calibrated phase-field parameters.
HUNT_KINETIC_A_M_S_K_N = 3.97e-6
HUNT_KINETIC_EXPONENT = 3.1
FULLY_COLUMNAR_EQUIAXED_FRACTION = 0.0066
FULLY_EQUIAXED_EQUIAXED_FRACTION = 0.66
REFERENCE_DOI = "10.1088/1757-899X/861/1/012007"

EXPECTED_FORWARD = {
    "mu12_sigma6": (97, 1522.570908820382, 4.493179711820565),
    "mu8_sigma4": (126, 1525.1172938328984, 3.306009426205447),
    "mu6_sigma3": (131, 1526.950824039904, 2.703360206319149),
    "mu4_sigma2": (136, 1528.8647549035832, 1.84929720020106),
}


def _write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write an empty event table")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def site_neighbor_indices(site_linear_indices, grid_shape):
    """Return central-difference neighbors in x, y, z order."""
    shape = tuple(int(value) for value in grid_shape)
    sites = np.asarray(site_linear_indices, dtype=np.int64).reshape(-1)
    coordinates = np.stack(np.unravel_index(sites, shape), axis=1)
    if np.any(coordinates <= 0) or np.any(
        coordinates >= np.asarray(shape, dtype=np.int64) - 1
    ):
        raise ValueError("G-R diagnostic requires interior event sites")

    neighbors = []
    for axis in (2, 1, 0):
        lower = coordinates.copy()
        upper = coordinates.copy()
        lower[:, axis] -= 1
        upper[:, axis] += 1
        neighbors.append(
            (
                np.ravel_multi_index(lower.T, shape).astype(np.int32),
                np.ravel_multi_index(upper.T, shape).astype(np.int32),
            )
        )
    return tuple(neighbors)


def local_gr_values(
    temperature_previous,
    temperature_current,
    site_linear_indices,
    neighbor_indices,
    spacing_m_xyz,
    dt_s,
):
    """Evaluate G and R=|dT/dt|/G at fixed sites."""
    previous = jnp.reshape(temperature_previous, (-1,))
    current = jnp.reshape(temperature_current, (-1,))
    gradients = []
    for (lower, upper), spacing in zip(neighbor_indices, spacing_m_xyz):
        gradients.append(
            (current[upper] - current[lower]) / (2.0 * float(spacing))
        )
    gradient_xyz = jnp.stack(gradients, axis=1)
    gradient_magnitude = jnp.sqrt(jnp.sum(gradient_xyz**2, axis=1))
    site_indices = jnp.asarray(site_linear_indices)
    cooling_rate = (
        previous[site_indices] - current[site_indices]
    ) / float(dt_s)
    solidification_rate = jnp.where(
        gradient_magnitude > 0.0,
        jnp.maximum(cooling_rate, 0.0) / gradient_magnitude,
        jnp.nan,
    )
    return gradient_xyz, gradient_magnitude, cooling_rate, solidification_rate


def hunt_gaumann_boundary(
    solidification_rate_m_s,
    equiaxed_fraction,
    effective_density_m3,
    kinetic_a=HUNT_KINETIC_A_M_S_K_N,
    exponent=HUNT_KINETIC_EXPONENT,
):
    """Return G(R) for the high-gradient Hunt/Gaeumann criterion."""
    rate = np.asarray(solidification_rate_m_s, dtype=np.float64)
    coefficient = (
        1.0
        / float(kinetic_a)
        * (
            1.0
            / (float(exponent) + 1.0)
            * (
                4.0
                * np.pi
                * float(effective_density_m3)
                / (3.0 * float(equiaxed_fraction))
            )
            ** (1.0 / 3.0)
        )
        ** float(exponent)
    )
    return (rate * coefficient) ** (1.0 / float(exponent))


def hunt_gaumann_metrics(
    gradient_K_m,
    solidification_rate_m_s,
    effective_density_m3,
    kinetic_a=HUNT_KINETIC_A_M_S_K_N,
    exponent=HUNT_KINETIC_EXPONENT,
):
    """Return criterion value, implied equiaxed fraction, and regime."""
    gradient = np.asarray(gradient_K_m, dtype=np.float64)
    rate = np.asarray(solidification_rate_m_s, dtype=np.float64)
    criterion = gradient**float(exponent) / rate
    implied_fraction = (
        4.0
        * np.pi
        * float(effective_density_m3)
        / (
            3.0
            * (float(exponent) + 1.0) ** 3
            * (float(kinetic_a) * criterion) ** (3.0 / float(exponent))
        )
    )
    columnar_boundary = (
        hunt_gaumann_boundary(
            np.ones_like(rate),
            FULLY_COLUMNAR_EQUIAXED_FRACTION,
            effective_density_m3,
            kinetic_a,
            exponent,
        )
        ** float(exponent)
    )
    equiaxed_boundary = (
        hunt_gaumann_boundary(
            np.ones_like(rate),
            FULLY_EQUIAXED_EQUIAXED_FRACTION,
            effective_density_m3,
            kinetic_a,
            exponent,
        )
        ** float(exponent)
    )
    normalized_columnar = criterion / columnar_boundary
    normalized_equiaxed = criterion / equiaxed_boundary
    regime = np.where(
        normalized_columnar > 1.0,
        "fully_columnar",
        np.where(normalized_equiaxed < 1.0, "fully_equiaxed", "mixed"),
    )
    return criterion, implied_fraction, normalized_columnar, regime


def _make_event_runner(problem, sphere):
    model = problem["config"]
    bank = problem["bank"]
    initialize, step = make_compact_sphere_stepper(model, bank, sphere)
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    chunk = int(problem["chunk"])
    num_sites = int(stencil.num_sites)
    site_indices = np.asarray(stencil.site_linear_indices[:num_sites])
    neighbors_host = site_neighbor_indices(site_indices, model.grid_shape)
    neighbors = tuple(
        (jnp.asarray(lower), jnp.asarray(upper))
        for lower, upper in neighbors_host
    )
    spacing_m_xyz = tuple(float(value) * 1.0e-3 for value in model.spacing)

    @jax.jit
    def run_chunk(state, records, step_start, parameters):
        def thermal_step(carry, offset):
            values, stored = carry
            step_id = step_start + offset + 1
            current = temperature_at_step(step_id, thermal)
            previous = values.temperature_prev
            values, diagnostic = step(values, current, parameters)
            event = diagnostic.threshold.event_hard[:num_sites]
            not_recorded = stored[0] < 0
            write = event & not_recorded
            gradient_xyz, gradient, cooling, rate = local_gr_values(
                previous,
                current,
                stencil.site_linear_indices[:num_sites],
                neighbors,
                spacing_m_xyz,
                model.dt,
            )
            site_temperature = jnp.reshape(current, (-1,))[
                stencil.site_linear_indices[:num_sites]
            ]
            stored_next = (
                jnp.where(write, step_id, stored[0]),
                jnp.where(write, site_temperature, stored[1]),
                jnp.where(write, cooling, stored[2]),
                jnp.where(write, gradient_xyz[:, 0], stored[3]),
                jnp.where(write, gradient_xyz[:, 1], stored[4]),
                jnp.where(write, gradient_xyz[:, 2], stored[5]),
                jnp.where(write, gradient, stored[6]),
                jnp.where(write, rate, stored[7]),
            )
            return (values, stored_next), None

        return jax.lax.scan(
            thermal_step,
            (state, records),
            jnp.arange(chunk, dtype=jnp.int32),
        )[0]

    def run(parameters):
        initial_temperature = temperature_at_step(0, thermal)
        state = initialize(problem["initial_eta"], initial_temperature)
        temperature_dtype = initial_temperature.dtype
        records = (
            jnp.full((num_sites,), -1, dtype=jnp.int32),
            *(
                jnp.full((num_sites,), jnp.nan, dtype=temperature_dtype)
                for _ in range(7)
            ),
        )
        for step_start in range(0, int(problem["n_steps"]), chunk):
            state, records = run_chunk(
                state,
                records,
                jnp.asarray(step_start, dtype=jnp.int32),
                parameters,
            )
        return jax.device_get((state, records))

    return run, stencil


def _finite_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "maximum": float(np.max(values)),
    }


def run(out_dir, case_name, bank_seed=0):
    if not jax.config.x64_enabled:
        raise RuntimeError("G-R diagnostic requires JAX_ENABLE_X64=true")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    sphere = CompactSphereConfig(
        radius_um=8.0,
        interface_width_um=4.0,
        ac_substeps=4,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    base_parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=4.0,
        anisotropy_epsilon=0.0,
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=bank_seed,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
        case=case_name,
        n_grains=N_GRAINS,
        domain_length_mm=DOMAIN_LENGTH_MM,
        domain_width_mm=DOMAIN_WIDTH_MM,
        domain_height_mm=DOMAIN_HEIGHT_MM,
        nx=NX,
        ny=NY,
        nz=NZ,
    )
    run_events, stencil = _make_event_runner(problem, sphere)
    num_sites = int(stencil.num_sites)
    site_cells = np.asarray(
        stencil.site_linear_indices[:num_sites], dtype=np.int32
    )
    site_centers_um = np.asarray(problem["centroids"])[site_cells] * 1000.0
    critical_uniform = np.asarray(stencil.threshold_uniform[:num_sites])
    effective_density = float(problem["bank_summary"]["effective_density_m3"])

    started = time.perf_counter()
    event_rows = []
    case_rows = []
    arrays = {}
    for mean_undercooling, std_undercooling in THRESHOLD_DISTRIBUTIONS_K:
        parameters = base_parameters._replace(
            mean_undercooling_K=mean_undercooling,
            std_undercooling_K=std_undercooling,
        )
        state, records = run_events(parameters)
        del state
        (
            event_step,
            event_temperature,
            cooling_rate,
            gradient_x,
            gradient_y,
            gradient_z,
            gradient,
            solidification_rate,
        ) = (np.asarray(value) for value in records)
        fired = event_step >= 0
        case_id = f"mu{mean_undercooling:g}_sigma{std_undercooling:g}"
        event_count = int(np.count_nonzero(fired))
        if event_count == 0:
            raise RuntimeError(f"{case_id} produced no events")
        if np.any(~np.isfinite(gradient[fired])) or np.any(
            gradient[fired] <= 0.0
        ):
            raise RuntimeError(f"{case_id} has invalid event gradients")
        if np.any(~np.isfinite(solidification_rate[fired])) or np.any(
            solidification_rate[fired] <= 0.0
        ):
            raise RuntimeError(f"{case_id} has invalid event rates")

        criterion, implied_fraction, normalized, regime = hunt_gaumann_metrics(
            gradient[fired],
            solidification_rate[fired],
            effective_density,
        )
        fired_indices = np.flatnonzero(fired)
        critical_undercooling = np.asarray(
            jax.device_get(
                truncated_gaussian_undercooling(
                    jnp.asarray(critical_uniform),
                    mean_undercooling,
                    std_undercooling,
                )
            )
        )
        for local_row, site_id in enumerate(fired_indices):
            event_rows.append(
                {
                    "case_id": case_id,
                    "mean_undercooling_K": mean_undercooling,
                    "std_undercooling_K": std_undercooling,
                    "site_id": int(site_id),
                    "cell_linear_index": int(site_cells[site_id]),
                    "x_um": float(site_centers_um[site_id, 0]),
                    "y_um": float(site_centers_um[site_id, 1]),
                    "z_um": float(site_centers_um[site_id, 2]),
                    "event_step": int(event_step[site_id]),
                    "event_time_ms": float(
                        event_step[site_id] * problem["config"].dt * 1000.0
                    ),
                    "critical_undercooling_K": float(
                        critical_undercooling[site_id]
                    ),
                    "event_temperature_K": float(event_temperature[site_id]),
                    "cooling_rate_K_s": float(cooling_rate[site_id]),
                    "gradient_x_K_m": float(gradient_x[site_id]),
                    "gradient_y_K_m": float(gradient_y[site_id]),
                    "gradient_z_K_m": float(gradient_z[site_id]),
                    "G_K_m": float(gradient[site_id]),
                    "R_m_s": float(solidification_rate[site_id]),
                    "G_power_n_over_R": float(criterion[local_row]),
                    "implied_equiaxed_fraction": float(
                        implied_fraction[local_row]
                    ),
                    "normalized_columnar_criterion": float(
                        normalized[local_row]
                    ),
                    "reference_regime": str(regime[local_row]),
                }
            )

        event_temperatures = event_temperature[fired]
        actual_forward = (
            event_count,
            float(np.mean(event_temperatures)),
            float(np.std(event_temperatures)),
        )
        expected_forward = EXPECTED_FORWARD[case_id]
        exact_forward = bool(
            actual_forward[0] == expected_forward[0]
            and np.isclose(actual_forward[1], expected_forward[1], atol=1.0e-8)
            and np.isclose(actual_forward[2], expected_forward[2], atol=1.0e-8)
        )
        if not exact_forward:
            raise RuntimeError(
                f"{case_id} forward mismatch: {actual_forward} != "
                f"{expected_forward}"
            )
        unique_regimes, counts = np.unique(regime, return_counts=True)
        case_row = {
            "case_id": case_id,
            "mean_undercooling_K": mean_undercooling,
            "std_undercooling_K": std_undercooling,
            "event_count": event_count,
            "event_temperature_mean_K": actual_forward[1],
            "event_temperature_std_K": actual_forward[2],
            "forward_exact": exact_forward,
            "G_K_m": _finite_summary(gradient[fired]),
            "R_m_s": _finite_summary(solidification_rate[fired]),
            "G_power_n_over_R": _finite_summary(criterion),
            "implied_equiaxed_fraction": _finite_summary(implied_fraction),
            "normalized_columnar_criterion": _finite_summary(normalized),
            "reference_regime_counts": {
                str(name): int(count)
                for name, count in zip(unique_regimes, counts)
            },
        }
        case_rows.append(case_row)
        arrays[f"{case_id}_event_step"] = event_step.astype(np.int32)
        arrays[f"{case_id}_G_K_m"] = gradient.astype(np.float64)
        arrays[f"{case_id}_R_m_s"] = solidification_rate.astype(np.float64)
        print(json.dumps(case_row), flush=True)

    report = {
        "task": "event-resolved compact-sphere G-R diagnostic",
        "complete": True,
        "forward_exact": bool(all(row["forward_exact"] for row in case_rows)),
        "cases": case_rows,
        "bank_summary": problem["bank_summary"],
        "domain_mm_xyz": [
            DOMAIN_LENGTH_MM,
            DOMAIN_WIDTH_MM,
            DOMAIN_HEIGHT_MM,
        ],
        "grid_shape_zyx": [NZ, NY, NX],
        "n_steps": N_STEPS,
        "dt_s": float(problem["config"].dt),
        "final_time_ms": N_STEPS * float(problem["config"].dt) * 1000.0,
        "gr_definition": {
            "G": "central spatial difference of the existing temperature field at the hard event step",
            "R": "positive backward cooling rate divided by G at the hard event step",
        },
        "hunt_gaumann_reference": {
            "doi": REFERENCE_DOI,
            "kinetic_a_m_s_K_minus_n": HUNT_KINETIC_A_M_S_K_N,
            "kinetic_exponent": HUNT_KINETIC_EXPONENT,
            "fully_columnar_phi_E": FULLY_COLUMNAR_EQUIAXED_FRACTION,
            "fully_equiaxed_phi_E": FULLY_EQUIAXED_EQUIAXED_FRACTION,
            "n0_m3": effective_density,
            "limitation": (
                "IN625 literature kinetics used as a reference overlay; "
                "not calibrated to the present phase-field model"
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "event_gr.csv", event_rows)
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        numpy_dir / "event_gr.npz",
        site_linear_indices=site_cells,
        site_centers_um=site_centers_um,
        **arrays,
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--case-name", required=True)
    parser.add_argument("--bank-seed", type=int, default=0)
    arguments = parser.parse_args()
    run(**vars(arguments))


if __name__ == "__main__":
    main()
