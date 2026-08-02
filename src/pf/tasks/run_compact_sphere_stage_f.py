"""Validate compact-sphere local, dynamic, and full Case-0 gradients."""
import argparse
import json
from math import prod
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
    compact_sphere_interface_parameters,
)
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_simulator,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.gaussian_nucleation.config import GaussianModelConfig


REDUCED_SEEDS = tuple(range(8))
REDUCED_STEPS = 24
FULL_STEPS = 10000
FULL_CHUNK = 50
FINITE_DIFFERENCE_STEPS = jnp.asarray(
    [0.5, 0.01, 0.02, 0.25, 0.25], dtype=jnp.float64
)


def _manual_bank(shape, seed):
    rng = np.random.default_rng(seed)
    axes = [tuple(range(6, int(size) - 4, 8)) for size in shape]
    coordinates = np.asarray(
        [(z, y, x) for z in axes[0] for y in axes[1] for x in axes[2]],
        dtype=np.int32,
    )
    sites = np.ravel_multi_index(coordinates.T, shape).astype(np.int32)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(sites, dtype=jnp.int32),
        threshold_uniform=jnp.asarray(
            rng.random(sites.size), dtype=jnp.float64
        ),
        orientations=jnp.ones((sites.size,), dtype=jnp.int32),
        priority=jnp.arange(sites.size, dtype=jnp.float64),
        proposal_count=int(sites.size),
        accepted_count=int(sites.size),
        proposal_density_m3=0.0,
        reference_proposal_density_m3=0.0,
        effective_density_m3=0.0,
        minimum_center_spacing_um=0.0,
    )


def _gradient_energy(eta, shape):
    field = jnp.reshape(eta, shape + (eta.shape[1],))
    value = jnp.asarray(0.0, dtype=eta.dtype)
    for axis in range(3):
        value = value + jnp.mean(jnp.diff(field, axis=axis) ** 2)
    return value


def _reduced_objective(seed, values, sphere):
    shape = (29, 29, 29)
    cells = int(prod(shape))
    model = GaussianModelConfig(
        grid_shape=shape,
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=2,
        anisotropy_epsilon=0.0,
    )
    bank = _manual_bank(shape, seed)
    base_temperature = jnp.linspace(1650.0, 1480.0, REDUCED_STEPS + 1)
    z_coordinate = jnp.repeat(
        jnp.arange(shape[0], dtype=jnp.float64), shape[1] * shape[2]
    )
    spatial_temperature = 0.5 * (z_coordinate - 0.5 * (shape[0] - 1))

    def temperature_at_step(step, process_inputs):
        efficiency, offset = process_inputs
        return (
            300.0
            + efficiency
            * (base_temperature[step] - 300.0 + spatial_temperature)
            + offset
        )

    simulator = make_compact_sphere_simulator(
        temperature_at_step,
        REDUCED_STEPS,
        model,
        bank,
        sphere,
        chunk=6,
    )
    process_inputs = jnp.asarray([values[1], values[0]], dtype=jnp.float64)
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=values[2],
        mean_undercooling_K=values[3],
        std_undercooling_K=values[4],
        anisotropy_epsilon=0.0,
    )
    initial_eta = jnp.zeros((cells, 2), dtype=jnp.float64)
    state = simulator(initial_eta, process_inputs, parameters)
    q = jnp.sum(state.eta**2, axis=1)
    return jnp.mean(q) + 0.1 * _gradient_energy(state.eta, shape)


def _relative_error(actual, expected):
    return float(abs(actual - expected) / max(abs(expected), 1e-12))


def _local_checks(sphere, kinetic_scale):
    model = GaussianModelConfig(
        grid_shape=(7, 7, 7),
        spacing=(0.002, 0.002, 0.002),
        dt=2e-7,
        num_orientations=2,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(model, sphere)
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    eta = jax.nn.one_hot(
        jnp.zeros((343,), dtype=jnp.int32), 2, dtype=jnp.float64
    ) * 0.2

    def kinetic_temperature_objective(values):
        previous = jnp.full((343,), 1525.0 + values[0])
        current = jnp.full((343,), 1520.0 + values[0])
        parameters = CompactSphereParameters(
            m_g=m_g,
            kappa_g=kappa_g,
            kinetic_scale=values[1],
            anisotropy_epsilon=0.0,
        )
        result = integrate(eta, previous, current, parameters)
        return jnp.sum(result**2)

    kt = jnp.asarray([0.0, kinetic_scale], dtype=jnp.float64)
    kt_direction = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
    _, kt_jvp = jax.jvp(
        kinetic_temperature_objective, (kt,), (kt_direction,)
    )
    step = 1e-5
    kt_fd = (
        kinetic_temperature_objective(kt + step * kt_direction)
        - kinetic_temperature_objective(kt - step * kt_direction)
    ) / (2.0 * step)

    uniforms = jnp.asarray([0.1, 0.4, 0.8], dtype=jnp.float64)

    def threshold_objective(values):
        return jnp.sum(
            truncated_gaussian_undercooling(uniforms, values[0], values[1])
        )

    threshold_values = jnp.asarray([12.0, 6.0], dtype=jnp.float64)
    threshold_direction = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
    _, threshold_jvp = jax.jvp(
        threshold_objective,
        (threshold_values,),
        (threshold_direction,),
    )
    threshold_fd = (
        threshold_objective(threshold_values + step * threshold_direction)
        - threshold_objective(threshold_values - step * threshold_direction)
    ) / (2.0 * step)
    checks = {
        "temperature_kinetic": {
            "jvp": float(kt_jvp),
            "finite_difference": float(kt_fd),
            "relative_error": _relative_error(float(kt_jvp), float(kt_fd)),
        },
        "mean_std": {
            "jvp": float(threshold_jvp),
            "finite_difference": float(threshold_fd),
            "relative_error": _relative_error(
                float(threshold_jvp), float(threshold_fd)
            ),
        },
    }
    return checks, all(row["relative_error"] <= 0.02 for row in checks.values())


def _reduced_dynamic(sphere, kinetic_scale):
    baseline = jnp.asarray(
        [0.0, 1.0, kinetic_scale, 12.0, 6.0], dtype=jnp.float64
    )
    ad_gradients = []
    objectives = []
    for seed in REDUCED_SEEDS:
        value, gradient = jax.value_and_grad(_reduced_objective, argnums=1)(
            seed, baseline, sphere
        )
        objectives.append(float(value))
        ad_gradients.append(np.asarray(gradient))
    ad_mean = np.mean(ad_gradients, axis=0)
    fd_mean = []
    for parameter_id in range(baseline.size):
        step = FINITE_DIFFERENCE_STEPS[parameter_id]
        direction = jnp.zeros_like(baseline).at[parameter_id].set(step)
        plus = np.mean(
            [
                float(_reduced_objective(seed, baseline + direction, sphere))
                for seed in REDUCED_SEEDS
            ]
        )
        minus = np.mean(
            [
                float(_reduced_objective(seed, baseline - direction, sphere))
                for seed in REDUCED_SEEDS
            ]
        )
        fd_mean.append((plus - minus) / (2.0 * float(step)))
    fd_mean = np.asarray(fd_mean)
    denominator = np.linalg.norm(ad_mean) * np.linalg.norm(fd_mean)
    cosine = float(np.dot(ad_mean, fd_mean) / max(denominator, 1e-30))
    nonzero = (np.abs(ad_mean) > 1e-12) | (np.abs(fd_mean) > 1e-12)
    sign_matches = int(
        np.count_nonzero(
            (np.sign(ad_mean) == np.sign(fd_mean)) & nonzero
        )
    )
    report = {
        "seeds": REDUCED_SEEDS,
        "objective_mean": float(np.mean(objectives)),
        "ad_gradient_mean": ad_mean.tolist(),
        "hard_fd_gradient_mean": fd_mean.tolist(),
        "cosine_similarity": cosine,
        "sign_matches": sign_matches,
        "nonzero_parameter_count": int(np.count_nonzero(nonzero)),
    }
    passed = bool(cosine >= 0.8 and sign_matches >= 4)
    return report, passed


def _full_vjp(
    interface_width_um,
    radius_um,
    kinetic_scale,
    ac_substeps,
    density,
):
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    problem = build_compact_sphere_case0_problem(
        n_steps=FULL_STEPS,
        chunk=FULL_CHUNK,
        bank_seed=0,
        proposal_density_m3=density,
        sphere_config=sphere,
    )
    base_temperature_at_step = problem["temperature_at_step"]

    def temperature_at_step(step, process_inputs):
        efficiency, phi1, phi2, offset = process_inputs
        return base_temperature_at_step(
            step, (efficiency, phi1, phi2)
        ) + offset

    simulator = make_compact_sphere_simulator(
        temperature_at_step,
        FULL_STEPS,
        problem["config"],
        problem["bank"],
        sphere,
        chunk=FULL_CHUNK,
    )
    baseline = jnp.asarray(
        [
            0.0,
            problem["thermal_parameters"][0],
            kinetic_scale,
            12.0,
            6.0,
        ],
        dtype=jnp.float32,
    )
    reference_temperature = np.asarray(
        jax.device_get(
            base_temperature_at_step(3000, problem["thermal_parameters"])
        )
    )
    objective_mask = jnp.asarray(
        reference_temperature >= problem["config"].nucleation.liquidus_temperature
    )
    shape = tuple(problem["config"].grid_shape)

    def objective(values):
        process_inputs = (
            values[1],
            problem["thermal_parameters"][1],
            problem["thermal_parameters"][2],
            values[0],
        )
        parameters = CompactSphereParameters(
            m_g=m_g,
            kappa_g=kappa_g,
            kinetic_scale=values[2],
            mean_undercooling_K=values[3],
            std_undercooling_K=values[4],
            anisotropy_epsilon=0.0,
        )
        state = simulator(problem["initial_eta"], process_inputs, parameters)
        q = jnp.sum(state.eta**2, axis=1)
        solid = jnp.sum(jnp.where(objective_mask, q, 0.0)) / jnp.maximum(
            jnp.sum(objective_mask), 1
        )
        return solid + 0.01 * _gradient_energy(state.eta, shape)

    value, gradient = jax.value_and_grad(objective)(baseline)
    value_host, gradient_host = jax.device_get((value, gradient))
    gradient_host = np.asarray(gradient_host)
    return {
        "value": float(value_host),
        "gradient": gradient_host.tolist(),
        "finite": bool(
            np.isfinite(value_host) and np.all(np.isfinite(gradient_host))
        ),
        "nonzero_parameter_count": int(
            np.count_nonzero(np.abs(gradient_host) > 1e-12)
        ),
        "objective_mask_cell_count": int(np.count_nonzero(reference_temperature >= 1609.0)),
    }


def run(
    out_dir,
    interface_width_um,
    radius_um,
    kinetic_scale,
    ac_substeps,
    density,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    sphere = CompactSphereConfig(
        radius_um=radius_um,
        interface_width_um=interface_width_um,
        ac_substeps=ac_substeps,
    )
    m_g, kappa_g = compact_sphere_interface_parameters(interface_width_um)
    started = time.perf_counter()
    local, local_pass = _local_checks(sphere, kinetic_scale)
    reduced, reduced_pass = _reduced_dynamic(sphere, kinetic_scale)
    full = None
    if local_pass and reduced_pass:
        full = _full_vjp(
            interface_width_um,
            radius_um,
            kinetic_scale,
            ac_substeps,
            density,
        )
    full_pass = bool(
        full is not None
        and full["finite"]
        and full["nonzero_parameter_count"] >= 4
    )
    report = {
        "stage": "F",
        "model": "compact-sphere gradient validation",
        "pass": local_pass and reduced_pass and full_pass,
        "local_pass": local_pass,
        "reduced_dynamic_pass": reduced_pass,
        "full_vjp_pass": full_pass,
        "local": local,
        "reduced_dynamic": reduced,
        "full_vjp": full,
        "parameter_order": [
            "temperature_offset_K",
            "thermal_efficiency",
            "kinetic_scale",
            "mean_undercooling_K",
            "std_undercooling_K",
        ],
        "m_g": m_g,
        "kappa_g": kappa_g,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "claim_boundary": (
            "The full VJP validates a finite dynamic surrogate gradient; "
            "it is not the exact derivative of discrete event identities."
        ),
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if not report["pass"]:
        raise SystemExit(6)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--interface-width-um", type=float, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    parser.add_argument("--kinetic-scale", type=float, required=True)
    parser.add_argument("--ac-substeps", type=int, required=True)
    parser.add_argument("--density-m3", type=float, required=True)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.interface_width_um,
        arguments.radius_um,
        arguments.kinetic_scale,
        arguments.ac_substeps,
        arguments.density_m3,
    )


if __name__ == "__main__":
    main()
