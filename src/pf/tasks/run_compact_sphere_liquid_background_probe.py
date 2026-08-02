"""Evolve an implanted sphere in the dynamic Case-0 field without grains."""
import argparse
import json
from pathlib import Path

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
from src.pf.gaussian_nucleation.compact_sphere.integrator import (
    make_subcycled_ac_integrator,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.tasks.run_compact_sphere_stage_d import (
    N_STEPS,
    SOLID_Q_MIN,
    _single_site_bank,
)
from src.pf.tasks.run_compact_sphere_stage_d_gauss_temperature_probe import (
    make_gauss_legendre_temperature_at_step,
)


CASES = (
    {
        "label": "surface_r5",
        "site_linear_index": 954904,
        "orientation": 3,
        "radius_um": 5.0,
        "event_step": 5513,
    },
    {
        "label": "surface_r8",
        "site_linear_index": 954904,
        "orientation": 3,
        "radius_um": 8.0,
        "event_step": 5513,
    },
)


def _run_case(problem, case, gauss_order, kinetic_scale):
    sphere = CompactSphereConfig(
        radius_um=case["radius_um"],
        interface_width_um=4.0,
        ac_substeps=4,
    )
    bank = _single_site_bank(
        case["site_linear_index"], case["orientation"], 0.5
    )
    stencil = build_compact_sphere_stencil(
        problem["config"], bank, sphere
    )
    valid = np.asarray(stencil.target_valid[0], dtype=bool)
    support_indices = np.asarray(stencil.target_cell_indices[0])[valid]
    weights = np.asarray(stencil.kernel_weights[0])[valid]
    orientation = int(case["orientation"])
    eta = jnp.zeros_like(problem["initial_eta"])
    eta = eta.at[support_indices, orientation].set(weights)
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(problem["config"], sphere)
    temperature_at_step = make_gauss_legendre_temperature_at_step(
        problem["centroids"], gauss_order
    )
    thermal = problem["thermal_parameters"]
    event_step = int(case["event_step"])
    previous = jnp.reshape(temperature_at_step(event_step, thermal), (-1,))

    def make_run_steps(count):
        @jax.jit
        def run_steps(values, temperature_previous, step_start):
            def one_step(carry, offset):
                eta_previous, thermal_previous = carry
                current = jnp.reshape(
                    temperature_at_step(
                        step_start + offset + 1, thermal
                    ),
                    (-1,),
                )
                return (
                    integrate(
                        eta_previous,
                        thermal_previous,
                        current,
                        parameters,
                    ),
                    current,
                ), None

            result, _ = jax.lax.scan(
                one_step,
                (values, temperature_previous),
                jnp.arange(count, dtype=jnp.int32),
            )
            return result

        return run_steps

    initial_q = np.asarray(jax.device_get(jnp.sum(eta**2, axis=1)))
    initial_visible = int(np.count_nonzero(initial_q >= SOLID_Q_MIN))
    chunk_size = 50
    run_full_chunk = make_run_steps(chunk_size)
    current_step = event_step
    while current_step + chunk_size <= N_STEPS:
        eta, previous = run_full_chunk(
            eta, previous, jnp.asarray(current_step, dtype=jnp.int32)
        )
        current_step += chunk_size
    remainder = N_STEPS - current_step
    if remainder:
        eta, previous = make_run_steps(remainder)(
            eta, previous, jnp.asarray(current_step, dtype=jnp.int32)
        )

    eta_final = np.asarray(jax.device_get(eta))
    q = np.sum(eta_final**2, axis=1)
    dominant = np.argmax(eta_final, axis=1)
    visible = (q >= SOLID_Q_MIN) & (dominant == orientation)
    core = int(case["site_linear_index"])
    return {
        **case,
        "kinetic_scale": float(kinetic_scale),
        "gauss_legendre_order": int(gauss_order),
        "support_cell_count": int(support_indices.size),
        "initial_visible_cell_count": initial_visible,
        "final_target_visible_cell_count": int(np.count_nonzero(visible)),
        "final_to_initial_visible_ratio": float(
            np.count_nonzero(visible) / max(initial_visible, 1)
        ),
        "final_support_visible_cell_count": int(
            np.count_nonzero(visible[support_indices])
        ),
        "final_target_orientation_mass": float(
            np.sum(eta_final[:, orientation] ** 2)
        ),
        "core_q": float(q[core]),
        "core_target_eta": float(eta_final[core, orientation]),
        "core_visible": bool(visible[core]),
        "q_max": float(np.max(q)),
        "finite": bool(np.all(np.isfinite(eta_final))),
    }


def run(out_dir, gauss_order=32, kinetic_scale=4.0):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    problem = build_compact_sphere_case0_problem(
        n_steps=50,
        chunk=50,
        proposal_density_m3=0.0,
        sphere_config=CompactSphereConfig(),
    )
    rows = [
        _run_case(problem, case, gauss_order, kinetic_scale)
        for case in CASES
    ]
    report = {
        "probe": "dynamic thermal field with liquid background",
        "cases": rows,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gauss-order", type=int, default=32)
    parser.add_argument("--kinetic-scale", type=float, default=4.0)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.gauss_order, arguments.kinetic_scale)


if __name__ == "__main__":
    main()
