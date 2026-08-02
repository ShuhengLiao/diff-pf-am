"""Count dynamically eligible full-support sites for several sphere radii."""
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
    compact_sphere_offsets,
)
from src.pf.tasks.run_compact_sphere_stage_d import (
    CHUNK,
    N_STEPS,
    _full_support_candidates,
)
from src.pf.tasks.run_compact_sphere_stage_d_gauss_temperature_probe import (
    make_gauss_legendre_temperature_at_step,
)


RADII_UM = (8.0, 10.0, 14.0, 18.0)


def _crossing_fields(problem, sphere, kinetic_scale):
    model = problem["config"]
    m_g, kappa_g = compact_sphere_interface_parameters(
        sphere.interface_width_um
    )
    parameters = CompactSphereParameters(
        m_g=m_g,
        kappa_g=kappa_g,
        kinetic_scale=kinetic_scale,
        anisotropy_epsilon=0.0,
    )
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]

    @jax.jit
    def run_chunk(eta, previous, armed, crossed, q_at_crossing, step_start):
        def thermal_step(carry, offset):
            values, temperature_previous, armed_cells, seen, q_cross = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            values = integrate(
                values, temperature_previous, current, parameters
            )
            q = jnp.sum(values**2, axis=1)
            armed_cells = armed_cells | (
                (current > model.nucleation.liquidus_temperature)
                & (q < sphere.q_arm_max)
            )
            previous_under = (
                model.material.melting_temperature - temperature_previous
            )
            current_under = model.material.melting_temperature - current
            crossing = (
                armed_cells
                & (~seen)
                & (previous_under < 12.0)
                & (current_under >= 12.0)
            )
            return (
                values,
                current,
                armed_cells,
                seen | crossing,
                jnp.where(crossing, q, q_cross),
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (eta, previous, armed, crossed, q_at_crossing),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    armed = jnp.zeros((eta.shape[0],), dtype=bool)
    crossed = jnp.zeros((eta.shape[0],), dtype=bool)
    q_at_crossing = jnp.full((eta.shape[0],), jnp.inf, dtype=eta.dtype)
    for step_start in range(0, N_STEPS, CHUNK):
        eta, previous, armed, crossed, q_at_crossing = run_chunk(
            eta,
            previous,
            armed,
            crossed,
            q_at_crossing,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    return jax.device_get((crossed, q_at_crossing))


def _radius_candidates(problem, sphere, crossed, q_at_crossing):
    model = problem["config"]
    shape = np.asarray(model.grid_shape, dtype=int)
    coordinates = np.indices(tuple(shape)).reshape(3, -1).T
    support_um = sphere.radius_um + 0.5 * sphere.interface_width_um
    hx, hy, hz = (1000.0 * float(value) for value in model.spacing)
    margins = np.ceil(
        support_um / np.asarray((hz, hy, hx))
    ).astype(int)
    interior = np.all(
        (coordinates >= margins) & (coordinates < shape - margins), axis=1
    )
    center_candidates = (
        crossed & interior & (q_at_crossing < sphere.q_nucleation_max)
    )
    offsets = np.asarray(
        [row[:3] for row in compact_sphere_offsets(model, sphere)],
        dtype=np.int32,
    )
    full_support, support_q_max = _full_support_candidates(
        q_at_crossing,
        center_candidates,
        tuple(shape),
        offsets,
        sphere.q_write_max,
    )
    candidates = center_candidates & full_support
    indices = np.flatnonzero(candidates)
    coordinate_rows = coordinates[indices]
    return candidates, support_q_max, {
        "radius_um": sphere.radius_um,
        "support_radius_um": support_um,
        "support_cell_count": len(offsets),
        "margin_zyx_cells": margins.tolist(),
        "interior_crossing_candidate_count": int(
            np.count_nonzero(center_candidates)
        ),
        "full_support_candidate_count": int(indices.size),
        "candidate_zyx_min": (
            coordinate_rows.min(axis=0).tolist() if indices.size else None
        ),
        "candidate_zyx_max": (
            coordinate_rows.max(axis=0).tolist() if indices.size else None
        ),
    }


def run(out_dir, gauss_order=32, kinetic_scale=5.0):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    base_sphere = CompactSphereConfig(
        radius_um=5.0, interface_width_um=4.0, ac_substeps=4
    )
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        proposal_density_m3=0.0,
        sphere_config=base_sphere,
    )
    problem["temperature_at_step"] = (
        make_gauss_legendre_temperature_at_step(
            problem["centroids"], gauss_order
        )
    )
    crossed, q_at_crossing = _crossing_fields(
        problem, base_sphere, kinetic_scale
    )
    crossed = np.asarray(crossed, dtype=bool)
    q_at_crossing = np.asarray(q_at_crossing)
    candidates_by_radius = {}
    summaries = []
    support_q_by_radius = {}
    for radius_um in RADII_UM:
        sphere = base_sphere._replace(radius_um=radius_um)
        candidates, support_q_max, summary = _radius_candidates(
            problem, sphere, crossed, q_at_crossing
        )
        candidates_by_radius[radius_um] = candidates
        support_q_by_radius[radius_um] = support_q_max
        summaries.append(summary)

    common = np.logical_and.reduce(tuple(candidates_by_radius.values()))
    common_indices = np.flatnonzero(common)
    common_site = None
    if common_indices.size:
        largest_radius = max(RADII_UM)
        support_q = support_q_by_radius[largest_radius]
        shape = tuple(int(value) for value in problem["config"].grid_shape)
        coordinates = np.indices(shape).reshape(3, -1).T
        clearance = np.min(
            np.minimum(coordinates, np.asarray(shape) - 1 - coordinates),
            axis=1,
        )
        order = np.lexsort(
            (
                q_at_crossing[common_indices],
                -clearance[common_indices],
                support_q[common_indices],
            )
        )
        site = int(common_indices[order[0]])
        common_site = {
            "linear_index": site,
            "coordinate_zyx": [
                int(value) for value in np.unravel_index(site, shape)
            ],
            "q_at_12K_crossing": float(q_at_crossing[site]),
            "largest_support_q_max": float(support_q[site]),
            "clearance_cells": int(clearance[site]),
        }

    report = {
        "probe": "Stage-D dynamic radius feasibility",
        "gauss_legendre_order": int(gauss_order),
        "selection_kinetic_scale": float(kinetic_scale),
        "grid_shape": list(problem["config"].grid_shape),
        "crossing_cell_count": int(np.count_nonzero(crossed)),
        "radius_summaries": summaries,
        "common_candidate_count": int(common_indices.size),
        "common_site": common_site,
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
    parser.add_argument("--kinetic-scale", type=float, default=5.0)
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.gauss_order, arguments.kinetic_scale)


if __name__ == "__main__":
    main()
