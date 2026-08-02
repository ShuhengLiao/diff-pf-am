"""Measure the grain-front clearance around Stage-D event sites."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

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
    compact_sphere_offsets,
)
from src.pf.tasks.run_compact_sphere_stage_d import _single_site_bank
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
    {
        "label": "deep_r18",
        "site_linear_index": 414910,
        "orientation": 0,
        "radius_um": 18.0,
        "event_step": 2306,
    },
)


def _advance_to_steps(problem, sample_steps, gauss_order, kinetic_scale):
    sphere = CompactSphereConfig(
        radius_um=5.0, interface_width_um=4.0, ac_substeps=4
    )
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

    def make_run_steps(count):
        @jax.jit
        def run_steps(eta, previous, ever_molten, step_start):
            def one_step(carry, offset):
                values, temperature_previous, melted = carry
                current = jnp.reshape(
                    temperature_at_step(
                        step_start + offset + 1, thermal
                    ),
                    (-1,),
                )
                values_next = integrate(
                    values,
                    temperature_previous,
                    current,
                    parameters,
                )
                q_next = jnp.sum(values_next**2, axis=1)
                return (
                    values_next,
                    current,
                    melted
                    | (
                        (current > 1609.0)
                        & (q_next < sphere.q_arm_max)
                    ),
                ), None

            result, _ = jax.lax.scan(
                one_step,
                (eta, previous, ever_molten),
                jnp.arange(count, dtype=jnp.int32),
            )
            return result

        return run_steps

    eta = problem["initial_eta"]
    previous = jnp.reshape(temperature_at_step(0, thermal), (-1,))
    ever_molten = jnp.zeros((eta.shape[0],), dtype=bool)
    current_step = 0
    snapshots = {}
    molten_snapshots = {}
    run_full = make_run_steps(50)
    for target_step in sorted(set(int(value) for value in sample_steps)):
        while current_step + 50 <= target_step:
            eta, previous, ever_molten = run_full(
                eta,
                previous,
                ever_molten,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
            current_step += 50
        remainder = target_step - current_step
        if remainder:
            eta, previous, ever_molten = make_run_steps(remainder)(
                eta,
                previous,
                ever_molten,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
            current_step = target_step
        snapshots[target_step] = np.asarray(
            jax.device_get(jnp.sum(eta**2, axis=1))
        )
        molten_snapshots[target_step] = np.asarray(
            jax.device_get(ever_molten), dtype=bool
        )
    return snapshots, molten_snapshots


def _spherical_footprint(model, sphere):
    offsets = np.asarray(
        [row[:3] for row in compact_sphere_offsets(model, sphere)],
        dtype=np.int32,
    )
    limits = np.max(np.abs(offsets), axis=0)
    footprint = np.zeros(tuple(2 * limits + 1), dtype=bool)
    footprint[tuple((offsets + limits).T)] = True
    return footprint, limits


def _best_synchronous_site(
    problem,
    sphere,
    q_flat,
    ever_molten,
    previous_temperature,
    current_temperature,
):
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    q = q_flat.reshape(shape)
    footprint, limits = _spherical_footprint(problem["config"], sphere)
    support_q_max = ndimage.maximum_filter(
        q, footprint=footprint, mode="constant", cval=np.inf
    )
    distance_to_diffuse_front = ndimage.distance_transform_edt(
        q < sphere.q_write_max, sampling=(2.0, 2.0, 2.0)
    )
    support_clearance = ndimage.minimum_filter(
        distance_to_diffuse_front,
        footprint=footprint,
        mode="constant",
        cval=0.0,
    )
    coordinates = np.indices(shape).reshape(3, -1).T
    interior = np.all(
        (coordinates >= limits)
        & (coordinates < np.asarray(shape) - limits),
        axis=1,
    ).reshape(shape)
    previous = previous_temperature.reshape(shape)
    current = current_temperature.reshape(shape)
    first_threshold_crossing = (
        (1533.0 - previous < 12.0)
        & (1533.0 - current >= 12.0)
        & (current < previous)
    )
    candidates = (
        ever_molten.reshape(shape)
        & first_threshold_crossing
        & (q < sphere.q_nucleation_max)
        & (support_q_max < sphere.q_write_max)
        & interior
    )
    indices = np.flatnonzero(candidates.reshape(-1))
    if not indices.size:
        return {"candidate_count": 0, "site": None}
    clearance_flat = support_clearance.reshape(-1)
    support_q_flat = support_q_max.reshape(-1)
    order = np.lexsort(
        (
            q_flat[indices],
            support_q_flat[indices],
            -clearance_flat[indices],
        )
    )
    site = int(indices[order[0]])
    coordinate = tuple(int(value) for value in np.unravel_index(site, shape))
    initial = problem["initial_orientation_indices"].reshape(shape)
    local_radius = 10
    slices = tuple(
        slice(max(0, value - local_radius), min(size, value + local_radius + 1))
        for value, size in zip(coordinate, shape)
    )
    counts = np.bincount(
        initial[slices].reshape(-1),
        minlength=problem["config"].num_orientations,
    )
    counts[int(problem["initial_orientation_indices"][site])] = np.iinfo(
        counts.dtype
    ).max
    return {
        "candidate_count": int(indices.size),
        "site": {
            "linear_index": site,
            "coordinate_zyx": list(coordinate),
            "orientation": int(np.argmin(counts)),
            "center_q": float(q_flat[site]),
            "support_q_max": float(support_q_flat[site]),
            "minimum_support_clearance_um_to_q_ge_0p1": float(
                clearance_flat[site]
            ),
        },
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
    snapshots, molten_snapshots = _advance_to_steps(
        problem,
        [case["event_step"] for case in CASES],
        gauss_order,
        kinetic_scale,
    )
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    distance_fields = {}
    for step, q_flat in snapshots.items():
        q = q_flat.reshape(shape)
        distance_fields[step] = {
            threshold: ndimage.distance_transform_edt(
                q < threshold, sampling=spacing_um
            )
            for threshold in (0.1, 0.5)
        }
    temperature_at_step = make_gauss_legendre_temperature_at_step(
        problem["centroids"], gauss_order
    )
    thermal = problem["thermal_parameters"]

    rows = []
    for case in CASES:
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
        support = np.asarray(stencil.target_cell_indices[0])[valid]
        q = snapshots[case["event_step"]]
        row = {
            **case,
            "support_cell_count": int(support.size),
            "center_q": float(q[case["site_linear_index"]]),
            "support_q_min": float(np.min(q[support])),
            "support_q_median": float(np.median(q[support])),
            "support_q_max": float(np.max(q[support])),
            "support_fraction_below_write_threshold": float(
                np.mean(q[support] < sphere.q_write_max)
            ),
        }
        for threshold in (0.1, 0.5):
            distance = distance_fields[case["event_step"]][threshold].reshape(
                -1
            )
            name = str(threshold).replace(".", "p")
            row[f"center_distance_um_to_q_ge_{name}"] = float(
                distance[case["site_linear_index"]]
            )
            row[f"minimum_support_distance_um_to_q_ge_{name}"] = float(
                np.min(distance[support])
            )
            row[f"median_support_distance_um_to_q_ge_{name}"] = float(
                np.median(distance[support])
            )
        rows.append(row)

    synchronous_selection = []
    for radius_um in (5.0, 8.0):
        sphere = CompactSphereConfig(
            radius_um=radius_um,
            interface_width_um=4.0,
            ac_substeps=4,
        )
        event_step = 5513
        previous_temperature = np.asarray(
            temperature_at_step(event_step - 1, thermal)
        ).reshape(-1)
        current_temperature = np.asarray(
            temperature_at_step(event_step, thermal)
        ).reshape(-1)
        synchronous_selection.append(
            {
                "radius_um": radius_um,
                "event_step": event_step,
                **_best_synchronous_site(
                    problem,
                    sphere,
                    snapshots[event_step],
                    molten_snapshots[event_step],
                    previous_temperature,
                    current_temperature,
                ),
            }
        )

    report = {
        "probe": "compact-sphere event front clearance",
        "gauss_legendre_order": int(gauss_order),
        "kinetic_scale": float(kinetic_scale),
        "cases": rows,
        "synchronous_site_selection": synchronous_selection,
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
