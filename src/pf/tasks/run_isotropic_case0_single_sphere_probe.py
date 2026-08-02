"""Test one Gaussian diffuse sphere against an isotropic columnar front."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.gaussian_nucleation.ambbench_case0 import (
    LIQUIDUS_TEMPERATURE,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.bank import GaussianNucleationBank
from src.pf.gaussian_nucleation.config import GaussianModelParameters
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
)
from src.pf.gaussian_nucleation.diffuse_sphere.implantation import (
    apply_diffuse_sphere,
)
from src.pf.gaussian_nucleation.diffuse_sphere.state import (
    DiffuseSpherePFState,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.diffuse_sphere.threshold import (
    diffuse_sphere_event_step,
    initialize_lifecycle,
)


CHUNK = 50
CHECK_INTERVAL = 250
MAX_STEPS = 10000
SUBCYCLES = 6
SOLID_Q_MIN = 0.5
SPHERE_CONFIG = GaussianDiffuseSphereConfig(
    radius_um=10.0,
    closure_undercooling_K=60.0,
)
PARAMETERS = GaussianModelParameters()


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _select_site(
    problem, sphere_config, fixed_coordinate_zyx=None
):
    config = problem["config"]
    shape = tuple(config.grid_shape)
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    temperatures = {
        step: np.asarray(
            jax.device_get(
                temperature_at_step(step, process_inputs)
            )
        ).reshape(shape)
        for step in (3000, 6500, 7000, 7500)
    }
    support_um = (
        sphere_config.radius_um
        + 0.5 * sphere_config.interface_width_um
    )
    spacing_um = np.asarray(config.spacing) * 1000.0
    margins = np.ceil(support_um / spacing_um).astype(int) + 1
    coordinates = np.indices(shape).reshape(3, -1).T
    inside = np.all(
        (coordinates >= margins)
        & (coordinates < np.asarray(shape) - margins),
        axis=1,
    ).reshape(shape)
    shifted_temperature = (
        LIQUIDUS_TEMPERATURE
        - config.nucleation.mean_undercooling
        - sphere_config.closure_undercooling_K
    )
    if fixed_coordinate_zyx is not None:
        coordinate = np.asarray(
            fixed_coordinate_zyx, dtype=int
        )
        if coordinate.shape != (3,):
            raise ValueError(
                "fixed site coordinate must have three values"
            )
        if np.any(coordinate < margins) or np.any(
            coordinate >= np.asarray(shape) - margins
        ):
            raise ValueError(
                "fixed site does not clear the sphere support"
            )
        maximum_clearance = int(
            np.min(
                np.minimum(
                    coordinate,
                    np.asarray(shape) - 1 - coordinate,
                )
            )
        )
    else:
        candidate = (
        inside
        & (temperatures[3000] > 1800.0)
        & (temperatures[6500] > shifted_temperature)
        & (temperatures[7500] < shifted_temperature)
        )
        candidate_coordinates = np.argwhere(candidate)
        if candidate_coordinates.size == 0:
            raise RuntimeError(
                "no interior thermal-history site found"
            )
        clearance = np.min(
            np.minimum(
                candidate_coordinates,
                np.asarray(shape) - 1 - candidate_coordinates,
            ),
            axis=1,
        )
        maximum_clearance = np.max(clearance)
        tied = candidate_coordinates[
            clearance == maximum_clearance
        ]
        center = 0.5 * (np.asarray(shape) - 1)
        coordinate = tied[
            np.argmin(np.sum((tied - center) ** 2, axis=1))
        ]
    linear_index = int(
        np.ravel_multi_index(tuple(coordinate), shape)
    )
    return {
        "coordinate_zyx": coordinate.astype(int),
        "linear_index": linear_index,
        "physical_xyz_mm": np.asarray(
            problem["centroids"][linear_index]
        ),
        "temperature_K": {
            str(step): float(
                temperatures[step][tuple(coordinate)]
            )
            for step in temperatures
        },
        "shifted_trigger_temperature_K": float(
            shifted_temperature
        ),
        "clearance_cells": int(maximum_clearance),
    }


def _least_local_orientation(initial_eta, shape, site_coordinate):
    orientations = np.argmax(
        np.asarray(initial_eta), axis=1
    ).reshape(shape)
    coordinate = np.asarray(site_coordinate)
    radius_cells = 10
    slices = tuple(
        slice(
            max(0, int(value) - radius_cells),
            min(size, int(value) + radius_cells + 1),
        )
        for value, size in zip(coordinate, shape)
    )
    counts = np.bincount(
        orientations[slices].reshape(-1),
        minlength=initial_eta.shape[1],
    )
    return int(np.argmin(counts)), counts


def _single_site_bank(cells, site_index, orientation):
    site_mask = np.zeros((cells,), dtype=bool)
    threshold_noise = np.zeros((cells,), dtype=np.float32)
    orientation_draw = np.zeros((cells,), dtype=np.int32)
    priority_draw = np.zeros((cells,), dtype=np.float32)
    site_mask[site_index] = True
    orientation_draw[site_index] = orientation
    return GaussianNucleationBank(
        site_mask=jnp.asarray(site_mask),
        threshold_noise=jnp.asarray(threshold_noise),
        orientation_draw=jnp.asarray(orientation_draw),
        priority_draw=jnp.asarray(priority_draw),
    )


def _visible_descendant_component(
    eta, support, orientation, shape
):
    q = np.sum(eta**2, axis=1).reshape(shape)
    dominant = np.argmax(eta, axis=1).reshape(shape)
    visible = (q >= SOLID_Q_MIN) & (dominant == orientation)
    labels, _ = ndimage.label(
        visible, structure=ndimage.generate_binary_structure(3, 1)
    )
    source_labels = np.unique(labels[support.reshape(shape)])
    source_labels = source_labels[source_labels > 0]
    descendant = np.isin(labels, source_labels)
    return descendant, q, dominant


def run(
    out_dir,
    subcycles=SUBCYCLES,
    radius_um=SPHERE_CONFIG.radius_um,
    closure_undercooling_K=(
        SPHERE_CONFIG.closure_undercooling_K
    ),
    site_coordinate_zyx=None,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    subcycles = int(subcycles)
    if subcycles <= 0:
        raise ValueError("subcycles must be positive")
    sphere_config = SPHERE_CONFIG._replace(
        radius_um=float(radius_um),
        closure_undercooling_K=float(closure_undercooling_K),
    )
    problem = build_gaussian_case0_problem(
        n_steps=7500,
        chunk=75,
        bank_seed=0,
        implantation="single_cell",
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    shape = tuple(config.grid_shape)
    cells = int(np.prod(shape))
    site = _select_site(
        problem,
        sphere_config,
        fixed_coordinate_zyx=site_coordinate_zyx,
    )
    orientation, local_counts = _least_local_orientation(
        problem["initial_eta"],
        shape,
        site["coordinate_zyx"],
    )
    bank = _single_site_bank(
        cells, site["linear_index"], orientation
    )
    stencil = build_diffuse_sphere_stencil(
        config, bank, sphere_config
    )
    hard, soft = initialize_lifecycle(
        stencil, problem["initial_eta"].dtype
    )
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    initial_temperature = jnp.reshape(
        temperature_at_step(0, process_inputs), (-1,)
    )
    state = DiffuseSpherePFState(
        eta=problem["initial_eta"],
        temperature_prev=initial_temperature,
        hard=hard,
        soft=soft,
    )
    control_eta = problem["initial_eta"]
    rhs = make_allen_cahn_rhs(config)

    @jax.jit
    def run_chunk(
        state,
        control,
        event_step,
        event_temperature,
        event_q,
        raw_step,
        capture_step,
        implanted_support,
        step_start,
    ):
        def thermal_step(carry, offset):
            (
                current,
                control_values,
                first_event,
                first_event_temperature,
                first_event_q,
                first_raw,
                first_capture,
                support,
            ) = carry

            def phase_step(_, pair):
                values, reference = pair
                return (
                    allen_cahn_step(
                        values,
                        current.temperature_prev,
                        PARAMETERS,
                        config,
                        rhs=rhs,
                    ),
                    allen_cahn_step(
                        reference,
                        current.temperature_prev,
                        PARAMETERS,
                        config,
                        rhs=rhs,
                    ),
                )

            eta_ac, control_next = jax.lax.fori_loop(
                0,
                subcycles,
                phase_step,
                (current.eta, control_values),
            )
            step_id = step_start + offset + 1
            temperature_next = jnp.reshape(
                temperature_at_step(step_id, process_inputs),
                (-1,),
            )
            hard_next, soft_next, q_dense, threshold = (
                diffuse_sphere_event_step(
                    eta_ac,
                    current.temperature_prev,
                    temperature_next,
                    current.hard,
                    current.soft,
                    stencil,
                    config,
                    sphere_config,
                )
            )
            eta_next, implantation = apply_diffuse_sphere(
                eta_ac,
                threshold.implant_event_hard,
                threshold.implant_event_soft,
                stencil,
                sphere_config,
            )
            event_now = jnp.any(
                threshold.implant_event_hard
            )
            raw_now = jnp.any(threshold.raw_gaussian_trigger)
            capture_now = jnp.any(threshold.captured_now)
            site_q = q_dense[site["linear_index"]]
            site_temperature = temperature_next[
                site["linear_index"]
            ]
            first_event_now = event_now & (first_event < 0)
            first_raw_now = raw_now & (first_raw < 0)
            first_capture_now = capture_now & (first_capture < 0)
            return (
                DiffuseSpherePFState(
                    eta_next,
                    temperature_next,
                    hard_next,
                    soft_next,
                ),
                control_next,
                jnp.where(
                    first_event_now, step_id, first_event
                ),
                jnp.where(
                    first_event_now,
                    site_temperature,
                    first_event_temperature,
                ),
                jnp.where(
                    first_event_now, site_q, first_event_q
                ),
                jnp.where(first_raw_now, step_id, first_raw),
                jnp.where(
                    first_capture_now, step_id, first_capture
                ),
                support | implantation.implantation_support_hard,
            ), None

        result, _ = jax.lax.scan(
            thermal_step,
            (
                state,
                control,
                event_step,
                event_temperature,
                event_q,
                raw_step,
                capture_step,
                implanted_support,
            ),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    event_step = jnp.asarray(-1, dtype=jnp.int32)
    event_temperature = jnp.asarray(np.nan, dtype=jnp.float32)
    event_q = jnp.asarray(np.nan, dtype=jnp.float32)
    raw_step = jnp.asarray(-1, dtype=jnp.int32)
    capture_step = jnp.asarray(-1, dtype=jnp.int32)
    implanted_support = jnp.zeros((cells,), dtype=bool)
    rows = []
    section_steps = []
    section_orientation = []
    section_q = []
    started = time.perf_counter()

    for step_start in range(0, MAX_STEPS, CHUNK):
        (
            state,
            control_eta,
            event_step,
            event_temperature,
            event_q,
            raw_step,
            capture_step,
            implanted_support,
        ) = run_chunk(
            state,
            control_eta,
            event_step,
            event_temperature,
            event_q,
            raw_step,
            capture_step,
            implanted_support,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step % CHECK_INTERVAL != 0:
            continue
        eta_host, control_host, temperature_host = jax.device_get(
            (
                state.eta,
                control_eta,
                state.temperature_prev,
            )
        )
        eta_host = np.asarray(eta_host)
        control_host = np.asarray(control_host)
        q = np.sum(eta_host**2, axis=1)
        control_q = np.sum(control_host**2, axis=1)
        support_host = np.asarray(
            jax.device_get(implanted_support), dtype=bool
        )
        target_dominant = (
            np.argmax(eta_host, axis=1) == orientation
        )
        control_target = (
            np.argmax(control_host, axis=1) == orientation
        )
        row = {
            "step": step,
            "time_microseconds": step * config.dt * 1e6,
            "site_temperature_K": float(
                np.asarray(temperature_host)[
                    site["linear_index"]
                ]
            ),
            "site_q": float(q[site["linear_index"]]),
            "event_step": int(jax.device_get(event_step)),
            "capture_step": int(jax.device_get(capture_step)),
            "implanted_support_cell_count": int(
                np.count_nonzero(support_host)
            ),
            "target_visible_cell_count": int(
                np.count_nonzero(
                    target_dominant & (q >= SOLID_Q_MIN)
                )
            ),
            "control_target_visible_cell_count": int(
                np.count_nonzero(
                    control_target
                    & (control_q >= SOLID_Q_MIN)
                )
            ),
            "target_orientation_mass": float(
                np.sum(eta_host[:, orientation] ** 2)
            ),
            "control_target_orientation_mass": float(
                np.sum(control_host[:, orientation] ** 2)
            ),
            "q_max": float(np.max(q)),
            "finite": bool(np.all(np.isfinite(eta_host))),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        if step >= 6000:
            field = eta_host.reshape(
                shape + (config.num_orientations,)
            )
            q_field = q.reshape(shape)
            section_steps.append(step)
            section_orientation.append(
                np.argmax(field[:, 49, :, :], axis=-1).astype(
                    np.uint8
                )
            )
            section_q.append(
                q_field[:, 49, :].astype(np.float32)
            )

    (
        eta_host,
        control_host,
        support_host,
        event_step_host,
        event_temperature_host,
        event_q_host,
        raw_step_host,
        capture_step_host,
    ) = jax.device_get(
        (
            state.eta,
            control_eta,
            implanted_support,
            event_step,
            event_temperature,
            event_q,
            raw_step,
            capture_step,
        )
    )
    eta_host = np.asarray(eta_host)
    control_host = np.asarray(control_host)
    support_host = np.asarray(support_host, dtype=bool)
    descendant, final_q, final_dominant = (
        _visible_descendant_component(
            eta_host,
            support_host,
            orientation,
            shape,
        )
    )
    control_q = np.sum(control_host**2, axis=1).reshape(shape)
    control_dominant = np.argmax(
        control_host, axis=1
    ).reshape(shape)
    control_visible = (
        (control_q >= SOLID_Q_MIN)
        & (control_dominant == orientation)
    )
    report = {
        "model": (
            "single diffuse sphere versus isotropic columnar "
            "Allen-Cahn front"
        ),
        "anisotropy_epsilon": 0.0,
        "subcycles": subcycles,
        "effective_L0_factor": subcycles,
        "sphere": sphere_config._asdict(),
        "site": {
            **{
                key: value.tolist()
                if isinstance(value, np.ndarray)
                else value
                for key, value in site.items()
            },
            "orientation": orientation,
            "initial_local_orientation_counts": (
                local_counts.tolist()
            ),
        },
        "raw_trigger_step": int(raw_step_host),
        "implant_event_step": int(event_step_host),
        "implant_temperature_K": float(event_temperature_host),
        "implant_q_before": float(event_q_host),
        "capture_step": int(capture_step_host),
        "implanted_support_cell_count": int(
            np.count_nonzero(support_host)
        ),
        "final_descendant_visible_cell_count": int(
            np.count_nonzero(descendant)
        ),
        "final_descendant_to_support_ratio": float(
            np.count_nonzero(descendant)
            / max(np.count_nonzero(support_host), 1)
        ),
        "final_target_visible_cell_count": int(
            np.count_nonzero(
                (final_q >= SOLID_Q_MIN)
                & (final_dominant == orientation)
            )
        ),
        "control_target_visible_cell_count": int(
            np.count_nonzero(control_visible)
        ),
        "target_visible_increment_over_control": int(
            np.count_nonzero(
                (final_q >= SOLID_Q_MIN)
                & (final_dominant == orientation)
            )
            - np.count_nonzero(control_visible)
        ),
        "q_max": float(np.max(final_q)),
        "eta_all_finite": bool(
            np.all(np.isfinite(eta_host))
        ),
    }
    report["pass"] = bool(
        report["implant_event_step"] >= 0
        and report["implanted_support_cell_count"] > 0
        and report["final_descendant_to_support_ratio"] >= 0.5
        and report["target_visible_increment_over_control"] > 0
        and report["q_max"] <= 1.0 + 1e-5
        and report["eta_all_finite"]
    )
    _write_csv(reports_dir / "single_sphere_history.csv", rows)
    with (reports_dir / "single_sphere_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(
        numpy_dir / "single_sphere_probe.npz",
        final_q=final_q.astype(np.float32),
        final_orientation=final_dominant.astype(np.uint8),
        control_q=control_q.astype(np.float32),
        control_orientation=control_dominant.astype(np.uint8),
        implanted_support=support_host.reshape(shape),
        descendant=descendant,
        section_steps=np.asarray(section_steps, dtype=np.int32),
        section_orientation=np.asarray(
            section_orientation, dtype=np.uint8
        ),
        section_q=np.asarray(section_q, dtype=np.float32),
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--subcycles", type=int, default=SUBCYCLES)
    parser.add_argument(
        "--radius-um",
        type=float,
        default=SPHERE_CONFIG.radius_um,
    )
    parser.add_argument(
        "--closure-K",
        type=float,
        default=SPHERE_CONFIG.closure_undercooling_K,
    )
    parser.add_argument(
        "--site-zyx",
        type=int,
        nargs=3,
        default=None,
    )
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        subcycles=arguments.subcycles,
        radius_um=arguments.radius_um,
        closure_undercooling_K=arguments.closure_K,
        site_coordinate_zyx=arguments.site_zyx,
    )


if __name__ == "__main__":
    main()
