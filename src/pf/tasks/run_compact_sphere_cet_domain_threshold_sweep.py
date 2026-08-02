"""Run a 400 um, 3 ms compact-sphere CET threshold sweep."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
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
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.gaussian_nucleation.compact_sphere.stencil import (
    build_compact_sphere_stencil,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _contact_count,
    _equiaxed_mask,
    _first_batch_liquid_fraction,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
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
CHECKPOINT_STEPS = (10000, 12500, 15000)
THRESHOLD_DISTRIBUTIONS_K = ((12.0, 6.0), (8.0, 4.0), (6.0, 3.0), (4.0, 2.0))
PROPOSAL_DENSITY_M3 = 1.0e14
MIN_EQUIAXED_SHARE = 0.5
MIN_EQUIAXED_Y_SPAN_FRACTION = 0.8
MAX_COLUMNAR_Z_REACH_FRACTION = 0.8
MIN_CET_BAND_UM = 20.0


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _longest_true_run(values):
    values = np.asarray(values, dtype=bool)
    padded = np.pad(values.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    if not starts.size:
        return 0, -1, -1
    lengths = stops - starts
    index = int(np.argmax(lengths))
    return int(lengths[index]), int(starts[index]), int(stops[index])


def cet_topology_metrics(
    equiaxed,
    columnar,
    track_solid,
    spacing_zyx_um,
    min_equiaxed_share=MIN_EQUIAXED_SHARE,
    min_y_span_fraction=MIN_EQUIAXED_Y_SPAN_FRACTION,
    max_columnar_z_reach=MAX_COLUMNAR_Z_REACH_FRACTION,
    min_band_um=MIN_CET_BAND_UM,
):
    equiaxed = np.asarray(equiaxed, dtype=bool)
    columnar = np.asarray(columnar, dtype=bool)
    track_solid = np.asarray(track_solid, dtype=bool)
    if equiaxed.shape != columnar.shape or equiaxed.shape != track_solid.shape:
        raise ValueError("CET topology masks must have identical shapes")
    if equiaxed.ndim != 3:
        raise ValueError("CET topology masks must be three-dimensional")
    spacing_z, spacing_y, spacing_x = (
        float(value) for value in spacing_zyx_um
    )
    del spacing_z, spacing_y
    rows = []
    section_passes = []
    structure = ndimage.generate_binary_structure(2, 2)
    for x_index in range(equiaxed.shape[2]):
        track = track_solid[:, :, x_index]
        equiaxed_section = equiaxed[:, :, x_index] & track
        columnar_section = columnar[:, :, x_index] & track
        track_count = int(np.count_nonzero(track))
        equiaxed_share = (
            float(np.count_nonzero(equiaxed_section) / track_count)
            if track_count
            else 0.0
        )
        y_span_fraction = 0.0
        columnar_z_reach = 1.0 if track_count else 0.0
        if track_count:
            track_z, track_y = np.where(track)
            track_y_span = int(track_y.max() - track_y.min() + 1)
            track_z_min = int(track_z.min())
            track_z_span = int(track_z.max() - track_z_min + 1)
            labels, component_count = ndimage.label(
                equiaxed_section, structure=structure
            )
            for component in range(1, component_count + 1):
                _, component_y = np.where(labels == component)
                if component_y.size:
                    y_span_fraction = max(
                        y_span_fraction,
                        float(
                            (component_y.max() - component_y.min() + 1)
                            / max(track_y_span, 1)
                        ),
                    )
            columnar_z, _ = np.where(columnar_section)
            columnar_z_reach = (
                float(
                    (columnar_z.max() - track_z_min + 1)
                    / max(track_z_span, 1)
                )
                if columnar_z.size
                else 0.0
            )
        section_pass = bool(
            track_count
            and equiaxed_share >= float(min_equiaxed_share)
            and y_span_fraction >= float(min_y_span_fraction)
            and columnar_z_reach <= float(max_columnar_z_reach)
        )
        section_passes.append(section_pass)
        rows.append(
            {
                "x_index": x_index,
                "x_um": (x_index + 0.5) * spacing_x,
                "track_solid_cells": track_count,
                "equiaxed_share": equiaxed_share,
                "largest_equiaxed_y_span_fraction": y_span_fraction,
                "columnar_z_reach_fraction": columnar_z_reach,
                "section_pass": section_pass,
            }
        )
    run_cells, run_start, run_stop = _longest_true_run(section_passes)
    band_um = run_cells * spacing_x
    return {
        "pass": bool(band_um >= float(min_band_um)),
        "maximum_equiaxed_share": float(
            max((row["equiaxed_share"] for row in rows), default=0.0)
        ),
        "maximum_equiaxed_y_span_fraction": float(
            max(
                (
                    row["largest_equiaxed_y_span_fraction"]
                    for row in rows
                ),
                default=0.0,
            )
        ),
        "minimum_columnar_z_reach_fraction": float(
            min(
                (
                    row["columnar_z_reach_fraction"]
                    for row in rows
                    if row["track_solid_cells"]
                ),
                default=0.0,
            )
        ),
        "maximum_passing_band_um": float(band_um),
        "passing_band_x_um": (
            [run_start * spacing_x, run_stop * spacing_x]
            if run_cells
            else None
        ),
        "criteria": {
            "minimum_equiaxed_share": float(min_equiaxed_share),
            "minimum_equiaxed_y_span_fraction": float(min_y_span_fraction),
            "maximum_columnar_z_reach_fraction": float(
                max_columnar_z_reach
            ),
            "minimum_sustained_band_um": float(min_band_um),
        },
    }, rows


def _run_control_checkpoints(problem, sphere, parameters, checkpoints):
    model = problem["config"]
    integrate = make_subcycled_ac_integrator(model, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    chunk = int(problem["chunk"])

    @jax.jit
    def run_chunk(eta, previous, ever_liquid, step_start):
        def thermal_step(carry, offset):
            values, previous_temperature, melted = carry
            current = jnp.reshape(
                temperature_at_step(step_start + offset + 1, thermal), (-1,)
            )
            values = integrate(
                values, previous_temperature, current, parameters
            )
            return (
                values,
                current,
                melted | (
                    current >= model.nucleation.liquidus_temperature
                ),
            ), None

        return jax.lax.scan(
            thermal_step,
            (eta, previous, ever_liquid),
            jnp.arange(chunk, dtype=jnp.int32),
        )[0]

    eta = problem["initial_eta"]
    previous = jnp.reshape(
        temperature_at_step(0, thermal), (-1,)
    )
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    saved = {}
    for step_start in range(0, int(problem["n_steps"]), chunk):
        eta, previous, ever_liquid = run_chunk(
            eta,
            previous,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step_end = step_start + chunk
        if step_end in checkpoints:
            eta_host, melted_host = jax.device_get((eta, ever_liquid))
            saved[step_end] = (
                np.asarray(eta_host).copy(),
                np.asarray(melted_host, dtype=bool).copy(),
            )
    return saved


def _make_population_runner(problem, sphere):
    model = problem["config"]
    bank = problem["bank"]
    initialize, step = make_compact_sphere_stepper(model, bank, sphere)
    stencil = build_compact_sphere_stencil(model, bank, sphere)
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    chunk = int(problem["chunk"])
    support_cells = jnp.sum(stencil.target_valid[0].astype(jnp.int32))

    @jax.jit
    def run_chunk(
        state,
        ever_liquid,
        maximum_batch_fraction,
        event_count,
        event_temperature_sum,
        event_temperature_squared_sum,
        step_start,
        parameters,
    ):
        def thermal_step(carry, offset):
            (
                values,
                melted,
                max_fraction,
                count,
                temperature_sum,
                temperature_squared_sum,
            ) = carry
            current = temperature_at_step(step_start + offset + 1, thermal)
            current_flat = jnp.reshape(current, (-1,))
            melted_next = melted | (
                current_flat >= model.nucleation.liquidus_temperature
            )
            eta_before_event = values.eta
            values, diagnostic = step(values, current, parameters)
            event = diagnostic.threshold.event_hard
            event_float = event.astype(values.eta.dtype)
            new_events = jnp.sum(event_float)
            batch_fraction = _first_batch_liquid_fraction(
                new_events,
                support_cells,
                eta_before_event,
                melted_next,
                sphere.q_write_max,
            )
            site_temperature = current_flat[stencil.site_linear_indices]
            return (
                values,
                melted_next,
                jnp.maximum(max_fraction, batch_fraction),
                count + new_events,
                temperature_sum + jnp.sum(event_float * site_temperature),
                temperature_squared_sum
                + jnp.sum(event_float * site_temperature**2),
            ), None

        return jax.lax.scan(
            thermal_step,
            (
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_count,
                event_temperature_sum,
                event_temperature_squared_sum,
            ),
            jnp.arange(chunk, dtype=jnp.int32),
        )[0]

    def run(parameters, control_checkpoints, checkpoint_steps):
        state = initialize(
            problem["initial_eta"], temperature_at_step(0, thermal)
        )
        temperature_dtype = temperature_at_step(0, thermal).dtype
        ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)
        maximum_batch_fraction = jnp.asarray(0.0, dtype=state.eta.dtype)
        event_count = jnp.asarray(0.0, dtype=state.eta.dtype)
        event_temperature_sum = jnp.asarray(0.0, dtype=temperature_dtype)
        event_temperature_squared_sum = jnp.asarray(
            0.0, dtype=temperature_dtype
        )
        checkpoints = {}
        for step_start in range(
            0, int(problem["n_steps"]), int(problem["chunk"])
        ):
            (
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_count,
                event_temperature_sum,
                event_temperature_squared_sum,
            ) = run_chunk(
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_count,
                event_temperature_sum,
                event_temperature_squared_sum,
                jnp.asarray(step_start, dtype=jnp.int32),
                parameters,
            )
            step_end = step_start + int(problem["chunk"])
            if step_end in checkpoint_steps:
                state_host, melted_host = jax.device_get(
                    (state, ever_liquid)
                )
                checkpoints[step_end] = _analyze_checkpoint(
                    problem,
                    stencil,
                    np.asarray(state_host.eta),
                    np.asarray(state_host.hard.fired, dtype=bool),
                    np.asarray(melted_host, dtype=bool),
                    control_checkpoints[step_end][0],
                    parameters,
                )
        result = jax.device_get(
            (
                state,
                ever_liquid,
                maximum_batch_fraction,
                event_count,
                event_temperature_sum,
                event_temperature_squared_sum,
            )
        )
        return result, checkpoints

    return run, stencil


def _analyze_checkpoint(
    problem,
    stencil,
    eta,
    fired,
    ever_liquid,
    control_eta,
    parameters,
):
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta, control_eta, fired, stencil, shape
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    columnar = _columnar_mask(final_solid, melted, equiaxed)
    denominator = max(np.count_nonzero(track_solid), 1)
    equiaxed_track = equiaxed & track_solid
    topology, topology_rows = cet_topology_metrics(
        equiaxed_track,
        columnar,
        track_solid,
        tuple(
            1000.0 * float(value)
            for value in problem["config"].spacing[::-1]
        ),
    )
    return {
        "fired_site_count": int(np.count_nonzero(fired)),
        "final_track_solid_fraction": float(
            np.count_nonzero(track_solid)
            / max(np.count_nonzero(melted), 1)
        ),
        "equiaxed_track_fraction": float(
            np.count_nonzero(equiaxed_track) / denominator
        ),
        "columnar_track_fraction": float(
            np.count_nonzero(columnar) / denominator
        ),
        "equiaxed_columnar_contact_count": _contact_count(
            equiaxed_track, columnar
        ),
        "q_max": float(np.max(q)),
        "finite": bool(np.all(np.isfinite(eta))),
        "topology": topology,
        "topology_rows": topology_rows,
        "fields": {
            "q": q,
            "phi": phi,
            "dominant": dominant,
            "ever_liquid": melted,
            "equiaxed": equiaxed_track,
            "columnar": columnar,
        },
        "parameters": parameters,
    }


def run(out_dir, case_name, bank_seed=0):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports.mkdir(parents=True, exist_ok=True)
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
    plt.close("all")
    started = time.perf_counter()
    control_checkpoints = _run_control_checkpoints(
        problem, sphere, base_parameters, set(CHECKPOINT_STEPS)
    )
    run_population, stencil = _make_population_runner(problem, sphere)
    del stencil

    case_rows = []
    checkpoint_rows = []
    topology_rows = []
    for mean_undercooling, std_undercooling in THRESHOLD_DISTRIBUTIONS_K:
        parameters = base_parameters._replace(
            mean_undercooling_K=mean_undercooling,
            std_undercooling_K=std_undercooling,
        )
        result, checkpoints = run_population(
            parameters, control_checkpoints, set(CHECKPOINT_STEPS)
        )
        (
            state,
            ever_liquid,
            maximum_batch_fraction,
            event_count,
            event_temperature_sum,
            event_temperature_squared_sum,
        ) = result
        case_id = f"mu{mean_undercooling:g}_sigma{std_undercooling:g}"
        onset_steps = [
            step
            for step in CHECKPOINT_STEPS
            if checkpoints[step]["topology"]["pass"]
        ]
        final = checkpoints[CHECKPOINT_STEPS[-1]]
        event_count_value = float(np.asarray(event_count))
        event_temperature_mean = float(np.asarray(event_temperature_sum)) / max(
            event_count_value, 1.0
        )
        event_temperature_variance = max(
            float(np.asarray(event_temperature_squared_sum))
            / max(event_count_value, 1.0)
            - event_temperature_mean**2,
            0.0,
        )
        row = {
            "case_id": case_id,
            "mean_undercooling_K": mean_undercooling,
            "std_undercooling_K": std_undercooling,
            **problem["bank_summary"],
            "captured_site_count": int(
                np.count_nonzero(np.asarray(state.hard.captured))
            ),
            "event_temperature_mean_K": event_temperature_mean,
            "event_temperature_std_K": float(
                np.sqrt(event_temperature_variance)
            ),
            "maximum_first_batch_liquid_fraction": float(
                np.asarray(maximum_batch_fraction)
            ),
            "cet_pass": final["topology"]["pass"],
            "cet_onset_step": min(onset_steps) if onset_steps else None,
            "cet_onset_time_ms": (
                min(onset_steps) * problem["config"].dt * 1000.0
                if onset_steps
                else None
            ),
            **{
                key: value
                for key, value in final.items()
                if key
                in {
                    "fired_site_count",
                    "final_track_solid_fraction",
                    "equiaxed_track_fraction",
                    "columnar_track_fraction",
                    "equiaxed_columnar_contact_count",
                    "q_max",
                    "finite",
                }
            },
            **{
                f"cet_{key}": value
                for key, value in final["topology"].items()
                if key != "criteria"
            },
        }
        case_rows.append(row)
        for step in CHECKPOINT_STEPS:
            checkpoint = checkpoints[step]
            checkpoint_rows.append(
                {
                    "case_id": case_id,
                    "mean_undercooling_K": mean_undercooling,
                    "std_undercooling_K": std_undercooling,
                    "step": step,
                    "time_ms": step * problem["config"].dt * 1000.0,
                    **{
                        key: value
                        for key, value in checkpoint.items()
                        if key
                        in {
                            "fired_site_count",
                            "final_track_solid_fraction",
                            "equiaxed_track_fraction",
                            "columnar_track_fraction",
                            "equiaxed_columnar_contact_count",
                            "q_max",
                            "finite",
                        }
                    },
                    **{
                        f"cet_{key}": value
                        for key, value in checkpoint["topology"].items()
                        if key != "criteria"
                    },
                }
            )
            for topology_row in checkpoint["topology_rows"]:
                topology_rows.append(
                    {
                        "case_id": case_id,
                        "step": step,
                        "time_ms": step * problem["config"].dt * 1000.0,
                        **topology_row,
                    }
                )
        fields = final["fields"]
        np.savez_compressed(
            numpy_dir / f"{case_id}.npz",
            q=fields["q"].astype(np.float32),
            phi=fields["phi"].astype(np.float32),
            dominant=fields["dominant"].astype(np.int16),
            ever_liquid=fields["ever_liquid"],
            equiaxed=fields["equiaxed"],
            columnar=fields["columnar"],
        )
        print(json.dumps(row), flush=True)

    passing = [row for row in case_rows if row["cet_pass"]]
    selected = (
        min(
            passing,
            key=lambda row: (
                row["cet_onset_step"],
                -row["mean_undercooling_K"],
            ),
        )
        if passing
        else None
    )
    report = {
        "task": "compact-sphere 400 um CET threshold sweep",
        "complete": True,
        "cet_pass": selected is not None,
        "selected": selected,
        "cases": case_rows,
        "domain_mm_xyz": [
            DOMAIN_LENGTH_MM,
            DOMAIN_WIDTH_MM,
            DOMAIN_HEIGHT_MM,
        ],
        "grid_shape_zyx": [NZ, NY, NX],
        "grid_spacing_um_zyx": [
            DOMAIN_HEIGHT_MM / NZ * 1000.0,
            DOMAIN_WIDTH_MM / NY * 1000.0,
            DOMAIN_LENGTH_MM / NX * 1000.0,
        ],
        "n_steps": N_STEPS,
        "dt_s": problem["config"].dt,
        "final_time_ms": N_STEPS * problem["config"].dt * 1000.0,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "proposal_density_m3": PROPOSAL_DENSITY_M3,
        "bank_seed": bank_seed,
        "sphere": {
            "radius_um": sphere.radius_um,
            "interface_width_um": sphere.interface_width_um,
            "kinetic_scale": base_parameters.kinetic_scale,
            "ac_substeps": sphere.ac_substeps,
        },
        "cet_criteria": {
            "minimum_equiaxed_share": MIN_EQUIAXED_SHARE,
            "minimum_equiaxed_y_span_fraction": (
                MIN_EQUIAXED_Y_SPAN_FRACTION
            ),
            "maximum_columnar_z_reach_fraction": (
                MAX_COLUMNAR_Z_REACH_FRACTION
            ),
            "minimum_sustained_band_um": MIN_CET_BAND_UM,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports / "cases.csv", case_rows)
    _write_csv(reports / "checkpoints.csv", checkpoint_rows)
    _write_csv(reports / "topology_by_x.csv", topology_rows)
    (reports / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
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
