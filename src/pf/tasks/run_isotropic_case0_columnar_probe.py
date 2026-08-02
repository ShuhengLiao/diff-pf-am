"""Run a no-nucleation isotropic Case 0 heating and adaptive cooling probe."""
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
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.config import (
    GaussianModelParameters,
)


CHECK_INTERVAL = 500
CHUNK = 50
MAX_STEPS = 15000
SOLID_Q_MIN = 0.5
TARGET_SOLID_FRACTION = 0.95
SECTION_Y = 51
PARAMETERS = GaussianModelParameters()


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _connectivity(final_solid, ever_liquid):
    structure = ndimage.generate_binary_structure(3, 1)
    labels, component_count = ndimage.label(
        final_solid, structure=structure
    )
    source_labels = np.unique(labels[final_solid & (~ever_liquid)])
    source_labels = source_labels[source_labels > 0]
    connected = np.isin(labels, source_labels) & final_solid
    track_solid = final_solid & ever_liquid
    connected_track = connected & ever_liquid
    track_count = int(np.count_nonzero(track_solid))
    return {
        "solid_component_count": int(component_count),
        "track_solid_cell_count": track_count,
        "connected_track_solid_cell_count": int(
            np.count_nonzero(connected_track)
        ),
        "connected_track_fraction": float(
            np.count_nonzero(connected_track) / max(track_count, 1)
        ),
        "isolated_track_solid_cell_count": int(
            np.count_nonzero(track_solid & (~connected))
        ),
    }


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    problem = build_gaussian_case0_problem(
        n_steps=N_STEPS,
        chunk=75,
        bank_seed=0,
        implantation="single_cell",
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    rhs = make_allen_cahn_rhs(config)
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    grid_shape = tuple(config.grid_shape)
    initial_temperature = jnp.reshape(
        temperature_at_step(0, process_inputs), (-1,)
    )

    @jax.jit
    def run_chunk(eta, temperature_prev, ever_liquid, q_max, step_start):
        def body(carry, offset):
            values, previous_temperature, melted, maximum_q = carry
            values_next = allen_cahn_step(
                values,
                previous_temperature,
                PARAMETERS,
                config,
                rhs=rhs,
            )
            temperature_next = jnp.reshape(
                temperature_at_step(
                    step_start + offset + 1, process_inputs
                ),
                (-1,),
            )
            q = jnp.sum(values_next**2, axis=1)
            return (
                values_next,
                temperature_next,
                melted
                | (temperature_next >= LIQUIDUS_TEMPERATURE),
                jnp.maximum(maximum_q, jnp.max(q)),
            ), None

        result, _ = jax.lax.scan(
            body,
            (eta, temperature_prev, ever_liquid, q_max),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    temperature = initial_temperature
    ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
    q_max = jnp.asarray(1.0, dtype=eta.dtype)
    rows = []
    section_steps = []
    section_orientation = []
    section_q = []
    started = time.perf_counter()

    for step_start in range(0, MAX_STEPS, CHUNK):
        eta, temperature, ever_liquid, q_max = run_chunk(
            eta,
            temperature,
            ever_liquid,
            q_max,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        step = step_start + CHUNK
        if step % CHECK_INTERVAL != 0:
            continue
        jax.block_until_ready(eta)
        eta_host, temperature_host, melted_host = jax.device_get(
            (eta, temperature, ever_liquid)
        )
        eta_host = np.asarray(eta_host)
        q_host = np.sum(eta_host**2, axis=1)
        melted_host = np.asarray(melted_host, dtype=bool)
        solid = q_host >= SOLID_Q_MIN
        melted_count = int(np.count_nonzero(melted_host))
        solid_fraction = float(
            np.count_nonzero(solid & melted_host)
            / max(melted_count, 1)
        )
        rows.append(
            {
                "step": step,
                "time_microseconds": step * config.dt * 1e6,
                "ever_liquid_cell_count": melted_count,
                "track_solid_fraction": solid_fraction,
                "track_solid_cell_count": int(
                    np.count_nonzero(solid & melted_host)
                ),
                "q_max": float(np.max(q_host)),
                "temperature_max_K": float(
                    np.max(np.asarray(temperature_host))
                ),
                "temperature_median_track_K": float(
                    np.median(
                        np.asarray(temperature_host)[melted_host]
                    )
                    if melted_count
                    else np.nan
                ),
                "finite": bool(np.all(np.isfinite(eta_host))),
            }
        )
        field = eta_host.reshape(
            grid_shape + (config.num_orientations,)
        )
        q_field = q_host.reshape(grid_shape)
        section_steps.append(step)
        section_orientation.append(
            np.argmax(field[:, SECTION_Y, :, :], axis=-1).astype(
                np.uint8
            )
        )
        section_q.append(
            q_field[:, SECTION_Y, :].astype(np.float32)
        )
        print(json.dumps(rows[-1]), flush=True)
        if (
            step >= N_STEPS
            and solid_fraction >= TARGET_SOLID_FRACTION
            and len(rows) >= 2
            and rows[-2]["track_solid_fraction"]
            >= TARGET_SOLID_FRACTION
        ):
            break

    elapsed = time.perf_counter() - started
    eta_host, melted_host = jax.device_get((eta, ever_liquid))
    eta_host = np.asarray(eta_host)
    q_host = np.sum(eta_host**2, axis=1)
    final_solid = (q_host >= SOLID_Q_MIN).reshape(grid_shape)
    melted_host = np.asarray(melted_host, dtype=bool).reshape(
        grid_shape
    )
    connectivity = _connectivity(final_solid, melted_host)
    final_fraction = rows[-1]["track_solid_fraction"]
    report = {
        "model": "Case 0 isotropic Allen-Cahn without nucleation",
        "anisotropy_epsilon": 0.0,
        "heating_steps": N_STEPS,
        "completed_steps": int(rows[-1]["step"]),
        "maximum_steps": MAX_STEPS,
        "adaptive_stop_target": TARGET_SOLID_FRACTION,
        "solid_q_min": SOLID_Q_MIN,
        "elapsed_seconds": elapsed,
        "final_track_solid_fraction": final_fraction,
        "q_max_ever": float(jax.device_get(q_max)),
        "eta_all_finite": bool(np.all(np.isfinite(eta_host))),
        "connectivity": connectivity,
        "pass": bool(
            final_fraction >= TARGET_SOLID_FRACTION
            and np.all(np.isfinite(eta_host))
            and float(jax.device_get(q_max)) <= 1.0 + 1e-5
            and connectivity["connected_track_fraction"] >= 0.99
        ),
        "history": rows,
    }
    _write_csv(reports_dir / "columnar_history.csv", rows)
    with (
        reports_dir / "columnar_report.json"
    ).open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(
        numpy_dir / "columnar_probe.npz",
        final_q=q_host.reshape(grid_shape).astype(np.float32),
        final_orientation=np.argmax(
            eta_host.reshape(
                grid_shape + (config.num_orientations,)
            ),
            axis=-1,
        ).astype(np.uint8),
        ever_liquid=melted_host,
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
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
