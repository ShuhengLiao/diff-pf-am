"""Probe accelerated isotropic Case 0 kinetics with stable subcycling."""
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
from src.pf.gaussian_nucleation.config import GaussianModelParameters


CHUNK = 50
CHECK_INTERVAL = 500
MAX_STEPS = 10000
SUBCYCLES = (3, 10)
SOLID_Q_MIN = 0.5
PARAMETERS = GaussianModelParameters()


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _connectivity(final_solid, ever_liquid):
    labels, _ = ndimage.label(
        final_solid, structure=ndimage.generate_binary_structure(3, 1)
    )
    source_labels = np.unique(labels[final_solid & (~ever_liquid)])
    source_labels = source_labels[source_labels > 0]
    track_solid = final_solid & ever_liquid
    connected_track = np.isin(labels, source_labels) & track_solid
    return {
        "track_solid_cell_count": int(np.count_nonzero(track_solid)),
        "connected_track_solid_cell_count": int(
            np.count_nonzero(connected_track)
        ),
        "connected_track_fraction": float(
            np.count_nonzero(connected_track)
            / max(np.count_nonzero(track_solid), 1)
        ),
    }


def run(out_dir, subcycle_values=SUBCYCLES):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)

    problem = build_gaussian_case0_problem(
        n_steps=7500,
        chunk=75,
        bank_seed=0,
        implantation="single_cell",
    )
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    rhs = make_allen_cahn_rhs(config)
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    initial_temperature = jnp.reshape(
        temperature_at_step(0, process_inputs), (-1,)
    )
    grid_shape = tuple(config.grid_shape)
    rows = []
    summaries = []
    final_q_fields = []
    final_orientation_fields = []
    ever_liquid_fields = []
    started = time.perf_counter()

    subcycle_values = tuple(int(value) for value in subcycle_values)
    if any(value <= 0 for value in subcycle_values):
        raise ValueError("subcycles must be positive integers")
    for subcycles in subcycle_values:
        @jax.jit
        def run_chunk(
            eta, temperature_prev, ever_liquid, step_start
        ):
            def thermal_step(carry, offset):
                values, previous_temperature, melted = carry

                def phase_step(_, phase_values):
                    return allen_cahn_step(
                        phase_values,
                        previous_temperature,
                        PARAMETERS,
                        config,
                        rhs=rhs,
                    )

                values_next = jax.lax.fori_loop(
                    0, subcycles, phase_step, values
                )
                temperature_next = jnp.reshape(
                    temperature_at_step(
                        step_start + offset + 1, process_inputs
                    ),
                    (-1,),
                )
                return (
                    values_next,
                    temperature_next,
                    melted
                    | (
                        temperature_next
                        >= LIQUIDUS_TEMPERATURE
                    ),
                ), None

            result, _ = jax.lax.scan(
                thermal_step,
                (eta, temperature_prev, ever_liquid),
                jnp.arange(CHUNK, dtype=jnp.int32),
            )
            return result

        eta = problem["initial_eta"]
        temperature = initial_temperature
        ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
        subcycle_rows = []
        for step_start in range(0, MAX_STEPS, CHUNK):
            eta, temperature, ever_liquid = run_chunk(
                eta,
                temperature,
                ever_liquid,
                jnp.asarray(step_start, dtype=jnp.int32),
            )
            step = step_start + CHUNK
            if step % CHECK_INTERVAL != 0:
                continue
            eta_host, temperature_host, melted_host = jax.device_get(
                (eta, temperature, ever_liquid)
            )
            eta_host = np.asarray(eta_host)
            q = np.sum(eta_host**2, axis=1)
            melted_host = np.asarray(melted_host, dtype=bool)
            track_q = q[melted_host]
            row = {
                "subcycles": subcycles,
                "effective_L0_factor": subcycles,
                "step": step,
                "time_microseconds": step * config.dt * 1e6,
                "ever_liquid_cell_count": int(
                    np.count_nonzero(melted_host)
                ),
                "track_solid_fraction": float(
                    np.count_nonzero(track_q >= SOLID_Q_MIN)
                    / max(track_q.size, 1)
                ),
                "track_q_mean": float(np.mean(track_q)),
                "track_q_max": float(np.max(track_q)),
                "global_q_min": float(np.min(q)),
                "global_q_max": float(np.max(q)),
                "temperature_max_K": float(
                    np.max(np.asarray(temperature_host))
                ),
                "finite": bool(np.all(np.isfinite(eta_host))),
            }
            rows.append(row)
            subcycle_rows.append(row)
            print(json.dumps(row), flush=True)

        q_field = q.reshape(grid_shape)
        melted_field = melted_host.reshape(grid_shape)
        connectivity = _connectivity(
            q_field >= SOLID_Q_MIN, melted_field
        )
        summary = {
            "subcycles": subcycles,
            "effective_L0_factor": subcycles,
            "ever_liquid_cell_count": int(
                np.count_nonzero(melted_host)
            ),
            "final_track_solid_fraction": subcycle_rows[-1][
                "track_solid_fraction"
            ],
            "maximum_track_solid_fraction": max(
                row["track_solid_fraction"]
                for row in subcycle_rows
            ),
            "finite": all(row["finite"] for row in subcycle_rows),
            "q_bounded": (
                min(row["global_q_min"] for row in subcycle_rows)
                >= -1e-5
                and max(
                    row["global_q_max"] for row in subcycle_rows
                )
                <= 1.0 + 1e-5
            ),
            "connectivity": connectivity,
        }
        summary["usable"] = bool(
            summary["finite"]
            and summary["q_bounded"]
            and summary["final_track_solid_fraction"] >= 0.5
            and connectivity["connected_track_fraction"] >= 0.99
        )
        summaries.append(summary)
        final_q_fields.append(q_field.astype(np.float32))
        final_orientation_fields.append(
            np.argmax(
                eta_host.reshape(
                    grid_shape + (config.num_orientations,)
                ),
                axis=-1,
            ).astype(np.uint8)
        )
        ever_liquid_fields.append(melted_field)

    usable = [row for row in summaries if row["usable"]]
    selected = (
        min(row["effective_L0_factor"] for row in usable)
        if usable
        else None
    )
    report = {
        "model": "isotropic Case 0 subcycled kinetic probe",
        "anisotropy_epsilon": 0.0,
        "subcycles": list(subcycle_values),
        "completed_steps": MAX_STEPS,
        "solid_q_min": SOLID_Q_MIN,
        "interpretation": (
            "N stable base-L0 Allen-Cahn updates per thermal step "
            "approximate an N-fold kinetic prefactor with dt/N "
            "substeps and piecewise-constant temperature"
        ),
        "selection_rule": (
            "smallest finite q-bounded factor with at least 50% "
            "connected resolidification of the ever-liquid region"
        ),
        "selected_effective_L0_factor": selected,
        "summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "pass": selected is not None,
    }
    _write_csv(reports_dir / "subcycle_history.csv", rows)
    with (reports_dir / "subcycle_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(
        numpy_dir / "subcycle_probe.npz",
        subcycles=np.asarray(subcycle_values, dtype=np.int32),
        final_q=np.asarray(final_q_fields, dtype=np.float32),
        final_orientation=np.asarray(
            final_orientation_fields, dtype=np.uint8
        ),
        ever_liquid=np.asarray(ever_liquid_fields, dtype=bool),
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--subcycles",
        type=int,
        nargs="+",
        default=SUBCYCLES,
    )
    arguments = parser.parse_args()
    run(arguments.out_dir, arguments.subcycles)


if __name__ == "__main__":
    main()
