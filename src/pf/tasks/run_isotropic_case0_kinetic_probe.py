"""Probe isotropic Case 0 resolidification across kinetic prefactors."""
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
L0_FACTORS = (1.0, 3.0, 10.0, 30.0)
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


def run(out_dir):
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
    base_config = problem["config"]._replace(anisotropy_epsilon=0.0)
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    initial_temperature = jnp.reshape(
        temperature_at_step(0, process_inputs), (-1,)
    )
    grid_shape = tuple(base_config.grid_shape)
    rows = []
    final_q_fields = []
    final_orientation_fields = []
    ever_liquid_fields = []
    summaries = []
    started = time.perf_counter()

    for factor in L0_FACTORS:
        material = base_config.material._replace(
            L0=base_config.material.L0 * factor
        )
        config = base_config._replace(material=material)
        rhs = make_allen_cahn_rhs(config)

        @jax.jit
        def run_chunk(
            eta, temperature_prev, ever_liquid, step_start
        ):
            def body(carry, offset):
                values, previous_temperature, melted = carry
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
                body,
                (eta, temperature_prev, ever_liquid),
                jnp.arange(CHUNK, dtype=jnp.int32),
            )
            return result

        eta = problem["initial_eta"]
        temperature = initial_temperature
        ever_liquid = jnp.zeros((eta.shape[0],), dtype=bool)
        factor_rows = []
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
                "L0_factor": factor,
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
            factor_rows.append(row)
            print(json.dumps(row), flush=True)

        q_field = q.reshape(grid_shape)
        final_solid = q_field >= SOLID_Q_MIN
        melted_field = melted_host.reshape(grid_shape)
        connectivity = _connectivity(final_solid, melted_field)
        summary = {
            "L0_factor": factor,
            "L0": material.L0,
            "ever_liquid_cell_count": int(
                np.count_nonzero(melted_host)
            ),
            "final_track_solid_fraction": factor_rows[-1][
                "track_solid_fraction"
            ],
            "maximum_track_solid_fraction": max(
                row["track_solid_fraction"]
                for row in factor_rows
            ),
            "finite": all(row["finite"] for row in factor_rows),
            "q_bounded": (
                min(row["global_q_min"] for row in factor_rows)
                >= -1e-5
                and max(
                    row["global_q_max"] for row in factor_rows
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
    selected_factor = (
        min(row["L0_factor"] for row in usable)
        if usable
        else None
    )
    report = {
        "model": "isotropic Case 0 kinetic prefactor probe",
        "anisotropy_epsilon": 0.0,
        "L0_factors": list(L0_FACTORS),
        "completed_steps": MAX_STEPS,
        "solid_q_min": SOLID_Q_MIN,
        "selection_rule": (
            "smallest finite q-bounded factor with at least 50% "
            "connected resolidification of the ever-liquid region"
        ),
        "selected_L0_factor": selected_factor,
        "summaries": summaries,
        "elapsed_seconds": time.perf_counter() - started,
        "pass": selected_factor is not None,
    }
    _write_csv(reports_dir / "kinetic_history.csv", rows)
    with (reports_dir / "kinetic_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(
        numpy_dir / "kinetic_probe.npz",
        L0_factors=np.asarray(L0_FACTORS, dtype=np.float32),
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
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
