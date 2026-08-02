"""Branch a melted isotropic Case 0 state into isothermal recovery holds."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.gaussian_nucleation.ambbench_case0 import (
    LIQUIDUS_TEMPERATURE,
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.config import GaussianModelParameters


CHUNK = 50
CHECK_INTERVAL = 250
HOLD_STEPS = 10000
HOLD_TEMPERATURES_K = (1520.0, 1500.0, 1450.0)
SOLID_Q_MIN = 0.5
PARAMETERS = GaussianModelParameters()


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    initial_temperature = jnp.reshape(
        temperature_at_step(0, process_inputs), (-1,)
    )

    @jax.jit
    def heat_chunk(eta, temperature_prev, ever_liquid, step_start):
        def body(carry, offset):
            values, previous_temperature, melted = carry
            values_next = allen_cahn_step(
                values, previous_temperature, PARAMETERS, config, rhs=rhs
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
                | (temperature_next >= LIQUIDUS_TEMPERATURE),
            ), None

        result, _ = jax.lax.scan(
            body,
            (eta, temperature_prev, ever_liquid),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )
        return result

    @jax.jit
    def hold_chunk(eta, hold_temperature):
        temperature = jnp.full(
            (eta.shape[0],), hold_temperature, dtype=eta.dtype
        )

        def body(_, values):
            return allen_cahn_step(
                values, temperature, PARAMETERS, config, rhs=rhs
            )

        return jax.lax.fori_loop(0, CHUNK, body, eta)

    started = time.perf_counter()
    eta_melted = problem["initial_eta"]
    temperature = initial_temperature
    ever_liquid = jnp.zeros((eta_melted.shape[0],), dtype=bool)
    for step_start in range(0, N_STEPS, CHUNK):
        eta_melted, temperature, ever_liquid = heat_chunk(
            eta_melted,
            temperature,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
    jax.block_until_ready(eta_melted)
    melted_host = np.asarray(jax.device_get(ever_liquid), dtype=bool)
    melted_count = int(np.count_nonzero(melted_host))

    rows = []
    final_q = []
    for hold_temperature in HOLD_TEMPERATURES_K:
        eta = eta_melted
        for hold_step in range(0, HOLD_STEPS + 1, CHUNK):
            if hold_step > 0:
                eta = hold_chunk(
                    eta, jnp.asarray(hold_temperature, dtype=eta.dtype)
                )
            if hold_step % CHECK_INTERVAL != 0:
                continue
            eta_host = np.asarray(jax.device_get(eta))
            q = np.sum(eta_host**2, axis=1)
            track_q = q[melted_host]
            row = {
                "hold_temperature_K": hold_temperature,
                "hold_step": hold_step,
                "hold_time_microseconds": hold_step * config.dt * 1e6,
                "track_solid_fraction": float(
                    np.count_nonzero(track_q >= SOLID_Q_MIN)
                    / max(melted_count, 1)
                ),
                "track_q_mean": float(np.mean(track_q)),
                "track_q_p50": float(np.quantile(track_q, 0.5)),
                "track_q_p90": float(np.quantile(track_q, 0.9)),
                "track_q_max": float(np.max(track_q)),
                "global_q_max": float(np.max(q)),
                "finite": bool(np.all(np.isfinite(eta_host))),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        final_q.append(q.reshape(config.grid_shape).astype(np.float32))

    per_temperature = []
    for hold_temperature in HOLD_TEMPERATURES_K:
        history = [
            row
            for row in rows
            if row["hold_temperature_K"] == hold_temperature
        ]
        per_temperature.append(
            {
                "hold_temperature_K": hold_temperature,
                "initial_track_solid_fraction": history[0][
                    "track_solid_fraction"
                ],
                "final_track_solid_fraction": history[-1][
                    "track_solid_fraction"
                ],
                "initial_track_q_mean": history[0]["track_q_mean"],
                "final_track_q_mean": history[-1]["track_q_mean"],
                "finite": all(row["finite"] for row in history),
                "q_bounded": max(
                    row["global_q_max"] for row in history
                )
                <= 1.0 + 1e-5,
                "recovery_detected": (
                    history[-1]["track_solid_fraction"]
                    > history[0]["track_solid_fraction"] + 1e-4
                    or history[-1]["track_q_mean"]
                    > history[0]["track_q_mean"] + 1e-3
                ),
            }
        )

    report = {
        "model": "isotropic Case 0 isothermal recovery probe",
        "anisotropy_epsilon": 0.0,
        "heating_steps": N_STEPS,
        "hold_steps": HOLD_STEPS,
        "hold_time_microseconds": HOLD_STEPS * config.dt * 1e6,
        "hold_temperatures_K": list(HOLD_TEMPERATURES_K),
        "ever_liquid_cell_count": melted_count,
        "elapsed_seconds": time.perf_counter() - started,
        "per_temperature": per_temperature,
        "pass": bool(
            all(row["finite"] and row["q_bounded"] for row in per_temperature)
            and any(row["recovery_detected"] for row in per_temperature)
        ),
    }
    _write_csv(reports_dir / "hold_history.csv", rows)
    with (reports_dir / "hold_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    np.savez_compressed(
        numpy_dir / "hold_probe.npz",
        ever_liquid=melted_host.reshape(config.grid_shape),
        hold_temperatures_K=np.asarray(
            HOLD_TEMPERATURES_K, dtype=np.float32
        ),
        final_q=np.asarray(final_q, dtype=np.float32),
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
