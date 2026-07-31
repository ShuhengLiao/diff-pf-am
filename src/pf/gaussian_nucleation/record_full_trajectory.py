"""Record one full-size AM-Bench Gaussian nucleation trajectory."""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.ambbench_case0 import (
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.config import GaussianModelParameters
from src.pf.gaussian_nucleation.solver import make_gaussian_stepper
from src.pf.nucleation.grain_ids import expand_nucleus_ids


DEFAULT_PARAMETERS = GaussianModelParameters(
    m_g=2.4e-4,
    kappa_g=2.77e-9,
)
FRAME_INTERVAL = 50
SOLID_Q_MIN = 0.5


class FullTrajectoryRecord(NamedTuple):
    state: object
    event_step: jax.Array
    seed_step: jax.Array
    nucleus_step: jax.Array
    liquid_in_chunk: jax.Array


def _initialize_record(initial_eta, initial_temperature, initialize):
    state = initialize(initial_eta, initial_temperature)
    cells = initial_eta.shape[0]
    never = jnp.full((cells,), -1, dtype=jnp.int32)
    return FullTrajectoryRecord(
        state=state,
        event_step=never,
        seed_step=never,
        nucleus_step=never,
        liquid_in_chunk=jnp.zeros((cells,), dtype=bool),
    )


def _make_chunk_runner(
    temperature_at_step,
    parameters,
    config,
    step,
    chunk,
):
    chunk = int(chunk)

    def run_chunk(record, process_inputs, step_start):
        def one_step(carry, local_step):
            step_number = step_start + local_step + 1
            temperature_next = jnp.reshape(
                temperature_at_step(step_number, process_inputs), (-1,)
            )
            state_next, diagnostics = step(
                carry.state, temperature_next, parameters
            )
            first_event = (
                diagnostics.event_hard & (carry.event_step < 0)
            )
            first_seed = diagnostics.seed_hard & (carry.seed_step < 0)
            first_nucleus = (
                diagnostics.nucleus_hard & (carry.nucleus_step < 0)
            )
            return FullTrajectoryRecord(
                state=state_next,
                event_step=jnp.where(
                    first_event, step_number, carry.event_step
                ),
                seed_step=jnp.where(
                    first_seed, step_number, carry.seed_step
                ),
                nucleus_step=jnp.where(
                    first_nucleus, step_number, carry.nucleus_step
                ),
                liquid_in_chunk=(
                    carry.liquid_in_chunk
                    | (
                        diagnostics.q
                        < config.nucleation.q_nucleation_max
                    )
                ),
            ), None

        return jax.lax.scan(
            one_step,
            record,
            jnp.arange(chunk, dtype=jnp.int32),
        )[0]

    return jax.jit(run_chunk)


def _frame_fields(eta, grid_shape, solid_q_min):
    orientation = jnp.argmax(eta, axis=1).astype(jnp.uint8)
    q = jnp.sum(eta**2, axis=1)
    orientation, solid = jax.device_get(
        (orientation, q >= solid_q_min)
    )
    return (
        np.asarray(orientation).reshape(grid_shape),
        np.asarray(solid, dtype=np.uint8).reshape(grid_shape),
    )


def _assign_bank_site_ids(seed_step, seed_orientation, bank, grid_shape):
    seed_step_flat = np.asarray(seed_step, dtype=np.int32).reshape(-1)
    orientation_flat = np.asarray(
        seed_orientation, dtype=np.int32
    ).reshape(-1)
    bank_sites = np.flatnonzero(np.asarray(bank.site_mask))
    id_by_linear_index = {
        int(linear_index): site_id
        for site_id, linear_index in enumerate(bank_sites, start=1)
    }
    accepted = np.flatnonzero(seed_step_flat >= 0)
    accepted = accepted[
        np.lexsort((accepted, seed_step_flat[accepted]))
    ]
    seed_id_grid = np.zeros(seed_step_flat.size, dtype=np.int32)
    rows = []
    for linear_index in accepted:
        seed_id = id_by_linear_index[int(linear_index)]
        seed_id_grid[linear_index] = seed_id
        z, y, x = np.unravel_index(linear_index, grid_shape)
        rows.append((
            seed_id,
            int(seed_step_flat[linear_index]),
            int(orientation_flat[linear_index]),
            int(z),
            int(y),
            int(x),
            int(linear_index),
        ))
    table = np.asarray(rows, dtype=np.int32).reshape((-1, 7))
    return seed_id_grid.reshape(grid_shape), table


def _write_seed_table(path, table):
    columns = (
        "seed_id",
        "birth_step",
        "orientation",
        "z_index",
        "y_index",
        "x_index",
        "linear_index",
    )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(table.tolist())


def run(
    out_dir,
    implantation,
    bank_seed=0,
    frame_interval=FRAME_INTERVAL,
    solid_q_min=SOLID_Q_MIN,
    parameters=DEFAULT_PARAMETERS,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    numpy_dir = out_dir / "numpy"
    reports_dir = out_dir / "reports"
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if N_STEPS % frame_interval != 0:
        raise ValueError("N_STEPS must be divisible by frame_interval")

    problem = build_gaussian_case0_problem(
        n_steps=N_STEPS,
        chunk=75,
        bank_seed=bank_seed,
        implantation=implantation,
    )
    config = problem["config"]
    bank = problem["bank"]
    grid_shape = tuple(config.grid_shape)
    frame_steps = np.arange(
        0, N_STEPS + 1, frame_interval, dtype=np.int32
    )
    orientation_frames = np.lib.format.open_memmap(
        numpy_dir / "dominant_orientation_frames.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(frame_steps.size,) + grid_shape,
    )
    solid_frames = np.lib.format.open_memmap(
        numpy_dir / "solid_frames.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(frame_steps.size,) + grid_shape,
    )
    liquid_frames = np.lib.format.open_memmap(
        numpy_dir / "liquid_interval_frames.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(frame_steps.size,) + grid_shape,
    )

    initialize, step = make_gaussian_stepper(
        config, bank, implantation=implantation
    )
    initial_temperature = problem["temperature_at_step"](
        0, problem["thermal_parameters"]
    )
    record = _initialize_record(
        problem["initial_eta"], initial_temperature, initialize
    )
    orientation_frames[0], solid_frames[0] = _frame_fields(
        record.state.eta, grid_shape, solid_q_min
    )
    liquid_frames[0] = 0
    run_chunk = _make_chunk_runner(
        problem["temperature_at_step"],
        parameters,
        config,
        step,
        frame_interval,
    )

    start = time.perf_counter()
    chunk_times = []
    for frame_index, step_start in enumerate(
        frame_steps[:-1], start=1
    ):
        chunk_start = time.perf_counter()
        record = record._replace(
            liquid_in_chunk=jnp.zeros_like(record.liquid_in_chunk)
        )
        record = run_chunk(
            record,
            problem["thermal_parameters"],
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        jax.block_until_ready(record)
        chunk_times.append(time.perf_counter() - chunk_start)
        orientation_frames[frame_index], solid_frames[frame_index] = (
            _frame_fields(record.state.eta, grid_shape, solid_q_min)
        )
        liquid_frames[frame_index] = np.asarray(
            jax.device_get(record.liquid_in_chunk), dtype=np.uint8
        ).reshape(grid_shape)
        print(
            f"{implantation} frame={frame_index:03d}/"
            f"{frame_steps.size - 1:03d} "
            f"step={int(frame_steps[frame_index]):04d} "
            f"chunk_seconds={chunk_times[-1]:.3f}",
            flush=True,
        )
    orientation_frames.flush()
    solid_frames.flush()
    liquid_frames.flush()

    (
        event_step,
        seed_step,
        nucleus_step,
        eta_finite,
    ) = jax.device_get((
        record.event_step,
        record.seed_step,
        record.nucleus_step,
        jnp.all(jnp.isfinite(record.state.eta)),
    ))
    event_step = np.asarray(event_step, dtype=np.int32).reshape(grid_shape)
    seed_step = np.asarray(seed_step, dtype=np.int32).reshape(grid_shape)
    seed_orientation = np.asarray(
        bank.orientation_draw, dtype=np.int32
    ).reshape(grid_shape)
    nucleus_step = np.asarray(
        nucleus_step, dtype=np.int32
    ).reshape(grid_shape)
    seed_id_grid, seed_table = _assign_bank_site_ids(
        seed_step, seed_orientation, bank, grid_shape
    )
    if implantation == "single_cell":
        nucleus_id_grid = seed_id_grid.copy()
    else:
        nucleus_id_grid = expand_nucleus_ids(
            seed_id_grid, seed_step, nucleus_step
        )
    np.savez_compressed(
        numpy_dir / "nucleation_events.npz",
        frame_steps=frame_steps,
        event_step=event_step,
        seed_step=seed_step,
        seed_orientation=seed_orientation,
        nucleus_step=nucleus_step,
        seed_id_grid=seed_id_grid,
        nucleus_id_grid=nucleus_id_grid,
        seed_table=seed_table,
    )
    _write_seed_table(reports_dir / "seed_table.csv", seed_table)

    elapsed = time.perf_counter() - start
    raw_event_count = int(np.count_nonzero(event_step >= 0))
    accepted_seed_count = int(seed_table.shape[0])
    report = {
        "model": "full-size AM-Bench Gaussian hard-forward trajectory",
        "implantation": implantation,
        "grid_shape_zyx": list(grid_shape),
        "num_orientations": config.num_orientations,
        "n_steps": N_STEPS,
        "frame_interval": frame_interval,
        "frame_count": int(frame_steps.size),
        "solid_q_min": solid_q_min,
        "bank_seed": bank_seed,
        "bank_summary": problem["bank_summary"],
        "parameters": parameters._asdict(),
        "raw_event_count": raw_event_count,
        "accepted_seed_count": accepted_seed_count,
        "conflict_loss_count": raw_event_count - accepted_seed_count,
        "initial_nucleus_cell_count": int(
            np.count_nonzero(nucleus_id_grid)
        ),
        "eta_all_finite": bool(eta_finite),
        "elapsed_seconds": elapsed,
        "chunk_seconds": {
            "first": chunk_times[0],
            "median_after_first": float(np.median(chunk_times[1:])),
            "min_after_first": float(np.min(chunk_times[1:])),
            "max_after_first": float(np.max(chunk_times[1:])),
        },
    }
    with (reports_dir / "forward_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if not report["eta_all_finite"]:
        raise RuntimeError("Gaussian trajectory produced non-finite eta")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--implantation",
        choices=("single_cell", "cube27"),
        required=True,
    )
    parser.add_argument("--bank-seed", type=int, default=0)
    parser.add_argument(
        "--frame-interval", type=int, default=FRAME_INTERVAL
    )
    parser.add_argument(
        "--solid-q-min", type=float, default=SOLID_Q_MIN
    )
    namespace = parser.parse_args()
    if namespace.frame_interval <= 0:
        parser.error("--frame-interval must be positive")
    if not 0.0 < namespace.solid_q_min <= 1.0:
        parser.error("--solid-q-min must be in (0, 1]")
    run(
        namespace.out_dir,
        namespace.implantation,
        namespace.bank_seed,
        namespace.frame_interval,
        namespace.solid_q_min,
    )


if __name__ == "__main__":
    main()
