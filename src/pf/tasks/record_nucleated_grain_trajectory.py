"""Record a pure hard-forward AM-Bench nucleation trajectory."""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import src.pf.nucleation.hard as hard
from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.calibration.ambbench_case0 import N_STEPS, build_case0_problem
from src.pf.config import ModelParameters
from src.pf.nucleation.common import (
    episode_draws,
    liquid_fields,
    nucleation_intensity,
)
from src.pf.nucleation.grain_ids import assign_seed_ids, expand_nucleus_ids
from src.pf.solver import initialize_state
from src.pf.state import HardNucleationState


DEFAULT_PARAMETERS = ModelParameters(
    m_g=2.4e-4,
    kappa_g=2.77e-9,
    rate_scale=1e-3,
)
DEFAULT_OUT_DIR = Path("data/local_results/pf/nucleated_grain_trajectory")
FRAME_INTERVAL = 50
SOLID_Q_MIN = 0.5


class HardForwardRecord(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    rng_key: jax.Array
    hard: HardNucleationState
    seed_step: jax.Array
    seed_orientation: jax.Array
    nucleus_step: jax.Array
    liquid_in_chunk: jax.Array


def initialize_record(initial_eta, initial_temperature, rng_key, config):
    state = initialize_state(
        initial_eta, initial_temperature, rng_key, config
    )
    cells = initial_eta.shape[0]
    never = jnp.full((cells,), -1, dtype=jnp.int32)
    false = jnp.zeros((cells,), dtype=bool)
    return HardForwardRecord(
        eta=state.eta,
        temperature_prev=state.temperature_prev,
        rng_key=state.rng_key,
        hard=state.hard,
        seed_step=never,
        seed_orientation=never,
        nucleus_step=never,
        liquid_in_chunk=false,
    )


def make_hard_forward_chunk(temperature_at_step, config, chunk=FRAME_INTERVAL):
    """Build one reusable JIT chunk with no soft path and no reverse-mode state."""
    rhs = make_allen_cahn_rhs(config)
    chunk = int(chunk)

    def run_chunk(record, process_inputs, step_start, parameters):
        def step_fn(carry, local_step):
            step_number = step_start + local_step + 1
            temperature_next = jnp.reshape(
                temperature_at_step(step_number, process_inputs), (-1,)
            )
            eta_ac = allen_cahn_step(
                carry.eta,
                carry.temperature_prev,
                parameters,
                config,
                rhs=rhs,
            )
            q, liquid_hard, _ = liquid_fields(eta_ac, config)
            new_episode = liquid_hard & (~carry.hard.liquid_prev)
            threshold_draw, orientation_draw, priority_draw = episode_draws(
                carry.rng_key,
                step_number,
                q.shape,
                config.num_orientations,
                eta_ac.dtype,
            )
            hard_intensity, _ = nucleation_intensity(
                temperature_next, parameters, config
            )
            eta_hard, hard_state, diagnostics = hard.step(
                eta_ac,
                carry.hard,
                new_episode,
                liquid_hard,
                q,
                temperature_next,
                threshold_draw,
                orientation_draw,
                priority_draw,
                jax.lax.stop_gradient(hard_intensity),
                config,
            )
            seed = diagnostics[2]
            nucleus = diagnostics[3]
            seed_orientation = diagnostics[5]
            first_seed = seed & (carry.seed_step < 0)
            first_nucleus = nucleus & (carry.nucleus_step < 0)
            return HardForwardRecord(
                eta=eta_hard,
                temperature_prev=temperature_next,
                rng_key=carry.rng_key,
                hard=hard_state,
                seed_step=jnp.where(
                    first_seed, step_number, carry.seed_step
                ),
                seed_orientation=jnp.where(
                    first_seed, seed_orientation, carry.seed_orientation
                ),
                nucleus_step=jnp.where(
                    first_nucleus, step_number, carry.nucleus_step
                ),
                liquid_in_chunk=carry.liquid_in_chunk | liquid_hard,
            ), None

        final_record, _ = jax.lax.scan(
            step_fn, record, jnp.arange(chunk, dtype=jnp.int32)
        )
        return final_record

    return jax.jit(run_chunk)


def frame_fields(eta, grid_shape, solid_q_min=SOLID_Q_MIN):
    orientation = jnp.argmax(eta, axis=1).astype(jnp.uint8)
    q = jnp.sum(eta**2, axis=1)
    solid = q >= solid_q_min
    orientation, solid = jax.device_get((orientation, solid))
    return (
        np.asarray(orientation).reshape(grid_shape),
        np.asarray(solid, dtype=np.uint8).reshape(grid_shape),
    )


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
    out_dir=DEFAULT_OUT_DIR,
    seed=0,
    frame_interval=FRAME_INTERVAL,
    solid_q_min=SOLID_Q_MIN,
    parameters=DEFAULT_PARAMETERS,
    parameter_source="built-in defaults",
):
    out_dir = Path(out_dir)
    numpy_dir = out_dir / "numpy"
    reports_dir = out_dir / "reports"
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if N_STEPS % frame_interval != 0:
        raise ValueError("N_STEPS must be divisible by frame_interval")

    problem = build_case0_problem(n_steps=N_STEPS, chunk=75)
    config = problem["config"]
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
    liquid_interval_frames = np.lib.format.open_memmap(
        numpy_dir / "liquid_interval_frames.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(frame_steps.size,) + grid_shape,
    )

    rng_key = jax.random.PRNGKey(seed)
    initial_temperature = problem["temperature_at_step"](
        0, problem["thermal_parameters"]
    )
    record = initialize_record(
        problem["initial_eta"], initial_temperature, rng_key, config
    )
    orientation_frames[0], solid_frames[0] = frame_fields(
        record.eta, grid_shape, solid_q_min
    )
    liquid_interval_frames[0] = 0
    run_chunk = make_hard_forward_chunk(
        problem["temperature_at_step"], config, chunk=frame_interval
    )

    start = time.perf_counter()
    chunk_times = []
    for frame_index, step_start in enumerate(frame_steps[:-1], start=1):
        chunk_start = time.perf_counter()
        record = record._replace(
            liquid_in_chunk=jnp.zeros_like(record.liquid_in_chunk)
        )
        record = run_chunk(
            record,
            problem["thermal_parameters"],
            jnp.asarray(step_start, dtype=jnp.int32),
            parameters,
        )
        jax.block_until_ready(record)
        chunk_times.append(time.perf_counter() - chunk_start)
        orientation_frames[frame_index], solid_frames[frame_index] = frame_fields(
            record.eta, grid_shape, solid_q_min
        )
        liquid_interval_frames[frame_index] = np.asarray(
            jax.device_get(record.liquid_in_chunk), dtype=np.uint8
        ).reshape(grid_shape)
        print(
            f"frame={frame_index:03d}/{frame_steps.size - 1:03d} "
            f"step={int(frame_steps[frame_index]):04d} "
            f"chunk_seconds={chunk_times[-1]:.3f}",
            flush=True,
        )
    orientation_frames.flush()
    solid_frames.flush()
    liquid_interval_frames.flush()

    seed_step, seed_orientation, nucleus_step, eta_finite = jax.device_get(
        (
            record.seed_step,
            record.seed_orientation,
            record.nucleus_step,
            jnp.all(jnp.isfinite(record.eta)),
        )
    )
    seed_step = np.asarray(seed_step, dtype=np.int32).reshape(grid_shape)
    seed_orientation = np.asarray(seed_orientation, dtype=np.int32).reshape(
        grid_shape
    )
    nucleus_step = np.asarray(nucleus_step, dtype=np.int32).reshape(grid_shape)
    seed_id_grid, seed_table = assign_seed_ids(
        seed_step, seed_orientation, grid_shape
    )
    nucleus_id_grid = expand_nucleus_ids(
        seed_id_grid, seed_step, nucleus_step
    )
    np.savez_compressed(
        numpy_dir / "nucleation_events.npz",
        frame_steps=frame_steps,
        seed_step=seed_step,
        seed_orientation=seed_orientation,
        nucleus_step=nucleus_step,
        seed_id_grid=seed_id_grid,
        nucleus_id_grid=nucleus_id_grid,
        seed_table=seed_table,
    )
    _write_seed_table(reports_dir / "seed_table.csv", seed_table)

    report = {
        "model": "current anisotropic Allen-Cahn plus pure hard cube27 nucleation",
        "gradient_evaluated": False,
        "soft_nucleation_evaluated": False,
        "grid_shape": list(grid_shape),
        "num_orientations": config.num_orientations,
        "n_steps": N_STEPS,
        "frame_interval": frame_interval,
        "frame_count": int(frame_steps.size),
        "solid_q_min": solid_q_min,
        "seed": seed,
        "parameters": parameters._asdict(),
        "parameter_source": parameter_source,
        "seed_count": int(seed_table.shape[0]),
        "initial_nucleus_cell_count": int(np.count_nonzero(nucleus_id_grid)),
        "eta_all_finite": bool(eta_finite),
        "elapsed_seconds": time.perf_counter() - start,
        "chunk_seconds": {
            "first": chunk_times[0],
            "median_after_first": float(np.median(chunk_times[1:])),
            "min_after_first": float(np.min(chunk_times[1:])),
            "max_after_first": float(np.max(chunk_times[1:])),
        },
        "artifacts": {
            "orientation_frames": str(
                numpy_dir / "dominant_orientation_frames.npy"
            ),
            "solid_frames": str(numpy_dir / "solid_frames.npy"),
            "liquid_interval_frames": str(
                numpy_dir / "liquid_interval_frames.npy"
            ),
            "events": str(numpy_dir / "nucleation_events.npz"),
            "seed_table": str(reports_dir / "seed_table.csv"),
        },
    }
    with (reports_dir / "forward_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if not report["eta_all_finite"]:
        raise RuntimeError("pure hard-forward trajectory produced non-finite eta")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame-interval", type=int, default=FRAME_INTERVAL)
    parser.add_argument("--solid-q-min", type=float, default=SOLID_Q_MIN)
    parser.add_argument("--m-g", type=float, default=DEFAULT_PARAMETERS.m_g)
    parser.add_argument(
        "--kappa-g", type=float, default=DEFAULT_PARAMETERS.kappa_g
    )
    parser.add_argument(
        "--rate-scale", type=float, default=DEFAULT_PARAMETERS.rate_scale
    )
    parser.add_argument(
        "--anisotropy-epsilon",
        type=float,
        default=DEFAULT_PARAMETERS.anisotropy_epsilon,
    )
    parser.add_argument(
        "--parameter-source", default="built-in defaults"
    )
    namespace = parser.parse_args()
    if namespace.frame_interval <= 0:
        parser.error("--frame-interval must be positive")
    if not 0.0 < namespace.solid_q_min <= 1.0:
        parser.error("--solid-q-min must be in (0, 1]")
    parameter_values = (
        namespace.m_g,
        namespace.kappa_g,
        namespace.rate_scale,
    )
    if any(value <= 0.0 for value in parameter_values):
        parser.error("--m-g, --kappa-g, and --rate-scale must be positive")
    if (
        namespace.anisotropy_epsilon is not None
        and namespace.anisotropy_epsilon <= 0.0
    ):
        parser.error("--anisotropy-epsilon must be positive")
    parameters = ModelParameters(
        m_g=namespace.m_g,
        kappa_g=namespace.kappa_g,
        rate_scale=namespace.rate_scale,
        anisotropy_epsilon=namespace.anisotropy_epsilon,
    )
    run(
        namespace.out_dir,
        namespace.seed,
        namespace.frame_interval,
        namespace.solid_q_min,
        parameters,
        namespace.parameter_source,
    )


if __name__ == "__main__":
    main()
