"""Record a full-size AM-Bench Gaussian diffuse-sphere trajectory."""
import argparse
import csv
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.ambbench_case0 import (
    N_STEPS,
    build_gaussian_case0_problem,
)
from src.pf.gaussian_nucleation.bank import summarize_gaussian_bank
from src.pf.gaussian_nucleation.config import GaussianModelParameters
from src.pf.gaussian_nucleation.crn_density import (
    REFERENCE_SITE_DENSITY_M3,
    build_nested_gaussian_bank,
)
from src.pf.gaussian_nucleation.diffuse_sphere.config import (
    GaussianDiffuseSphereConfig,
)
from src.pf.gaussian_nucleation.diffuse_sphere.stencil import (
    build_diffuse_sphere_stencil,
)
from src.pf.gaussian_nucleation.solver import make_gaussian_stepper


DEFAULT_PARAMETERS = GaussianModelParameters()
FRAME_INTERVAL = 50
SOLID_Q_MIN = 0.5


class DiffuseSphereFullRecord(NamedTuple):
    state: object
    raw_step: jax.Array
    raw_temperature: jax.Array
    implant_step: jax.Array
    implant_temperature: jax.Array
    capture_step: jax.Array
    support_step: jax.Array
    overlap_ever: jax.Array
    liquid_in_chunk: jax.Array
    q_max: jax.Array


def _initialize_record(initial_eta, initial_temperature, initialize, stencil):
    never_site = jnp.full(
        (stencil.num_padded_sites,), -1, dtype=jnp.int32
    )
    nan_site = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=initial_eta.dtype
    )
    never_cell = jnp.full(
        (stencil.num_cells,), -1, dtype=jnp.int32
    )
    return DiffuseSphereFullRecord(
        state=initialize(initial_eta, initial_temperature),
        raw_step=never_site,
        raw_temperature=nan_site,
        implant_step=never_site,
        implant_temperature=nan_site,
        capture_step=never_site,
        support_step=never_cell,
        overlap_ever=jnp.zeros((stencil.num_cells,), dtype=bool),
        liquid_in_chunk=jnp.zeros((stencil.num_cells,), dtype=bool),
        q_max=jnp.asarray(0.0, dtype=initial_eta.dtype),
    )


def _make_chunk_runner(
    temperature_at_step,
    parameters,
    config,
    stencil,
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
            state_next, diagnostic = step(
                carry.state, temperature_next, parameters
            )
            threshold = diagnostic.threshold
            implantation = diagnostic.implantation
            site_temperature = temperature_next[
                stencil.site_linear_indices
            ]
            first_raw = (
                threshold.raw_gaussian_trigger & (carry.raw_step < 0)
            )
            first_implant = (
                threshold.implant_event_hard & (carry.implant_step < 0)
            )
            first_capture = (
                threshold.captured_now & (carry.capture_step < 0)
            )
            first_support = (
                implantation.implantation_support_hard
                & (carry.support_step < 0)
            )
            return DiffuseSphereFullRecord(
                state=state_next,
                raw_step=jnp.where(
                    first_raw, step_number, carry.raw_step
                ),
                raw_temperature=jnp.where(
                    first_raw, site_temperature, carry.raw_temperature
                ),
                implant_step=jnp.where(
                    first_implant, step_number, carry.implant_step
                ),
                implant_temperature=jnp.where(
                    first_implant,
                    site_temperature,
                    carry.implant_temperature,
                ),
                capture_step=jnp.where(
                    first_capture, step_number, carry.capture_step
                ),
                support_step=jnp.where(
                    first_support, step_number, carry.support_step
                ),
                overlap_ever=(
                    carry.overlap_ever | implantation.overlap_hard
                ),
                liquid_in_chunk=(
                    carry.liquid_in_chunk
                    | (
                        diagnostic.q_before
                        < config.nucleation.q_nucleation_max
                    )
                ),
                q_max=jnp.maximum(
                    carry.q_max, jnp.max(implantation.q_after)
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


def _site_arrays_to_dense(values, stencil, fill_value):
    dense = np.full((stencil.num_cells,), fill_value, dtype=values.dtype)
    valid = np.asarray(stencil.site_valid)
    dense[np.asarray(stencil.site_linear_indices)[valid]] = values[valid]
    return dense


def _assign_seed_ids(
    implant_step_site,
    stencil,
    grid_shape,
):
    site_linear = np.asarray(stencil.site_linear_indices)
    orientations = np.asarray(stencil.orientations)
    valid_site = np.asarray(stencil.site_valid)
    accepted = np.flatnonzero(valid_site & (implant_step_site >= 0))
    accepted = accepted[
        np.lexsort((site_linear[accepted], implant_step_site[accepted]))
    ]
    bank_site_linear = np.sort(site_linear[valid_site])
    id_by_linear = {
        int(linear): seed_id
        for seed_id, linear in enumerate(bank_site_linear, start=1)
    }
    center_id = np.zeros((stencil.num_cells,), dtype=np.int32)
    rows = []
    for site_index in accepted:
        linear = int(site_linear[site_index])
        seed_id = id_by_linear[linear]
        center_id[linear] = seed_id
        z, y, x = np.unravel_index(linear, grid_shape)
        rows.append(
            (
                seed_id,
                int(implant_step_site[site_index]),
                int(orientations[site_index]),
                int(z),
                int(y),
                int(x),
                linear,
                int(site_index),
            )
        )
    return center_id.reshape(grid_shape), np.asarray(
        rows, dtype=np.int32
    ).reshape((-1, 8))


def _visualization_nucleus_ids(
    seed_table,
    support_step,
    stencil,
    grid_shape,
):
    """Assign display-only ownership; this never enters phase-field evolution."""
    owner = np.zeros((stencil.num_cells,), dtype=np.int32)
    owner_weight = np.zeros((stencil.num_cells,), dtype=np.float32)
    target = np.asarray(stencil.target_cell_indices)
    weight = np.asarray(stencil.kernel_weights)
    valid = np.asarray(stencil.target_valid)
    for row in seed_table:
        seed_id = int(row[0])
        birth_step = int(row[1])
        site_index = int(row[7])
        supported = valid[site_index]
        cells = target[site_index, supported]
        weights = weight[site_index, supported]
        written = support_step[cells] == birth_step
        cells = cells[written]
        weights = weights[written]
        better = weights > owner_weight[cells]
        tied = (weights == owner_weight[cells]) & (
            (owner[cells] == 0) | (seed_id < owner[cells])
        )
        choose = better | tied
        owner[cells[choose]] = seed_id
        owner_weight[cells[choose]] = weights[choose]
    return owner.reshape(grid_shape)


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
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(table[:, :7].tolist())


def run(
    out_dir,
    sphere_config,
    bank_seed=0,
    site_density_m3=REFERENCE_SITE_DENSITY_M3,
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
        implantation="diffuse_sphere",
        diffuse_sphere_config=sphere_config,
    )
    config = problem["config"]._replace(
        nucleation=problem["config"].nucleation._replace(
            site_density_m3=float(site_density_m3)
        )
    )
    bank = build_nested_gaussian_bank(config, bank_seed)
    problem["config"] = config
    problem["bank"] = bank
    problem["bank_summary"] = summarize_gaussian_bank(bank, config)
    stencil = build_diffuse_sphere_stencil(
        config, bank, sphere_config
    )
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
        config,
        bank,
        implantation="diffuse_sphere",
        diffuse_sphere_config=sphere_config,
    )
    initial_temperature = problem["temperature_at_step"](
        0, problem["thermal_parameters"]
    )
    record = _initialize_record(
        problem["initial_eta"],
        initial_temperature,
        initialize,
        stencil,
    )
    orientation_frames[0], solid_frames[0] = _frame_fields(
        record.state.eta, grid_shape, solid_q_min
    )
    liquid_frames[0] = 0
    run_chunk = _make_chunk_runner(
        problem["temperature_at_step"],
        parameters,
        config,
        stencil,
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
            f"diffuse_sphere frame={frame_index:03d}/"
            f"{frame_steps.size - 1:03d} "
            f"step={int(frame_steps[frame_index]):04d} "
            f"chunk_seconds={chunk_times[-1]:.3f}",
            flush=True,
        )
    orientation_frames.flush()
    solid_frames.flush()
    liquid_frames.flush()

    (
        raw_step_site,
        raw_temperature_site,
        implant_step_site,
        implant_temperature_site,
        capture_step_site,
        support_step,
        overlap_ever,
        q_max,
        final_eta,
    ) = jax.device_get(
        (
            record.raw_step,
            record.raw_temperature,
            record.implant_step,
            record.implant_temperature,
            record.capture_step,
            record.support_step,
            record.overlap_ever,
            record.q_max,
            record.state.eta,
        )
    )
    raw_step_site = np.asarray(raw_step_site, dtype=np.int32)
    implant_step_site = np.asarray(implant_step_site, dtype=np.int32)
    capture_step_site = np.asarray(capture_step_site, dtype=np.int32)
    support_step = np.asarray(support_step, dtype=np.int32)
    overlap_ever = np.asarray(overlap_ever, dtype=bool)
    final_eta = np.asarray(final_eta)
    raw_step_dense = _site_arrays_to_dense(
        raw_step_site, stencil, -1
    ).reshape(grid_shape)
    implant_step_dense = _site_arrays_to_dense(
        implant_step_site, stencil, -1
    ).reshape(grid_shape)
    capture_step_dense = _site_arrays_to_dense(
        capture_step_site, stencil, -1
    ).reshape(grid_shape)
    seed_id_grid, seed_table_internal = _assign_seed_ids(
        implant_step_site, stencil, grid_shape
    )
    nucleus_id_grid = _visualization_nucleus_ids(
        seed_table_internal,
        support_step,
        stencil,
        grid_shape,
    )
    seed_table = seed_table_internal[:, :7]
    np.savez_compressed(
        numpy_dir / "nucleation_events.npz",
        frame_steps=frame_steps,
        event_step=raw_step_dense,
        raw_event_step=raw_step_dense,
        seed_step=implant_step_dense,
        implant_step=implant_step_dense,
        capture_step=capture_step_dense,
        seed_orientation=np.asarray(
            bank.orientation_draw, dtype=np.int32
        ).reshape(grid_shape),
        nucleus_step=support_step.reshape(grid_shape),
        seed_id_grid=seed_id_grid,
        nucleus_id_grid=nucleus_id_grid,
        seed_table=seed_table,
        overlap_ever=overlap_ever.reshape(grid_shape),
    )
    _write_seed_table(reports_dir / "seed_table.csv", seed_table_internal)

    eta_squared = final_eta**2
    final_q = np.sum(eta_squared, axis=1)
    ordered = np.sort(eta_squared, axis=1)
    secondary_fraction = ordered[:, -2] / (final_q + 1e-12)
    unresolved = (
        overlap_ever & (final_q >= 0.05) & (secondary_fraction >= 0.1)
    )
    valid_site = np.asarray(stencil.site_valid)
    raw_temperature = np.asarray(raw_temperature_site)[
        valid_site & (raw_step_site >= 0)
    ]
    implant_temperature = np.asarray(implant_temperature_site)[
        valid_site & (implant_step_site >= 0)
    ]
    raw_std = float(np.std(raw_temperature))
    implant_std = float(np.std(implant_temperature))
    elapsed = time.perf_counter() - start
    report = {
        "model": "full-size AM-Bench Gaussian diffuse-sphere trajectory",
        "implantation": "diffuse_sphere",
        "grid_shape_zyx": list(grid_shape),
        "num_orientations": config.num_orientations,
        "n_steps": N_STEPS,
        "frame_interval": frame_interval,
        "frame_count": int(frame_steps.size),
        "solid_q_min": solid_q_min,
        "bank_seed": bank_seed,
        "site_density_m3": float(site_density_m3),
        "bank_summary": problem["bank_summary"],
        "sphere_config": sphere_config._asdict(),
        "parameters": parameters._asdict(),
        "raw_event_count": int(np.count_nonzero(raw_step_site >= 0)),
        "actual_implant_event_count": int(
            np.count_nonzero(implant_step_site >= 0)
        ),
        "captured_before_implant_count": int(
            np.count_nonzero(capture_step_site >= 0)
        ),
        "initial_nucleus_cell_count": int(
            np.count_nonzero(nucleus_id_grid)
        ),
        "overlap_cell_count": int(np.count_nonzero(overlap_ever)),
        "unresolved_overlap_cell_count": int(
            np.count_nonzero(unresolved)
        ),
        "unresolved_overlap_fraction": float(
            np.count_nonzero(unresolved)
            / max(np.count_nonzero(overlap_ever), 1)
        ),
        "unresolved_domain_fraction": float(
            np.count_nonzero(unresolved) / stencil.num_cells
        ),
        "raw_temperature_std_K": raw_std,
        "implant_temperature_std_K": implant_std,
        "temperature_std_retention": (
            implant_std / raw_std if raw_std > 0.0 else 1.0
        ),
        "eta_all_finite": bool(np.all(np.isfinite(final_eta))),
        "q_max": float(q_max),
        "q_above_one_plus_tolerance_count": int(
            np.count_nonzero(final_q > 1.0 + 1e-5)
        ),
        "elapsed_seconds": elapsed,
        "chunk_seconds": {
            "first": chunk_times[0],
            "median_after_first": float(np.median(chunk_times[1:])),
            "min_after_first": float(np.min(chunk_times[1:])),
            "max_after_first": float(np.max(chunk_times[1:])),
        },
        "visualization_owner_note": (
            "display-only highest-kernel ownership with deterministic seed-ID "
            "tie break; never used by the phase-field solver"
        ),
    }
    with (reports_dir / "forward_report.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    if not report["eta_all_finite"]:
        raise RuntimeError("diffuse-sphere trajectory produced non-finite eta")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--radius-um", type=float, required=True)
    parser.add_argument("--closure-K", type=float, required=True)
    parser.add_argument("--bank-seed", type=int, default=0)
    parser.add_argument(
        "--site-density-m3",
        type=float,
        default=REFERENCE_SITE_DENSITY_M3,
    )
    parser.add_argument("--frame-interval", type=int, default=FRAME_INTERVAL)
    parser.add_argument("--solid-q-min", type=float, default=SOLID_Q_MIN)
    arguments = parser.parse_args()
    sphere_config = GaussianDiffuseSphereConfig(
        radius_um=arguments.radius_um,
        closure_undercooling_K=arguments.closure_K,
    )
    run(
        out_dir=arguments.out_dir,
        sphere_config=sphere_config,
        bank_seed=arguments.bank_seed,
        site_density_m3=arguments.site_density_m3,
        frame_interval=arguments.frame_interval,
        solid_q_min=arguments.solid_q_min,
    )


if __name__ == "__main__":
    main()
