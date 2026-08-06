"""Run the 100^3 isotropic Allen--Cahn Case 0 and export a timed VTU series."""

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import pyvista as pv

from src.pf.allen_cahn import allen_cahn_step, make_allen_cahn_rhs
from src.pf.calibration.ambbench_case0 import N_STEPS, build_case0_problem
from src.pf.config import ModelParameters


SNAPSHOT_STRIDE = 500
SOLID_Q_MIN = 0.5
SPACING_UM = (2.0, 2.0, 2.0)


def _write_pvd(path, entries):
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for time_us, filename in entries:
        lines.append(
            f'    <DataSet timestep="{time_us:.12g}" group="" part="0" '
            f'file="{filename}"/>'
        )
    lines.extend(("  </Collection>", "</VTKFile>"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_grid(grid_shape):
    nz, ny, nx = grid_shape
    image = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=SPACING_UM,
        origin=(0.0, 0.0, 0.0),
    )
    return image.cast_to_unstructured_grid()


def _save_snapshot(grid, eta, temperature, step, dt, path):
    eta_host, temperature_host = jax.device_get((eta, temperature))
    eta_host = np.asarray(eta_host)
    temperature_host = np.asarray(temperature_host).reshape(-1)
    q = np.sum(eta_host**2, axis=1, dtype=np.float32)
    dominant_orientation_id = (
        np.argmax(eta_host, axis=1).astype(np.uint8) + np.uint8(1)
    )
    orientation_id = np.where(
        q >= SOLID_Q_MIN,
        dominant_orientation_id,
        np.uint8(0),
    )
    time_seconds = float(step) * float(dt)
    time_us = time_seconds * 1.0e6
    grid.cell_data.clear()
    grid.field_data.clear()
    grid.cell_data["orientation_id"] = orientation_id
    grid.cell_data["dominant_orientation_id"] = dominant_orientation_id
    grid.cell_data["solid_fraction_q"] = q
    grid.cell_data["temperature_K"] = temperature_host.astype(np.float32)
    grid.field_data["step"] = np.asarray([step], dtype=np.int32)
    grid.field_data["time_seconds"] = np.asarray(
        [time_seconds], dtype=np.float64
    )
    grid.field_data["time_us"] = np.asarray([time_us], dtype=np.float64)
    grid.save(path, binary=True)
    return {
        "step": int(step),
        "time_us": time_us,
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "solid_cell_count": int(np.count_nonzero(q >= SOLID_Q_MIN)),
        "liquid_cell_count": int(np.count_nonzero(q < SOLID_Q_MIN)),
        "temperature_min_K": float(np.min(temperature_host)),
        "temperature_max_K": float(np.max(temperature_host)),
        "finite": bool(
            np.all(np.isfinite(eta_host))
            and np.all(np.isfinite(temperature_host))
        ),
    }


def run(
    out_dir,
    n_steps=N_STEPS,
    snapshot_stride=SNAPSHOT_STRIDE,
    m_g=ModelParameters().m_g,
    kappa_g=ModelParameters().kappa_g,
    series_name="pure_ac_case0",
    ac_substeps=1,
):
    out_dir = Path(out_dir)
    live_log = out_dir / "logs" / "run.log"
    if out_dir.exists():
        existing = [
            path
            for path in out_dir.rglob("*")
            if path.is_file() and path != live_log
        ]
        if existing:
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    vtk_dir = out_dir / "vtk"
    reports_dir = out_dir / "reports"
    logs_dir = out_dir / "logs"
    for directory in (vtk_dir, reports_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    n_steps = int(n_steps)
    snapshot_stride = int(snapshot_stride)
    ac_substeps = int(ac_substeps)
    if n_steps <= 0 or snapshot_stride <= 0 or ac_substeps <= 0:
        raise ValueError(
            "n_steps, snapshot_stride, and ac_substeps must be positive"
        )
    if n_steps % snapshot_stride != 0:
        raise ValueError("n_steps must be divisible by snapshot_stride")

    problem = build_case0_problem(n_steps=n_steps, chunk=25)
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    parameters = ModelParameters(
        m_g=float(m_g),
        kappa_g=float(kappa_g),
        anisotropy_epsilon=0.0,
    )
    temperature_at_step = problem["temperature_at_step"]
    process_inputs = problem["thermal_parameters"]
    rhs = make_allen_cahn_rhs(config)
    substep_config = config._replace(dt=config.dt / ac_substeps)

    @jax.jit
    def run_chunk(eta, temperature_prev, step_start):
        def body(carry, offset):
            values, previous_temperature = carry
            values_next = jax.lax.fori_loop(
                0,
                ac_substeps,
                lambda _, substep_values: allen_cahn_step(
                    substep_values,
                    previous_temperature,
                    parameters,
                    substep_config,
                    rhs=rhs,
                ),
                values,
            )
            temperature_next = jnp.reshape(
                temperature_at_step(
                    step_start + offset + 1,
                    process_inputs,
                ),
                (-1,),
            )
            return (values_next, temperature_next), None

        result, _ = jax.lax.scan(
            body,
            (eta, temperature_prev),
            jnp.arange(snapshot_stride, dtype=jnp.int32),
        )
        return result

    eta = problem["initial_eta"]
    temperature = jnp.reshape(
        temperature_at_step(0, process_inputs),
        (-1,),
    )
    grid = _make_grid(tuple(config.grid_shape))
    entries = []
    snapshot_rows = []
    vtu_paths = []
    chunk_seconds = []
    simulation_started = time.perf_counter()

    initial_path = vtk_dir / f"{series_name}_00000.vtu"
    initial_row = _save_snapshot(
        grid, eta, temperature, 0, config.dt, initial_path
    )
    snapshot_rows.append(initial_row)
    entries.append((initial_row["time_us"], initial_path.name))
    vtu_paths.append(initial_path)
    print(json.dumps(initial_row), flush=True)

    for step_start in range(0, n_steps, snapshot_stride):
        chunk_started = time.perf_counter()
        eta, temperature = run_chunk(
            eta,
            temperature,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        eta.block_until_ready()
        chunk_seconds.append(time.perf_counter() - chunk_started)
        step = step_start + snapshot_stride
        path = vtk_dir / f"{series_name}_{step:05d}.vtu"
        row = _save_snapshot(
            grid, eta, temperature, step, config.dt, path
        )
        row["chunk_seconds"] = chunk_seconds[-1]
        snapshot_rows.append(row)
        entries.append((row["time_us"], path.name))
        vtu_paths.append(path)
        print(json.dumps(row), flush=True)

    simulation_seconds = time.perf_counter() - simulation_started
    pvd_path = vtk_dir / f"{series_name}.pvd"
    _write_pvd(pvd_path, entries)

    expected_fields = {
        "dominant_orientation_id",
        "orientation_id",
        "solid_fraction_q",
        "temperature_K",
    }
    for path, expected_step in (
        (vtu_paths[0], 0),
        (vtu_paths[-1], n_steps),
    ):
        saved = pv.read(path)
        if saved.n_cells != 100**3:
            raise RuntimeError(f"unexpected VTU cell count in {path}")
        if set(saved.cell_data) != expected_fields:
            raise RuntimeError(f"unexpected VTU fields in {path}")
        if int(saved.field_data["step"][0]) != expected_step:
            raise RuntimeError(f"unexpected saved step in {path}")

    report = {
        "task": "100^3 pure Allen-Cahn Case 0 timed VTU series",
        "complete": True,
        "model": "isotropic_allen_cahn_without_anisotropy_or_nucleation",
        "allen_cahn": True,
        "anisotropy": False,
        "nucleation": False,
        "anisotropy_epsilon": 0.0,
        "m_g": float(parameters.m_g),
        "kappa_g": float(parameters.kappa_g),
        "diffuse_width_sqrt_kappa_over_m_um": float(
            np.sqrt(float(parameters.kappa_g) / float(parameters.m_g))
            * 1000.0
        ),
        "grid_shape_zyx": list(config.grid_shape),
        "spacing_xyz_um": list(SPACING_UM),
        "num_orientations": config.num_orientations,
        "dt_seconds": config.dt,
        "ac_substeps": ac_substeps,
        "ac_substep_dt_seconds": substep_config.dt,
        "n_steps": n_steps,
        "snapshot_stride_steps": snapshot_stride,
        "frame_count": len(entries),
        "time_range_us": [entries[0][0], entries[-1][0]],
        "pvd_time_unit": "microseconds",
        "pvd": str(pvd_path),
        "vtu_total_bytes": int(
            sum(path.stat().st_size for path in vtu_paths)
        ),
        "cell_fields": sorted(expected_fields),
        "orientation_encoding": "0=liquid, 1..30=solid orientation channel",
        "dominant_orientation_encoding": (
            "1..30=argmax orientation channel without a q threshold"
        ),
        "solid_q_min": SOLID_Q_MIN,
        "all_snapshots_finite": all(row["finite"] for row in snapshot_rows),
        "snapshot_summaries": snapshot_rows,
        "chunk_seconds": chunk_seconds,
        "simulation_and_export_seconds": simulation_seconds,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "round_trip_verified": True,
    }
    report_path = reports_dir / "pure_ac_case0_vtu_report.json"
    report_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument(
        "--snapshot-stride",
        type=int,
        default=SNAPSHOT_STRIDE,
    )
    parser.add_argument(
        "--m-g",
        type=float,
        default=ModelParameters().m_g,
    )
    parser.add_argument(
        "--kappa-g",
        type=float,
        default=ModelParameters().kappa_g,
    )
    parser.add_argument("--series-name", default="pure_ac_case0")
    parser.add_argument("--ac-substeps", type=int, default=1)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        n_steps=arguments.n_steps,
        snapshot_stride=arguments.snapshot_stride,
        m_g=arguments.m_g,
        kappa_g=arguments.kappa_g,
        series_name=arguments.series_name,
        ac_substeps=arguments.ac_substeps,
    )


if __name__ == "__main__":
    main()
