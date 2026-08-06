"""Run no-nucleation isotropic AC baselines for visible columnar growth."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.neper_mesh import parse_tesr
from src.pf.allen_cahn import initialization
from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.ambbench_case0 import NUM_ORIENTATIONS
from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
)
from src.pf.tasks.run_independent_cet_probes import CHUNK, N_STEPS
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    YANG_PHASE_BETA,
    _make_control_stepper,
)


FRAME_STRIDE = 250
MIN_COMPONENT_CELLS = 32
MIN_ASPECT_RATIO = 2.5
MIN_PENETRATION_UM = 30.0
MIN_LONG_COLUMNAR_VOLUME_FRACTION = 0.5
SIX_CONNECTED = ndimage.generate_binary_structure(3, 1)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not values.size:
        return None
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))
    return float(values[order[index]])


def front_metrics(solid, ever_liquid, spacing_zyx_um=(2.0, 2.0, 2.0)):
    solid = np.asarray(solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    columnar = substrate_connected_columnar_mask(
        solid, ever_liquid, np.zeros(solid.shape, dtype=bool)
    )
    track_solid = solid & ever_liquid
    connected_count = int(np.count_nonzero(columnar))
    track_count = int(np.count_nonzero(track_solid))
    depth = ndimage.distance_transform_edt(
        ever_liquid, sampling=spacing_zyx_um
    )
    return {
        "track_solid_cell_count": track_count,
        "fusion_connected_cell_count": connected_count,
        "fusion_connected_fraction": float(
            connected_count / max(track_count, 1)
        ),
        "maximum_front_penetration_um": (
            float(np.max(depth[columnar])) if connected_count else 0.0
        ),
    }


def columnar_grain_metrics(
    dominant,
    solid,
    ever_liquid,
    spacing_zyx_um=(2.0, 2.0, 2.0),
):
    dominant = np.asarray(dominant)
    solid = np.asarray(solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    if not (
        dominant.shape == solid.shape == ever_liquid.shape
        and dominant.ndim == 3
    ):
        raise ValueError("columnar morphology fields must be matching 3D arrays")
    columnar = substrate_connected_columnar_mask(
        solid, ever_liquid, np.zeros(solid.shape, dtype=bool)
    )
    track_solid = solid & ever_liquid
    source = solid & ~ever_liquid
    depth = ndimage.distance_transform_edt(
        ever_liquid, sampling=spacing_zyx_um
    )
    rows = []
    for orientation in np.unique(dominant[columnar]):
        orientation = int(orientation)
        labels, count = ndimage.label(
            columnar & (dominant == orientation), structure=SIX_CONNECTED
        )
        source_neighborhood = ndimage.binary_dilation(
            source & (dominant == orientation), structure=SIX_CONNECTED
        )
        for component_id in range(1, count + 1):
            component = labels == component_id
            cell_count = int(np.count_nonzero(component))
            if cell_count < MIN_COMPONENT_CELLS:
                continue
            coordinates = np.argwhere(component).astype(float)
            coordinates *= np.asarray(spacing_zyx_um, dtype=float)
            centered = coordinates - np.mean(coordinates, axis=0)
            covariance = centered.T @ centered / max(cell_count, 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[order]
            major_axis = eigenvectors[:, order[0]]
            aspect_ratio = float(
                np.sqrt(eigenvalues[0] / max(eigenvalues[1], 1.0e-12))
            )
            projection = coordinates @ major_axis
            major_extent = float(np.max(projection) - np.min(projection))
            penetration = float(np.max(depth[component]))
            touches_source = bool(np.any(component & source_neighborhood))
            long_columnar = bool(
                touches_source
                and aspect_ratio >= MIN_ASPECT_RATIO
                and penetration >= MIN_PENETRATION_UM
            )
            rows.append(
                {
                    "orientation": orientation,
                    "component_id": component_id,
                    "cell_count": cell_count,
                    "aspect_ratio": aspect_ratio,
                    "major_extent_um": major_extent,
                    "maximum_penetration_um": penetration,
                    "touches_same_orientation_source": touches_source,
                    "long_columnar": long_columnar,
                }
            )
    track_count = int(np.count_nonzero(track_solid))
    connected_count = int(np.count_nonzero(columnar))
    source_rows = [row for row in rows if row["touches_same_orientation_source"]]
    long_rows = [row for row in rows if row["long_columnar"]]
    long_cells = sum(row["cell_count"] for row in long_rows)
    maximum_penetration = (
        float(np.max(depth[columnar])) if connected_count else 0.0
    )
    summary = {
        "track_solid_cell_count": track_count,
        "fusion_connected_cell_count": connected_count,
        "fusion_connected_fraction": float(
            connected_count / max(track_count, 1)
        ),
        "maximum_front_penetration_um": maximum_penetration,
        "source_connected_grain_count": len(source_rows),
        "long_columnar_grain_count": len(long_rows),
        "long_columnar_volume_fraction": float(
            long_cells / max(track_count, 1)
        ),
        "source_volume_weighted_median_aspect_ratio": _weighted_median(
            [row["aspect_ratio"] for row in source_rows],
            [row["cell_count"] for row in source_rows],
        ),
    }
    summary["morphological_columnar_pass"] = bool(
        summary["fusion_connected_fraction"] >= 0.95
        and summary["maximum_front_penetration_um"] >= MIN_PENETRATION_UM
        and summary["long_columnar_grain_count"] >= 3
        and summary["long_columnar_volume_fraction"]
        >= MIN_LONG_COLUMNAR_VOLUME_FRACTION
    )
    return summary, rows, columnar


def _orientation_indices(case, n_grains, num_orientations):
    grid, grain_ids = parse_tesr(f"data/neper/{case}/raster.tesr")
    actual_grains = int(np.max(grain_ids))
    if actual_grains != int(n_grains):
        raise ValueError(
            f"mesh has {actual_grains} grains, expected {n_grains}"
        )
    grain_orientations = np.random.RandomState(0).randint(
        int(num_orientations), size=actual_grains
    )
    return grid, grain_orientations[grain_ids - 1].astype(np.int32)


def run(
    out_dir,
    case,
    n_grains,
    num_orientations,
    regenerate_mesh=False,
    initial_orientation_indices_override=None,
    initial_condition_label="neper_polycrystal",
    initial_condition_metadata=None,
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
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=0.0,
        sphere_config=sphere,
        case=case,
        n_grains=n_grains,
        regenerate_mesh=regenerate_mesh,
    )
    grid, orientation_indices = _orientation_indices(
        case, n_grains, num_orientations
    )
    expected_grid = tuple(
        reversed(tuple(int(value) for value in problem["config"].grid_shape))
    )
    if grid != expected_grid:
        raise ValueError(f"mesh grid {grid} does not match {expected_grid}")
    if (
        initial_orientation_indices_override is None
        and int(num_orientations) == NUM_ORIENTATIONS
    ):
        np.testing.assert_array_equal(
            orientation_indices, problem["initial_orientation_indices"]
        )
    if initial_orientation_indices_override is not None:
        orientation_indices = np.asarray(
            initial_orientation_indices_override, dtype=np.int32
        ).reshape(-1)
        expected_cells = int(np.prod(problem["config"].grid_shape))
        if orientation_indices.shape != (expected_cells,):
            raise ValueError("initial orientation override has the wrong cell count")
        if np.any(orientation_indices < 0) or np.any(
            orientation_indices >= int(num_orientations)
        ):
            raise ValueError("initial orientation override is outside the channel range")
    problem = dict(problem)
    problem["config"] = problem["config"]._replace(
        num_orientations=int(num_orientations)
    )
    problem["initial_orientation_indices"] = orientation_indices
    problem["initial_eta"] = initialization(
        orientation_indices, int(num_orientations)
    )
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
    if float(problem["config"].anisotropy_epsilon) != 0.0:
        raise RuntimeError("isotropic probe must keep config anisotropy at zero")
    if parameters.anisotropy_epsilon not in (None, 0.0):
        raise RuntimeError("isotropic probe must keep parameter anisotropy off")
    initialize, step = _make_control_stepper(
        problem["config"],
        sphere,
        1609.0,
        YANG_PHASE_BETA,
        zeta_parameters,
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = temperature_at_step(0, thermal)
    state = initialize(problem["initial_eta"], initial_temperature)
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    ever_liquid = jnp.zeros((state.eta.shape[0],), dtype=bool)

    @jax.jit
    def run_chunk(values, melted, step_start):
        def body(carry, offset):
            current_values, current_melted = carry
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            current_values = step(current_values, temperature, parameters)
            current_melted = current_melted | (
                jnp.reshape(temperature, (-1,))
                >= problem["config"].nucleation.liquidus_temperature
            )
            return (current_values, current_melted), None

        return jax.lax.scan(
            body,
            (values, melted),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    @jax.jit
    def reduced(values):
        phi = jnp.clip(jnp.sum(values.eta, axis=1), 0.0, 1.0)
        return (
            jnp.reshape(jnp.argmax(values.eta, axis=1), shape),
            jnp.reshape(phi >= SOLID_PHI_MIN, shape),
            jnp.reshape(values.zeta < 0.5, shape),
        )

    frame_steps = []
    dominant_frames = []
    solid_frames = []
    liquid_frames = []
    ever_liquid_frames = []
    frame_rows = []

    def capture_frame(completed):
        dominant, solid, liquid = jax.device_get(reduced(state))
        melted = np.asarray(jax.device_get(ever_liquid), dtype=bool).reshape(shape)
        morphology = front_metrics(solid, melted, spacing_zyx_um)
        frame_steps.append(int(completed))
        dominant_frames.append(np.asarray(dominant, dtype=np.uint8))
        solid_frames.append(np.asarray(solid, dtype=bool))
        liquid_frames.append(np.asarray(liquid, dtype=bool))
        ever_liquid_frames.append(melted)
        frame_rows.append({"step": int(completed), **morphology})
        print(
            json.dumps(
                {
                    "frame_step": int(completed),
                    "liquid_cells": int(np.count_nonzero(liquid)),
                    "track_solid_cells": morphology["track_solid_cell_count"],
                    "front_penetration_um": morphology[
                        "maximum_front_penetration_um"
                    ],
                }
            ),
            flush=True,
        )

    capture_frame(0)
    for step_start in range(0, N_STEPS, CHUNK):
        state, ever_liquid = run_chunk(
            state,
            ever_liquid,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        completed = step_start + CHUNK
        if completed % FRAME_STRIDE == 0 or completed == N_STEPS:
            capture_frame(completed)

    final_summary, grain_rows, final_columnar = columnar_grain_metrics(
        dominant_frames[-1],
        solid_frames[-1],
        ever_liquid_frames[-1],
        spacing_zyx_um,
    )
    np.savez_compressed(
        numpy_dir / "isotropic_columnar_baseline_frames.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        dominant=np.stack(dominant_frames),
        solid=np.stack(solid_frames),
        liquid=np.stack(liquid_frames),
        ever_liquid=np.stack(ever_liquid_frames),
        final_fusion_connected=final_columnar,
    )
    _write_csv(reports_dir / "frame_metrics.csv", frame_rows)
    _write_csv(reports_dir / "final_grain_metrics.csv", grain_rows)
    report = {
        "task": "no-nucleation isotropic AC columnar baseline",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": True,
        "case": case,
        "requested_initial_grains": int(n_grains),
        "num_orientations": int(num_orientations),
        "initial_condition": initial_condition_label,
        "initial_condition_metadata": initial_condition_metadata or {},
        "initial_orientation_component_count": int(
            sum(
                ndimage.label(
                    dominant_frames[0] == orientation,
                    structure=SIX_CONNECTED,
                )[1]
                for orientation in np.unique(dominant_frames[0])
            )
        ),
        "frame_stride": FRAME_STRIDE,
        "frame_count": len(frame_steps),
        "fixed_yang2021_coefficients": coefficients,
        "gates": {
            "minimum_fusion_connected_fraction": 0.95,
            "minimum_front_penetration_um": MIN_PENETRATION_UM,
            "minimum_long_columnar_grain_count": 3,
            "minimum_long_columnar_volume_fraction": (
                MIN_LONG_COLUMNAR_VOLUME_FRACTION
            ),
            "minimum_aspect_ratio": MIN_ASPECT_RATIO,
        },
        "final_morphology": final_summary,
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    report_path = reports_dir / "isotropic_columnar_baseline_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--n-grains", type=int, required=True)
    parser.add_argument(
        "--num-orientations", type=int, default=NUM_ORIENTATIONS
    )
    parser.add_argument("--regenerate-mesh", action="store_true")
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.case,
        arguments.n_grains,
        arguments.num_orientations,
        regenerate_mesh=arguments.regenerate_mesh,
    )


if __name__ == "__main__":
    main()
