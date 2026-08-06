"""Run one clean 3D algebraic-zeta columnar baseline without nucleation."""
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
from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.independent_zeta.liquid_memory import (
    GRAIN_Q_MIN,
    erase_fully_liquid_orientation,
    propagate_epitaxial_owners,
    update_fully_liquid_history,
)
from src.pf.independent_zeta.model import (
    IndependentZetaState,
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.independent_zeta.columnar_front import (
    owner_columnar_morphology_metrics,
)
from src.pf.tasks.run_independent_cet_probes import CHUNK, N_STEPS
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import YANG_LG_UM
FRAME_STRIDE = 250
KINETIC_SCALE = 4.0
RELEASE_ZETA_MIN = 0.5
PHASE_BETA = 100.0
CLEAR_DOMINANT_SHARE_MIN = 0.9


def _front_lag_metrics(thermal_solid, eta_solid, track, spacing_zyx_um):
    """Measure the ordered-grain front lag behind the algebraic solid front."""
    thermal_solid = np.asarray(thermal_solid, dtype=bool)
    eta_solid = np.asarray(eta_solid, dtype=bool)
    track = np.asarray(track, dtype=bool)
    lagging = track & thermal_solid & ~eta_solid
    target = track & thermal_solid
    lag_count = int(np.count_nonzero(lagging))
    if lag_count and np.any(eta_solid):
        distance = ndimage.distance_transform_edt(
            ~eta_solid, sampling=tuple(float(value) for value in spacing_zyx_um)
        )
        lag_p95 = float(np.percentile(distance[lagging], 95.0))
        lag_max = float(np.max(distance[lagging]))
    else:
        lag_p95 = 0.0
        lag_max = 0.0
    return {
        "thermal_solidified_track_cells": int(np.count_nonzero(target)),
        "eta_lagging_cell_count": lag_count,
        "eta_lagging_fraction": float(
            lag_count / max(np.count_nonzero(target), 1)
        ),
        "eta_front_lag_p95_um": lag_p95,
        "eta_front_lag_max_um": lag_max,
    }


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    out_dir,
    n_steps=N_STEPS,
    frame_stride=FRAME_STRIDE,
    grid_size=100,
    mesh_case="full1",
    regenerate_mesh=False,
    ac_substeps=4,
    n_grains=64000,
    grain_interface_width_um=YANG_LG_UM,
    kinetic_scale=KINETIC_SCALE,
    phase_beta=PHASE_BETA,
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

    sphere = _radius12_sphere()._replace(ac_substeps=int(ac_substeps))
    problem = build_compact_sphere_case0_problem(
        n_steps=int(n_steps),
        chunk=min(CHUNK, int(n_steps)),
        bank_seed=0,
        proposal_density_m3=0.0,
        sphere_config=sphere,
        case=str(mesh_case),
        n_grains=int(n_grains),
        nx=int(grid_size),
        ny=int(grid_size),
        nz=int(grid_size),
        regenerate_mesh=bool(regenerate_mesh),
    )
    problem = dict(problem)
    problem, parameters, zeta_parameters, coefficients = _exact_problem(
        problem, grain_width_um=float(grain_interface_width_um)
    )
    parameters = parameters._replace(kinetic_scale=float(kinetic_scale))
    model = problem["config"]._replace(anisotropy_epsilon=0.0)
    problem["config"] = model
    if parameters.anisotropy_epsilon not in (None, 0.0):
        raise RuntimeError("clean columnar baseline must remain isotropic")
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=False,
        phase_beta=float(phase_beta),
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = temperature_at_step(0, thermal)
    temperature_flat = jnp.reshape(initial_temperature, (-1,))
    state = IndependentZetaState(
        eta=problem["initial_eta"],
        zeta=algebraic_phase(
            temperature_flat, 1609.0, beta=float(phase_beta)
        ).astype(problem["initial_eta"].dtype),
        temperature_prev=temperature_flat,
    )
    shape = tuple(int(value) for value in model.grid_shape)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in model.spacing[::-1]
    )
    cells = int(np.prod(shape))
    mesh_path = Path("data/neper") / str(mesh_case) / "raster.tesr"
    grid, grain_ids = parse_tesr(mesh_path)
    if tuple(reversed(grid)) != shape or grain_ids.shape != (cells,):
        raise RuntimeError("original Neper owner field does not match Case-0 grid")
    initial_orientation_indices = np.asarray(
        problem["initial_orientation_indices"], dtype=np.int32
    )
    max_owner_id = int(np.max(grain_ids))
    present_owner_ids = np.unique(grain_ids)
    owner_orientation_host = np.full((max_owner_id + 1,), -1, dtype=np.int32)
    owner_orientation_host[grain_ids] = initial_orientation_indices
    if not np.array_equal(
        owner_orientation_host[grain_ids], initial_orientation_indices
    ):
        raise RuntimeError("original Neper grain orientations are not unique per owner")
    owner = jnp.asarray(grain_ids, dtype=jnp.int32)
    owner_orientation = jnp.asarray(owner_orientation_host, dtype=jnp.int32)
    metadata = {
        "construction": "original seed-0 random Neper polycrystal",
        "requested_grain_count": int(n_grains),
        "grain_count": int(present_owner_ids.size),
        "maximum_owner_id": max_owner_id,
        "orientation_channels": int(model.num_orientations),
        "mesh": str(mesh_path),
        "grid_size": int(grid_size),
        "cell_size_um": float(spacing_zyx_um[0]),
    }
    false = jnp.zeros((cells,), dtype=bool)
    ever_above_liquidus = false
    ever_fully_liquid = false
    previous_solid = jnp.ones((cells,), dtype=bool)
    orphan_ever = false
    initial_q = jnp.sum(state.eta**2, axis=1)
    minimum_q_before_liquid_erase = initial_q
    minimum_q_after_liquid_erase = initial_q
    minimum_zeta = state.zeta

    @jax.jit
    def run_chunk(
        values,
        above,
        fully_liquid,
        owner_value,
        previous_solid_value,
        orphan_history,
        minimum_q_raw_value,
        minimum_q_erased_value,
        minimum_zeta_value,
        step_start,
        count,
    ):
        def body(carry, offset):
            (
                current,
                above_value,
                fully_liquid_value,
                current_owner,
                solid_previous,
                orphan_value,
                minimum_q_raw,
                minimum_q_erased,
                minimum_phase,
            ) = carry
            current_temperature = temperature_at_step(
                step_start + offset + 1, thermal
            )
            eta, zeta = integrate(
                current.eta,
                current.zeta,
                current.temperature_prev,
                current_temperature,
                parameters,
                zeta_parameters,
            )
            temperature = jnp.reshape(current_temperature, (-1,))
            above_next, fully_liquid_next = update_fully_liquid_history(
                zeta,
                temperature,
                above_value,
                fully_liquid_value,
                model.nucleation.liquidus_temperature,
            )
            q_before_erase = jnp.sum(eta**2, axis=1)
            eta, held_zero = erase_fully_liquid_orientation(
                eta,
                zeta,
                fully_liquid_next,
                release_zeta_min=RELEASE_ZETA_MIN,
            )
            q = jnp.sum(eta**2, axis=1)
            solid_current = q >= GRAIN_Q_MIN
            dominant = jnp.argmax(eta, axis=1).astype(jnp.int32)
            owner_next, _, orphan_birth = propagate_epitaxial_owners(
                current_owner,
                owner_orientation,
                dominant,
                solid_previous,
                solid_current,
                held_zero,
                shape,
            )
            return (
                IndependentZetaState(
                    eta=eta,
                    zeta=zeta,
                    temperature_prev=temperature,
                ),
                above_next,
                fully_liquid_next,
                owner_next,
                solid_current,
                orphan_value | orphan_birth,
                jnp.minimum(minimum_q_raw, q_before_erase),
                jnp.minimum(minimum_q_erased, q),
                jnp.minimum(minimum_phase, zeta),
            ), None

        offsets = jnp.arange(CHUNK, dtype=jnp.int32)
        return jax.lax.scan(
            lambda carry, offset: jax.lax.cond(
                offset < count,
                lambda value: body(value, offset),
                lambda value: (value, None),
                carry,
            ),
            (
                values,
                above,
                fully_liquid,
                owner_value,
                previous_solid_value,
                orphan_history,
                minimum_q_raw_value,
                minimum_q_erased_value,
                minimum_zeta_value,
            ),
            offsets,
        )[0]

    frame_steps = []
    dominant_frames = []
    owner_frames = []
    solid_frames = []
    fully_liquid_frames = []
    zeta_liquid_frames = []
    frame_rows = []

    def capture(completed):
        eta, zeta, fully, owner_host, orphan = jax.device_get(
            (state.eta, state.zeta, ever_fully_liquid, owner, orphan_ever)
        )
        q = np.sum(np.asarray(eta) ** 2, axis=1).reshape(shape)
        dominant = np.argmax(np.asarray(eta), axis=1).reshape(shape)
        solid = q >= GRAIN_Q_MIN
        fully = np.asarray(fully, dtype=bool).reshape(shape)
        owner_field = np.asarray(owner_host, dtype=np.int32).reshape(shape)
        orphan_field = np.asarray(orphan, dtype=bool).reshape(shape)
        target = fully & (np.asarray(zeta).reshape(shape) >= 0.5)
        recovered = target & solid
        lag = _front_lag_metrics(
            np.asarray(zeta).reshape(shape) >= 0.5,
            solid,
            fully,
            spacing_zyx_um,
        )
        frame_steps.append(int(completed))
        dominant_frames.append(dominant.astype(np.uint8))
        owner_frames.append(owner_field.astype(np.uint16))
        solid_frames.append(solid)
        fully_liquid_frames.append(fully)
        zeta_liquid_frames.append(np.asarray(zeta).reshape(shape) < 0.5)
        frame_rows.append(
            {
                "step": int(completed),
                "time_us": float(completed * model.dt * 1.0e6),
                "fully_liquid_cells": int(np.count_nonzero(fully)),
                "eta_recovered_cells": int(np.count_nonzero(recovered)),
                "eta_recovery_fraction": float(
                    np.count_nonzero(recovered) / max(np.count_nonzero(target), 1)
                ),
                "owned_recovered_fraction": float(
                    np.count_nonzero(recovered & (owner_field > 0))
                    / max(np.count_nonzero(recovered), 1)
                ),
                "orphan_recovered_fraction": float(
                    np.count_nonzero(recovered & orphan_field)
                    / max(np.count_nonzero(recovered), 1)
                ),
                **lag,
            }
        )
        print(json.dumps(frame_rows[-1]), flush=True)

    capture(0)
    for step_start in range(0, int(n_steps), CHUNK):
        count = min(CHUNK, int(n_steps) - step_start)
        (
            state,
            ever_above_liquidus,
            ever_fully_liquid,
            owner,
            previous_solid,
            orphan_ever,
            minimum_q_before_liquid_erase,
            minimum_q_after_liquid_erase,
            minimum_zeta,
        ) = run_chunk(
            state,
            ever_above_liquidus,
            ever_fully_liquid,
            owner,
            previous_solid,
            orphan_ever,
            minimum_q_before_liquid_erase,
            minimum_q_after_liquid_erase,
            minimum_zeta,
            jnp.asarray(step_start, dtype=jnp.int32),
            jnp.asarray(count, dtype=jnp.int32),
        )
        completed = step_start + count
        if completed % int(frame_stride) == 0 or completed == int(n_steps):
            capture(completed)

    (
        eta,
        zeta,
        fully,
        owner_host,
        orphan,
        minimum_q_raw,
        minimum_q_erased,
        minimum_phase,
    ) = jax.device_get(
        (
            state.eta,
            state.zeta,
            ever_fully_liquid,
            owner,
            orphan_ever,
            minimum_q_before_liquid_erase,
            minimum_q_after_liquid_erase,
            minimum_zeta,
        )
    )
    q = np.sum(np.asarray(eta) ** 2, axis=1).reshape(shape)
    phi = np.clip(np.sum(np.asarray(eta), axis=1), 0.0, 1.0).reshape(shape)
    solid = q >= GRAIN_Q_MIN
    fully = np.asarray(fully, dtype=bool).reshape(shape)
    owner_field = np.asarray(owner_host, dtype=np.int32).reshape(shape)
    orphan_field = np.asarray(orphan, dtype=bool).reshape(shape)
    morphology, grain_rows, columnar_mask = owner_columnar_morphology_metrics(
        owner_field,
        solid,
        fully,
        spacing_zyx_um,
    )
    target = fully & (np.asarray(zeta).reshape(shape) >= 0.5)
    recovered = target & solid
    eta_squared = np.asarray(eta) ** 2
    dominant_share = np.max(eta_squared, axis=1) / np.maximum(
        np.sum(eta_squared, axis=1), 1.0e-12
    )
    dominant_share = dominant_share.reshape(shape)
    minimum_q_raw = np.asarray(minimum_q_raw).reshape(shape)
    minimum_q_erased = np.asarray(minimum_q_erased).reshape(shape)
    minimum_phase = np.asarray(minimum_phase).reshape(shape)
    core = fully & (minimum_phase <= 1.0e-3)
    lag = _front_lag_metrics(
        np.asarray(zeta).reshape(shape) >= 0.5,
        solid,
        fully,
        spacing_zyx_um,
    )
    final_history = {
        "fully_liquid_cell_count": int(np.count_nonzero(fully)),
        "eta_recovered_cell_count": int(np.count_nonzero(recovered)),
        "eta_recovery_fraction": float(
            np.count_nonzero(recovered) / max(np.count_nonzero(target), 1)
        ),
        "fully_ordered_phi_ge_0p99_fraction": float(
            np.count_nonzero(fully & (phi >= 0.99))
            / max(np.count_nonzero(fully), 1)
        ),
        "clear_single_orientation_fraction": float(
            np.count_nonzero(recovered & (dominant_share >= CLEAR_DOMINANT_SHARE_MIN))
            / max(np.count_nonzero(recovered), 1)
        ),
        "owned_recovered_fraction": float(
            np.count_nonzero(recovered & (owner_field > 0))
            / max(np.count_nonzero(recovered), 1)
        ),
        "orphan_recovered_fraction": float(
            np.count_nonzero(recovered & orphan_field)
            / max(np.count_nonzero(recovered), 1)
        ),
        "final_zeta_liquid_cell_count": int(
            np.count_nonzero(np.asarray(zeta) < 0.5)
        ),
        "strict_melt_core_cell_count": int(np.count_nonzero(core)),
        "strict_melt_core_fraction_of_fully_liquid": float(
            np.count_nonzero(core) / max(np.count_nonzero(fully), 1)
        ),
        "core_q_le_0p1_before_liquid_erase_fraction": float(
            np.count_nonzero(core & (minimum_q_raw <= 0.1))
            / max(np.count_nonzero(core), 1)
        ),
        "core_q_le_1e_3_before_liquid_erase_fraction": float(
            np.count_nonzero(core & (minimum_q_raw <= 1.0e-3))
            / max(np.count_nonzero(core), 1)
        ),
        "core_q_le_1e_8_after_liquid_erase_fraction": float(
            np.count_nonzero(core & (minimum_q_erased <= 1.0e-8))
            / max(np.count_nonzero(core), 1)
        ),
        **lag,
    }
    report = {
        "task": "clean algebraic-zeta 3D columnar baseline",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": False,
        "temperature_only_zeta": {
            "center_temperature_K": 1609.0,
            "phase_beta": float(phase_beta),
        },
        "state_clipping": False,
        "fully_liquid_orientation_erase": True,
        "kinetic_scale": float(kinetic_scale),
        "eta_mobility_multiplier": float(kinetic_scale),
        "ac_substeps": int(ac_substeps),
        "release_zeta_min": RELEASE_ZETA_MIN,
        "initial_condition": "original_random_neper_polycrystal",
        "initial_condition_metadata": metadata,
        "fixed_yang2021_coefficients": coefficients,
        "grain_interface_width_um": float(grain_interface_width_um),
        "grain_interface_cells": float(
            grain_interface_width_um / spacing_zyx_um[0]
        ),
        "n_steps": int(n_steps),
        "frame_stride": int(frame_stride),
        "final_history": final_history,
        "final_owner_morphology": morphology,
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    np.savez_compressed(
        numpy_dir / "clean_algebraic_columnar_frames.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        dominant=np.stack(dominant_frames),
        owner=np.stack(owner_frames),
        solid=np.stack(solid_frames),
        fully_liquid=np.stack(fully_liquid_frames),
        zeta_liquid=np.stack(zeta_liquid_frames),
        final_columnar=columnar_mask,
        minimum_q_before_liquid_erase=minimum_q_raw,
        minimum_q_after_liquid_erase=minimum_q_erased,
        minimum_zeta=minimum_phase,
        final_dominant_share=dominant_share,
        final_owner=owner_field,
        final_solid=solid,
    )
    _write_csv(reports_dir / "frame_metrics.csv", frame_rows)
    _write_csv(reports_dir / "final_owner_grain_metrics.csv", grain_rows)
    report_path = reports_dir / "clean_algebraic_columnar_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--mesh-case", default="full1")
    parser.add_argument("--regenerate-mesh", action="store_true")
    parser.add_argument("--ac-substeps", type=int, default=8)
    parser.add_argument("--n-grains", type=int, default=64000)
    parser.add_argument(
        "--grain-interface-width-um", type=float, default=YANG_LG_UM
    )
    parser.add_argument("--kinetic-scale", type=float, default=KINETIC_SCALE)
    parser.add_argument("--phase-beta", type=float, default=PHASE_BETA)
    arguments = parser.parse_args()
    run(
        arguments.out_dir,
        arguments.n_steps,
        arguments.frame_stride,
        grid_size=arguments.grid_size,
        mesh_case=arguments.mesh_case,
        regenerate_mesh=arguments.regenerate_mesh,
        ac_substeps=arguments.ac_substeps,
        n_grains=arguments.n_grains,
        grain_interface_width_um=arguments.grain_interface_width_um,
        kinetic_scale=arguments.kinetic_scale,
        phase_beta=arguments.phase_beta,
    )


if __name__ == "__main__":
    main()
