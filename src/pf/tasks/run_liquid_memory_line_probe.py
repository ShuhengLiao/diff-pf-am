"""Audit ghost regrowth versus epitaxial regrowth on one actual Case-0 line."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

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
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.tasks.run_independent_cet_probes import CHUNK, N_STEPS
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    SHARED_SITES,
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang_survival_existence_probes import YANG_PHASE_BETA


LINE_TRANSVERSE_CELLS = 3
FRAME_STRIDE = 100
ETA_RECOVERY_MIN = 0.95
ORPHAN_FRACTION_MAX = 0.05
FRONT_LAG_P95_MAX_UM = 4.0
FRONT_ADVANCE_MIN_UM = 30.0


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _line_temperature(temperature, full_shape, y_index, x_index):
    field = jnp.reshape(temperature, full_shape)
    line = field[:, int(y_index), int(x_index)]
    return jnp.broadcast_to(
        line[:, None, None],
        (full_shape[0], LINE_TRANSVERSE_CELLS, LINE_TRANSVERSE_CELLS),
    ).reshape(-1)


def _front_metrics(
    eta,
    zeta,
    fully_liquid,
    owner,
    orphan_ever,
    line_shape,
    spacing_um,
):
    eta = np.asarray(eta)
    center = (slice(None), 1, 1)
    zeta = np.asarray(zeta).reshape(line_shape)[center]
    fully_liquid = np.asarray(fully_liquid, dtype=bool).reshape(line_shape)[center]
    owner = np.asarray(owner).reshape(line_shape)[center]
    orphan_ever = np.asarray(orphan_ever, dtype=bool).reshape(line_shape)[center]
    q = np.sum(eta**2, axis=1).reshape(line_shape)[center]
    eta_solid = q >= GRAIN_Q_MIN
    zeta_solid = zeta >= 0.5
    target = fully_liquid & zeta_solid
    fully_liquid_count = int(np.count_nonzero(fully_liquid))
    target_count = int(np.count_nonzero(target))
    recovered = target & eta_solid
    recovered_count = int(np.count_nonzero(recovered))
    owned = recovered & (owner > 0)
    orphan = recovered & orphan_ever

    if np.any(eta_solid):
        distance_to_eta = ndimage.distance_transform_edt(
            ~eta_solid, sampling=float(spacing_um)
        )
        lag_p95 = (
            float(np.percentile(distance_to_eta[target], 95.0))
            if target_count
            else 0.0
        )
    else:
        lag_p95 = float("inf") if target_count else 0.0

    source = eta_solid & ~fully_liquid
    if np.any(source) and np.any(owned):
        distance_from_source = ndimage.distance_transform_edt(
            ~source, sampling=float(spacing_um)
        )
        advance = float(np.max(distance_from_source[owned]))
    else:
        advance = 0.0
    return {
        "fully_liquid_cell_count": fully_liquid_count,
        "fully_liquid_final_zeta_solid_cell_count": target_count,
        "eta_recovered_cell_count": recovered_count,
        "eta_recovery_fraction": float(recovered_count / max(target_count, 1)),
        "owned_recovered_fraction": float(
            np.count_nonzero(owned) / max(recovered_count, 1)
        ),
        "orphan_recovered_fraction": float(
            np.count_nonzero(orphan) / max(recovered_count, 1)
        ),
        "eta_zeta_front_lag_p95_um": lag_p95,
        "maximum_owned_front_advance_um": advance,
    }


def run(
    out_dir,
    n_steps=N_STEPS,
    frame_stride=FRAME_STRIDE,
    zeta_feedback_gamma=1.0,
    dynamic_zeta=True,
):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    logs_dir = out_dir / "logs"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=int(n_steps),
        chunk=min(CHUNK, int(n_steps)),
        bank_seed=0,
        proposal_density_m3=0.0,
        sphere_config=sphere,
        case="full1",
        n_grains=64000,
    )
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
    original_feedback_gamma = float(zeta_parameters.gamma_p)
    zeta_parameters = zeta_parameters._replace(
        gamma_p=float(zeta_feedback_gamma)
    )
    full_shape = tuple(int(value) for value in problem["config"].grid_shape)
    medium = next(
        site for site in SHARED_SITES if site["clearance_class"] == "median"
    )
    _, y_index, x_index = medium["coordinate_zyx"]
    line_shape = (
        full_shape[0],
        LINE_TRANSVERSE_CELLS,
        LINE_TRANSVERSE_CELLS,
    )
    model = problem["config"]._replace(
        grid_shape=line_shape,
        num_orientations=1,
        anisotropy_epsilon=0.0,
    )
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=bool(dynamic_zeta),
        phase_beta=YANG_PHASE_BETA,
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = _line_temperature(
        temperature_at_step(0, thermal), full_shape, y_index, x_index
    )
    cells = int(np.prod(line_shape))
    eta_a = jnp.ones((cells, 1), dtype=jnp.float32)
    eta_b = eta_a
    zeta_a = algebraic_phase(
        initial_temperature, 1609.0, beta=YANG_PHASE_BETA
    ).astype(eta_a.dtype)
    zeta_b = zeta_a
    previous_temperature = initial_temperature.astype(eta_a.dtype)
    false = jnp.zeros((cells,), dtype=bool)
    above_a = false
    above_b = false
    fully_a = false
    fully_b = false
    owner = jnp.ones((cells,), dtype=jnp.int32)
    owner_orientation = jnp.array([-1, 0], dtype=jnp.int32)
    previous_solid_b = jnp.ones((cells,), dtype=bool)
    orphan_ever = false
    epitaxial_ever = false

    @jax.jit
    def advance(
        eta_current_a,
        zeta_current_a,
        eta_current_b,
        zeta_current_b,
        previous,
        above_current_a,
        fully_current_a,
        above_current_b,
        fully_current_b,
        owner_current,
        previous_solid,
        orphan_history,
        epitaxial_history,
        step_id,
    ):
        temperature = _line_temperature(
            temperature_at_step(step_id + 1, thermal),
            full_shape,
            y_index,
            x_index,
        ).astype(eta_current_a.dtype)
        eta_next_a, zeta_next_a = integrate(
            eta_current_a,
            zeta_current_a,
            previous,
            temperature,
            parameters,
            zeta_parameters,
        )
        eta_next_b, zeta_next_b = integrate(
            eta_current_b,
            zeta_current_b,
            previous,
            temperature,
            parameters,
            zeta_parameters,
        )
        above_next_a, fully_next_a = update_fully_liquid_history(
            zeta_next_a,
            temperature,
            above_current_a,
            fully_current_a,
            model.nucleation.liquidus_temperature,
        )
        above_next_b, fully_next_b = update_fully_liquid_history(
            zeta_next_b,
            temperature,
            above_current_b,
            fully_current_b,
            model.nucleation.liquidus_temperature,
        )
        eta_next_b, held_zero = erase_fully_liquid_orientation(
            eta_next_b, zeta_next_b, fully_next_b
        )
        q_next_b = jnp.sum(eta_next_b**2, axis=1)
        current_solid = q_next_b >= GRAIN_Q_MIN
        dominant = jnp.argmax(eta_next_b, axis=1).astype(jnp.int32)
        owner_next, epitaxial_birth, orphan_birth = propagate_epitaxial_owners(
            owner_current,
            owner_orientation,
            dominant,
            previous_solid,
            current_solid,
            held_zero,
            line_shape,
        )
        return (
            eta_next_a,
            zeta_next_a,
            eta_next_b,
            zeta_next_b,
            temperature,
            above_next_a,
            fully_next_a,
            above_next_b,
            fully_next_b,
            owner_next,
            current_solid,
            orphan_history | orphan_birth,
            epitaxial_history | epitaxial_birth,
        )

    frame_steps = []
    temperature_frames = []
    q_a_frames = []
    zeta_a_frames = []
    fully_a_frames = []
    q_b_frames = []
    zeta_b_frames = []
    fully_b_frames = []
    owner_frames = []
    orphan_frames = []
    frame_rows = []

    def centerline(values):
        array = np.asarray(jax.device_get(values))
        return array.reshape(line_shape)[..., 1, 1]

    def capture(step):
        q_a = jnp.sum(eta_a**2, axis=1)
        q_b = jnp.sum(eta_b**2, axis=1)
        frame_steps.append(int(step))
        temperature_frames.append(centerline(previous_temperature))
        q_a_frames.append(centerline(q_a))
        zeta_a_frames.append(centerline(zeta_a))
        fully_a_frames.append(centerline(fully_a))
        q_b_frames.append(centerline(q_b))
        zeta_b_frames.append(centerline(zeta_b))
        fully_b_frames.append(centerline(fully_b))
        owner_frames.append(centerline(owner))
        orphan_frames.append(centerline(orphan_ever))
        frame_rows.append(
            {
                "step": int(step),
                "time_us": float(step * model.dt * 1.0e6),
                "maximum_temperature_K": float(
                    np.max(np.asarray(jax.device_get(previous_temperature)))
                ),
                "current_fully_liquid_cells": int(
                    np.count_nonzero(np.asarray(jax.device_get(fully_b)))
                ),
                "current_erased_eta_solid_cells": int(
                    np.count_nonzero(np.asarray(jax.device_get(q_b)) >= GRAIN_Q_MIN)
                ),
                "current_owned_cells": int(
                    np.count_nonzero(np.asarray(jax.device_get(owner)) > 0)
                ),
            }
        )

    capture(0)
    for step in range(int(n_steps)):
        (
            eta_a,
            zeta_a,
            eta_b,
            zeta_b,
            previous_temperature,
            above_a,
            fully_a,
            above_b,
            fully_b,
            owner,
            previous_solid_b,
            orphan_ever,
            epitaxial_ever,
        ) = advance(
            eta_a,
            zeta_a,
            eta_b,
            zeta_b,
            previous_temperature,
            above_a,
            fully_a,
            above_b,
            fully_b,
            owner,
            previous_solid_b,
            orphan_ever,
            epitaxial_ever,
            jnp.asarray(step, dtype=jnp.int32),
        )
        completed = step + 1
        if completed % int(frame_stride) == 0 or completed == int(n_steps):
            capture(completed)

    host = jax.device_get(
        (
            eta_a,
            zeta_a,
            fully_a,
            eta_b,
            zeta_b,
            fully_b,
            owner,
            orphan_ever,
        )
    )
    spacing_um = 1000.0 * float(model.spacing[2])
    zeros = np.zeros((cells,), dtype=bool)
    current_metrics = _front_metrics(
        host[0],
        host[1],
        host[2],
        np.ones((cells,), dtype=np.int32),
        zeros,
        line_shape,
        spacing_um,
    )
    erased_metrics = _front_metrics(
        host[3], host[4], host[5], host[6], host[7], line_shape, spacing_um
    )
    finite = bool(
        all(np.all(np.isfinite(np.asarray(value))) for value in host[:6])
    )
    current_q_history = np.stack(q_a_frames)
    current_zeta_history = np.stack(zeta_a_frames)
    erased_q_history = np.stack(q_b_frames)
    erased_zeta_history = np.stack(zeta_b_frames)
    observed_extrema = {
        "maximum_temperature_K": float(np.max(np.stack(temperature_frames))),
        "current_historical_minimum_q": float(np.min(current_q_history)),
        "current_historical_minimum_zeta": float(
            np.min(current_zeta_history)
        ),
        "erased_historical_minimum_q": float(np.min(erased_q_history)),
        "erased_historical_minimum_zeta": float(
            np.min(erased_zeta_history)
        ),
        "final_current_erased_eta_max_abs_difference": float(
            np.max(np.abs(np.asarray(host[0]) - np.asarray(host[3])))
        ),
        "historical_current_erased_q_max_abs_difference": float(
            np.max(np.abs(current_q_history - erased_q_history))
        ),
    }
    gates = {
        "finite": finite,
        "full_liquid_history_present": bool(
            erased_metrics["fully_liquid_cell_count"] > 0
        ),
        "eta_recovery": bool(
            erased_metrics["eta_recovery_fraction"] >= ETA_RECOVERY_MIN
        ),
        "orphan_fraction": bool(
            erased_metrics["orphan_recovered_fraction"] <= ORPHAN_FRACTION_MAX
        ),
        "front_lag": bool(
            erased_metrics["eta_zeta_front_lag_p95_um"]
            <= FRONT_LAG_P95_MAX_UM
        ),
        "front_advance": bool(
            erased_metrics["maximum_owned_front_advance_um"]
            >= FRONT_ADVANCE_MIN_UM
        ),
    }
    report = {
        "task": "actual-thermal-line liquid-memory and epitaxial-front probe",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_epsilon": 0.0,
        "dynamic_zeta": bool(dynamic_zeta),
        "zeta_feedback_gamma": float(zeta_feedback_gamma),
        "structural_ablation": (
            "temperature-only algebraic zeta"
            if not dynamic_zeta
            else "none"
            if float(zeta_feedback_gamma) == original_feedback_gamma
            else "eta-to-zeta feedback removed while zeta-to-eta penalty remains"
        ),
        "line_source": {
            "site_class": "median",
            "site_coordinate_zyx": medium["coordinate_zyx"],
            "line_yx": [int(y_index), int(x_index)],
            "line_grid_shape": list(line_shape),
        },
        "n_steps": int(n_steps),
        "frame_stride": int(frame_stride),
        "fixed_yang2021_coefficients": coefficients,
        "thresholds": {
            "fully_liquid_zeta_max": 0.05,
            "solid_release_zeta_min": 0.5,
            "grain_q_min": GRAIN_Q_MIN,
            "minimum_eta_recovery_fraction": ETA_RECOVERY_MIN,
            "maximum_orphan_fraction": ORPHAN_FRACTION_MAX,
            "maximum_front_lag_p95_um": FRONT_LAG_P95_MAX_UM,
            "minimum_front_advance_um": FRONT_ADVANCE_MIN_UM,
        },
        "current_continuous_eta": current_metrics,
        "fully_liquid_eta_erased": erased_metrics,
        "observed_extrema": observed_extrema,
        "gates": gates,
        "pass": bool(all(gates.values())),
        "stop_stage": (
            None
            if all(gates.values())
            else "full_liquid_precondition"
            if not gates["full_liquid_history_present"]
            else "epitaxial_front"
        ),
        "interpretation": (
            "The dynamic zeta state never reached the strict fully-liquid "
            "threshold, so the eta-erasure branch never activated."
            if not gates["full_liquid_history_present"]
            else "The strict fully-liquid history was reached; evaluate the "
            "remaining eta-recovery and front gates."
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    np.savez_compressed(
        numpy_dir / "liquid_memory_line_frames.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        temperature_K=np.stack(temperature_frames).astype(np.float32),
        current_q=np.stack(q_a_frames).astype(np.float32),
        current_zeta=np.stack(zeta_a_frames).astype(np.float32),
        current_fully_liquid=np.stack(fully_a_frames),
        erased_q=np.stack(q_b_frames).astype(np.float32),
        erased_zeta=np.stack(zeta_b_frames).astype(np.float32),
        erased_fully_liquid=np.stack(fully_b_frames),
        erased_owner=np.stack(owner_frames).astype(np.int32),
        erased_orphan_ever=np.stack(orphan_frames),
    )
    _write_csv(reports_dir / "liquid_memory_line_frames.csv", frame_rows)
    report_path = reports_dir / "liquid_memory_line_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--frame-stride", type=int, default=FRAME_STRIDE)
    parser.add_argument("--zeta-feedback-gamma", type=float, default=1.0)
    arguments = parser.parse_args()
    if arguments.zeta_feedback_gamma not in (0.0, 1.0):
        raise ValueError("zeta feedback probe only accepts gamma 0 or 1")
    run(
        arguments.out_dir,
        arguments.n_steps,
        arguments.frame_stride,
        arguments.zeta_feedback_gamma,
    )


if __name__ == "__main__":
    main()
