"""Run an isolated three-dimensional bidirectional-zeta epitaxy smoke test.

The physical coefficients are frozen to the candidate selected by the
zero-dimensional energy gate and one-dimensional moving-front gate.  Only
the explicit integration resolution changes from four to eight Allen-Cahn
substeps.  The default solver is not modified or called by this task.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import (
    GaussianMaterialConfig,
    GaussianModelConfig,
    GaussianNucleationConfig,
)
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    algebraic_phase,
    make_independent_zeta_integrator,
    stable_lp_upper_bound,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    YANG_LP_UM,
    yang2021_coefficients,
)


GRID_SHAPE = (24, 24, 48)
NUM_ORIENTATIONS = 4
SPACING_MM = 0.002
DT_SECONDS = 2.0e-7
AC_SUBSTEPS = 8
CENTER_TEMPERATURE_K = 1609.0
HOT_TEMPERATURE_K = 2000.0
COLD_TEMPERATURE_K = 1400.0
THERMAL_SLOPE_K_PER_UM = 50.0
PULLING_SPEED_UM_PER_US = 0.2
INITIAL_FRONT_UM = 70.0
FINAL_FRONT_UM = 30.0
PREHOLD_STEPS = 250
MOVE_STEPS = int(
    round(
        (INITIAL_FRONT_UM - FINAL_FRONT_UM)
        / PULLING_SPEED_UM_PER_US
        / (DT_SECONDS * 1.0e6)
    )
)
POSTHOLD_STEPS = 500
TOTAL_STEPS = PREHOLD_STEPS + MOVE_STEPS + POSTHOLD_STEPS
FRAME_STRIDE = 25

MP_OVER_MG = 0.55
PHASE_BETA = 100.0
ETA_MOBILITY_MULTIPLIER = 4.0
L_P = 1_986_330_186.011546
GAMMA_PHASE_GRAIN = 1.0
STRICT_LIQUID_ZETA_MAX = 0.05
STRICT_LIQUID_Q_MAX = 0.1
SOLID_ZETA_MIN = 0.95
GRAIN_Q_MIN = 0.5


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mother_orientation_ids(shape=GRID_SHAPE):
    nz, ny, nx = (int(value) for value in shape)
    z = np.arange(nz)[:, None]
    y = np.arange(ny)[None, :]
    ids_yz = (z >= nz // 2).astype(np.int32) * 2 + (y >= ny // 2).astype(
        np.int32
    )
    return np.broadcast_to(ids_yz[:, :, None], (nz, ny, nx)).copy()


def core_cross_section_mask(shape=GRID_SHAPE):
    nz, ny, _ = (int(value) for value in shape)
    z = np.arange(nz)[:, None]
    y = np.arange(ny)[None, :]
    # Keep only points at least one 9.6 um diffuse-boundary width away
    # from the two central grain boundaries.
    core_distance_cells = np.ceil(YANG_LP_UM / (SPACING_MM * 1000.0)) + 1.0
    away_z = np.abs(z - (nz - 1) / 2.0) >= core_distance_cells
    away_y = np.abs(y - (ny - 1) / 2.0) >= core_distance_cells
    return away_z & away_y


def right_connected_fronts(mask):
    mask = np.asarray(mask, dtype=bool)
    connected = np.logical_and.accumulate(mask[..., ::-1], axis=-1)[..., ::-1]
    has_connection = np.any(connected, axis=-1)
    fronts = np.argmax(connected, axis=-1)
    return np.where(has_connection, fronts, mask.shape[-1]).astype(np.int32)


def _model():
    coefficients = yang2021_coefficients()
    return GaussianModelConfig(
        grid_shape=GRID_SHAPE,
        spacing=(SPACING_MM, SPACING_MM, SPACING_MM),
        dt=DT_SECONDS,
        num_orientations=NUM_ORIENTATIONS,
        material=GaussianMaterialConfig(
            L0=(
                coefficients["L0_mm3_per_J_s"]
                * ETA_MOBILITY_MULTIPLIER
            ),
            Qg=coefficients["Qg_J_per_mol"],
            gas_const=coefficients["gas_const_J_per_mol_K"],
            melting_temperature=1533.0,
        ),
        nucleation=GaussianNucleationConfig(),
        anisotropy_epsilon=0.0,
    )


def _parameters():
    coefficients = yang2021_coefficients()
    return CompactSphereParameters(
        m_g=coefficients["m_g"],
        kappa_g=coefficients["kappa_g"],
        kinetic_scale=1.0,
        mean_undercooling_K=12.0,
        std_undercooling_K=6.0,
        anisotropy_epsilon=0.0,
    )


def _zeta_parameters():
    coefficients = yang2021_coefficients()
    return IndependentZetaParameters(
        m_p=MP_OVER_MG * coefficients["m_g"],
        kappa_p=coefficients["kappa_p"],
        L_p=L_P,
        gamma_p=GAMMA_PHASE_GRAIN,
    )


def front_position_um(step_id):
    moving_step = jnp.clip(step_id - PREHOLD_STEPS, 0, MOVE_STEPS)
    distance_um = (
        moving_step.astype(jnp.float32)
        * DT_SECONDS
        * 1.0e6
        * PULLING_SPEED_UM_PER_US
    )
    return INITIAL_FRONT_UM - distance_um


def temperature_field(step_id):
    nz, ny, nx = GRID_SHAPE
    x_um = jnp.arange(nx, dtype=jnp.float32) * (SPACING_MM * 1000.0)
    front_um = front_position_um(step_id)
    line = CENTER_TEMPERATURE_K + THERMAL_SLOPE_K_PER_UM * (
        front_um - x_um
    )
    line = jnp.clip(line, COLD_TEMPERATURE_K, HOT_TEMPERATURE_K)
    return jnp.broadcast_to(line[None, None, :], (nz, ny, nx)).reshape((-1,))


def _initial_fields():
    nz, ny, nx = GRID_SHAPE
    temperature = temperature_field(jnp.asarray(0, dtype=jnp.int32))
    zeta = algebraic_phase(
        temperature, CENTER_TEMPERATURE_K, beta=PHASE_BETA
    ).astype(jnp.float32)
    ids = mother_orientation_ids()
    x_um = np.arange(nx) * SPACING_MM * 1000.0
    solid_x = x_um >= INITIAL_FRONT_UM
    eta = np.zeros((nz, ny, nx, NUM_ORIENTATIONS), dtype=np.float32)
    for orientation in range(NUM_ORIENTATIONS):
        eta[..., orientation] = (
            (ids == orientation) & solid_x[None, None, :]
        ).astype(np.float32)
    return jnp.asarray(eta.reshape((-1, NUM_ORIENTATIONS))), zeta, temperature


def stability_audit(model, parameters, zeta_parameters):
    coefficients = yang2021_coefficients()
    sphere = CompactSphereConfig(ac_substeps=AC_SUBSTEPS)
    zeta_upper = stable_lp_upper_bound(
        model,
        sphere,
        zeta_parameters.m_p,
        zeta_parameters.kappa_p,
        parameters.m_g,
        gamma_p=zeta_parameters.gamma_p,
    )
    hot_L_g_base = coefficients["L0_mm3_per_J_s"] * np.exp(
        -coefficients["Qg_J_per_mol"]
        / (coefficients["gas_const_J_per_mol_K"] * HOT_TEMPERATURE_K)
    )
    local_spectral_bound = 4.0 * coefficients["m_g"]
    gradient_spectral_bound = 12.0 * coefficients["kappa_g"] / SPACING_MM**2
    eta_multiplier_upper = 2.0 / (
        (DT_SECONDS / AC_SUBSTEPS)
        * hot_L_g_base
        * (local_spectral_bound + gradient_spectral_bound)
    )
    return {
        "L_p": float(zeta_parameters.L_p),
        "stable_L_p_upper_bound": float(zeta_upper),
        "L_p_fraction_of_upper_bound": float(zeta_parameters.L_p / zeta_upper),
        "eta_mobility_multiplier": ETA_MOBILITY_MULTIPLIER,
        "eta_multiplier_absolute_upper_at_2000K": float(eta_multiplier_upper),
        "eta_multiplier_fraction_of_upper": float(
            ETA_MOBILITY_MULTIPLIER / eta_multiplier_upper
        ),
        "clipping": False,
    }


def simulate():
    model = _model()
    parameters = _parameters()
    zeta_parameters = _zeta_parameters()
    integrate = make_independent_zeta_integrator(
        model,
        CompactSphereConfig(ac_substeps=AC_SUBSTEPS),
        CENTER_TEMPERATURE_K,
        dynamic=True,
        phase_beta=PHASE_BETA,
    )
    eta_initial, zeta_initial, temperature_initial = _initial_fields()
    nz, ny, nx = GRID_SHAPE
    right_ids = mother_orientation_ids()[..., -1].reshape((-1,))
    right_one_hot = jax.nn.one_hot(
        jnp.asarray(right_ids), NUM_ORIENTATIONS, dtype=jnp.float32
    ).reshape((nz, ny, 1, NUM_ORIENTATIONS))

    def enforce_boundaries(eta, zeta):
        eta_grid = eta.reshape((nz, ny, nx, NUM_ORIENTATIONS))
        zeta_grid = zeta.reshape((nz, ny, nx))
        eta_grid = eta_grid.at[..., :2, :].set(0.0)
        zeta_grid = zeta_grid.at[..., :2].set(0.0)
        eta_grid = eta_grid.at[..., -2:, :].set(
            jnp.broadcast_to(right_one_hot, (nz, ny, 2, NUM_ORIENTATIONS))
        )
        zeta_grid = zeta_grid.at[..., -2:].set(1.0)
        return eta_grid.reshape(eta.shape), zeta_grid.reshape(zeta.shape)

    @jax.jit
    def run_scan():
        def one_step(carry, step_id):
            eta_value, zeta_value, previous = carry
            temperature = temperature_field(step_id + 1)
            eta_next, zeta_next = integrate(
                eta_value,
                zeta_value,
                previous,
                temperature,
                parameters,
                zeta_parameters,
            )
            eta_next, zeta_next = enforce_boundaries(eta_next, zeta_next)
            return eta_next, zeta_next, temperature

        def one_frame(carry, frame_start):
            final = jax.lax.fori_loop(
                frame_start,
                frame_start + FRAME_STRIDE,
                lambda step_id, value: one_step(value, step_id),
                carry,
            )
            eta_value, zeta_value, temperature = final
            q_value = jnp.sum(eta_value**2, axis=1)
            dominant = jnp.argmax(eta_value**2, axis=1).astype(jnp.int16)
            return final, (q_value, zeta_value, temperature, dominant)

        frame_starts = jnp.arange(0, TOTAL_STEPS, FRAME_STRIDE, dtype=jnp.int32)
        return jax.lax.scan(
            one_frame,
            (eta_initial, zeta_initial, temperature_initial),
            frame_starts,
        )

    final, frames = run_scan()
    final, frames = jax.device_get((final, frames))
    return final, frames, stability_audit(model, parameters, zeta_parameters)


def assess(final, frames, stability):
    nz, ny, nx = GRID_SHAPE
    eta_final, zeta_final, _ = final
    q_frames, zeta_frames, temperature_frames, dominant_frames = frames
    q_frames = np.asarray(q_frames).reshape((-1, nz, ny, nx))
    zeta_frames = np.asarray(zeta_frames).reshape((-1, nz, ny, nx))
    temperature_frames = np.asarray(temperature_frames).reshape((-1, nz, ny, nx))
    dominant_frames = np.asarray(dominant_frames).reshape((-1, nz, ny, nx))
    eta_final = np.asarray(eta_final).reshape((nz, ny, nx, NUM_ORIENTATIONS))
    zeta_final = np.asarray(zeta_final).reshape((nz, ny, nx))
    q_final = np.sum(eta_final**2, axis=-1)
    dominant_final = np.argmax(eta_final**2, axis=-1)
    expected = mother_orientation_ids()
    core_yz = core_cross_section_mask()
    x_um = np.arange(nx) * SPACING_MM * 1000.0

    rows = []
    for frame_index in range(q_frames.shape[0]):
        step = (frame_index + 1) * FRAME_STRIDE
        thermal_front = float(front_position_um(step))
        zeta_fronts = right_connected_fronts(zeta_frames[frame_index] >= 0.5)
        eta_fronts = right_connected_fronts(q_frames[frame_index] >= GRAIN_Q_MIN)
        zeta_front_core = zeta_fronts[core_yz] * SPACING_MM * 1000.0
        eta_front_core = eta_fronts[core_yz] * SPACING_MM * 1000.0
        lag = eta_front_core - zeta_front_core
        rows.append(
            {
                "step": int(step),
                "time_us": float(step * DT_SECONDS * 1.0e6),
                "thermal_front_um": thermal_front,
                "median_zeta_thermal_lag_um": float(
                    np.median(zeta_front_core - thermal_front)
                ),
                "maximum_absolute_zeta_thermal_lag_um": float(
                    np.max(np.abs(zeta_front_core - thermal_front))
                ),
                "median_eta_zeta_lag_um": float(np.median(lag)),
                "maximum_eta_zeta_lag_um": float(np.max(lag)),
            }
        )

    moving_rows = [
        row
        for row in rows
        if PREHOLD_STEPS < row["step"] <= PREHOLD_STEPS + MOVE_STEPS
    ]
    far_hot_x = x_um <= FINAL_FRONT_UM - 2.0 * YANG_LP_UM
    swept_x = (
        (x_um >= FINAL_FRONT_UM + YANG_LP_UM)
        & (x_um <= INITIAL_FRONT_UM - YANG_LP_UM)
    )
    core_3d = core_yz[:, :, None] & np.ones((1, 1, nx), dtype=bool)
    swept_core = core_3d & swept_x[None, None, :]
    far_hot = np.ones((nz, ny, 1), dtype=bool) & far_hot_x[None, None, :]
    strict_liquid = (
        (zeta_final <= STRICT_LIQUID_ZETA_MAX)
        & (q_final <= STRICT_LIQUID_Q_MAX)
    )
    inherited = (
        swept_core
        & (zeta_final >= SOLID_ZETA_MIN)
        & (q_final >= GRAIN_Q_MIN)
        & (dominant_final == expected)
    )
    swept_solid = (
        swept_core
        & (zeta_final >= SOLID_ZETA_MIN)
        & (q_final >= GRAIN_Q_MIN)
    )
    maximum_moving_eta_lag = max(
        row["maximum_eta_zeta_lag_um"] for row in moving_rows
    )
    maximum_moving_zeta_lag = max(
        row["maximum_absolute_zeta_thermal_lag_um"] for row in moving_rows
    )
    summary = {
        "finite": bool(
            np.all(np.isfinite(eta_final))
            and np.all(np.isfinite(zeta_final))
        ),
        "maximum_moving_eta_zeta_lag_um": float(maximum_moving_eta_lag),
        "maximum_moving_absolute_zeta_thermal_lag_um": float(
            maximum_moving_zeta_lag
        ),
        "final_strict_liquid_fraction_of_bulk_hot": float(
            np.count_nonzero(strict_liquid & far_hot)
            / max(np.count_nonzero(far_hot), 1)
        ),
        "final_solid_fraction_of_swept_core": float(
            np.count_nonzero(swept_solid) / max(np.count_nonzero(swept_core), 1)
        ),
        "final_correct_orientation_fraction_of_swept_core": float(
            np.count_nonzero(inherited) / max(np.count_nonzero(swept_core), 1)
        ),
        "final_orientation_ids_in_solid": [
            int(value)
            for value in np.unique(dominant_final[q_final >= GRAIN_Q_MIN])
        ],
        "final_q_min": float(np.min(q_final)),
        "final_q_max": float(np.max(q_final)),
        "final_zeta_min": float(np.min(zeta_final)),
        "final_zeta_max": float(np.max(zeta_final)),
    }
    passed = bool(
        summary["finite"]
        and maximum_moving_eta_lag <= YANG_LP_UM
        and maximum_moving_zeta_lag <= YANG_LP_UM
        and summary["final_strict_liquid_fraction_of_bulk_hot"] >= 0.99
        and summary["final_solid_fraction_of_swept_core"] >= 0.95
        and summary["final_correct_orientation_fraction_of_swept_core"] >= 0.95
        and summary["final_orientation_ids_in_solid"] == list(range(NUM_ORIENTATIONS))
        and stability["L_p_fraction_of_upper_bound"] < 1.0
        and stability["eta_multiplier_fraction_of_upper"] < 1.0
    )
    fields = {
        "frame_steps": (
            np.arange(1, q_frames.shape[0] + 1) * FRAME_STRIDE
        ).astype(np.int32),
        "q_xz_mid": q_frames[:, :, ny // 2, :].astype(np.float32),
        "zeta_xz_mid": zeta_frames[:, :, ny // 2, :].astype(np.float32),
        "temperature_xz_mid_K": temperature_frames[:, :, ny // 2, :].astype(
            np.float32
        ),
        "orientation_id_xz_mid": dominant_frames[:, :, ny // 2, :].astype(
            np.int16
        ),
        "final_q": q_final.astype(np.float32),
        "final_zeta": zeta_final.astype(np.float32),
        "final_orientation_id": dominant_final.astype(np.int16),
        "expected_mother_orientation_id": expected.astype(np.int16),
    }
    return summary, rows, fields, passed


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    final, frames, stability = simulate()
    summary, frame_rows, fields, passed = assess(final, frames, stability)
    report = {
        "task": "three-dimensional bidirectional dynamic-zeta smoke",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_enabled": False,
        "grid_shape_zyx": list(GRID_SHAPE),
        "spacing_um": SPACING_MM * 1000.0,
        "dt_us": DT_SECONDS * 1.0e6,
        "ac_substeps": AC_SUBSTEPS,
        "physical_coefficients": {
            "mp_over_mg": MP_OVER_MG,
            "phase_beta": PHASE_BETA,
            "eta_mobility_multiplier": ETA_MOBILITY_MULTIPLIER,
            "L_p": L_P,
        },
        "front": {
            "pulling_speed_um_per_us": PULLING_SPEED_UM_PER_US,
            "initial_front_um": INITIAL_FRONT_UM,
            "final_front_um": FINAL_FRONT_UM,
            "prehold_steps": PREHOLD_STEPS,
            "move_steps": MOVE_STEPS,
            "posthold_steps": POSTHOLD_STEPS,
        },
        "stability": stability,
        "metrics": summary,
        "pass": passed,
        "production_model_authorized": False,
        "production_blocker": (
            "candidate remains an uncalibrated IN718 structural probe"
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "front_frames.csv", frame_rows)
    np.savez_compressed(numpy_dir / "smoke_fields.npz", **fields)
    report_path = reports_dir / "three_dimensional_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
