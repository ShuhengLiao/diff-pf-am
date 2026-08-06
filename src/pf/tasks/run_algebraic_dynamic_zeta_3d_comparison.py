"""Compare algebraic and bidirectional dynamic zeta in isolated 3D probes.

Both branches use the same eta coefficients, beta, thermal histories, grid,
and eight Allen-Cahn substeps.  The comparison includes directional
solidification, connected remelting with deliberately mismatched old/mother
orientations, and complete remelting without a surviving mother grain.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.config import CompactSphereConfig
from src.pf.independent_zeta.model import (
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.tasks.run_bidirectional_zeta_3d_smoke import (
    AC_SUBSTEPS,
    CENTER_TEMPERATURE_K,
    COLD_TEMPERATURE_K,
    DT_SECONDS,
    ETA_MOBILITY_MULTIPLIER,
    FINAL_FRONT_UM,
    FRAME_STRIDE,
    GAMMA_PHASE_GRAIN,
    GRAIN_Q_MIN,
    GRID_SHAPE,
    HOT_TEMPERATURE_K,
    INITIAL_FRONT_UM,
    L_P,
    MP_OVER_MG,
    NUM_ORIENTATIONS,
    PHASE_BETA,
    PULLING_SPEED_UM_PER_US,
    SOLID_ZETA_MIN,
    SPACING_MM,
    STRICT_LIQUID_Q_MAX,
    STRICT_LIQUID_ZETA_MAX,
    THERMAL_SLOPE_K_PER_UM,
    _model,
    _parameters,
    _zeta_parameters,
    core_cross_section_mask,
    mother_orientation_ids,
    right_connected_fronts,
    stability_audit,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import YANG_LP_UM


DIRECTIONAL_PREHOLD_STEPS = 250
DIRECTIONAL_MOVE_STEPS = 1_000
DIRECTIONAL_POSTHOLD_STEPS = 500
DIRECTIONAL_TOTAL_STEPS = (
    DIRECTIONAL_PREHOLD_STEPS
    + DIRECTIONAL_MOVE_STEPS
    + DIRECTIONAL_POSTHOLD_STEPS
)
HEAT_RAMP_STEPS = 250
HOT_HOLD_STEPS = 750
COOL_MOVE_STEPS = 1_000
COOL_POSTHOLD_STEPS = 500
REMELT_TOTAL_STEPS = (
    HEAT_RAMP_STEPS + HOT_HOLD_STEPS + COOL_MOVE_STEPS + COOL_POSTHOLD_STEPS
)
PEAK_MELT_STEP = HEAT_RAMP_STEPS + HOT_HOLD_STEPS


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _line_at_front(front_um):
    nx = GRID_SHAPE[-1]
    x_um = jnp.arange(nx, dtype=jnp.float32) * (SPACING_MM * 1000.0)
    line = CENTER_TEMPERATURE_K + THERMAL_SLOPE_K_PER_UM * (
        front_um - x_um
    )
    return jnp.clip(line, COLD_TEMPERATURE_K, HOT_TEMPERATURE_K)


def directional_front_um(step_id):
    moving_step = jnp.clip(
        step_id - DIRECTIONAL_PREHOLD_STEPS, 0, DIRECTIONAL_MOVE_STEPS
    )
    return INITIAL_FRONT_UM - (
        moving_step.astype(jnp.float32)
        * DT_SECONDS
        * 1.0e6
        * PULLING_SPEED_UM_PER_US
    )


def directional_temperature(step_id):
    nz, ny, nx = GRID_SHAPE
    line = _line_at_front(directional_front_um(step_id))
    return jnp.broadcast_to(line[None, None, :], (nz, ny, nx)).reshape((-1,))


def connected_remelt_front_um(step_id):
    cooling_step = jnp.clip(
        step_id - PEAK_MELT_STEP, 0, COOL_MOVE_STEPS
    )
    return INITIAL_FRONT_UM - (
        cooling_step.astype(jnp.float32)
        * DT_SECONDS
        * 1.0e6
        * PULLING_SPEED_UM_PER_US
    )


def connected_remelt_temperature(step_id):
    nz, ny, nx = GRID_SHAPE
    step = jnp.asarray(step_id, dtype=jnp.float32)
    target = _line_at_front(INITIAL_FRONT_UM)
    ramp_fraction = jnp.minimum(step / HEAT_RAMP_STEPS, 1.0)
    heating = COLD_TEMPERATURE_K + ramp_fraction * (
        target - COLD_TEMPERATURE_K
    )
    cooling = _line_at_front(connected_remelt_front_um(step_id))
    line = jnp.where(step_id <= HEAT_RAMP_STEPS, heating, target)
    line = jnp.where(step_id > PEAK_MELT_STEP, cooling, line)
    return jnp.broadcast_to(line[None, None, :], (nz, ny, nx)).reshape((-1,))


def isolated_remelt_temperature(step_id):
    nz, ny, nx = GRID_SHAPE
    step = jnp.asarray(step_id, dtype=jnp.float32)
    heating_fraction = jnp.minimum(step / HEAT_RAMP_STEPS, 1.0)
    cooling_fraction = jnp.clip(
        (step - PEAK_MELT_STEP) / COOL_MOVE_STEPS, 0.0, 1.0
    )
    heating = COLD_TEMPERATURE_K + heating_fraction * (
        HOT_TEMPERATURE_K - COLD_TEMPERATURE_K
    )
    cooling = HOT_TEMPERATURE_K + cooling_fraction * (
        COLD_TEMPERATURE_K - HOT_TEMPERATURE_K
    )
    temperature = jnp.where(step_id <= PEAK_MELT_STEP, heating, cooling)
    return jnp.full((nz * ny * nx,), temperature, dtype=jnp.float32)


def initial_fields(scenario):
    nz, ny, nx = GRID_SHAPE
    mother_ids = mother_orientation_ids()
    old_ids = (mother_ids + 1) % NUM_ORIENTATIONS
    if scenario == "directional":
        temperature = directional_temperature(jnp.asarray(0, dtype=jnp.int32))
        zeta = algebraic_phase(
            temperature, CENTER_TEMPERATURE_K, beta=PHASE_BETA
        ).astype(jnp.float32)
        x_um = np.arange(nx) * SPACING_MM * 1000.0
        solid = x_um >= INITIAL_FRONT_UM
        ids = mother_ids
    elif scenario == "connected_remelt":
        temperature = jnp.full(
            (nz * ny * nx,), COLD_TEMPERATURE_K, dtype=jnp.float32
        )
        zeta = jnp.ones((nz * ny * nx,), dtype=jnp.float32)
        x_um = np.arange(nx) * SPACING_MM * 1000.0
        ids = np.where(
            x_um[None, None, :] < INITIAL_FRONT_UM,
            old_ids,
            mother_ids,
        )
        solid = np.ones((nx,), dtype=bool)
    elif scenario == "isolated_remelt":
        temperature = jnp.full(
            (nz * ny * nx,), COLD_TEMPERATURE_K, dtype=jnp.float32
        )
        zeta = jnp.ones((nz * ny * nx,), dtype=jnp.float32)
        ids = old_ids
        solid = np.ones((nx,), dtype=bool)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    eta = np.zeros((nz, ny, nx, NUM_ORIENTATIONS), dtype=np.float32)
    for orientation in range(NUM_ORIENTATIONS):
        eta[..., orientation] = (
            (ids == orientation) & solid[None, None, :]
        ).astype(np.float32)
    return jnp.asarray(eta.reshape((-1, NUM_ORIENTATIONS))), zeta, temperature


def _temperature_function(scenario):
    if scenario == "directional":
        return directional_temperature, DIRECTIONAL_TOTAL_STEPS
    if scenario == "connected_remelt":
        return connected_remelt_temperature, REMELT_TOTAL_STEPS
    if scenario == "isolated_remelt":
        return isolated_remelt_temperature, REMELT_TOTAL_STEPS
    raise ValueError(f"unknown scenario {scenario}")


def simulate_variant(name, dynamic, scenario):
    model = _model()
    parameters = _parameters()
    zeta_parameters = _zeta_parameters()
    temperature_function, total_steps = _temperature_function(scenario)
    if total_steps % FRAME_STRIDE:
        raise ValueError("total steps must be divisible by frame stride")
    integrate = make_independent_zeta_integrator(
        model,
        CompactSphereConfig(ac_substeps=AC_SUBSTEPS),
        CENTER_TEMPERATURE_K,
        dynamic=dynamic,
        phase_beta=PHASE_BETA,
    )
    eta_initial, zeta_initial, temperature_initial = initial_fields(scenario)
    nz, ny, nx = GRID_SHAPE
    right_ids = mother_orientation_ids()[..., -1].reshape((-1,))
    right_one_hot = jax.nn.one_hot(
        jnp.asarray(right_ids), NUM_ORIENTATIONS, dtype=jnp.float32
    ).reshape((nz, ny, 1, NUM_ORIENTATIONS))

    def enforce_boundaries(eta, zeta):
        eta_grid = eta.reshape((nz, ny, nx, NUM_ORIENTATIONS))
        zeta_grid = zeta.reshape((nz, ny, nx))
        if scenario == "directional":
            eta_grid = eta_grid.at[..., :2, :].set(0.0)
            zeta_grid = zeta_grid.at[..., :2].set(0.0)
        if scenario != "isolated_remelt":
            eta_grid = eta_grid.at[..., -2:, :].set(
                jnp.broadcast_to(right_one_hot, (nz, ny, 2, NUM_ORIENTATIONS))
            )
            zeta_grid = zeta_grid.at[..., -2:].set(1.0)
        return eta_grid.reshape(eta.shape), zeta_grid.reshape(zeta.shape)

    @jax.jit
    def run_scan():
        def one_step(carry, step_id):
            eta_value, zeta_value, previous = carry
            temperature = temperature_function(step_id + 1)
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

        return jax.lax.scan(
            one_frame,
            (eta_initial, zeta_initial, temperature_initial),
            jnp.arange(0, total_steps, FRAME_STRIDE, dtype=jnp.int32),
        )

    final, frames = run_scan()
    final, frames = jax.device_get((final, frames))
    q, zeta, temperature, dominant = frames
    fields = {
        "frame_steps": (
            np.arange(1, q.shape[0] + 1) * FRAME_STRIDE
        ).astype(np.int32),
        "q": np.asarray(q).reshape((-1, nz, ny, nx)),
        "zeta": np.asarray(zeta).reshape((-1, nz, ny, nx)),
        "temperature_K": np.asarray(temperature).reshape((-1, nz, ny, nx)),
        "orientation_id": np.asarray(dominant).reshape((-1, nz, ny, nx)),
    }
    return {
        "name": name,
        "dynamic_zeta": bool(dynamic),
        "scenario": scenario,
        "total_steps": total_steps,
        "fields": fields,
    }


def assess_directional(result):
    fields = result["fields"]
    q = fields["q"]
    zeta = fields["zeta"]
    core = core_cross_section_mask()
    rows = []
    for frame_index, step in enumerate(fields["frame_steps"]):
        thermal_front = float(directional_front_um(step))
        zeta_front = right_connected_fronts(zeta[frame_index] >= 0.5)
        eta_front = right_connected_fronts(q[frame_index] >= GRAIN_Q_MIN)
        zeta_core = zeta_front[core] * SPACING_MM * 1000.0
        eta_core = eta_front[core] * SPACING_MM * 1000.0
        rows.append(
            {
                "variant": result["name"],
                "scenario": result["scenario"],
                "step": int(step),
                "time_us": float(step * DT_SECONDS * 1.0e6),
                "maximum_absolute_zeta_thermal_lag_um": float(
                    np.max(np.abs(zeta_core - thermal_front))
                ),
                "maximum_eta_zeta_lag_um": float(np.max(eta_core - zeta_core)),
            }
        )
    moving = [
        row
        for row in rows
        if DIRECTIONAL_PREHOLD_STEPS
        < row["step"]
        <= DIRECTIONAL_PREHOLD_STEPS + DIRECTIONAL_MOVE_STEPS
    ]
    final_q = q[-1]
    final_zeta = zeta[-1]
    nx = GRID_SHAPE[-1]
    x_um = np.arange(nx) * SPACING_MM * 1000.0
    far_hot = x_um <= FINAL_FRONT_UM - 2.0 * YANG_LP_UM
    swept = (
        (x_um >= FINAL_FRONT_UM + YANG_LP_UM)
        & (x_um <= INITIAL_FRONT_UM - YANG_LP_UM)
    )
    core_3d = core[:, :, None] & np.ones((1, 1, nx), dtype=bool)
    far_hot_3d = np.ones(GRID_SHAPE[:2] + (1,), dtype=bool) & far_hot
    swept_core = core_3d & swept
    strict_liquid = (
        (final_zeta <= STRICT_LIQUID_ZETA_MAX)
        & (final_q <= STRICT_LIQUID_Q_MAX)
    )
    solid = (final_zeta >= SOLID_ZETA_MIN) & (final_q >= GRAIN_Q_MIN)
    summary = {
        "variant": result["name"],
        "scenario": result["scenario"],
        "finite": bool(np.all(np.isfinite(q)) and np.all(np.isfinite(zeta))),
        "maximum_moving_eta_zeta_lag_um": float(
            max(row["maximum_eta_zeta_lag_um"] for row in moving)
        ),
        "maximum_moving_absolute_zeta_thermal_lag_um": float(
            max(row["maximum_absolute_zeta_thermal_lag_um"] for row in moving)
        ),
        "final_strict_liquid_fraction_of_bulk_hot": float(
            np.count_nonzero(strict_liquid & far_hot_3d)
            / np.count_nonzero(far_hot_3d)
        ),
        "final_solid_fraction_of_swept_core": float(
            np.count_nonzero(solid & swept_core) / np.count_nonzero(swept_core)
        ),
    }
    summary["pass"] = bool(
        summary["finite"]
        and summary["maximum_moving_eta_zeta_lag_um"] <= YANG_LP_UM
        and summary["maximum_moving_absolute_zeta_thermal_lag_um"] <= YANG_LP_UM
        and summary["final_strict_liquid_fraction_of_bulk_hot"] >= 0.99
        and summary["final_solid_fraction_of_swept_core"] >= 0.95
    )
    return summary, rows


def assess_connected_remelt(result):
    fields = result["fields"]
    peak_index = PEAK_MELT_STEP // FRAME_STRIDE - 1
    peak_q = fields["q"][peak_index]
    peak_zeta = fields["zeta"][peak_index]
    final_q = fields["q"][-1]
    final_zeta = fields["zeta"][-1]
    final_ids = fields["orientation_id"][-1]
    mother_ids = mother_orientation_ids()
    old_ids = (mother_ids + 1) % NUM_ORIENTATIONS
    core = core_cross_section_mask()
    nx = GRID_SHAPE[-1]
    x_um = np.arange(nx) * SPACING_MM * 1000.0
    bulk_melt = x_um <= INITIAL_FRONT_UM - 2.0 * YANG_LP_UM
    swept = (
        (x_um >= FINAL_FRONT_UM + YANG_LP_UM)
        & (x_um <= INITIAL_FRONT_UM - YANG_LP_UM)
    )
    core_3d = core[:, :, None] & np.ones((1, 1, nx), dtype=bool)
    bulk_melt_3d = core_3d & bulk_melt
    swept_core = core_3d & swept
    peak_liquid = (
        (peak_zeta <= STRICT_LIQUID_ZETA_MAX)
        & (peak_q <= STRICT_LIQUID_Q_MAX)
    )
    final_solid = (final_zeta >= SOLID_ZETA_MIN) & (final_q >= GRAIN_Q_MIN)
    correct_mother = final_solid & (final_ids == mother_ids)
    recovered_old = final_solid & (final_ids == old_ids)
    summary = {
        "variant": result["name"],
        "scenario": result["scenario"],
        "finite": bool(
            np.all(np.isfinite(fields["q"]))
            and np.all(np.isfinite(fields["zeta"]))
        ),
        "peak_strict_liquid_fraction_of_bulk_melt": float(
            np.count_nonzero(peak_liquid & bulk_melt_3d)
            / np.count_nonzero(bulk_melt_3d)
        ),
        "peak_maximum_q_in_bulk_melt": float(np.max(peak_q[bulk_melt_3d])),
        "peak_maximum_zeta_in_bulk_melt": float(
            np.max(peak_zeta[bulk_melt_3d])
        ),
        "final_solid_fraction_of_swept_core": float(
            np.count_nonzero(final_solid & swept_core)
            / np.count_nonzero(swept_core)
        ),
        "final_mother_orientation_fraction_of_swept_core": float(
            np.count_nonzero(correct_mother & swept_core)
            / np.count_nonzero(swept_core)
        ),
        "final_old_orientation_fraction_of_swept_core": float(
            np.count_nonzero(recovered_old & swept_core)
            / np.count_nonzero(swept_core)
        ),
    }
    summary["pass"] = bool(
        summary["finite"]
        and summary["peak_strict_liquid_fraction_of_bulk_melt"] >= 0.99
        and summary["final_solid_fraction_of_swept_core"] >= 0.95
        and summary["final_mother_orientation_fraction_of_swept_core"] >= 0.95
        and summary["final_old_orientation_fraction_of_swept_core"] <= 0.05
    )
    return summary


def assess_isolated_remelt(result):
    fields = result["fields"]
    peak_index = PEAK_MELT_STEP // FRAME_STRIDE - 1
    peak_q = fields["q"][peak_index]
    peak_zeta = fields["zeta"][peak_index]
    final_q = fields["q"][-1]
    final_zeta = fields["zeta"][-1]
    peak_liquid = (
        (peak_zeta <= STRICT_LIQUID_ZETA_MAX)
        & (peak_q <= STRICT_LIQUID_Q_MAX)
    )
    final_grain = (final_zeta >= SOLID_ZETA_MIN) & (final_q >= GRAIN_Q_MIN)
    summary = {
        "variant": result["name"],
        "scenario": result["scenario"],
        "finite": bool(
            np.all(np.isfinite(fields["q"]))
            and np.all(np.isfinite(fields["zeta"]))
        ),
        "peak_strict_liquid_fraction": float(np.mean(peak_liquid)),
        "peak_maximum_q": float(np.max(peak_q)),
        "peak_maximum_zeta": float(np.max(peak_zeta)),
        "final_spontaneous_grain_fraction": float(np.mean(final_grain)),
        "final_maximum_q": float(np.max(final_q)),
    }
    summary["pass"] = bool(
        summary["finite"]
        and summary["peak_strict_liquid_fraction"] >= 0.99
        and summary["final_spontaneous_grain_fraction"] <= 0.01
    )
    return summary


def mask_iou(left, right):
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(path.is_file() for path in out_dir.rglob("*")):
        raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    definitions = (
        ("dynamic_directional", True, "directional"),
        ("algebraic_directional", False, "directional"),
        ("dynamic_connected_remelt", True, "connected_remelt"),
        ("algebraic_connected_remelt", False, "connected_remelt"),
        ("dynamic_isolated_remelt", True, "isolated_remelt"),
        ("algebraic_isolated_remelt", False, "isolated_remelt"),
    )
    results = {}
    directional_rows = []
    remelt_rows = []
    isolated_rows = []
    frame_rows = []
    saved_fields = {}
    for name, dynamic, scenario in definitions:
        result = simulate_variant(name, dynamic, scenario)
        results[name] = result
        if scenario == "directional":
            summary, rows = assess_directional(result)
            directional_rows.append(summary)
            frame_rows.extend(rows)
        elif scenario == "connected_remelt":
            remelt_rows.append(assess_connected_remelt(result))
        else:
            isolated_rows.append(assess_isolated_remelt(result))
        fields = result["fields"]
        ny = GRID_SHAPE[1]
        saved_fields[f"{name}_frame_steps"] = fields["frame_steps"]
        for key in ("q", "zeta", "temperature_K", "orientation_id"):
            saved_fields[f"{name}_{key}_xz_mid"] = fields[key][:, :, ny // 2, :]
        saved_fields[f"{name}_final_q"] = fields["q"][-1]
        saved_fields[f"{name}_final_zeta"] = fields["zeta"][-1]
        saved_fields[f"{name}_final_orientation_id"] = fields["orientation_id"][-1]

    directional_by_name = {row["variant"]: row for row in directional_rows}
    remelt_by_name = {row["variant"]: row for row in remelt_rows}
    isolated_by_name = {row["variant"]: row for row in isolated_rows}
    dynamic_final_solid = (
        results["dynamic_connected_remelt"]["fields"]["zeta"][-1]
        >= SOLID_ZETA_MIN
    ) & (
        results["dynamic_connected_remelt"]["fields"]["q"][-1] >= GRAIN_Q_MIN
    )
    algebraic_final_solid = (
        results["algebraic_connected_remelt"]["fields"]["zeta"][-1]
        >= SOLID_ZETA_MIN
    ) & (
        results["algebraic_connected_remelt"]["fields"]["q"][-1] >= GRAIN_Q_MIN
    )
    comparison = {
        "connected_final_solid_mask_iou": mask_iou(
            dynamic_final_solid, algebraic_final_solid
        ),
        "connected_mother_orientation_fraction_difference": abs(
            remelt_by_name["dynamic_connected_remelt"][
                "final_mother_orientation_fraction_of_swept_core"
            ]
            - remelt_by_name["algebraic_connected_remelt"][
                "final_mother_orientation_fraction_of_swept_core"
            ]
        ),
    }
    dynamic_pass = bool(
        directional_by_name["dynamic_directional"]["pass"]
        and remelt_by_name["dynamic_connected_remelt"]["pass"]
        and isolated_by_name["dynamic_isolated_remelt"]["pass"]
    )
    algebraic_pass = bool(
        directional_by_name["algebraic_directional"]["pass"]
        and remelt_by_name["algebraic_connected_remelt"]["pass"]
        and isolated_by_name["algebraic_isolated_remelt"]["pass"]
        and comparison["connected_final_solid_mask_iou"] >= 0.95
        and comparison["connected_mother_orientation_fraction_difference"] <= 0.05
    )
    model = _model()
    stability = stability_audit(model, _parameters(), _zeta_parameters())
    report = {
        "task": "algebraic versus bidirectional dynamic zeta 3D comparison",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "nucleation_enabled": False,
        "anisotropy_enabled": False,
        "shared_parameters": {
            "grid_shape_zyx": list(GRID_SHAPE),
            "spacing_um": SPACING_MM * 1000.0,
            "dt_us": DT_SECONDS * 1.0e6,
            "ac_substeps": AC_SUBSTEPS,
            "phase_beta": PHASE_BETA,
            "eta_mobility_multiplier": ETA_MOBILITY_MULTIPLIER,
            "m_p_over_m_g_dynamic_only": MP_OVER_MG,
            "L_p_dynamic_only": L_P,
            "gamma_phase_grain_dynamic_only": GAMMA_PHASE_GRAIN,
        },
        "directional": directional_rows,
        "connected_remelt": remelt_rows,
        "isolated_remelt": isolated_rows,
        "comparison": comparison,
        "dynamic_zeta_pass": dynamic_pass,
        "algebraic_zeta_pass": algebraic_pass,
        "stability": stability,
        "production_model_modified": False,
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "directional_summary.csv", directional_rows)
    _write_csv(reports_dir / "connected_remelt_summary.csv", remelt_rows)
    _write_csv(reports_dir / "isolated_remelt_summary.csv", isolated_rows)
    _write_csv(reports_dir / "directional_frames.csv", frame_rows)
    np.savez_compressed(numpy_dir / "comparison_fields.npz", **saved_fields)
    report_path = reports_dir / "algebraic_dynamic_comparison_report.json"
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
