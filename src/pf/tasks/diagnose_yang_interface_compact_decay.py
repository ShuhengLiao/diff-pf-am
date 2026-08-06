"""Decompose the early eta decay of the isolated D3 interface embryo."""
import argparse
import csv
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    compact_sphere_interface_parameters,
)
from src.pf.independent_zeta.calibration import calibrate_L_p
from src.pf.independent_zeta.model import (
    IndependentZetaParameters,
    isotropic_eta_rhs_components,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    INTERFACE_WIDTH_UM,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
    TARGET_INCREMENT_MIN,
    _one_site_bank,
    _parameters,
    _sphere,
    select_sites,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    INTERFACE_Q_MAX,
    PROBE_D3,
    YANG_GAMMA_P,
    YANG_MG_OVER_MP,
    YANG_PHASE_BETA,
    _make_control_stepper,
    _make_d2_stepper,
    _site_cooling_rate,
)


FINE_STEPS = (0, 1, 2, 5, 10, 20, 50)
COMPONENT_NAMES = (
    "curvature",
    "double_well",
    "grain_competition",
    "liquid_penalty",
)


class EventMetadata(NamedTuple):
    event_step: jax.Array
    written_support: jax.Array


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fallback_calibration(problem, high_site, m_p, kappa_p):
    cooling, crossing = _site_cooling_rate(problem, high_site, 1609.0)
    calibration = calibrate_L_p(
        problem["config"],
        cooling,
        center_temperature_K=1609.0,
        phase_beta=YANG_PHASE_BETA,
        m_p=m_p,
        kappa_p=kappa_p,
        gamma_p=YANG_GAMMA_P,
    )
    calibration["high_site_crossing_step"] = crossing
    if calibration["pass"]:
        return calibration, "velocity_matched", calibration["selected_L_p"]
    best = calibration["best"]
    if not (best["eta_finite"] and best["zeta_finite"]):
        raise RuntimeError("Yang D3 L_p calibration has no finite stable fallback")
    return calibration, "fallback_best_stable", best["L_p"]


def _metric_function(model, parameters, orientation):
    dt = jnp.asarray(float(model.dt), dtype=jnp.float32)
    kinetic_scale = jnp.asarray(parameters.kinetic_scale, dtype=jnp.float32)

    def metrics(eta, zeta, control_eta, control_zeta, temperature, support):
        treatment_components = isotropic_eta_rhs_components(
            eta, temperature, zeta, model, parameters
        )
        control_components = isotropic_eta_rhs_components(
            control_eta, temperature, control_zeta, model, parameters
        )
        mask = support.astype(eta.dtype)
        count = jnp.maximum(jnp.sum(mask), 1.0)
        eta_target = eta[:, orientation]
        control_target = control_eta[:, orientation]
        q = jnp.sum(eta**2, axis=1)
        control_q = jnp.sum(control_eta**2, axis=1)
        dominant = jnp.argmax(eta, axis=1)
        increment = eta_target**2 - control_target**2
        visible = (
            support
            & (q >= 0.5)
            & (dominant == orientation)
            & (increment > TARGET_INCREMENT_MIN)
        )
        values = {
            "local_visible_cell_count": jnp.sum(visible.astype(jnp.int32)),
            "target_eta2_mean": jnp.sum(mask * eta_target**2) / count,
            "control_target_eta2_mean": (
                jnp.sum(mask * control_target**2) / count
            ),
            "target_eta2_excess_mean": jnp.sum(mask * increment) / count,
            "q_mean": jnp.sum(mask * q) / count,
            "control_q_mean": jnp.sum(mask * control_q) / count,
            "zeta_mean": jnp.sum(mask * zeta) / count,
            "control_zeta_mean": jnp.sum(mask * control_zeta) / count,
            "other_orientation_eta2_mean": (
                jnp.sum(mask * (q - eta_target**2)) / count
            ),
            "temperature_mean_K": (
                jnp.sum(mask * jnp.reshape(temperature, (-1,))) / count
            ),
        }
        treatment_total = jnp.zeros_like(eta_target)
        control_total = jnp.zeros_like(control_target)
        for name in COMPONENT_NAMES:
            treatment_rate = kinetic_scale * getattr(
                treatment_components, name
            )[:, orientation]
            control_rate = kinetic_scale * getattr(
                control_components, name
            )[:, orientation]
            treatment_total = treatment_total + treatment_rate
            control_total = control_total + control_rate
            treatment_eta2_rate = 2.0 * eta_target * treatment_rate
            control_eta2_rate = 2.0 * control_target * control_rate
            values[f"{name}_target_eta2_delta_per_step"] = (
                dt * jnp.sum(mask * treatment_eta2_rate) / count
            )
            values[f"{name}_excess_eta2_delta_per_step"] = (
                dt
                * jnp.sum(
                    mask * (treatment_eta2_rate - control_eta2_rate)
                )
                / count
            )
            values[f"{name}_target_eta2_abs_delta_per_step"] = (
                dt * jnp.sum(mask * jnp.abs(treatment_eta2_rate)) / count
            )
        values["total_target_eta2_delta_per_step"] = (
            dt * jnp.sum(mask * 2.0 * eta_target * treatment_total) / count
        )
        values["total_excess_eta2_delta_per_step"] = (
            dt
            * jnp.sum(
                mask
                * (
                    2.0 * eta_target * treatment_total
                    - 2.0 * control_target * control_total
                )
            )
            / count
        )
        values["finite"] = (
            jnp.all(jnp.isfinite(eta))
            & jnp.all(jnp.isfinite(zeta))
            & jnp.all(jnp.isfinite(control_eta))
            & jnp.all(jnp.isfinite(control_zeta))
        )
        return values

    return jax.jit(metrics)


def run(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        live_log = out_dir / "logs" / "run.log"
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
    sphere = _sphere()
    parameters = _parameters()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    sites, candidates = select_sites(problem, sphere, parameters)
    high_site = next(site for site in sites if site["clearance_class"] == "high")
    (reports_dir / "selected_sites.json").write_text(
        json.dumps({"sites": sites, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )
    m_g, kappa_g = compact_sphere_interface_parameters(INTERFACE_WIDTH_UM)
    m_p = m_g / YANG_MG_OVER_MP
    calibration, calibration_mode, L_p = _fallback_calibration(
        problem, high_site, m_p, kappa_g
    )
    (reports_dir / "zeta_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    zeta_parameters = IndependentZetaParameters(
        m_p=m_p,
        kappa_p=kappa_g,
        L_p=L_p,
        gamma_p=YANG_GAMMA_P,
    )
    bank = _one_site_bank(problem["bank"], high_site["site_id"])
    initialize, treatment_step, stencil = _make_d2_stepper(
        problem["config"],
        bank,
        sphere,
        zeta_parameters,
        q_write_max=INTERFACE_Q_MAX,
    )
    initialize_control, control_step = _make_control_stepper(
        problem["config"],
        sphere,
        1609.0,
        YANG_PHASE_BETA,
        zeta_parameters,
    )
    temperature_at_step = problem["temperature_at_step"]
    thermal = problem["thermal_parameters"]
    initial_temperature = temperature_at_step(0, thermal)
    treatment = initialize(problem["initial_eta"], initial_temperature)
    control = initialize_control(problem["initial_eta"], initial_temperature)
    metadata = EventMetadata(
        event_step=jnp.asarray(-1, dtype=jnp.int32),
        written_support=jnp.zeros((treatment.eta.shape[0],), dtype=bool),
    )

    def pair_step(treatment_state, control_state, values, step_id):
        temperature = temperature_at_step(step_id, thermal)
        treatment_next, diagnostic = treatment_step(
            treatment_state, temperature, parameters
        )
        control_next = control_step(control_state, temperature, parameters)
        event = jnp.any(diagnostic.event_now)
        first = event & (values.event_step < 0)
        written = (diagnostic.event_weight > 0.0) & diagnostic.write_hard
        return treatment_next, control_next, EventMetadata(
            event_step=jnp.where(first, step_id, values.event_step),
            written_support=values.written_support | written,
        )

    pair_step_jit = jax.jit(pair_step)

    @jax.jit
    def run_chunk(treatment_state, control_state, values, step_start):
        def body(carry, offset):
            return pair_step(
                carry[0], carry[1], carry[2], step_start + offset + 1
            ), None

        return jax.lax.scan(
            body,
            (treatment_state, control_state, values),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    step_start = 0
    while step_start < N_STEPS:
        start_values = treatment, control, metadata
        next_values = run_chunk(
            treatment,
            control,
            metadata,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        event_step = int(np.asarray(jax.device_get(next_values[2].event_step)))
        if event_step < 0:
            treatment, control, metadata = next_values
            step_start += CHUNK
            continue
        treatment, control, metadata = start_values
        break
    else:
        raise RuntimeError("D3 high-clearance site never implanted")

    orientation = int(high_site["orientation"])
    metric_fn = _metric_function(problem["config"], parameters, orientation)
    rows = []
    selected_fields = []
    selected_relative = []
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    y_index = int(high_site["coordinate_zyx"][1])
    current_step = step_start
    event_step = -1
    while event_step < 0 or current_step < event_step + max(FINE_STEPS):
        current_step += 1
        treatment, control, metadata = pair_step_jit(
            treatment,
            control,
            metadata,
            jnp.asarray(current_step, dtype=jnp.int32),
        )
        event_step = int(np.asarray(jax.device_get(metadata.event_step)))
        if event_step < 0:
            continue
        relative = current_step - event_step
        if relative < 0 or relative > max(FINE_STEPS):
            continue
        temperature = temperature_at_step(current_step, thermal)
        values = jax.device_get(
            metric_fn(
                treatment.eta,
                treatment.zeta,
                control.eta,
                control.zeta,
                temperature,
                metadata.written_support,
            )
        )
        row = {
            "relative_step": int(relative),
            "time_after_implant_us": (
                relative * float(problem["config"].dt) * 1.0e6
            ),
            **{
                name: (
                    bool(np.asarray(value))
                    if name == "finite"
                    else int(np.asarray(value))
                    if name == "local_visible_cell_count"
                    else float(np.asarray(value))
                )
                for name, value in values.items()
            },
        }
        rows.append(row)
        if relative in FINE_STEPS:
            eta, zeta, control_eta = jax.device_get(
                (treatment.eta, treatment.zeta, control.eta)
            )
            eta_field = np.asarray(eta).reshape(shape + (-1,))
            control_field = np.asarray(control_eta).reshape(shape + (-1,))
            q_field = np.sum(eta_field**2, axis=3)
            selected_fields.append(
                (
                    eta_field[:, y_index, :, orientation].astype(np.float32),
                    control_field[:, y_index, :, orientation].astype(np.float32),
                    q_field[:, y_index, :].astype(np.float32),
                    np.asarray(zeta).reshape(shape)[:, y_index, :].astype(np.float32),
                )
            )
            selected_relative.append(relative)

    _write_csv(reports_dir / "rhs_timeseries.csv", rows)
    selected_by_step = {row["relative_step"]: row for row in rows}
    selected_rows = [selected_by_step[step] for step in FINE_STEPS]
    initial = selected_by_step[0]
    component_values = {
        name: initial[f"{name}_target_eta2_delta_per_step"]
        for name in COMPONENT_NAMES
    }
    largest_negative = min(component_values, key=component_values.get)
    first_zero = next(
        (
            row["relative_step"]
            for row in rows
            if row["relative_step"] > 0
            and row["local_visible_cell_count"] == 0
        ),
        None,
    )
    arrays = list(zip(*selected_fields))
    np.savez_compressed(
        numpy_dir / "d3_decay_fine_snapshots.npz",
        relative_steps=np.asarray(selected_relative, dtype=np.int32),
        target_eta_xz=np.asarray(arrays[0], dtype=np.float32),
        control_target_eta_xz=np.asarray(arrays[1], dtype=np.float32),
        q_xz=np.asarray(arrays[2], dtype=np.float32),
        zeta_xz=np.asarray(arrays[3], dtype=np.float32),
        written_support=np.asarray(jax.device_get(metadata.written_support)),
        site_coordinate_zyx=np.asarray(high_site["coordinate_zyx"], dtype=np.int32),
    )
    report = {
        "task": "D3 interface compact embryo early eta RHS decomposition",
        "complete": True,
        "probe": PROBE_D3,
        "site": high_site,
        "event_step": event_step,
        "written_cell_count": int(
            np.count_nonzero(np.asarray(jax.device_get(metadata.written_support)))
        ),
        "fine_steps": list(FINE_STEPS),
        "first_zero_local_visible_step": first_zero,
        "largest_negative_component_at_implant": largest_negative,
        "component_target_eta2_delta_per_step_at_implant": component_values,
        "selected_rows": selected_rows,
        "calibration_mode": calibration_mode,
        "effective_L_p": float(L_p),
        "calibration_pass": bool(calibration["pass"]),
        "soft_backward_executed": False,
        "soft_backward_reason": (
            "D3 hard-forward high-site survival gate failed before this diagnostic"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
