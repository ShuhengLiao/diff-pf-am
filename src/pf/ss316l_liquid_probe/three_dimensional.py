"""Full-grid hard-forward SS316L history probe without owner attribution."""
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.ss316l_design.parameters import (
    DT_S,
    FROZEN_RADIUS_UM,
    GAUSSIAN_FIXED,
    LASER_POWER_W,
    LIQUIDUS_TEMPERATURE_K,
    N_STEPS,
    PARENT_DENSITY_M3,
    SIM_TO_REAL_CODE_EFFECTIVE,
    SOLIDUS_TEMPERATURE_K,
)
from src.pf.ss316l_design.problem import build_phase1_case
from src.pf.ss316l_liquid_probe.analysis import (
    LOW_Q_MAX,
    classify_low_q_case,
    gradient_energy,
    recovery_exposure_increments,
)
from src.pf.ss316l_liquid_probe.vtk import export_probe_vtk_series


SEGMENT_STEPS = 50
SELECTED_FRAME_STEPS = (2500, 3500, 4700, 5000, 7500, 10000)


def _write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _case_label(density_m3):
    return "no_nucleation" if float(density_m3) == 0.0 else "high_density"


def _initial_carry(case):
    initialize, _ = make_compact_sphere_stepper(
        case["config"], case["bank"], case["sphere_config"]
    )
    temperature = jnp.reshape(
        case["temperature_at_step"](0, LASER_POWER_W), (-1,)
    )
    state = initialize(case["initial_eta"], temperature)
    cells = int(case["initial_eta"].shape[0])
    return (
        state,
        jnp.zeros((cells,), dtype=bool),
        jnp.full((cells,), -1, dtype=jnp.int32),
        jnp.full((cells,), -1, dtype=jnp.int32),
        jnp.full((cells,), -1, dtype=jnp.int32),
        jnp.full((cells,), jnp.nan, dtype=case["initial_eta"].dtype),
        jnp.full((cells,), jnp.nan, dtype=case["initial_eta"].dtype),
        jnp.full((cells,), -1, dtype=jnp.int32),
        jnp.full((cells,), jnp.inf, dtype=case["initial_eta"].dtype),
        jnp.zeros((cells,), dtype=case["initial_eta"].dtype),
        jnp.zeros((cells,), dtype=case["initial_eta"].dtype),
        jnp.zeros((cells,), dtype=bool),
        jnp.full((cells,), jnp.nan, dtype=case["initial_eta"].dtype),
    )


def _host_frame(carry, step, shape, spacing_zyx_um, threshold, width):
    host = jax.device_get(carry)
    state = host[0]
    eta = np.asarray(state.eta, dtype=np.float32)
    temperature = np.asarray(state.temperature_prev, dtype=np.float32).reshape(shape)
    ever = np.asarray(host[1], dtype=bool).reshape(shape)
    q_down = np.asarray(host[5], dtype=np.float32).reshape(shape)
    exposure = np.asarray(host[9], dtype=np.float32).reshape(shape)
    diffusion = np.asarray(host[10], dtype=np.float32).reshape(shape)
    implanted = np.asarray(host[11], dtype=bool).reshape(shape)
    classified = classify_low_q_case(
        eta=eta,
        temperature_K=temperature,
        ever_liquid=ever,
        q_at_down_liquidus=q_down,
        amplitude_exposure=exposure,
        diffusion_integral_mm2=diffusion,
        implanted_cells=implanted,
        spacing_zyx_um=spacing_zyx_um,
        gradient_threshold_per_mm2=threshold,
        width_reference_um=width,
    )
    fields = classified["fields"]
    return {
        "step": int(step),
        "q": fields["q"],
        "gradient_energy_per_mm2": fields["gradient_energy_per_mm2"],
        "temperature_K": temperature,
        "ever_liquid": ever,
        "low_q_class": fields["low_q_class"],
        "dominant_orientation": np.argmax(
            eta.reshape(shape + (-1,)), axis=-1
        ).astype(np.int16),
        "classification_report": classified["report"],
    }


def run_three_dimensional_case(
    output_dir,
    density_m3,
    gradient_threshold_per_mm2,
    width_reference_um,
    *,
    grid="full",
    n_steps=N_STEPS,
    selected_frame_steps=SELECTED_FRAME_STEPS,
):
    """Run one fixed SS316L endpoint and record causal low-q histories."""
    if float(GAUSSIAN_FIXED["kinetic_scale"]) != 1.0:
        raise RuntimeError("3D liquid probe requires kinetic_scale=1.0")
    n_steps = int(n_steps)
    if n_steps <= 0 or n_steps % SEGMENT_STEPS:
        raise ValueError("n_steps must be positive and divisible by 50")
    selected = tuple(
        sorted(
            set(
                int(value)
                for value in selected_frame_steps
                if 0 < int(value) <= n_steps and int(value) % SEGMENT_STEPS == 0
            )
        )
    )
    if n_steps not in selected:
        selected = (*selected, n_steps)
    output_dir = Path(output_dir)
    reports_dir = output_dir / "reports"
    numpy_dir = output_dir / "numpy"
    vtk_dir = output_dir / "vtk"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    case = build_phase1_case(
        SIM_TO_REAL_CODE_EFFECTIVE,
        float(density_m3),
        FROZEN_RADIUS_UM,
        grid=grid,
    )
    if float(case["parameters"].kinetic_scale) != 1.0:
        raise RuntimeError("built case does not preserve kinetic_scale=1.0")
    _, raw_step = make_compact_sphere_stepper(
        case["config"], case["bank"], case["sphere_config"]
    )
    values = case["parameter_set"]["effective_ac"]
    m_g = float(values["m_g_J_per_mm3"])
    kappa_g = float(values["kappa_g_J_per_mm"])
    material = case["config"].material
    shape = tuple(int(value) for value in case["config"].grid_shape)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in case["config"].spacing[::-1]
    )

    def one_step(carry, step_index):
        (
            state,
            ever,
            first_up_liquidus,
            first_down_liquidus,
            first_down_solidus,
            q_down_liquidus,
            q_down_solidus,
            first_recovered,
            minimum_q_after_melt,
            amplitude_exposure,
            diffusion_integral,
            implanted_cells,
            q_up_liquidus,
        ) = carry
        previous_temperature = jnp.reshape(state.temperature_prev, (-1,))
        previous_q = jnp.sum(state.eta**2, axis=1)
        temperature = case["temperature_at_step"](
            step_index + 1, LASER_POWER_W
        )
        state_next, diagnostics = raw_step(
            state, temperature, case["parameters"]
        )
        current_temperature = jnp.reshape(temperature, (-1,))
        current_q = jnp.sum(state_next.eta**2, axis=1)
        liquid_now = current_temperature >= LIQUIDUS_TEMPERATURE_K
        ever_next = ever | liquid_now
        upward = (
            (first_up_liquidus < 0)
            & (previous_temperature < LIQUIDUS_TEMPERATURE_K)
            & liquid_now
        )
        downward_liquidus = (
            (first_down_liquidus < 0)
            & ever_next
            & (previous_temperature >= LIQUIDUS_TEMPERATURE_K)
            & (current_temperature < LIQUIDUS_TEMPERATURE_K)
        )
        downward_solidus = (
            (first_down_solidus < 0)
            & ever_next
            & (previous_temperature >= SOLIDUS_TEMPERATURE_K)
            & (current_temperature < SOLIDUS_TEMPERATURE_K)
        )
        step_number = step_index + 1
        up_next = jnp.where(upward, step_number, first_up_liquidus)
        down_liquidus_next = jnp.where(
            downward_liquidus, step_number, first_down_liquidus
        )
        down_solidus_next = jnp.where(
            downward_solidus, step_number, first_down_solidus
        )
        q_liquidus_next = jnp.where(
            downward_liquidus, current_q, q_down_liquidus
        )
        q_up_liquidus_next = jnp.where(upward, current_q, q_up_liquidus)
        q_solidus_next = jnp.where(
            downward_solidus, current_q, q_down_solidus
        )
        recovered_now = (
            (first_recovered < 0)
            & (down_liquidus_next >= 0)
            & (previous_q < LOW_Q_MAX)
            & (current_q >= LOW_Q_MAX)
        )
        recovered_next = jnp.where(
            recovered_now, step_number, first_recovered
        )
        minimum_next = jnp.where(
            ever_next,
            jnp.minimum(minimum_q_after_melt, current_q),
            minimum_q_after_melt,
        )
        midpoint_temperature = 0.5 * (
            previous_temperature + current_temperature
        )
        mobility = material.L0 * jnp.exp(
            -material.Qg
            / (
                jnp.maximum(midpoint_temperature, 1.0)
                * material.gas_const
            )
        )
        exposure_active = (
            (down_liquidus_next >= 0)
            & ever_next
            & (current_temperature < LIQUIDUS_TEMPERATURE_K)
        )
        dt_value = jnp.asarray(DT_S, dtype=current_q.dtype)
        m_g_value = jnp.asarray(m_g, dtype=current_q.dtype)
        kappa_g_value = jnp.asarray(kappa_g, dtype=current_q.dtype)
        amplitude_increment, diffusion_increment = recovery_exposure_increments(
            mobility.astype(current_q.dtype),
            dt_value,
            m_g_value,
            kappa_g_value,
        )
        exposure_next = amplitude_exposure + jnp.where(
            exposure_active,
            amplitude_increment,
            jnp.asarray(0.0, dtype=current_q.dtype),
        )
        diffusion_next = diffusion_integral + jnp.where(
            exposure_active,
            diffusion_increment,
            jnp.asarray(0.0, dtype=current_q.dtype),
        )
        written_now = (
            diagnostics.implantation.write_hard
            & (diagnostics.implantation.event_weight > 0.0)
        )
        return (
            state_next,
            ever_next,
            up_next,
            down_liquidus_next,
            down_solidus_next,
            q_liquidus_next,
            q_solidus_next,
            recovered_next,
            minimum_next,
            exposure_next,
            diffusion_next,
            implanted_cells | written_now,
            q_up_liquidus_next,
        ), None

    @jax.jit
    def run_segment(carry, start_step):
        return jax.lax.scan(
            one_step,
            carry,
            start_step + jnp.arange(SEGMENT_STEPS, dtype=jnp.int32),
        )[0]

    carry = _initial_carry(case)
    frames = []
    history_rows = []
    for start_step in range(0, n_steps, SEGMENT_STEPS):
        carry = run_segment(carry, jnp.asarray(start_step, dtype=jnp.int32))
        step = start_step + SEGMENT_STEPS
        if step not in selected:
            continue
        frame = _host_frame(
            carry,
            step,
            shape,
            spacing_zyx_um,
            gradient_threshold_per_mm2,
            width_reference_um,
        )
        frames.append(frame)
        row = {
            "step": int(step),
            "time_s": float(step * DT_S),
            "maximum_temperature_K": float(np.max(frame["temperature_K"])),
            **frame["classification_report"],
        }
        history_rows.append(row)
        print(
            json.dumps(
                {
                    "stage": "three_dimensional_frame",
                    "density_m3": float(density_m3),
                    "step": int(step),
                    "unresolved_fraction_in_remelt": row[
                        "unresolved_fraction_in_remelt"
                    ],
                    "bulk_fraction_in_remelt": row["bulk_fraction_in_remelt"],
                }
            ),
            flush=True,
        )

    host = jax.device_get(carry)
    state = host[0]
    eta = np.asarray(state.eta, dtype=np.float32)
    temperature = np.asarray(state.temperature_prev, dtype=np.float32).reshape(shape)
    ever = np.asarray(host[1], dtype=bool).reshape(shape)
    q_down_liquidus = np.asarray(host[5], dtype=np.float32).reshape(shape)
    q_down_solidus = np.asarray(host[6], dtype=np.float32).reshape(shape)
    exposure = np.asarray(host[9], dtype=np.float32).reshape(shape)
    diffusion = np.asarray(host[10], dtype=np.float32).reshape(shape)
    implanted = np.asarray(host[11], dtype=bool).reshape(shape)
    classified = classify_low_q_case(
        eta=eta,
        temperature_K=temperature,
        ever_liquid=ever,
        q_at_down_liquidus=q_down_liquidus,
        amplitude_exposure=exposure,
        diffusion_integral_mm2=diffusion,
        implanted_cells=implanted,
        spacing_zyx_um=spacing_zyx_um,
        gradient_threshold_per_mm2=gradient_threshold_per_mm2,
        width_reference_um=width_reference_um,
    )
    fields = classified["fields"]
    report = {
        "task": "SS316L full-grid low-q history classification",
        "case": _case_label(density_m3),
        "parameter_name": SIM_TO_REAL_CODE_EFFECTIVE,
        "kinetic_scale": 1.0,
        "density_m3": float(density_m3),
        "radius_um": FROZEN_RADIUS_UM,
        "grid": grid,
        "grid_shape_zyx": list(shape),
        "spacing_zyx_um": list(spacing_zyx_um),
        "power_W": float(case["power_W"]),
        "scan_velocity_mm_per_s": float(case["scan_velocity_mm_per_s"]),
        "requested_steps": n_steps,
        "actual_steps": n_steps,
        "actual_time_s": float(n_steps * DT_S),
        "early_stopping": False,
        "selected_frame_steps": list(selected),
        "raw_event_count": int(
            np.count_nonzero(np.asarray(state.hard.fired)[: case["stencil"].num_sites])
        ),
        "implanted_cell_count": int(np.count_nonzero(implanted)),
        "finite": bool(np.all(np.isfinite(eta))),
        "classification": classified["report"],
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
    }
    _write_json(reports_dir / "report.json", report)
    _write_csv(reports_dir / "history.csv", history_rows)
    _write_csv(reports_dir / "bulk_components.csv", classified["component_rows"])
    np.savez_compressed(
        numpy_dir / "final_fields.npz",
        eta=eta,
        q=fields["q"],
        gradient_energy_per_mm2=fields["gradient_energy_per_mm2"],
        temperature_K=temperature,
        ever_liquid=ever,
        final_solid=fields["final_solid"],
        low_q_class=fields["low_q_class"],
        first_up_liquidus_step=np.asarray(host[2], dtype=np.int32).reshape(shape),
        q_at_up_liquidus=np.asarray(host[12], dtype=np.float32).reshape(shape),
        first_down_liquidus_step=np.asarray(host[3], dtype=np.int32).reshape(shape),
        first_down_solidus_step=np.asarray(host[4], dtype=np.int32).reshape(shape),
        q_at_down_liquidus=q_down_liquidus,
        q_at_down_solidus=q_down_solidus,
        first_recovered_q05_step=np.asarray(host[7], dtype=np.int32).reshape(shape),
        minimum_q_after_melt=np.asarray(host[8], dtype=np.float32).reshape(shape),
        amplitude_exposure=exposure,
        diffusion_integral_mm2=diffusion,
        diffusion_length_um=fields["diffusion_length_um"],
        implanted_cells=implanted,
        distance_to_epitaxy_um=fields["distance_to_epitaxy_um"],
        distance_to_nucleus_um=fields["distance_to_nucleus_um"],
        nearest_source_distance_um=fields["nearest_source_distance_um"],
        required_amplitude_exposure=fields["required_amplitude_exposure"],
        no_deterministic_source=fields["no_deterministic_source"],
        insufficient_amplitude_exposure=fields[
            "insufficient_amplitude_exposure"
        ],
    )
    for frame in frames:
        np.savez_compressed(
            numpy_dir / f"derived_step_{int(frame['step']):05d}.npz",
            q=frame["q"],
            gradient_energy_per_mm2=frame["gradient_energy_per_mm2"],
            temperature_K=frame["temperature_K"],
            ever_liquid=frame["ever_liquid"],
            low_q_class=frame["low_q_class"],
            dominant_orientation=frame["dominant_orientation"],
        )
    export_probe_vtk_series(case, frames, vtk_dir, _case_label(density_m3))
    return {"report": report, "frames": frames, "classification": classified}


def run_endpoint_pair(
    output_dir,
    gradient_threshold_per_mm2,
    width_reference_um,
    *,
    grid="full",
    n_steps=N_STEPS,
    selected_frame_steps=SELECTED_FRAME_STEPS,
):
    """Run the no-nucleation and parent-density endpoints."""
    output_dir = Path(output_dir)
    cases = []
    for index, density in enumerate((0.0, PARENT_DENSITY_M3), start=2):
        label = _case_label(density)
        result = run_three_dimensional_case(
            output_dir / f"{index:02d}_3d_{label}",
            density,
            gradient_threshold_per_mm2,
            width_reference_um,
            grid=grid,
            n_steps=n_steps,
            selected_frame_steps=selected_frame_steps,
        )
        cases.append(result)
    return cases
