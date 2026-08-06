"""Run a fixed-physics CET history probe with pre-event q/zeta and owner IDs."""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.independent_zeta.operational_cet import (
    substrate_connected_columnar_mask,
)
from src.pf.independent_zeta.overlapping_compact import (
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
)
from src.pf.independent_zeta.owner_tracking import (
    descendant_mask_from_summary,
    owner_event_step_grid,
    unique_nucleus_owner_map,
)
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    Q_WRITE_MAX,
    _exact_problem,
    _radius12_sphere,
)
from src.pf.tasks.run_yang2021_radius12_overlapping_population import (
    _make_overlap_d2_stepper,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    YANG_PHASE_BETA,
    _make_control_stepper,
)


PRE_EVENT_Q_MAX = 0.1
PRE_EVENT_ZETA_MAX = 0.05


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _reduced_fields(treatment, control, shape):
    eta = treatment.eta
    control_eta = control.eta
    q = jnp.sum(eta**2, axis=1)
    phi = jnp.clip(jnp.sum(eta, axis=1), 0.0, 1.0)
    dominant = jnp.argmax(eta, axis=1)
    flat = jnp.arange(eta.shape[0])
    dominant_delta = (
        eta[flat, dominant] ** 2 - control_eta[flat, dominant] ** 2
    )
    return jax.device_get(
        (
            jnp.reshape(q, shape),
            jnp.reshape(phi, shape),
            jnp.reshape(dominant, shape),
            jnp.reshape(dominant_delta, shape),
            jnp.reshape(treatment.zeta, shape),
            jnp.reshape(control.zeta, shape),
        )
    )


def _owner_rows(
    owner,
    qualified,
    pre_q,
    pre_zeta,
    fired,
    event_step,
    event_temperature,
    orientations,
):
    rows = []
    for site_index in np.flatnonzero(fired):
        owner_id = int(site_index) + 1
        mask = owner == owner_id
        count = int(np.count_nonzero(mask))
        qualified_count = int(np.count_nonzero(qualified & mask))
        if count:
            q_values = pre_q[mask]
            zeta_values = pre_zeta[mask]
            q_min, q_median, q_max = (
                float(np.min(q_values)),
                float(np.median(q_values)),
                float(np.max(q_values)),
            )
            zeta_min, zeta_median, zeta_max = (
                float(np.min(zeta_values)),
                float(np.median(zeta_values)),
                float(np.max(zeta_values)),
            )
        else:
            q_min = q_median = q_max = None
            zeta_min = zeta_median = zeta_max = None
        rows.append(
            {
                "owner_id": owner_id,
                "site_index": int(site_index),
                "orientation": int(orientations[site_index]),
                "event_step": int(event_step[site_index]),
                "event_temperature_K": float(event_temperature[site_index]),
                "final_descendant_cells": count,
                "qualified_descendant_cells": qualified_count,
                "qualified_fraction": float(qualified_count / max(count, 1)),
                "pre_event_q_min": q_min,
                "pre_event_q_median": q_median,
                "pre_event_q_max": q_max,
                "pre_event_zeta_min": zeta_min,
                "pre_event_zeta_median": zeta_median,
                "pre_event_zeta_max": zeta_max,
            }
        )
    return rows


def run(reference_npz, out_dir, frame_stride, proposal_density_m3):
    reference_npz = Path(reference_npz)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.rglob("*")):
        live_log = out_dir / "logs" / "run.log"
        if any(path.is_file() and path != live_log for path in out_dir.rglob("*")):
            raise FileExistsError(f"refusing to overwrite nonempty {out_dir}")
    if frame_stride <= 0 or frame_stride % CHUNK:
        raise ValueError(f"frame_stride must be a positive multiple of {CHUNK}")
    reports_dir = out_dir / "reports"
    numpy_dir = out_dir / "numpy"
    reports_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    sphere = _radius12_sphere()
    common_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=proposal_density_m3,
        sphere_config=sphere,
    )
    problem, parameters, zeta_parameters, coefficients = _exact_problem(
        common_problem
    )
    overlap_bank = build_overlap_permitting_bank(
        problem["config"],
        sphere,
        problem["initial_orientation_indices"],
        proposal_density_m3,
        seed=0,
    )
    problem["bank"] = overlap_bank
    problem["sphere_config"] = sphere
    stencil = build_overlap_permitting_stencil(
        problem["config"], overlap_bank, sphere
    )
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )

    with np.load(reference_npz) as reference:
        reference_fields = {
            name: np.asarray(reference[name]) for name in reference.files
        }
    count = int(stencil.num_sites)
    fired_reference = reference_fields["fired"].astype(bool)
    event_step_reference = reference_fields["event_step"].astype(np.int32)
    event_temperature_reference = reference_fields[
        "event_temperature_K"
    ].astype(np.float32)
    np.testing.assert_array_equal(
        np.asarray(stencil.site_linear_indices[:count]),
        reference_fields["site_linear_indices"],
    )
    np.testing.assert_array_equal(
        np.asarray(stencil.orientations[:count]),
        reference_fields["site_orientations"],
    )
    final_descendant_reference = reference_fields["equiaxed"].astype(bool)
    full_final_descendant = descendant_mask_from_summary(
        reference_fields["dominant"],
        reference_fields["final_solid"],
        reference_fields["dominant_eta2_control_delta"],
        fired_reference,
        stencil,
    )
    if np.any(final_descendant_reference & ~full_final_descendant):
        raise RuntimeError("saved track descendants disagree with full descendant mask")
    full_final_owner = unique_nucleus_owner_map(
        full_final_descendant,
        reference_fields["dominant"],
        fired_reference,
        stencil,
    )
    final_owner = np.where(
        final_descendant_reference, full_final_owner, 0
    ).astype(np.int32)
    if np.any(final_descendant_reference & (final_owner == 0)):
        raise RuntimeError("some final descendants have no unique owner")
    target_event_step = owner_event_step_grid(
        final_owner, event_step_reference
    )

    initialize, treatment_step, run_stencil = _make_overlap_d2_stepper(
        problem["config"],
        problem["bank"],
        sphere,
        zeta_parameters,
        q_write_max=Q_WRITE_MAX,
    )
    np.testing.assert_array_equal(
        np.asarray(run_stencil.site_linear_indices),
        np.asarray(stencil.site_linear_indices),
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
    model = problem["config"]
    initial_temperature = temperature_at_step(0, thermal)
    treatment = initialize(problem["initial_eta"], initial_temperature)
    control = initialize_control(problem["initial_eta"], initial_temperature)
    initial_q = jnp.sum(treatment.eta**2, axis=1)
    minimum_q = initial_q
    minimum_zeta = treatment.zeta
    first_strict_history_step = jnp.full(
        initial_q.shape, -1, dtype=jnp.int32
    )
    pre_event_minimum_q = jnp.full_like(initial_q, jnp.nan)
    pre_event_minimum_zeta = jnp.full_like(treatment.zeta, jnp.nan)
    target_event_step_device = jnp.asarray(
        target_event_step.reshape(-1), dtype=jnp.int32
    )
    ever_liquid = jnp.zeros((treatment.eta.shape[0],), dtype=bool)
    event_step = jnp.full(
        (stencil.num_padded_sites,), -1, dtype=jnp.int32
    )
    event_temperature = jnp.full(
        (stencil.num_padded_sites,), jnp.nan, dtype=initial_temperature.dtype
    )

    @jax.jit
    def run_chunk(
        treatment_state,
        control_state,
        melted,
        minimum_q_value,
        minimum_zeta_value,
        first_strict_step_value,
        captured_q,
        captured_zeta,
        first_step,
        first_temperature,
        step_start,
    ):
        def body(carry, offset):
            (
                values,
                control_values,
                melted_value,
                q_minimum,
                zeta_minimum,
                first_strict_step,
                q_before_owner_event,
                zeta_before_owner_event,
                steps,
                temperatures,
            ) = carry
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            values, diagnostic = treatment_step(values, temperature, parameters)
            control_values = control_step(control_values, temperature, parameters)
            q_minimum = jnp.minimum(q_minimum, diagnostic.q_before)
            zeta_minimum = jnp.minimum(
                zeta_minimum, diagnostic.zeta_before_write
            )
            strict_history = (
                (q_minimum < PRE_EVENT_Q_MAX)
                & (zeta_minimum < PRE_EVENT_ZETA_MAX)
            )
            first_strict_step = jnp.where(
                strict_history & (first_strict_step < 0),
                current_step,
                first_strict_step,
            )
            capture = target_event_step_device == current_step
            q_before_owner_event = jnp.where(
                capture, q_minimum, q_before_owner_event
            )
            zeta_before_owner_event = jnp.where(
                capture, zeta_minimum, zeta_before_owner_event
            )
            temperature_flat = jnp.reshape(temperature, (-1,))
            first_event = diagnostic.event_now & (steps < 0)
            site_temperature = temperature_flat[stencil.site_linear_indices]
            return (
                values,
                control_values,
                melted_value
                | (temperature_flat >= model.nucleation.liquidus_temperature),
                q_minimum,
                zeta_minimum,
                first_strict_step,
                q_before_owner_event,
                zeta_before_owner_event,
                jnp.where(first_event, current_step, steps),
                jnp.where(first_event, site_temperature, temperatures),
            ), None

        return jax.lax.scan(
            body,
            (
                treatment_state,
                control_state,
                melted,
                minimum_q_value,
                minimum_zeta_value,
                first_strict_step_value,
                captured_q,
                captured_zeta,
                first_step,
                first_temperature,
            ),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    frame_steps = []
    dominant_frames = []
    solid_frames = []
    liquid_frames = []
    ever_liquid_frames = []
    descendant_frames = []
    owner_frames = []

    def capture_frame(step):
        q, phi, dominant, delta, zeta, _ = _reduced_fields(
            treatment, control, shape
        )
        fired_now = np.asarray(jax.device_get(treatment.fired), dtype=bool)
        melted_now = np.asarray(jax.device_get(ever_liquid), dtype=bool).reshape(
            shape
        )
        solid = np.asarray(phi >= SOLID_PHI_MIN, dtype=bool)
        descendants = descendant_mask_from_summary(
            dominant,
            solid,
            delta,
            fired_now,
            stencil,
        ) & melted_now
        retrospective_owner = np.where(
            descendants & (target_event_step >= 0) & (target_event_step <= step),
            final_owner,
            0,
        )
        frame_steps.append(int(step))
        dominant_frames.append(np.asarray(dominant, dtype=np.uint8))
        solid_frames.append(solid)
        liquid_frames.append(np.asarray(zeta < 0.5, dtype=bool))
        ever_liquid_frames.append(melted_now)
        descendant_frames.append(descendants)
        owner_frames.append(retrospective_owner.astype(np.int16))
        print(
            json.dumps(
                {
                    "history_frame_step": int(step),
                    "solid_cells": int(np.count_nonzero(solid)),
                    "liquid_cells": int(np.count_nonzero(zeta < 0.5)),
                    "descendant_cells": int(np.count_nonzero(descendants)),
                    "active_owner_count": int(
                        np.unique(retrospective_owner[retrospective_owner > 0]).size
                    ),
                }
            ),
            flush=True,
        )

    capture_frame(0)
    for step_start in range(0, N_STEPS, CHUNK):
        (
            treatment,
            control,
            ever_liquid,
            minimum_q,
            minimum_zeta,
            first_strict_history_step,
            pre_event_minimum_q,
            pre_event_minimum_zeta,
            event_step,
            event_temperature,
        ) = run_chunk(
            treatment,
            control,
            ever_liquid,
            minimum_q,
            minimum_zeta,
            first_strict_history_step,
            pre_event_minimum_q,
            pre_event_minimum_zeta,
            event_step,
            event_temperature,
            jnp.asarray(step_start, dtype=jnp.int32),
        )
        completed = step_start + CHUNK
        if completed % frame_stride == 0 or completed == N_STEPS:
            capture_frame(completed)

    event_step_actual = np.asarray(jax.device_get(event_step[:count]))
    event_temperature_actual = np.asarray(
        jax.device_get(event_temperature[:count])
    )
    fired_actual = np.asarray(jax.device_get(treatment.fired[:count]), dtype=bool)
    captured_actual = np.asarray(
        jax.device_get(treatment.captured[:count]), dtype=bool
    )
    np.testing.assert_array_equal(fired_actual, fired_reference)
    np.testing.assert_array_equal(
        event_step_actual[fired_actual], event_step_reference[fired_reference]
    )
    np.testing.assert_allclose(
        event_temperature_actual[fired_actual],
        event_temperature_reference[fired_reference],
        rtol=0.0,
        atol=0.0,
    )

    pre_q = np.asarray(jax.device_get(pre_event_minimum_q)).reshape(shape)
    pre_zeta = np.asarray(jax.device_get(pre_event_minimum_zeta)).reshape(shape)
    history_min_q = np.asarray(jax.device_get(minimum_q)).reshape(shape)
    history_min_zeta = np.asarray(jax.device_get(minimum_zeta)).reshape(shape)
    first_strict_step = np.asarray(
        jax.device_get(first_strict_history_step)
    ).reshape(shape)
    owned = final_owner > 0
    if np.any(~np.isfinite(pre_q[owned])) or np.any(~np.isfinite(pre_zeta[owned])):
        raise RuntimeError("pre-event history was not captured for every owner cell")
    fully_liquid_before_owner = (
        owned
        & (pre_q < PRE_EVENT_Q_MAX)
        & (pre_zeta < PRE_EVENT_ZETA_MAX)
    )
    qualified_descendant = (
        final_descendant_reference & fully_liquid_before_owner
    )
    eventual_strict_history = first_strict_step >= 0
    gate_failed_descendant = (
        final_descendant_reference & ~qualified_descendant
    )
    late_strict_descendant = (
        gate_failed_descendant
        & eventual_strict_history
        & (first_strict_step > target_event_step)
    )
    never_strict_descendant = (
        gate_failed_descendant & ~eventual_strict_history
    )

    final_q, final_phi, final_dominant, final_delta, final_zeta, control_zeta = (
        _reduced_fields(treatment, control, shape)
    )
    final_solid = final_phi >= SOLID_PHI_MIN
    melted_final = np.asarray(jax.device_get(ever_liquid), dtype=bool).reshape(shape)
    track_solid = final_solid & melted_final
    original_columnar = substrate_connected_columnar_mask(
        final_solid, melted_final, final_descendant_reference
    )
    qualified_columnar = substrate_connected_columnar_mask(
        final_solid, melted_final, qualified_descendant
    )
    gate_failed_channel = gate_failed_descendant & qualified_columnar
    late_fillable_channel = gate_failed_channel & late_strict_descendant
    never_fillable_channel = gate_failed_channel & never_strict_descendant
    original_topology, _ = cet_topology_metrics(
        final_descendant_reference,
        original_columnar,
        track_solid,
        spacing,
    )
    qualified_topology, qualified_sections = cet_topology_metrics(
        qualified_descendant,
        qualified_columnar,
        track_solid,
        spacing,
    )

    owner_frame_array = np.stack(owner_frames)
    qualified_frame_array = (
        (owner_frame_array > 0) & fully_liquid_before_owner[None, ...]
    )
    frame_rows = []
    for frame_index, step in enumerate(frame_steps):
        descendants = descendant_frames[frame_index]
        qualified_frame = qualified_frame_array[frame_index]
        frame_rows.append(
            {
                "frame": frame_index,
                "step": int(step),
                "liquid_cells": int(np.count_nonzero(liquid_frames[frame_index])),
                "track_solid_cells": int(
                    np.count_nonzero(
                        solid_frames[frame_index] & ever_liquid_frames[frame_index]
                    )
                ),
                "descendant_cells": int(np.count_nonzero(descendants)),
                "qualified_descendant_cells": int(
                    np.count_nonzero(qualified_frame)
                ),
                "active_owner_count": int(
                    np.unique(owner_frame_array[frame_index][owner_frame_array[frame_index] > 0]).size
                ),
            }
        )
    owner_rows = _owner_rows(
        final_owner,
        qualified_descendant,
        pre_q,
        pre_zeta,
        fired_actual,
        event_step_actual,
        event_temperature_actual,
        np.asarray(stencil.orientations[:count]),
    )

    np.savez_compressed(
        numpy_dir / "seed00_cet_history_owner_probe.npz",
        final_owner_id=final_owner.astype(np.int16),
        owner_event_step=target_event_step,
        pre_event_min_q=pre_q.astype(np.float32),
        pre_event_min_zeta=pre_zeta.astype(np.float32),
        history_min_q=history_min_q.astype(np.float32),
        history_min_zeta=history_min_zeta.astype(np.float32),
        first_strict_history_step=first_strict_step,
        fully_liquid_before_owner=fully_liquid_before_owner,
        eventual_strict_history=eventual_strict_history,
        final_descendant=final_descendant_reference,
        qualified_descendant=qualified_descendant,
        gate_failed_descendant=gate_failed_descendant,
        late_strict_descendant=late_strict_descendant,
        never_strict_descendant=never_strict_descendant,
        gate_failed_columnar_channel=gate_failed_channel,
        late_fillable_channel=late_fillable_channel,
        never_fillable_channel=never_fillable_channel,
        original_operational_columnar=original_columnar,
        qualified_operational_columnar=qualified_columnar,
        final_q=np.asarray(final_q, dtype=np.float32),
        final_zeta=np.asarray(final_zeta, dtype=np.float32),
        final_phi=np.asarray(final_phi, dtype=np.float32),
        final_dominant=np.asarray(final_dominant, dtype=np.uint8),
        final_dominant_eta2_control_delta=np.asarray(final_delta, dtype=np.float32),
        control_zeta=np.asarray(control_zeta, dtype=np.float32),
        ever_liquid=melted_final,
        track_solid=track_solid,
        fired=fired_actual,
        captured=captured_actual,
        event_step=event_step_actual,
        event_temperature_K=event_temperature_actual,
        site_linear_indices=np.asarray(stencil.site_linear_indices[:count]),
        site_orientations=np.asarray(stencil.orientations[:count]),
    )
    np.savez_compressed(
        numpy_dir / "seed00_cet_3d_frames.npz",
        frame_steps=np.asarray(frame_steps, dtype=np.int32),
        dominant=np.stack(dominant_frames),
        solid=np.stack(solid_frames),
        liquid=np.stack(liquid_frames),
        ever_liquid=np.stack(ever_liquid_frames),
        descendant=np.stack(descendant_frames),
        owner_id=owner_frame_array,
        qualified_descendant=qualified_frame_array,
    )
    _write_csv(reports_dir / "seed00_owner_summary.csv", owner_rows)
    _write_csv(reports_dir / "seed00_history_frames.csv", frame_rows)
    _write_csv(
        reports_dir / "seed00_qualified_cet_sections.csv", qualified_sections
    )

    final_count = int(np.count_nonzero(final_descendant_reference))
    qualified_count = int(np.count_nonzero(qualified_descendant))
    upper = np.zeros(shape, dtype=bool)
    upper[int(np.ceil(150.0 / spacing[0])) :, :, :] = True
    report = {
        "task": "seed-0 CET pre-event q/zeta and unique-owner probe",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "physics_parameters_changed": False,
        "reference_npz": str(reference_npz),
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": float(zeta_parameters.L_p),
            "zeta_phase_center_K": 1609.0,
            "zeta_phase_beta": YANG_PHASE_BETA,
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "q_write_max": Q_WRITE_MAX,
            "ac_substeps": int(sphere.ac_substeps),
            "proposal_density_m3": float(proposal_density_m3),
            "bank_seed": 0,
        },
        "history_gate": {
            "definition": (
                "For each final descendant cell, retrospectively assign one "
                "fired embryo owner and capture that cell's cumulative minimum "
                "treatment q and zeta immediately before the owner's event."
            ),
            "pre_event_q_max": PRE_EVENT_Q_MAX,
            "pre_event_zeta_max": PRE_EVENT_ZETA_MAX,
            "strict_less_than": True,
        },
        "owner_definition": (
            "One-based fired site ID; same-orientation connected descendants "
            "are partitioned by nearest actual written-support source."
        ),
        "event_reproduction_exact": True,
        "fired_site_count": int(np.count_nonzero(fired_actual)),
        "final_owner_count": int(np.unique(final_owner[final_owner > 0]).size),
        "final_descendant_cell_count": final_count,
        "qualified_descendant_cell_count": qualified_count,
        "qualified_descendant_fraction": float(
            qualified_count / max(final_count, 1)
        ),
        "gate_failed_descendant_cell_count": int(
            np.count_nonzero(gate_failed_descendant)
        ),
        "late_strict_descendant_cell_count": int(
            np.count_nonzero(late_strict_descendant)
        ),
        "never_strict_descendant_cell_count": int(
            np.count_nonzero(never_strict_descendant)
        ),
        "gate_failed_columnar_channel_cell_count": int(
            np.count_nonzero(gate_failed_channel)
        ),
        "late_fillable_channel_cell_count": int(
            np.count_nonzero(late_fillable_channel)
        ),
        "never_fillable_channel_cell_count": int(
            np.count_nonzero(never_fillable_channel)
        ),
        "upper_descendant_cell_count": int(
            np.count_nonzero(final_descendant_reference & upper)
        ),
        "upper_qualified_descendant_cell_count": int(
            np.count_nonzero(qualified_descendant & upper)
        ),
        "original_operational_topology": original_topology,
        "qualified_operational_topology": qualified_topology,
        "qualified_operational_cet": bool(qualified_topology["pass"]),
        "frame_count": len(frame_steps),
        "frame_stride": int(frame_stride),
        "elapsed_seconds": float(time.perf_counter() - started),
        "devices": [str(device) for device in jax.devices()],
        "interpretation_limits": [
            (
                "Owner IDs are a deterministic retrospective spatial partition, "
                "not an additional phase-field degree of freedom."
            ),
            (
                "The q/zeta gate tests loss of local phase-field memory before "
                "the assigned owner's event; it does not calibrate experimental "
                "nucleation density or grain size."
            ),
        ],
        "artifacts": {
            "history_npz": str(
                numpy_dir / "seed00_cet_history_owner_probe.npz"
            ),
            "animation_frames_npz": str(
                numpy_dir / "seed00_cet_3d_frames.npz"
            ),
            "owner_summary_csv": str(
                reports_dir / "seed00_owner_summary.csv"
            ),
            "frame_metrics_csv": str(
                reports_dir / "seed00_history_frames.csv"
            ),
            "qualified_sections_csv": str(
                reports_dir / "seed00_qualified_cet_sections.csv"
            ),
        },
    }
    report_path = reports_dir / "seed00_cet_history_owner_probe_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"final_history_owner_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-npz", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--frame-stride", type=int, default=200)
    parser.add_argument(
        "--proposal-density-m3",
        type=float,
        default=PROPOSAL_DENSITY_M3,
    )
    arguments = parser.parse_args()
    run(
        arguments.reference_npz,
        arguments.out_dir,
        arguments.frame_stride,
        arguments.proposal_density_m3,
    )


if __name__ == "__main__":
    main()
