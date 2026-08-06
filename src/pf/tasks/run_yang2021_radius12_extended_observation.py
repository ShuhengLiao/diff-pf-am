"""Extend the fixed Yang2021 radius-12 site observations to thermal end.

This diagnostic preserves the official +500 local gate and cannot construct a
population bank or run a population simulation.  It only distinguishes delayed
recovery from persistent subcritical shrinkage at the three fixed seed-0 sites.
"""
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
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
    _descendant_mask,
    _one_site_bank,
    _sphere,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    Q_WRITE_MAX,
    SHARED_SITES,
    _exact_problem,
    _radius12_sphere,
    _validate_shared_sites,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    YANG_PHASE_BETA,
    ProbeMetadata,
    _empty_metadata,
    _make_control_stepper,
    _make_d2_stepper,
)


OBSERVATION_STEPS = (0, 50, 200, 500, 1000, 2000)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_site(
    problem,
    site,
    sphere,
    parameters,
    zeta_parameters,
    numpy_dir,
    stepper_factory=_make_d2_stepper,
):
    bank = _one_site_bank(problem["bank"], site["site_id"])
    initialize, treatment_step, stencil = stepper_factory(
        problem["config"],
        bank,
        sphere,
        zeta_parameters,
        q_write_max=Q_WRITE_MAX,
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
    metadata = _empty_metadata(treatment.eta.shape[0], treatment.eta.dtype)
    site_linear = int(site["linear_index"])

    def pair_step(treatment_state, control_state, values, step_id):
        temperature = temperature_at_step(step_id, thermal)
        treatment_next, diagnostic = treatment_step(
            treatment_state, temperature, parameters
        )
        control_next = control_step(control_state, temperature, parameters)
        implanted = jnp.any(diagnostic.event_now)
        captured = jnp.any(diagnostic.captured_now)
        decision = implanted | captured
        first = decision & (values.decision_step < 0)
        support_now = (diagnostic.event_weight > 0.0) & diagnostic.write_hard
        return treatment_next, control_next, ProbeMetadata(
            decision_step=jnp.where(first, step_id, values.decision_step),
            terminal_code=jnp.where(
                first, jnp.where(implanted, 1, 2), values.terminal_code
            ),
            event_temperature=jnp.where(
                first,
                jnp.reshape(temperature, (-1,))[site_linear],
                values.event_temperature,
            ),
            event_q_center=jnp.where(
                first, diagnostic.q_before[site_linear], values.event_q_center
            ),
            q_event=jnp.where(first, diagnostic.q_before, values.q_event),
            zeta_before_event=jnp.where(
                first, diagnostic.zeta_before_write, values.zeta_before_event
            ),
            zeta_after_event=jnp.where(
                first, diagnostic.zeta_after_write, values.zeta_after_event
            ),
            written_support=values.written_support | support_now,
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

    current_step = 0
    decision_step = -1
    while current_step < N_STEPS:
        start_values = treatment, control, metadata
        next_values = run_chunk(
            treatment,
            control,
            metadata,
            jnp.asarray(current_step, dtype=jnp.int32),
        )
        decision_step = int(
            np.asarray(jax.device_get(next_values[2].decision_step))
        )
        if decision_step < 0:
            treatment, control, metadata = next_values
            current_step += CHUNK
            continue
        treatment, control, metadata = start_values
        while current_step < decision_step:
            current_step += 1
            treatment, control, metadata = pair_step_jit(
                treatment,
                control,
                metadata,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
        break

    metadata_host = jax.device_get(metadata)
    terminal_code = int(np.asarray(metadata_host.terminal_code))
    if terminal_code != 1:
        return {
            "site_panel_index": int(site["panel_index"]),
            "clearance_class": site["clearance_class"],
            "site_id": int(site["site_id"]),
            "decision_step": int(np.asarray(metadata_host.decision_step)),
            "terminal": {0: "unresolved", 2: "captured"}[terminal_code],
            "official_500_pass": False,
            "extended_outcome": "not_implanted",
            "observations": [],
        }

    shape = tuple(int(value) for value in problem["config"].grid_shape)
    orientation = int(site["orientation"])
    y_index = int(site["coordinate_zyx"][1])
    written_support = np.asarray(metadata_host.written_support, dtype=bool)
    requested = {
        step for step in OBSERVATION_STEPS if decision_step + step <= N_STEPS
    }
    observation_rows = []
    descendant_sections = []
    q_sections = []
    control_q_sections = []
    stored_relative_steps = []

    def observe(relative_step, label):
        eta, zeta, control_eta = jax.device_get(
            (treatment.eta, treatment.zeta, control.eta)
        )
        descendant, q, control_q, _ = _descendant_mask(
            eta,
            control_eta,
            written_support,
            orientation,
            shape,
        )
        count = int(np.count_nonzero(descendant))
        observation_rows.append(
            {
                "site_panel_index": int(site["panel_index"]),
                "clearance_class": site["clearance_class"],
                "relative_step": int(relative_step),
                "absolute_step": int(decision_step + relative_step),
                "observation": label,
                "descendant_visible_cell_count": count,
                "support_zeta_mean": float(np.mean(np.asarray(zeta)[written_support])),
            }
        )
        stored_relative_steps.append(int(relative_step))
        descendant_sections.append(descendant[:, y_index, :])
        q_sections.append(q[:, y_index, :].astype(np.float32))
        control_q_sections.append(control_q[:, y_index, :].astype(np.float32))

    observe(0, "+0")
    next_requested = sorted(requested - {0})
    final_relative_step = N_STEPS - decision_step
    target_relative_steps = sorted(
        set(next_requested) | {final_relative_step}
    )
    for target_relative in target_relative_steps:
        target_absolute = decision_step + target_relative
        while current_step + CHUNK <= target_absolute:
            treatment, control, metadata = run_chunk(
                treatment,
                control,
                metadata,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
            current_step += CHUNK
        while current_step < target_absolute:
            current_step += 1
            treatment, control, metadata = pair_step_jit(
                treatment,
                control,
                metadata,
                jnp.asarray(current_step, dtype=jnp.int32),
            )
        label = "thermal_end" if target_relative == final_relative_step else f"+{target_relative}"
        observe(target_relative, label)

    prefix = f"site{int(site['panel_index']):02d}_extended"
    np.savez_compressed(
        numpy_dir / f"{prefix}.npz",
        relative_steps=np.asarray(stored_relative_steps, dtype=np.int32),
        descendant_xz=np.asarray(descendant_sections, dtype=bool),
        q_xz=np.asarray(q_sections, dtype=np.float32),
        control_q_xz=np.asarray(control_q_sections, dtype=np.float32),
        written_support=written_support,
        site_coordinate_zyx=np.asarray(site["coordinate_zyx"], dtype=np.int32),
    )
    counts = {
        int(row["relative_step"]): int(row["descendant_visible_cell_count"])
        for row in observation_rows
    }
    initial_count = counts[0]
    official_500_pass = bool(counts.get(500, 0) >= initial_count)
    final_count = counts[final_relative_step]
    recovered_steps = [
        step
        for step in sorted(counts)
        if step > 500 and counts[step] >= initial_count
    ]
    if final_count >= initial_count:
        extended_outcome = "delayed_recovery"
    elif final_count > 0:
        extended_outcome = "persistent_but_subcritical"
    else:
        extended_outcome = "extinct"
    return {
        "site_panel_index": int(site["panel_index"]),
        "clearance_class": site["clearance_class"],
        "site_id": int(site["site_id"]),
        "linear_index": site_linear,
        "coordinate_zyx": list(site["coordinate_zyx"]),
        "orientation": orientation,
        "decision_step": decision_step,
        "event_temperature_K": float(np.asarray(metadata_host.event_temperature)),
        "terminal": "implanted",
        "initial_descendant_cell_count": initial_count,
        "official_500_descendant_cell_count": counts.get(500),
        "official_500_pass": official_500_pass,
        "thermal_end_relative_step": final_relative_step,
        "thermal_end_descendant_cell_count": final_count,
        "first_sampled_recovery_after_500": (
            recovered_steps[0] if recovered_steps else None
        ),
        "extended_outcome": extended_outcome,
        "observations": observation_rows,
    }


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

    common_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=_sphere(),
    )
    _validate_shared_sites(common_problem)
    problem, parameters, zeta_parameters, coefficients = _exact_problem(
        common_problem
    )
    sphere = _radius12_sphere()
    site_reports = []
    observation_rows = []
    for site in SHARED_SITES:
        site_report = _run_site(
            problem,
            site,
            sphere,
            parameters,
            zeta_parameters,
            numpy_dir,
        )
        site_reports.append(site_report)
        observation_rows.extend(site_report["observations"])
        print(json.dumps({"extended_site": site_report}), flush=True)

    official_passing_count = int(
        sum(row["official_500_pass"] for row in site_reports)
    )
    delayed_recovery_count = int(
        sum(row["extended_outcome"] == "delayed_recovery" for row in site_reports)
    )
    report = {
        "task": "fixed Yang2021 radius-12 extended site observation",
        "complete": True,
        "hard_forward_only": True,
        "population_bank_constructed": False,
        "population_executed": False,
        "official_gate_changed": False,
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": float(zeta_parameters.L_p),
            "zeta_phase_center_K": 1609.0,
            "zeta_phase_beta": YANG_PHASE_BETA,
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "q_write_max": Q_WRITE_MAX,
            "ac_substeps": int(sphere.ac_substeps),
        },
        "observation_steps": list(OBSERVATION_STEPS),
        "official_500_gate": {
            "pass": bool(official_passing_count >= 2),
            "passing_site_count": official_passing_count,
            "required_site_count": 2,
        },
        "extended_diagnostic": {
            "delayed_recovery_site_count": delayed_recovery_count,
            "persistent_subcritical_site_count": int(
                sum(
                    row["extended_outcome"] == "persistent_but_subcritical"
                    for row in site_reports
                )
            ),
            "extinct_site_count": int(
                sum(row["extended_outcome"] == "extinct" for row in site_reports)
            ),
        },
        "sites": site_reports,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    _write_csv(reports_dir / "extended_observations.csv", observation_rows)
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    report = run(arguments.out_dir)
    print(
        json.dumps(
            {
                "complete": report["complete"],
                "official_500_gate_pass": report["official_500_gate"]["pass"],
                "extended_diagnostic": report["extended_diagnostic"],
                "population_executed": report["population_executed"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
