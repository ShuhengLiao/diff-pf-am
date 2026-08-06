"""Decompose the implanted-nucleus edge RHS and probe its critical radius.

This is an isolated hard-forward diagnostic. It does not modify or connect to
the default solver. The fixed seed-0 high-clearance site is evaluated with the
current D3 parameters at 8 um and the exact Yang2021 parameters at 8, 10, and
12 um. All cases keep the thermal history, orientation, threshold, interface
width, q write ceiling, and AC substeps fixed.
"""

import argparse
import csv
import json
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import GaussianMaterialConfig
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
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    _calibrate,
    yang2021_coefficients,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    INTERFACE_Q_MAX,
    YANG_PHASE_BETA,
    _make_control_stepper,
    _make_d2_stepper,
)


CHECKPOINTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)
DESCENDANT_CHECKPOINTS = (0, 50, 100, 200, 500)
COMPONENT_NAMES = (
    "double_well",
    "curvature",
    "liquid_penalty",
    "grain_competition",
)
RADII_UM = (8.0, 10.0, 12.0)
EDGE_ETA_MIN = 0.1
EDGE_ETA_MAX = 0.9


class EventMetadata(NamedTuple):
    event_step: jax.Array
    written_support: jax.Array


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _local_ball(model, coordinate_zyx, radius_um):
    shape = tuple(int(value) for value in model.grid_shape)
    spacing_zyx_um = (
        1000.0 * float(model.spacing[2]),
        1000.0 * float(model.spacing[1]),
        1000.0 * float(model.spacing[0]),
    )
    zz, yy, xx = np.indices(shape)
    center = np.asarray(coordinate_zyx, dtype=float)
    distance = np.sqrt(
        ((zz - center[0]) * spacing_zyx_um[0]) ** 2
        + ((yy - center[1]) * spacing_zyx_um[1]) ** 2
        + ((xx - center[2]) * spacing_zyx_um[2]) ** 2
    )
    limit = float(radius_um) + 2.0 * INTERFACE_WIDTH_UM
    return distance <= limit, distance


def _metric_function(model, parameters, orientation, local_ball):
    dt = jnp.asarray(float(model.dt), dtype=jnp.float32)
    kinetic_scale = jnp.asarray(parameters.kinetic_scale, dtype=jnp.float32)
    local = jnp.asarray(local_ball.reshape(-1))

    def metrics(eta, zeta, control_eta, control_zeta, temperature):
        treatment = isotropic_eta_rhs_components(
            eta, temperature, zeta, model, parameters
        )
        control = isotropic_eta_rhs_components(
            control_eta, temperature, control_zeta, model, parameters
        )
        eta_target = eta[:, orientation]
        control_target = control_eta[:, orientation]
        q = jnp.sum(eta**2, axis=1)
        dominant = jnp.argmax(eta, axis=1)
        excess = eta_target**2 - control_target**2
        candidate = (
            local
            & (dominant == orientation)
            & (excess > TARGET_INCREMENT_MIN)
        )
        edge = (
            candidate
            & (eta_target >= EDGE_ETA_MIN)
            & (eta_target <= EDGE_ETA_MAX)
        )
        edge_weight = edge.astype(eta.dtype)
        local_weight = local.astype(eta.dtype)
        edge_count = jnp.sum(edge_weight)
        edge_denom = jnp.maximum(edge_count, 1.0)
        local_count = jnp.maximum(jnp.sum(local_weight), 1.0)
        values = {
            "edge_cell_count": edge_count.astype(jnp.int32),
            "local_candidate_cell_count": jnp.sum(candidate.astype(jnp.int32)),
            "edge_temperature_mean_K": (
                jnp.sum(edge_weight * jnp.reshape(temperature, (-1)))
                / edge_denom
            ),
            "edge_zeta_mean": jnp.sum(edge_weight * zeta) / edge_denom,
            "local_eta2_excess_sum": jnp.sum(
                local_weight * jnp.maximum(excess, 0.0)
            ),
        }
        treatment_total = jnp.zeros_like(eta_target)
        control_total = jnp.zeros_like(control_target)
        for name in COMPONENT_NAMES:
            treatment_rate = kinetic_scale * getattr(treatment, name)[:, orientation]
            control_rate = kinetic_scale * getattr(control, name)[:, orientation]
            treatment_total = treatment_total + treatment_rate
            control_total = control_total + control_rate
            eta2_rate = dt * (
                2.0 * eta_target * treatment_rate
                - 2.0 * control_target * control_rate
            )
            values[f"{name}_edge_eta2_delta_per_step"] = (
                jnp.sum(edge_weight * eta2_rate) / edge_denom
            )
            values[f"{name}_local_eta2_delta_per_step"] = (
                jnp.sum(local_weight * eta2_rate) / local_count
            )
        total_eta2_rate = dt * (
            2.0 * eta_target * treatment_total
            - 2.0 * control_target * control_total
        )
        values["total_edge_eta2_delta_per_step"] = (
            jnp.sum(edge_weight * total_eta2_rate) / edge_denom
        )
        values["total_local_eta2_delta_per_step"] = (
            jnp.sum(local_weight * total_eta2_rate) / local_count
        )
        values["component_sum_max_abs_error"] = jnp.max(
            jnp.abs(
                treatment_total
                - kinetic_scale
                * sum(
                    getattr(treatment, name)[:, orientation]
                    for name in COMPONENT_NAMES
                )
            )
        )
        return values

    return jax.jit(metrics)


def _component_maps(
    model,
    parameters,
    orientation,
    eta,
    zeta,
    control_eta,
    control_zeta,
    temperature,
    y_index,
):
    components = isotropic_eta_rhs_components(
        eta, temperature, zeta, model, parameters
    )
    control_components = isotropic_eta_rhs_components(
        control_eta, temperature, control_zeta, model, parameters
    )
    dt = jnp.asarray(float(model.dt), eta.dtype)
    kinetic_scale = jnp.asarray(parameters.kinetic_scale, eta.dtype)
    eta_target = eta[:, orientation]
    control_target = control_eta[:, orientation]
    shape = tuple(int(value) for value in model.grid_shape)
    maps = []
    for name in COMPONENT_NAMES:
        rate = kinetic_scale * getattr(components, name)[:, orientation]
        control_rate = (
            kinetic_scale * getattr(control_components, name)[:, orientation]
        )
        eta2_delta = dt * (
            2.0 * eta_target * rate - 2.0 * control_target * control_rate
        )
        maps.append(
            np.asarray(jax.device_get(eta2_delta))
            .reshape(shape)[:, y_index, :]
            .astype(np.float32)
        )
    eta_target_host, control_target_host, q_host = jax.device_get(
        (eta_target, control_target, jnp.sum(eta**2, axis=1))
    )
    return (
        np.asarray(maps, dtype=np.float32),
        np.asarray(eta_target_host**2 - control_target_host**2)
        .reshape(shape)[:, y_index, :]
        .astype(np.float32),
        np.asarray(q_host).reshape(shape)[:, y_index, :].astype(np.float32),
    )


def _descendant_count_and_section(
    eta,
    control_eta,
    support,
    orientation,
    shape,
    y_index,
):
    q, control_q, dominant, increment = jax.device_get(
        (
            jnp.sum(eta**2, axis=1),
            jnp.sum(control_eta**2, axis=1),
            jnp.argmax(eta, axis=1),
            eta[:, orientation] ** 2 - control_eta[:, orientation] ** 2,
        )
    )
    q = np.asarray(q).reshape(shape)
    control_q = np.asarray(control_q).reshape(shape)
    dominant = np.asarray(dominant).reshape(shape)
    increment = np.asarray(increment).reshape(shape)
    candidate = (
        (q >= 0.5)
        & (dominant == int(orientation))
        & (increment > TARGET_INCREMENT_MIN)
    )
    labels, _ = ndimage.label(
        candidate, structure=ndimage.generate_binary_structure(3, 1)
    )
    support_field = np.asarray(support, dtype=bool).reshape(shape)
    source_labels = np.unique(labels[support_field])
    source_labels = source_labels[source_labels > 0]
    descendant = np.isin(labels, source_labels)
    return (
        int(np.count_nonzero(descendant)),
        descendant[:, y_index, :],
        q[:, y_index, :],
        control_q[:, y_index, :],
    )


def _run_case(
    problem,
    site,
    sphere,
    parameters,
    zeta_parameters,
    case_name,
    numpy_dir,
):
    bank = _one_site_bank(problem["bank"], site["site_id"])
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
        support_now = (diagnostic.event_weight > 0.0) & diagnostic.write_hard
        return treatment_next, control_next, EventMetadata(
            event_step=jnp.where(first, step_id, values.event_step),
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
        raise RuntimeError(f"{case_name} never implanted")

    shape = tuple(int(value) for value in problem["config"].grid_shape)
    orientation = int(site["orientation"])
    y_index = int(site["coordinate_zyx"][1])
    local_ball, distance = _local_ball(
        problem["config"], site["coordinate_zyx"], sphere.radius_um
    )
    metric_fn = _metric_function(
        problem["config"], parameters, orientation, local_ball
    )
    rows = []
    descendant_rows = []
    sections = []
    component_maps = None
    target_excess_xz = None
    q_xz_at_implant = None
    current_step = step_start
    event_step = -1
    while event_step < 0 or current_step < event_step + max(CHECKPOINTS):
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
        if relative not in CHECKPOINTS:
            continue
        temperature = temperature_at_step(current_step, thermal)
        values = jax.device_get(
            metric_fn(
                treatment.eta,
                treatment.zeta,
                control.eta,
                control.zeta,
                temperature,
            )
        )
        row = {
            "case": case_name,
            "radius_um": float(sphere.radius_um),
            "relative_step": int(relative),
            "time_after_implant_us": (
                relative * float(problem["config"].dt) * 1.0e6
            ),
            **{
                name: (
                    int(np.asarray(value))
                    if name.endswith("cell_count")
                    else float(np.asarray(value))
                )
                for name, value in values.items()
            },
        }
        rows.append(row)
        if relative == 0:
            component_maps, target_excess_xz, q_xz_at_implant = _component_maps(
                problem["config"],
                parameters,
                orientation,
                treatment.eta,
                treatment.zeta,
                control.eta,
                control.zeta,
                temperature,
                y_index,
            )
        if relative in DESCENDANT_CHECKPOINTS:
            support = np.asarray(jax.device_get(metadata.written_support), dtype=bool)
            count, descendant_xz, q_xz, control_q_xz = (
                _descendant_count_and_section(
                    treatment.eta,
                    control.eta,
                    support,
                    orientation,
                    shape,
                    y_index,
                )
            )
            descendant_rows.append(
                {
                    "case": case_name,
                    "radius_um": float(sphere.radius_um),
                    "relative_step": int(relative),
                    "time_after_implant_us": (
                        relative * float(problem["config"].dt) * 1.0e6
                    ),
                    "descendant_cell_count": count,
                }
            )
            sections.append(
                (relative, descendant_xz, q_xz, control_q_xz)
            )

    support = np.asarray(jax.device_get(metadata.written_support), dtype=bool)
    intended_count = int(stencil.num_offsets)
    section_arrays = list(zip(*sections))
    radial_edges = np.arange(0.0, float(sphere.radius_um) + 12.0, 1.0)
    radial_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])
    distance_xz = distance[:, y_index, :]
    radial_profiles = []
    for name, values in zip(COMPONENT_NAMES, component_maps):
        for index, center in enumerate(radial_centers):
            mask = (
                (distance_xz >= radial_edges[index])
                & (distance_xz < radial_edges[index + 1])
            )
            if np.any(mask):
                radial_profiles.append(
                    {
                        "case": case_name,
                        "radius_um": float(sphere.radius_um),
                        "component": name,
                        "radial_distance_um": float(center),
                        "eta2_delta_per_step": float(np.mean(values[mask])),
                    }
                )
    np.savez_compressed(
        numpy_dir / f"{case_name}.npz",
        component_names=np.asarray(COMPONENT_NAMES),
        component_eta2_delta_xz=np.asarray(component_maps, dtype=np.float32),
        target_eta2_excess_xz=np.asarray(target_excess_xz, dtype=np.float32),
        q_xz_at_implant=np.asarray(q_xz_at_implant, dtype=np.float32),
        relative_steps=np.asarray(section_arrays[0], dtype=np.int32),
        descendant_xz=np.asarray(section_arrays[1], dtype=bool),
        q_xz=np.asarray(section_arrays[2], dtype=np.float32),
        control_q_xz=np.asarray(section_arrays[3], dtype=np.float32),
        written_support=support,
        site_coordinate_zyx=np.asarray(site["coordinate_zyx"], dtype=np.int32),
    )
    summary = {
        "case": case_name,
        "radius_um": float(sphere.radius_um),
        "event_step": int(event_step),
        "written_cell_count": int(np.count_nonzero(support)),
        "intended_support_cell_count": intended_count,
        "written_support_fraction": (
            float(np.count_nonzero(support) / max(intended_count, 1))
        ),
        "initial_descendant_cell_count": descendant_rows[0]["descendant_cell_count"],
        "final_descendant_cell_count": descendant_rows[-1]["descendant_cell_count"],
        "survived_to_500": descendant_rows[-1]["descendant_cell_count"] > 0,
        "nonshrinking_to_500": (
            descendant_rows[-1]["descendant_cell_count"]
            >= descendant_rows[0]["descendant_cell_count"]
        ),
    }
    return rows, descendant_rows, radial_profiles, summary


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

    base_sphere = _sphere()
    base_parameters = _parameters()
    base_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=base_sphere,
    )
    sites, candidates = select_sites(base_problem, base_sphere, base_parameters)
    high_site = next(site for site in sites if site["clearance_class"] == "high")
    (reports_dir / "selected_sites.json").write_text(
        json.dumps({"sites": sites, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )

    exact = yang2021_coefficients()
    current_coefficients = {
        "m_p": base_parameters.m_g / 2.0,
        "m_g": base_parameters.m_g,
        "kappa_p": base_parameters.kappa_g,
        "kappa_g": base_parameters.kappa_g,
        "L0_mm3_per_J_s": base_problem["config"].material.L0,
        "Qg_J_per_mol": base_problem["config"].material.Qg,
        "gas_const_J_per_mol_K": base_problem["config"].material.gas_const,
        "a_k": None,
    }
    exact_material = GaussianMaterialConfig(
        L0=exact["L0_mm3_per_J_s"],
        Qg=exact["Qg_J_per_mol"],
        gas_const=exact["gas_const_J_per_mol_K"],
        melting_temperature=base_problem["config"].material.melting_temperature,
    )
    exact_problem = dict(base_problem)
    exact_problem["config"] = base_problem["config"]._replace(
        material=exact_material
    )
    exact_parameters = CompactSphereParameters(
        m_g=exact["m_g"],
        kappa_g=exact["kappa_g"],
        kinetic_scale=1.0,
        mean_undercooling_K=base_parameters.mean_undercooling_K,
        std_undercooling_K=base_parameters.std_undercooling_K,
        anisotropy_epsilon=0.0,
    )
    current_calibration, current_mode, current_zeta = _calibrate(
        base_problem, high_site, current_coefficients
    )
    exact_calibration, exact_mode, exact_zeta = _calibrate(
        exact_problem, high_site, exact
    )
    (reports_dir / "current_zeta_calibration.json").write_text(
        json.dumps(current_calibration, indent=2), encoding="utf-8"
    )
    (reports_dir / "yang2021_zeta_calibration.json").write_text(
        json.dumps(exact_calibration, indent=2), encoding="utf-8"
    )

    case_specs = [
        (
            "current_d3_r8",
            base_problem,
            base_parameters,
            current_zeta,
            base_sphere._replace(radius_um=8.0),
        )
    ]
    case_specs.extend(
        (
            f"yang2021_r{int(radius)}",
            exact_problem,
            exact_parameters,
            exact_zeta,
            base_sphere._replace(radius_um=radius),
        )
        for radius in RADII_UM
    )

    metric_rows = []
    descendant_rows = []
    radial_rows = []
    summaries = []
    for case_name, problem, parameters, zeta_parameters, sphere in case_specs:
        case_metrics, case_descendants, case_radial, summary = _run_case(
            problem,
            high_site,
            sphere,
            parameters,
            zeta_parameters,
            case_name,
            numpy_dir,
        )
        metric_rows.extend(case_metrics)
        descendant_rows.extend(case_descendants)
        radial_rows.extend(case_radial)
        summaries.append(summary)
        print(json.dumps(summary), flush=True)

    _write_csv(reports_dir / "rhs_edge_timeseries.csv", metric_rows)
    _write_csv(reports_dir / "descendant_counts.csv", descendant_rows)
    _write_csv(reports_dir / "rhs_radial_profiles.csv", radial_rows)
    report = {
        "task": "Yang2021 edge RHS decomposition and critical-radius probe",
        "complete": True,
        "hard_forward_only": True,
        "site": high_site,
        "fixed_conditions": {
            "interface_width_um": INTERFACE_WIDTH_UM,
            "q_write_max": INTERFACE_Q_MAX,
            "ac_substeps": int(base_sphere.ac_substeps),
            "radii_um": list(RADII_UM),
            "checkpoints": list(CHECKPOINTS),
            "descendant_checkpoints": list(DESCENDANT_CHECKPOINTS),
        },
        "rhs_definition": {
            "double_well": "bulk ordering drive; not a separate undercooling term",
            "curvature": "gradient-energy Laplacian contribution",
            "liquid_penalty": "temperature-coupled suppression through dynamic zeta",
            "grain_competition": "penalty from other orientation amplitudes",
            "units": "instantaneous change in target eta squared per global step",
            "edge_mask": (
                "local target-dominant excess region with 0.1 <= eta_target <= 0.9"
            ),
        },
        "current_calibration_mode": current_mode,
        "yang2021_calibration_mode": exact_mode,
        "current_zeta_L_p": float(current_zeta.L_p),
        "yang2021_zeta_L_p": float(exact_zeta.L_p),
        "yang2021_coefficients": exact,
        "cases": summaries,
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
