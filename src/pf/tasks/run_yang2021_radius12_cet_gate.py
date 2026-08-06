"""Gate a seed-0 CET run on three fixed 12 um Yang2021 embryos.

This is an isolated hard-forward task.  It does not modify or connect to the
default solver.  The local gate, population-bank construction, and full
100^3 x 10,000 run are deliberately sequential: a failed 2/3 local gate
stops before the population bank is built.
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
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereConfig,
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import GaussianMaterialConfig
from src.pf.independent_zeta.model import IndependentZetaParameters
from src.pf.tasks.run_compact_sphere_cet_domain_threshold_sweep import (
    cet_topology_metrics,
)
from src.pf.tasks.run_compact_sphere_stage_c_indicator_sweep import (
    SOLID_PHI_MIN,
    solid_phase_indicator,
)
from src.pf.tasks.run_compact_sphere_stage_e import (
    _columnar_mask,
    _equiaxed_mask,
)
from src.pf.tasks.run_independent_cet_probes import (
    AC_SUBSTEPS,
    CHUNK,
    INTERFACE_WIDTH_UM,
    N_STEPS,
    POST_STEPS,
    PROPOSAL_DENSITY_M3,
    _sphere,
)
from src.pf.tasks.run_yang2021_exact_parameter_survival_probe import (
    YANG_LG_UM,
    yang2021_coefficients,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    PROBE_D3,
    YANG_GAMMA_P,
    YANG_PHASE_BETA,
    _make_control_stepper,
    _make_d2_stepper,
    _run_site,
)


RADIUS_UM = 12.0
Q_WRITE_MAX = 0.9
YANG_ZETA_L_P = 2231071807.66227
LOCAL_REQUIRED = 2

# Fixed seed-0 B-derived low/median/high sites.  These values are validated
# against the deterministic radius-8 common-random-number bank before use.
SHARED_SITES = (
    {
        "site_id": 97,
        "event_step": 2915,
        "clearance_um": 0.0,
        "support_q_max": 0.17330586910247803,
        "panel_index": 1,
        "clearance_class": "low",
        "linear_index": 465333,
        "coordinate_zyx": [46, 53, 33],
        "orientation": 10,
        "threshold_uniform": 0.7503648400306702,
    },
    {
        "site_id": 171,
        "event_step": 5397,
        "clearance_um": 0.0,
        "support_q_max": 0.11275030672550201,
        "panel_index": 2,
        "clearance_class": "median",
        "linear_index": 766353,
        "coordinate_zyx": [76, 63, 53],
        "orientation": 21,
        "threshold_uniform": 0.9606687426567078,
    },
    {
        "site_id": 188,
        "event_step": 6004,
        "clearance_um": 5.656854249492381,
        "support_q_max": 0.009437059983611107,
        "panel_index": 3,
        "clearance_class": "high",
        "linear_index": 855960,
        "coordinate_zyx": [85, 59, 60],
        "orientation": 5,
        "threshold_uniform": 0.2938022315502167,
    },
)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _radius12_sphere():
    return CompactSphereConfig(
        radius_um=RADIUS_UM,
        interface_width_um=INTERFACE_WIDTH_UM,
        ac_substeps=AC_SUBSTEPS,
    )


def _exact_problem(problem, grain_width_um=YANG_LG_UM):
    coefficients = yang2021_coefficients(grain_width_um=grain_width_um)
    material = GaussianMaterialConfig(
        L0=coefficients["L0_mm3_per_J_s"],
        Qg=coefficients["Qg_J_per_mol"],
        gas_const=coefficients["gas_const_J_per_mol_K"],
        melting_temperature=problem["config"].material.melting_temperature,
    )
    exact = dict(problem)
    exact["config"] = problem["config"]._replace(material=material)
    parameters = CompactSphereParameters(
        m_g=coefficients["m_g"],
        kappa_g=coefficients["kappa_g"],
        kinetic_scale=1.0,
        mean_undercooling_K=12.0,
        std_undercooling_K=6.0,
        anisotropy_epsilon=0.0,
    )
    zeta = IndependentZetaParameters(
        m_p=coefficients["m_p"],
        kappa_p=coefficients["kappa_p"],
        L_p=YANG_ZETA_L_P,
        gamma_p=YANG_GAMMA_P,
    )
    return exact, parameters, zeta, coefficients


def _validate_shared_sites(problem):
    bank = problem["bank"]
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    for site in SHARED_SITES:
        site_id = int(site["site_id"])
        linear = int(np.asarray(bank.site_linear_indices)[site_id])
        orientation = int(np.asarray(bank.orientations)[site_id])
        threshold = float(np.asarray(bank.threshold_uniform)[site_id])
        coordinate = [int(value) for value in np.unravel_index(linear, shape)]
        if linear != site["linear_index"]:
            raise RuntimeError(f"shared site {site_id} linear index drifted")
        if orientation != site["orientation"]:
            raise RuntimeError(f"shared site {site_id} orientation drifted")
        if coordinate != site["coordinate_zyx"]:
            raise RuntimeError(f"shared site {site_id} coordinate drifted")
        if not np.isclose(threshold, site["threshold_uniform"], atol=1.0e-7):
            raise RuntimeError(f"shared site {site_id} threshold drifted")


def _bank_diagnostics(problem, sphere):
    bank = problem["bank"]
    indices = np.asarray(bank.site_linear_indices, dtype=np.int64)
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    coordinates = np.stack(np.unravel_index(indices, shape), axis=1)
    spacing_zyx_um = np.asarray(
        [1000.0 * float(value) for value in problem["config"].spacing[::-1]]
    )
    physical = coordinates * spacing_zyx_um
    if len(physical) > 1:
        differences = physical[:, None, :] - physical[None, :, :]
        distances = np.sqrt(np.sum(differences**2, axis=2))
        upper = distances[np.triu_indices(len(physical), k=1)]
        minimum_distance = float(np.min(upper))
        support_diameter = 2.0 * (
            float(sphere.radius_um) + 0.5 * float(sphere.interface_width_um)
        )
        overlap_count = int(np.count_nonzero(upper < support_diameter))
    else:
        minimum_distance = None
        support_diameter = 2.0 * (
            float(sphere.radius_um) + 0.5 * float(sphere.interface_width_um)
        )
        overlap_count = 0
    return {
        **problem["bank_summary"],
        "seed": 0,
        "radius_um": float(sphere.radius_um),
        "profile_interface_width_um": float(sphere.interface_width_um),
        "support_diameter_um": support_diameter,
        "minimum_actual_center_distance_um": minimum_distance,
        "overlapping_support_pair_count": overlap_count,
        "nonoverlap_pass": bool(overlap_count == 0),
        "effective_to_requested_density_ratio": float(
            bank.effective_density_m3 / PROPOSAL_DENSITY_M3
        ),
    }


def _run_population(
    problem,
    sphere,
    parameters,
    zeta_parameters,
    stepper_factory=_make_d2_stepper,
    control_stepper_factory=_make_control_stepper,
):
    initialize, treatment_step, stencil = stepper_factory(
        problem["config"],
        problem["bank"],
        sphere,
        zeta_parameters,
        q_write_max=Q_WRITE_MAX,
    )
    initialize_control, control_step = control_stepper_factory(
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
        first_step,
        first_temperature,
        step_start,
    ):
        def body(carry, offset):
            values, control_values, melted_value, steps, temperatures = carry
            current_step = step_start + offset + 1
            temperature = temperature_at_step(current_step, thermal)
            values, diagnostic = treatment_step(
                values, temperature, parameters
            )
            control_values = control_step(
                control_values, temperature, parameters
            )
            temperature_flat = jnp.reshape(temperature, (-1,))
            first_event = diagnostic.event_now & (steps < 0)
            site_temperature = temperature_flat[stencil.site_linear_indices]
            return (
                values,
                control_values,
                melted_value
                | (temperature_flat >= model.nucleation.liquidus_temperature),
                jnp.where(first_event, current_step, steps),
                jnp.where(first_event, site_temperature, temperatures),
            ), None

        return jax.lax.scan(
            body,
            (
                treatment_state,
                control_state,
                melted,
                first_step,
                first_temperature,
            ),
            jnp.arange(CHUNK, dtype=jnp.int32),
        )[0]

    for step_start in range(0, N_STEPS, CHUNK):
        treatment, control, ever_liquid, event_step, event_temperature = (
            run_chunk(
                treatment,
                control,
                ever_liquid,
                event_step,
                event_temperature,
                jnp.asarray(step_start, dtype=jnp.int32),
            )
        )
        if (step_start + CHUNK) % 1000 == 0:
            jax.block_until_ready(treatment.eta)
            print(
                json.dumps({"population_completed_steps": step_start + CHUNK}),
                flush=True,
            )
    return jax.device_get(
        (
            treatment,
            control,
            ever_liquid,
            event_step,
            event_temperature,
        )
    ), stencil


def _safe_fraction(numerator, denominator):
    return float(numerator / max(denominator, 1))


def _summarize_population(problem, result, stencil, reports_dir, numpy_dir):
    treatment, control, ever_liquid, event_step, event_temperature = result
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    eta = np.asarray(treatment.eta)
    control_eta = np.asarray(control.eta)
    melted = np.asarray(ever_liquid, dtype=bool).reshape(shape)
    fired = np.asarray(treatment.fired, dtype=bool)
    captured = np.asarray(treatment.captured, dtype=bool)
    equiaxed, q, phi, dominant = _equiaxed_mask(
        eta, control_eta, fired, stencil, shape
    )
    final_solid = phi >= SOLID_PHI_MIN
    track_solid = final_solid & melted
    equiaxed_track = equiaxed & track_solid
    columnar = _columnar_mask(final_solid, melted, equiaxed_track)
    spacing_zyx_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing[::-1]
    )
    topology, section_rows = cet_topology_metrics(
        equiaxed_track,
        columnar,
        track_solid,
        spacing_zyx_um,
    )

    control_phi = np.asarray(solid_phase_indicator(control_eta, np)).reshape(shape)
    control_final_solid = control_phi >= SOLID_PHI_MIN
    control_track_solid = control_final_solid & melted
    union = track_solid | control_track_solid
    intersection = track_solid & control_track_solid
    solid_iou = _safe_fraction(
        np.count_nonzero(intersection), np.count_nonzero(union)
    )
    melted_count = int(np.count_nonzero(melted))
    track_solid_fraction = _safe_fraction(
        np.count_nonzero(track_solid), melted_count
    )
    control_track_solid_fraction = _safe_fraction(
        np.count_nonzero(control_track_solid), melted_count
    )
    baseline_shifted = bool(
        solid_iou < 0.95
        or abs(track_solid_fraction - control_track_solid_fraction) > 0.02
    )
    count = stencil.num_sites
    fired_actual = fired[:count]
    captured_actual = captured[:count]
    implanted_count = int(np.count_nonzero(fired_actual))
    track_count = int(np.count_nonzero(track_solid))
    columnar_track = columnar & track_solid

    np.savez_compressed(
        numpy_dir / "seed00_yang2021_radius12.npz",
        q=q.astype(np.float32),
        phi=phi.astype(np.float32),
        dominant=dominant.astype(np.int16),
        ever_liquid=melted,
        track_solid=track_solid,
        control_track_solid=control_track_solid,
        equiaxed=equiaxed_track,
        columnar=columnar_track,
        fired=fired_actual,
        captured=captured_actual,
        event_step=np.asarray(event_step[:count]),
        event_temperature_K=np.asarray(event_temperature[:count]),
        site_linear_indices=np.asarray(stencil.site_linear_indices[:count]),
        site_orientations=np.asarray(stencil.orientations[:count]),
    )
    _write_csv(reports_dir / "seed00_cet_sections.csv", section_rows)

    metrics = {
        "maximum_equiaxed_share": bool(
            topology["maximum_equiaxed_share"] >= 0.5
        ),
        "equiaxed_y_span_fraction": bool(
            topology["maximum_equiaxed_y_span_fraction"] >= 0.8
        ),
        "columnar_z_reach_fraction": bool(
            topology["minimum_columnar_z_reach_fraction"] <= 0.8
        ),
        "sustained_cet_band_um": bool(
            topology["maximum_passing_band_um"] >= 20.0
        ),
    }
    return {
        "executed": True,
        "seed": 0,
        "grid_shape": list(shape),
        "n_steps": N_STEPS,
        "proposal_density_m3": float(problem["bank"].proposal_density_m3),
        "eligible_site_count": int(
            np.count_nonzero(fired_actual | captured_actual)
        ),
        "implanted_site_count": implanted_count,
        "captured_site_count": int(np.count_nonzero(captured_actual)),
        "unresolved_site_count": int(
            count - np.count_nonzero(fired_actual | captured_actual)
        ),
        "event_temperature_mean_K": (
            float(np.nanmean(np.asarray(event_temperature[:count])[fired_actual]))
            if implanted_count
            else None
        ),
        "melted_cell_count": melted_count,
        "track_solid_fraction": track_solid_fraction,
        "control_track_solid_fraction": control_track_solid_fraction,
        "treatment_control_track_solid_iou": solid_iou,
        "baseline_shifted": baseline_shifted,
        "equiaxed_track_cell_count": int(np.count_nonzero(equiaxed_track)),
        "equiaxed_track_fraction": _safe_fraction(
            np.count_nonzero(equiaxed_track), track_count
        ),
        "columnar_track_cell_count": int(np.count_nonzero(columnar_track)),
        "columnar_track_fraction": _safe_fraction(
            np.count_nonzero(columnar_track), track_count
        ),
        "finite": bool(
            np.all(np.isfinite(eta))
            and np.all(np.isfinite(np.asarray(treatment.zeta)))
            and np.all(np.isfinite(control_eta))
            and np.all(np.isfinite(np.asarray(control.zeta)))
        ),
        "strict_four_metric_checks": metrics,
        "strict_cet_pass": bool(topology["pass"]),
        "cet_topology": topology,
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
    local_problem, parameters, zeta_parameters, coefficients = _exact_problem(
        common_problem
    )
    sphere = _radius12_sphere()
    (reports_dir / "shared_sites.json").write_text(
        json.dumps({"sites": SHARED_SITES}, indent=2), encoding="utf-8"
    )

    local_rows = []
    local_numpy_dir = numpy_dir / "local_sites"
    local_numpy_dir.mkdir(parents=True, exist_ok=True)
    for site in SHARED_SITES:
        row = _run_site(
            local_problem,
            site,
            PROBE_D3,
            sphere,
            parameters,
            zeta_parameters,
            local_numpy_dir,
        )
        local_rows.append(row)
        print(json.dumps({"local_site": row}), flush=True)
    passing_count = int(sum(row["local_pass"] for row in local_rows))
    local_gate = {
        "pass": bool(passing_count >= LOCAL_REQUIRED),
        "passing_site_count": passing_count,
        "required_site_count": LOCAL_REQUIRED,
        "total_site_count": len(local_rows),
        "criterion": (
            "implanted and connected descendant volume at +500 is nonzero "
            "and no smaller than at +0"
        ),
        "sites": local_rows,
    }
    _write_csv(reports_dir / "local_site_gate.csv", local_rows)
    (reports_dir / "local_gate.json").write_text(
        json.dumps(local_gate, indent=2), encoding="utf-8"
    )

    bank_report = None
    population_report = {
        "executed": False,
        "reason": "local 2-of-3 nonshrinking gate failed",
    }
    if local_gate["pass"]:
        population_problem = build_compact_sphere_case0_problem(
            n_steps=N_STEPS,
            chunk=CHUNK,
            bank_seed=0,
            proposal_density_m3=PROPOSAL_DENSITY_M3,
            sphere_config=sphere,
        )
        population_problem, _, _, _ = _exact_problem(population_problem)
        bank_report = _bank_diagnostics(population_problem, sphere)
        (reports_dir / "population_bank.json").write_text(
            json.dumps(bank_report, indent=2), encoding="utf-8"
        )
        if not bank_report["nonoverlap_pass"]:
            raise RuntimeError("radius-12 population bank contains support overlap")
        print(json.dumps({"population_bank": bank_report}), flush=True)
        result, stencil = _run_population(
            population_problem, sphere, parameters, zeta_parameters
        )
        population_report = _summarize_population(
            population_problem,
            result,
            stencil,
            reports_dir,
            numpy_dir,
        )
        print(json.dumps({"population": population_report}), flush=True)

    report = {
        "task": "fixed Yang2021 radius-12 local gate and seed-0 CET test",
        "complete": True,
        "hard_forward_only": True,
        "default_solver_modified": False,
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": YANG_ZETA_L_P,
            "zeta_phase_center_K": 1609.0,
            "zeta_phase_beta": YANG_PHASE_BETA,
            "radius_um": RADIUS_UM,
            "profile_interface_width_um": INTERFACE_WIDTH_UM,
            "q_write_max": Q_WRITE_MAX,
            "ac_substeps": AC_SUBSTEPS,
            "post_steps": list(POST_STEPS),
            "threshold_mean_K": 12.0,
            "threshold_std_K": 6.0,
        },
        "local_gate": local_gate,
        "population_bank": bank_report,
        "population": population_report,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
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
                "local_gate_pass": report["local_gate"]["pass"],
                "population_executed": report["population"]["executed"],
                "strict_cet_pass": report["population"].get(
                    "strict_cet_pass", False
                ),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
