"""Run the exact-Yang radius-12 population with normalized embryo overlap."""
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
from src.pf.gaussian_nucleation.compact_sphere.bank import _interior_mask
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.independent_zeta.model import (
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.independent_zeta.overlapping_compact import (
    NORMALIZATION_EPSILON,
    NORMALIZATION_TAU,
    apply_overlapping_compact_spheres,
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
)
from src.pf.tasks.inspect_yang2021_radius12_population_bank import (
    _evaluate_sites,
)
from src.pf.tasks.postprocess_yang2021_radius12_operational_cet import (
    write_rerun_operational_artifacts,
)
from src.pf.tasks.run_independent_cet_probes import (
    CHUNK,
    N_STEPS,
    PROPOSAL_DENSITY_M3,
    _sphere,
)
from src.pf.tasks.run_yang2021_radius12_cet_gate import (
    Q_WRITE_MAX,
    SHARED_SITES,
    _exact_problem,
    _radius12_sphere,
    _run_population,
    _summarize_population,
    _validate_shared_sites,
)
from src.pf.tasks.run_yang2021_radius12_extended_observation import (
    _run_site,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    YANG_PHASE_BETA,
    D1State,
    ProbeDiagnostics,
    yang_interface_decision,
)


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_overlap_d2_stepper(
    model,
    bank,
    sphere,
    zeta_parameters,
    *,
    q_write_max=None,
):
    stencil = build_overlap_permitting_stencil(model, bank, sphere)
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        1609.0,
        dynamic=True,
        phase_beta=YANG_PHASE_BETA,
    )
    critical = truncated_gaussian_undercooling(
        stencil.threshold_uniform, 12.0, 6.0
    )
    implantation_sphere = (
        sphere
        if q_write_max is None
        else sphere._replace(q_write_max=float(q_write_max))
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        false = jnp.zeros((stencil.num_padded_sites,), dtype=bool)
        return D1State(
            eta=initial_eta,
            zeta=algebraic_phase(
                temperature, 1609.0, beta=YANG_PHASE_BETA
            ).astype(initial_eta.dtype),
            temperature_prev=temperature,
            ever_thermally_molten=false,
            fired=false,
            captured=false,
        )

    def step(state, temperature, parameters):
        eta_ac, zeta_next = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        q_dense = jnp.sum(eta_ac**2, axis=1)
        previous = jnp.reshape(state.temperature_prev, (-1,))[
            stencil.site_linear_indices
        ]
        current = jnp.reshape(temperature, (-1))[
            stencil.site_linear_indices
        ]
        ever_molten, event, captured_now = yang_interface_decision(
            q_dense[stencil.site_linear_indices],
            previous,
            current,
            stencil.site_valid,
            state.ever_thermally_molten,
            state.fired,
            state.captured,
            critical,
            jnp.asarray(model.nucleation.liquidus_temperature, eta_ac.dtype),
        )
        eta_next, implantation = apply_overlapping_compact_spheres(
            eta_ac,
            event,
            stencil,
            implantation_sphere,
        )
        return D1State(
            eta=eta_next,
            zeta=zeta_next,
            temperature_prev=jnp.reshape(temperature, (-1,)),
            ever_thermally_molten=ever_molten,
            fired=state.fired | event,
            captured=state.captured | captured_now,
        ), ProbeDiagnostics(
            q_before=q_dense,
            event_now=event,
            captured_now=captured_now,
            write_hard=implantation.write_hard,
            event_weight=implantation.event_weight,
            zeta_before_write=zeta_next,
            zeta_after_write=zeta_next,
        )

    return initialize, step, stencil


def _overlap_geometry(problem, stencil, fired=None):
    count = stencil.num_sites
    if fired is None:
        selected = np.ones((count,), dtype=bool)
    else:
        selected = np.asarray(fired, dtype=bool)[:count]
    targets = np.asarray(stencil.target_cell_indices)[:count][selected]
    valid = np.asarray(stencil.target_valid)[:count][selected]
    occupied = targets[valid]
    if occupied.size:
        _, multiplicity = np.unique(occupied, return_counts=True)
        overlap_cells = int(np.count_nonzero(multiplicity > 1))
        maximum_multiplicity = int(np.max(multiplicity))
    else:
        overlap_cells = 0
        maximum_multiplicity = 0

    indices = np.asarray(stencil.site_linear_indices)[:count][selected]
    shape = tuple(int(value) for value in problem["config"].grid_shape)
    spacing_zyx_um = np.asarray(
        [1000.0 * float(value) for value in problem["config"].spacing[::-1]]
    )
    coordinates = (
        np.stack(np.unravel_index(indices, shape), axis=1) * spacing_zyx_um
        if indices.size
        else np.zeros((0, 3))
    )
    support_diameter = 2.0 * (
        float(problem["sphere_config"].radius_um)
        + 0.5 * float(problem["sphere_config"].interface_width_um)
    )
    if len(coordinates) > 1:
        differences = coordinates[:, None, :] - coordinates[None, :, :]
        distances = np.sqrt(np.sum(differences**2, axis=2))
        upper = distances[np.triu_indices(len(coordinates), k=1)]
        pair_count = int(np.count_nonzero(upper < support_diameter))
        minimum_distance = float(np.min(upper))
    else:
        pair_count = 0
        minimum_distance = None
    return {
        "selected_site_count": int(np.count_nonzero(selected)),
        "support_overlap_pair_count": pair_count,
        "overlap_cell_count": overlap_cells,
        "maximum_support_multiplicity": maximum_multiplicity,
        "minimum_center_distance_um": minimum_distance,
        "support_diameter_um": support_diameter,
    }


def _bank_report(
    problem,
    stencil,
    requested_density_m3=PROPOSAL_DENSITY_M3,
):
    bank = problem["bank"]
    model = problem["config"]
    interior_cells = int(
        np.count_nonzero(_interior_mask(model, problem["sphere_config"]))
    )
    interior_volume = interior_cells * problem["cell_volume_m3"]
    geometry = _overlap_geometry(problem, stencil)
    return {
        "seed": 0,
        "requested_density_m3": float(requested_density_m3),
        "boundary_safe_site_count": int(bank.accepted_count),
        "whole_domain_effective_density_m3": float(bank.effective_density_m3),
        "eligible_interior_cell_count": interior_cells,
        "eligible_interior_volume_m3": float(interior_volume),
        "eligible_interior_effective_density_m3": float(
            bank.accepted_count / interior_volume
        ),
        "eligible_interior_to_requested_density_ratio": float(
            bank.accepted_count
            / interior_volume
            / float(requested_density_m3)
        ),
        "normalization_tau": NORMALIZATION_TAU,
        "normalization_epsilon": NORMALIZATION_EPSILON,
        **geometry,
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
    local_rows = []
    local_numpy_dir = numpy_dir / "local_sites"
    local_numpy_dir.mkdir(parents=True, exist_ok=True)
    for site in SHARED_SITES:
        row = _run_site(
            local_problem,
            site,
            sphere,
            parameters,
            zeta_parameters,
            local_numpy_dir,
            stepper_factory=_make_overlap_d2_stepper,
        )
        local_rows.append(row)
        print(json.dumps({"normalized_overlap_local_site": row}), flush=True)
    local_check = _evaluate_sites({"sites": local_rows})
    _write_csv(reports_dir / "local_site_check.csv", local_check["sites"])
    if not local_check["pass"]:
        report = {
            "task": "exact-Yang radius-12 normalized-overlap CET population",
            "complete": True,
            "population_executed": False,
            "reason": "normalized-overlap local site check failed",
            "local_check": local_check,
            "local_sites": local_rows,
            "elapsed_seconds": time.perf_counter() - started,
        }
        (reports_dir / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report

    population_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    population_problem, _, _, _ = _exact_problem(population_problem)
    overlap_bank = build_overlap_permitting_bank(
        population_problem["config"],
        sphere,
        population_problem["initial_orientation_indices"],
        PROPOSAL_DENSITY_M3,
        seed=0,
    )
    population_problem["bank"] = overlap_bank
    population_problem["sphere_config"] = sphere
    overlap_stencil = build_overlap_permitting_stencil(
        population_problem["config"], overlap_bank, sphere
    )
    bank_report = _bank_report(population_problem, overlap_stencil)
    (reports_dir / "population_bank.json").write_text(
        json.dumps(bank_report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"overlap_population_bank": bank_report}), flush=True)

    result, stencil = _run_population(
        population_problem,
        sphere,
        parameters,
        zeta_parameters,
        stepper_factory=_make_overlap_d2_stepper,
    )
    population = _summarize_population(
        population_problem,
        result,
        stencil,
        reports_dir,
        numpy_dir,
    )
    operational_cet = write_rerun_operational_artifacts(
        population_problem,
        result,
        stencil,
        reports_dir,
        numpy_dir,
    )
    population["operational_cet"] = operational_cet
    fired_geometry = _overlap_geometry(
        population_problem, stencil, fired=np.asarray(result[0].fired)
    )
    population["fired_site_overlap_geometry"] = fired_geometry
    report = {
        "task": "exact-Yang radius-12 normalized-overlap CET population",
        "complete": True,
        "hard_forward_only": True,
        "default_solver_modified": False,
        "population_executed": True,
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_L_p": float(zeta_parameters.L_p),
            "zeta_phase_center_K": 1609.0,
            "zeta_phase_beta": YANG_PHASE_BETA,
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "q_write_max": Q_WRITE_MAX,
            "ac_substeps": int(sphere.ac_substeps),
            "proposal_density_m3": PROPOSAL_DENSITY_M3,
            "bank_seed": 0,
        },
        "overlap_operator": {
            "description": (
                "Sum simultaneous compact-kernel orientation contributions, "
                "apply the diffuse-sphere smooth mass/norm cap, then evolve "
                "all eta orientations continuously."
            ),
            "normalization_tau": NORMALIZATION_TAU,
            "normalization_epsilon": NORMALIZATION_EPSILON,
            "winner_take_all": False,
            "hard_core_site_filter": False,
        },
        "local_check": local_check,
        "local_sites": local_rows,
        "bank": bank_report,
        "population": population,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({"final_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
