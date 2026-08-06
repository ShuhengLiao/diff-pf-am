"""Run the fixed Yang radius-12 population with temperature-only zeta."""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.threshold import (
    truncated_gaussian_undercooling,
)
from src.pf.independent_zeta.model import (
    IndependentZetaState,
    algebraic_phase,
    make_independent_zeta_integrator,
)
from src.pf.independent_zeta.overlapping_compact import (
    apply_overlapping_compact_spheres,
    build_overlap_permitting_bank,
    build_overlap_permitting_stencil,
)
from src.pf.tasks.postprocess_yang2021_radius12_operational_cet import (
    write_rerun_operational_artifacts,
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
    _run_population,
    _summarize_population,
)
from src.pf.tasks.run_yang2021_radius12_overlapping_population import (
    _bank_report,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    D1State,
    ProbeDiagnostics,
    YANG_PHASE_BETA,
    yang_interface_decision,
)


def _make_algebraic_overlap_stepper(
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
        dynamic=False,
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
        previous = jnp.reshape(state.temperature_prev, (-1))[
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


def _make_algebraic_control_stepper(
    model,
    sphere,
    center_temperature_K,
    phase_beta,
    zeta_parameters,
):
    integrate = make_independent_zeta_integrator(
        model,
        sphere,
        center_temperature_K,
        dynamic=False,
        phase_beta=phase_beta,
    )

    def initialize(initial_eta, initial_temperature):
        temperature = jnp.reshape(initial_temperature, (-1,))
        return IndependentZetaState(
            eta=initial_eta,
            zeta=algebraic_phase(
                temperature, center_temperature_K, beta=phase_beta
            ).astype(initial_eta.dtype),
            temperature_prev=temperature,
        )

    def step(state, temperature, parameters):
        eta, zeta = integrate(
            state.eta,
            state.zeta,
            state.temperature_prev,
            temperature,
            parameters,
            zeta_parameters,
        )
        return IndependentZetaState(
            eta=eta,
            zeta=zeta,
            temperature_prev=jnp.reshape(temperature, (-1,)),
        )

    return initialize, step


def run(out_dir, dynamic_report=None):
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

    sphere = _radius12_sphere()
    problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    problem, parameters, zeta_parameters, coefficients = _exact_problem(problem)
    bank = build_overlap_permitting_bank(
        problem["config"],
        sphere,
        problem["initial_orientation_indices"],
        PROPOSAL_DENSITY_M3,
        seed=0,
    )
    problem["bank"] = bank
    problem["sphere_config"] = sphere
    stencil = build_overlap_permitting_stencil(problem["config"], bank, sphere)
    bank_report = _bank_report(problem, stencil)
    (reports_dir / "population_bank.json").write_text(
        json.dumps(bank_report, indent=2) + "\n", encoding="utf-8"
    )

    result, run_stencil = _run_population(
        problem,
        sphere,
        parameters,
        zeta_parameters,
        stepper_factory=_make_algebraic_overlap_stepper,
        control_stepper_factory=_make_algebraic_control_stepper,
    )
    population = _summarize_population(
        problem, result, run_stencil, reports_dir, numpy_dir
    )
    operational = write_rerun_operational_artifacts(
        problem, result, run_stencil, reports_dir, numpy_dir
    )
    comparison = None
    if dynamic_report is not None:
        dynamic_report = Path(dynamic_report)
        with dynamic_report.open(encoding="utf-8") as stream:
            dynamic = json.load(stream)
        dynamic_topology = dynamic["population"]["operational_cet"][
            "operational_topology"
        ]
        algebraic_topology = operational["operational_topology"]
        comparison = {
            "dynamic_report": str(dynamic_report),
            "dynamic_operational_cet": bool(
                dynamic["population"]["operational_cet"]["operational_success"]
            ),
            "algebraic_operational_cet": bool(
                operational["operational_success"]
            ),
            "dynamic_band_um": float(dynamic_topology["maximum_passing_band_um"]),
            "algebraic_band_um": float(
                algebraic_topology["maximum_passing_band_um"]
            ),
            "dynamic_maximum_equiaxed_share": float(
                dynamic_topology["maximum_equiaxed_share"]
            ),
            "algebraic_maximum_equiaxed_share": float(
                algebraic_topology["maximum_equiaxed_share"]
            ),
            "dynamic_minimum_columnar_z_reach_fraction": float(
                dynamic_topology["minimum_columnar_z_reach_fraction"]
            ),
            "algebraic_minimum_columnar_z_reach_fraction": float(
                algebraic_topology["minimum_columnar_z_reach_fraction"]
            ),
        }

    report = {
        "task": "fixed Yang radius-12 algebraic-zeta population ablation",
        "complete": True,
        "independent_probe": True,
        "default_solver_modified": False,
        "only_model_change_from_dynamic_case": (
            "zeta=phi_T(T) at every AC substep for treatment and control"
        ),
        "fixed_parameters": {
            "yang2021_coefficients": coefficients,
            "zeta_phase_center_K": 1609.0,
            "zeta_phase_beta": YANG_PHASE_BETA,
            "radius_um": float(sphere.radius_um),
            "profile_interface_width_um": float(sphere.interface_width_um),
            "q_write_max": Q_WRITE_MAX,
            "ac_substeps": int(sphere.ac_substeps),
            "proposal_density_m3": PROPOSAL_DENSITY_M3,
            "bank_seed": 0,
            "population_site_count": int(bank.accepted_count),
        },
        "algebraic_zeta": {
            "dynamic": False,
            "definition": "zeta=phi_T(T)",
            "L_p_used": False,
            "bidirectional_eta_to_zeta_coupling": False,
        },
        "bank": bank_report,
        "population": population,
        "operational_cet": operational,
        "comparison_to_dynamic": comparison,
        "elapsed_seconds": float(time.perf_counter() - started),
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    report_path = reports_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_algebraic_population_report": report}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dynamic-report")
    arguments = parser.parse_args()
    run(arguments.out_dir, dynamic_report=arguments.dynamic_report)


if __name__ == "__main__":
    main()
