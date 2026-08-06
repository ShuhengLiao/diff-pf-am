"""Compare the current D3 embryo with exact Yang2021 grain parameters.

This is an isolated hard-forward probe.  It keeps the selected seed-0 site,
8 um implantation radius, and 4 um implantation-profile width fixed.  The
Yang case changes only the phase-field thermodynamic coefficients and grain
mobility prefactor reconstructed from Yang et al. (2021).  It does not modify
or connect to the default solver.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import jax
import numpy as np

from src.pf.gaussian_nucleation.compact_sphere.ambbench_case0 import (
    build_compact_sphere_case0_problem,
)
from src.pf.gaussian_nucleation.compact_sphere.config import (
    CompactSphereParameters,
)
from src.pf.gaussian_nucleation.config import GaussianMaterialConfig
from src.pf.independent_zeta.calibration import calibrate_L_p
from src.pf.independent_zeta.model import IndependentZetaParameters
from src.pf.tasks.run_independent_cet_probes import (
    AC_SUBSTEPS,
    CHUNK,
    INTERFACE_WIDTH_UM,
    KINETIC_SCALE,
    N_STEPS,
    POST_STEPS,
    PROPOSAL_DENSITY_M3,
    RADIUS_UM,
    _parameters,
    _sphere,
    select_sites,
)
from src.pf.tasks.run_yang_survival_existence_probes import (
    PROBE_D3,
    YANG_GAMMA_P,
    YANG_PHASE_BETA,
    _run_site,
    _site_cooling_rate,
)


CURRENT_D3 = "current_d3"
YANG2021_EXACT = "yang2021_exact"
CASES = (CURRENT_D3, YANG2021_EXACT)

YANG_D0_M4_PER_J_S = 0.034
YANG_QG_J_PER_MOL = 140_000.0
YANG_SIGMA_J_PER_M2 = 0.385
YANG_LP_UM = 9.6
YANG_LG_UM = 9.6
YANG_DELTA_FP = 0.25
YANG_DELTA_FG = 0.125
YANG_AK = 3.0 / 4.0


def yang2021_coefficients(grain_width_um=YANG_LG_UM):
    """Return Yang2021 coefficients in this repository's mm-J-s units.

    ``grain_width_um`` is the numerical diffuse grain-boundary width.  The
    liquid/solid width remains the published 9.6 um.  Varying the grain width
    changes ``m_g``, ``kappa_g`` and ``L0`` together according to Yang et al.
    Eqs. (14), (16) and (17), so the prescribed grain-boundary energy and
    sharp-interface mobility are not changed accidentally.
    """
    sigma_j_per_mm2 = YANG_SIGMA_J_PER_M2 * 1.0e-6
    lp_mm = YANG_LP_UM * 1.0e-3
    lg_mm = float(grain_width_um) * 1.0e-3
    if lg_mm <= 0.0:
        raise ValueError("grain_width_um must be positive")
    m_p = 3.0 * sigma_j_per_mm2 / (4.0 * YANG_DELTA_FP * lp_mm)
    m_g = 3.0 * sigma_j_per_mm2 / (4.0 * YANG_DELTA_FG * lg_mm)
    kappa_p = 3.0 * sigma_j_per_mm2 * lp_mm / 4.0
    kappa_g = YANG_AK * sigma_j_per_mm2 * lg_mm
    # Eq. (17): L_g = D_g / (a_k l_g).  Convert m^3 to mm^3.
    L0 = (
        YANG_D0_M4_PER_J_S
        / (YANG_AK * float(grain_width_um) * 1.0e-6)
        * 1.0e9
    )
    return {
        "m_p": m_p,
        "m_g": m_g,
        "kappa_p": kappa_p,
        "kappa_g": kappa_g,
        "L0_mm3_per_J_s": L0,
        "Qg_J_per_mol": YANG_QG_J_PER_MOL,
        "gas_const_J_per_mol_K": 8.314462618,
        "a_k": YANG_AK,
        "sigma_g_J_per_m2": YANG_SIGMA_J_PER_M2,
        "grain_width_um": float(grain_width_um),
        "delta_f_g": YANG_DELTA_FG,
    }


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _calibrate(problem, site, coefficients):
    cooling_rate, crossing_step = _site_cooling_rate(problem, site, 1609.0)
    calibration = calibrate_L_p(
        problem["config"],
        cooling_rate,
        center_temperature_K=1609.0,
        phase_beta=YANG_PHASE_BETA,
        m_p=coefficients["m_p"],
        kappa_p=coefficients["kappa_p"],
        gamma_p=YANG_GAMMA_P,
    )
    calibration["high_site_crossing_step"] = crossing_step
    selected = calibration["selected_L_p"]
    mode = "velocity_matched"
    if not calibration["pass"]:
        best = calibration["best"]
        if not (
            best["eta_finite"]
            and best["zeta_finite"]
            and np.isfinite(best["relative_velocity_error"])
        ):
            raise RuntimeError("no finite stable L_p fallback")
        selected = best["L_p"]
        mode = "fallback_best_stable"
    return calibration, mode, IndependentZetaParameters(
        m_p=coefficients["m_p"],
        kappa_p=coefficients["kappa_p"],
        L_p=selected,
        gamma_p=YANG_GAMMA_P,
    )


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
    current_parameters = _parameters()
    base_problem = build_compact_sphere_case0_problem(
        n_steps=N_STEPS,
        chunk=CHUNK,
        bank_seed=0,
        proposal_density_m3=PROPOSAL_DENSITY_M3,
        sphere_config=sphere,
    )
    sites, candidates = select_sites(base_problem, sphere, current_parameters)
    high_site = next(site for site in sites if site["clearance_class"] == "high")
    (reports_dir / "selected_sites.json").write_text(
        json.dumps({"sites": sites, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )

    exact = yang2021_coefficients()
    current_coefficients = {
        "m_p": current_parameters.m_g / 2.0,
        "m_g": current_parameters.m_g,
        "kappa_p": current_parameters.kappa_g,
        "kappa_g": current_parameters.kappa_g,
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
        mean_undercooling_K=current_parameters.mean_undercooling_K,
        std_undercooling_K=current_parameters.std_undercooling_K,
        anisotropy_epsilon=0.0,
    )

    case_inputs = {
        CURRENT_D3: (base_problem, current_parameters, current_coefficients),
        YANG2021_EXACT: (exact_problem, exact_parameters, exact),
    }
    rows = []
    calibrations = {}
    calibration_modes = {}
    zeta_parameters = {}
    for case, (problem, parameters, coefficients) in case_inputs.items():
        calibration, mode, zeta = _calibrate(
            problem, high_site, coefficients
        )
        calibrations[case] = calibration
        calibration_modes[case] = mode
        zeta_parameters[case] = zeta
        (reports_dir / f"{case}_zeta_calibration.json").write_text(
            json.dumps(calibration, indent=2), encoding="utf-8"
        )
        case_numpy_dir = numpy_dir / case
        case_numpy_dir.mkdir(parents=True, exist_ok=True)
        row = _run_site(
            problem,
            high_site,
            PROBE_D3,
            sphere,
            parameters,
            zeta,
            case_numpy_dir,
        )
        row = {
            "case": case,
            "eta_kinetic_scale": float(parameters.kinetic_scale),
            "eta_L0_mm3_per_J_s": float(problem["config"].material.L0),
            "m_g": float(parameters.m_g),
            "kappa_g": float(parameters.kappa_g),
            "m_p": float(zeta.m_p),
            "kappa_p": float(zeta.kappa_p),
            "L_p": float(zeta.L_p),
            "calibration_mode": mode,
            "calibration_pass": bool(calibration["pass"]),
            **row,
        }
        rows.append(row)
        print(json.dumps({"high_site": row}), flush=True)

    report = {
        "task": "current D3 versus exact Yang2021 parameter survival probe",
        "complete": True,
        "hard_forward_only": True,
        "site_selection": "shared seed-0 B-derived high-clearance site",
        "high_site": high_site,
        "fixed_implantation": {
            "radius_um": RADIUS_UM,
            "profile_interface_width_um": INTERFACE_WIDTH_UM,
            "q_write_max": 0.9,
            "ac_substeps": AC_SUBSTEPS,
            "post_steps": list(POST_STEPS),
        },
        "yang2021_source_parameters": {
            "D0_m4_per_J_s": YANG_D0_M4_PER_J_S,
            "Qg_J_per_mol": YANG_QG_J_PER_MOL,
            "sigma_J_per_m2": YANG_SIGMA_J_PER_M2,
            "l_p_um": YANG_LP_UM,
            "l_g_um": YANG_LG_UM,
            "delta_f_p": YANG_DELTA_FP,
            "delta_f_g": YANG_DELTA_FG,
            "a_k": YANG_AK,
            "phase_beta": YANG_PHASE_BETA,
            "gamma_p": YANG_GAMMA_P,
        },
        "derived_coefficients": exact,
        "current_effective_eta_L0": (
            current_coefficients["L0_mm3_per_J_s"] * KINETIC_SCALE
        ),
        "yang_effective_eta_L0": exact["L0_mm3_per_J_s"],
        "calibrations": calibrations,
        "calibration_modes": calibration_modes,
        "cases": rows,
        "yang_high_site_pass": bool(rows[1]["local_pass"]),
        "expanded_to_three_sites": False,
        "soft_backward_executed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "jax_version": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
    }
    (reports_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_csv(reports_dir / "cases.csv", rows)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.out_dir)


if __name__ == "__main__":
    main()
