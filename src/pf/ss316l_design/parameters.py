"""Frozen SS316L phase-field, thermal, process, and Gaussian parameters."""
from copy import deepcopy


SIM_TO_REAL_CODE_EFFECTIVE = "sim_to_real_code_effective"
PAPER_RECONSTRUCTED_AK075 = "paper_reconstructed_ak075"
PARAMETER_NAMES = (
    SIM_TO_REAL_CODE_EFFECTIVE,
    PAPER_RECONSTRUCTED_AK075,
)

SIM_TO_REAL_COMMIT = "e93724cee024d890cd86f0deb4be54c1e3bd58bb"
SIM_TO_REAL_URL = (
    "https://github.com/CMSL-HKUST/sim-to-real/tree/"
    + SIM_TO_REAL_COMMIT
)
YANG2021_DOI = "10.1038/s41524-021-00524-6"

SOLIDUS_TEMPERATURE_K = 1650.0
LIQUIDUS_TEMPERATURE_K = 1723.0
DENSITY_KG_PER_MM3 = 8.0842e-6
HEAT_CAPACITY_J_PER_KG_K = 770.2
THERMAL_DIFFUSIVITY_MM2_PER_S = 5.2
AMBIENT_TEMPERATURE_K = 300.0

DOMAIN_MM = (0.6, 0.2, 0.1)
FULL_GRID_SHAPE_ZYX = (50, 100, 300)
REDUCED_GRID_SHAPE_ZYX = (24, 32, 96)
NUM_ORIENTATIONS = 20
NUM_GRAINS = 12000
NEPER_SEED = 1
GAUSSIAN_BANK_SEED = 0

DT_S = 2.0e-7
LASER_OFF_TIME_S = 5.0e-4
TOTAL_TIME_S = 2.0e-3
N_STEPS = 10000
LASER_POWER_W = 310.0
SCAN_VELOCITY_MM_PER_S = 800.0
ABSORBED_POWER_FRACTION = 0.4
LASER_START_X_MM = 0.05
HEAT_AXES_MM = (0.05, 0.05, 0.07)
THERMAL_INTEGRAL_STEPS = 50

THERMAL_SELECTION = {
    "method": "lowest line energy inside the prescribed full-grid melt-envelope target",
    "candidate_power_W": [220.0, 250.0, 280.0, 310.0, 340.0, 370.0],
    "candidate_velocity_mm_per_s": [800.0, 1000.0],
    "target_width_um": [120.0, 140.0],
    "target_depth_um": [65.0, 75.0],
    "selected_full_grid_width_um": 120.0,
    "selected_full_grid_depth_um": 66.0,
    "selected_full_grid_length_um": 452.0,
    "through_thickness": False,
}

FROZEN_RADIUS_UM = 2.0
RESOLIDIFICATION_Q_MIN = 0.5
RESOLIDIFICATION_FRACTION_MIN = 0.95
RESOLIDIFICATION_CHECK_STRIDE_STEPS = 100
RESOLIDIFICATION_CONSECUTIVE_CHECKS = 3

PARENT_DENSITY_M3 = 1.5e14
DENSITY_GRID_M3 = (
    2.5e13,
    5.0e13,
    7.5e13,
    1.0e14,
    1.25e14,
    1.5e14,
)
RADIUS_GRID_UM = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)

SPHERE_FIXED = {
    "interface_width_um": 4.0,
    "activation_tau_K": 1.0,
    "q_arm_max": 0.1,
    "q_nucleation_max": 0.1,
    "q_capture_min": 0.5,
    "q_write_max": 0.1,
    "q_tau": 0.02,
    "ac_substeps": 4,
    "site_chunk_size": 16,
}
GAUSSIAN_FIXED = {
    "mean_undercooling_K": 12.0,
    "std_undercooling_K": 6.0,
    "kinetic_scale": 1.0,
    "anisotropy_epsilon": 0.0,
}

_PARAMETERS = {
    SIM_TO_REAL_CODE_EFFECTIVE: {
        "name": SIM_TO_REAL_CODE_EFFECTIVE,
        "provenance": {
            "kind": "code-effective",
            "source": SIM_TO_REAL_URL,
            "commit": SIM_TO_REAL_COMMIT,
            "note": "literal PF coefficients with local x5 and gradient x0.1",
        },
        "source_values": {
            "m_g_J_per_mm3": 2.4e-4,
            "kappa_g_J_per_mm": 2.77e-9,
            "L0_mm3_per_J_s": 3.5e12,
            "local_energy_multiplier": 5.0,
            "gradient_energy_multiplier": 0.1,
            "Qg_J_per_mol": 1.4e5,
            "gas_const_J_per_mol_K": 8.3,
        },
        "effective_ac": {
            "m_g_J_per_mm3": 1.2e-3,
            "kappa_g_J_per_mm": 2.77e-10,
            "L0_mm3_per_J_s": 3.5e12,
            "Qg_J_per_mol": 1.4e5,
            "gas_const_J_per_mol_K": 8.3,
        },
    },
    PAPER_RECONSTRUCTED_AK075: {
        "name": PAPER_RECONSTRUCTED_AK075,
        "provenance": {
            "kind": "paper-reconstructed",
            "source": "https://doi.org/" + YANG2021_DOI,
            "doi": YANG2021_DOI,
            "note": "a_k=0.75 is a reconstruction assumption, not an explicit paper value",
        },
        "source_values": {
            "D0_m4_per_J_s": 0.034,
            "sigma_g_J_per_m2": 0.385,
            "grain_width_um": 9.6,
            "delta_f_g": 0.125,
            "a_k_reconstruction": 0.75,
            "Qg_J_per_mol": 1.4e5,
            "gas_const_J_per_mol_K": 8.314462618,
        },
        "effective_ac": {
            "m_g_J_per_mm3": 2.40625e-4,
            "kappa_g_J_per_mm": 2.772e-9,
            "L0_mm3_per_J_s": 4.722222222222222e12,
            "Qg_J_per_mol": 1.4e5,
            "gas_const_J_per_mol_K": 8.314462618,
        },
    },
}


def parameter_set(name):
    """Return one frozen parameter mapping without exposing mutable globals."""
    if name not in _PARAMETERS:
        raise ValueError(
            f"unknown SS316L parameter set {name!r}; expected {PARAMETER_NAMES}"
        )
    result = deepcopy(_PARAMETERS[name])
    result["thermal"] = {
        "solidus_temperature_K": SOLIDUS_TEMPERATURE_K,
        "liquidus_temperature_K": LIQUIDUS_TEMPERATURE_K,
        "density_kg_per_mm3": DENSITY_KG_PER_MM3,
        "heat_capacity_J_per_kg_K": HEAT_CAPACITY_J_PER_KG_K,
        "thermal_diffusivity_mm2_per_s": THERMAL_DIFFUSIVITY_MM2_PER_S,
        "ambient_temperature_K": AMBIENT_TEMPERATURE_K,
    }
    result["process"] = {
        "laser_power_W": LASER_POWER_W,
        "scan_velocity_mm_per_s": SCAN_VELOCITY_MM_PER_S,
        "absorbed_power_fraction": ABSORBED_POWER_FRACTION,
        "heat_axes_mm": list(HEAT_AXES_MM),
        "laser_start_x_mm": LASER_START_X_MM,
        "laser_off_time_s": LASER_OFF_TIME_S,
        "total_time_s": TOTAL_TIME_S,
        "dt_s": DT_S,
        "thermal_selection": deepcopy(THERMAL_SELECTION),
        "resolidification": {
            "q_min": RESOLIDIFICATION_Q_MIN,
            "minimum_fraction": RESOLIDIFICATION_FRACTION_MIN,
            "check_stride_steps": RESOLIDIFICATION_CHECK_STRIDE_STEPS,
            "consecutive_checks": RESOLIDIFICATION_CONSECUTIVE_CHECKS,
            "maximum_time_s": TOTAL_TIME_S,
        },
    }
    result["gaussian"] = {**GAUSSIAN_FIXED, **SPHERE_FIXED}
    return result
