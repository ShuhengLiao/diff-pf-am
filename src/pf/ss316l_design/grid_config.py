"""Frozen phase-two SS316L power-velocity grid contract."""
import math

from src.pf.ss316l_design.parameters import DT_S


POWERS_W = (220.0, 250.0, 280.0, 310.0, 340.0, 370.0)
VELOCITIES_MM_PER_S = (600.0, 700.0, 800.0, 900.0, 1000.0)

TRACK_LENGTH_MM = 0.4
COOLING_TAIL_S = 1.5e-3
MAX_EMISSION_INTERVAL_S = 1.0e-5
SCAN_CHUNK_STEPS = 50
STEADY_X_MM = (0.10, 0.40)
X_PROFILE_BIN_UM = 20.0

MAIN_BANK_SEED = 0
ROBUSTNESS_BANK_SEEDS = (1, 2)
MAIN_DENSITY_M3 = 1.5e14
RADIUS_UM = 2.0

MAX_MELT_DEPTH_DIFFERENCE_UM = 7.0
MAX_MELT_WIDTH_DIFFERENCE_UM = 12.0
SLICES_PER_PLANE = 5


def laser_on_time_s(velocity_mm_per_s):
    velocity = float(velocity_mm_per_s)
    if velocity <= 0.0:
        raise ValueError("velocity_mm_per_s must be positive")
    return TRACK_LENGTH_MM / velocity


def thermal_integral_steps(velocity_mm_per_s):
    return int(
        math.ceil(laser_on_time_s(velocity_mm_per_s) / MAX_EMISSION_INTERVAL_S)
    )


def simulation_steps(velocity_mm_per_s):
    raw = (laser_on_time_s(velocity_mm_per_s) + COOLING_TAIL_S) / DT_S
    return int(math.ceil(raw / SCAN_CHUNK_STEPS) * SCAN_CHUNK_STEPS)


def simulation_time_s(velocity_mm_per_s):
    return simulation_steps(velocity_mm_per_s) * DT_S


def case_key(power_W, velocity_mm_per_s, bank_seed=MAIN_BANK_SEED, density_m3=MAIN_DENSITY_M3):
    density = "0" if float(density_m3) == 0.0 else f"{float(density_m3):.3e}"
    return (
        f"p{float(power_W):06.1f}_v{float(velocity_mm_per_s):06.1f}"
        f"_seed{int(bank_seed)}_density{density}"
    ).replace("+", "")


def grid_cases(powers=POWERS_W, velocities=VELOCITIES_MM_PER_S):
    return tuple(
        (float(power), float(velocity))
        for velocity in velocities
        for power in powers
    )
