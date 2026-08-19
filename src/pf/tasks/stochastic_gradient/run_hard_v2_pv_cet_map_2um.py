"""Run the fixed-8/4-K hard-V2 P-v CET map on the native 2 um grid."""
import argparse
from pathlib import Path

import numpy as np

from src.pf.ss316l_design.parameters import DT_S
from src.pf.tasks.screen_ss316l_design_x_domain import build_x_problem
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    MEAN_UNDERCOOLING_K,
    POC_N_STEPS,
    STD_UNDERCOOLING_K,
    run_problem,
)


SHAPE_ZYX = (50, 100, 260)
SPACING_UM = 2.0
DOMAIN_XYZ_UM = (520.0, 200.0, 100.0)
EXPECTED_BANK_SHA256 = (
    "c78312d2931b8413ef0369c31fac1b44659e23dda80f64a1db2b992d33f7e20e"
)


def build_2um_problem():
    """Build and validate the native fine problem used by the 5 um mapping."""
    problem = build_x_problem(520)
    shape = tuple(int(value) for value in problem["shape_zyx"])
    spacing_xyz_um = tuple(
        1000.0 * float(value) for value in problem["config"].spacing
    )
    domain_xyz_um = tuple(
        shape[index] * spacing_xyz_um[2 - index]
        for index in (2, 1, 0)
    )
    if shape != SHAPE_ZYX:
        raise RuntimeError(f"unexpected 2 um shape {shape}")
    if not np.allclose(spacing_xyz_um, (SPACING_UM,) * 3):
        raise RuntimeError(f"unexpected 2 um spacing {spacing_xyz_um}")
    if not np.allclose(domain_xyz_um, DOMAIN_XYZ_UM):
        raise RuntimeError(f"2 um domain changed to {domain_xyz_um}")
    if float(problem["config"].dt) != DT_S:
        raise RuntimeError("2 um time step changed")
    if float(problem["sphere_config"].radius_um) != 2.0:
        raise RuntimeError("2 um nucleus radius changed")
    if float(problem["sphere_config"].interface_width_um) != 4.0:
        raise RuntimeError("2 um nucleus interface width changed")
    if problem["bank_sha256"] != EXPECTED_BANK_SHA256:
        raise RuntimeError("2 um candidate bank changed")
    if (MEAN_UNDERCOOLING_K, STD_UNDERCOOLING_K) != (8.0, 4.0):
        raise RuntimeError("P-v comparison must use the frozen 8/4 K threshold")
    problem["parameters"] = problem["parameters"]._replace(
        mean_undercooling_K=MEAN_UNDERCOOLING_K,
        std_undercooling_K=STD_UNDERCOOLING_K,
    )
    problem["xz_index"] = shape[1] // 2
    return problem


def run(output_dir, n_steps=POC_N_STEPS):
    return run_problem(
        output_dir,
        build_2um_problem(),
        n_steps,
        task="Stage V2-1B fixed-nucleation 2 um P-v CET capability map",
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Map fixed-8/4-K hard-V2 CET morphology on the 2 um grid."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    run(arguments.output_dir, arguments.n_steps)
