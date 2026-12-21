"""Design a laser power history for a reference target with a known power history."""
import argparse
import os
from pathlib import Path

N_STEPS = 14167
N_COEFFICIENTS = 100
INITIAL_POWER_W = 150.0
BETA = 10.0
WD0 = 15.696443557739258
MAX_UPDATES = 100
TARGET_FILE = "recover_target.npz"
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


def run(args):
    from core.tao import require_petsc
    require_petsc()
    import numpy as np
    from utils.io import read_npz, verify_inputs, sha256
    from utils.runtime import require_fp32
    from core.control import _build_basis
    from core.wd import WassersteinLoss
    from core.power import (build_problem, build_calls, section_temperature_maximum,
                                     saved_state_fields)
    from core.optimization import run_tao

    require_fp32(gpu=True)
    records = verify_inputs(args.input_dir)
    data = read_npz(args.input_dir / "fixed_inputs.npz")
    orientations = read_npz(args.input_dir / "orientations.npz")
    target = read_npz(args.input_dir / TARGET_FILE)
    if str(target["schema_name"]) != "simulation_full_domain_pf_target" or str(target["task"]) != "recover":
        raise ValueError("Expected the frozen reference target")
    if target["boundary"].shape != (101, 521) or not bool(target["target_locked"]):
        raise ValueError("Reference target shape or lock differs")
    if float(target["boundary_beta"]) != BETA or not bool(target["vgg_vertical_flip"]):
        raise ValueError("Reference target observation settings differ")
    problem = build_problem(data, orientations)
    _, _, basis, _ = _build_basis(N_COEFFICIENTS)
    basis = basis.astype(np.float32)
    q0 = np.full(N_COEFFICIENTS, INITIAL_POWER_W / 800., np.float32)
    visual = WassersteinLoss(target["boundary"][None], args.weights,
        scales=dict(wd0=WD0, density0=1.), density_enabled=True, vertical_flip=True)
    f, g = build_calls(problem, visual, n_steps=N_STEPS, basis=basis, beta=BETA,
        inner_steps=REMAT_INNER_STEPS, chunks_per_block=REMAT_CHUNKS_PER_BLOCK)
    maximum = section_temperature_maximum(data["centroids"], N_STEPS)

    def state_fields(q, aux):
        return dict(saved_state_fields(aux, target, orientations["ipf_z_colors"],
                                        np.asarray(maximum(aux["power_W"]))), basis_matrix=basis)

    experiment = dict(name="recover", input_files=records, weights_sha256=sha256(args.weights),
        target=TARGET_FILE, steps=N_STEPS, coefficients=N_COEFFICIENTS,
        initial_power_W=INITIAL_POWER_W, beta=BETA, normalization=WD0,
        remat_inner_steps=REMAT_INNER_STEPS, remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK)
    return run_tao(f, g, q0, WD0, args.output_dir, experiment, state_fields,
                   max_updates=args.max_updates, restart=args.restart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=int, default=MAX_UPDATES)
    parser.add_argument("--restart", type=Path)
    args = parser.parse_args()
    if args.max_updates < 0:
        parser.error("--max-updates must be nonnegative")
    from utils.runtime import configure_environment
    configure_environment()
    run(args)


if __name__ == "__main__":
    main()
