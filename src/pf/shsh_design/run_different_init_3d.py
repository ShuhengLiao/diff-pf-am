"""Warm-start different-init inversion with three orthogonal planes."""

import argparse
from pathlib import Path

import numpy as np

from src.pf.shsh_design import config


def run(
    output_directory,
    checkpoint,
    iterations=config.DEFAULT_ITERATIONS,
    full_slices=False,
    prepared_target=None,
):
    from src.pf.shsh_design.optimize import load_checkpoint
    from src.pf.shsh_design.optimize_3d import run_stage_3d
    from src.pf.shsh_design.problem import build_forward_problem
    from src.pf.shsh_design.workflow_3d import prepare_target_3d

    target = prepared_target or prepare_target_3d(
        full_slices=full_slices
    )
    candidate = build_forward_problem(2)
    parameters = load_checkpoint(checkpoint)
    result = run_stage_3d(
        stage_name="different_init_3d",
        target_problem=target.problem,
        candidate_problem=candidate,
        parameters=parameters,
        output_directory=output_directory,
        iterations=iterations,
        roi=target.roi,
        slice_indices=target.slice_indices,
        target_eta=target.eta,
        target_descriptor=target.descriptor,
        warm_start_source=checkpoint,
    )
    numpy_directory = Path(output_directory) / "numpy"
    np.save(
        numpy_directory / "target_melt_projection.npy",
        np.any(target.melted, axis=1),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--iterations",
        type=int,
        default=config.DEFAULT_ITERATIONS,
    )
    parser.add_argument("--full-slices", action="store_true")
    options = parser.parse_args()
    run(
        options.output_dir,
        options.checkpoint,
        iterations=options.iterations,
        full_slices=options.full_slices,
    )


if __name__ == "__main__":
    main()
