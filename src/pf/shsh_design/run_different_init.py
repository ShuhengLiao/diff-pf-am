"""Stage 2: optimize from Neper seed 2 using the stage-1 best MLP."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as onp

from src.pf.shsh_design import config


def run(
    output_directory,
    stage1_checkpoint,
    iterations=config.DEFAULT_ITERATIONS,
    prepared_target=None,
):
    from src.pf.shsh_design.optimize import load_checkpoint, run_stage
    from src.pf.shsh_design.problem import build_forward_problem
    from src.pf.shsh_design.workflow import prepare_target

    target = prepared_target or prepare_target()
    candidate = build_forward_problem(2)
    parameters = load_checkpoint(stage1_checkpoint)
    result = run_stage(
        stage_name="different_init",
        target_problem=target.problem,
        candidate_problem=candidate,
        parameters=parameters,
        output_directory=output_directory,
        iterations=iterations,
        roi=target.roi,
        target_eta=target.eta,
        target_descriptor=target.descriptor,
        warm_start_source=stage1_checkpoint,
    )
    numpy_directory = Path(output_directory) / "numpy"
    numpy_directory.mkdir(parents=True, exist_ok=True)
    onp.save(
        numpy_directory / "target_melt_projection.npy",
        onp.any(target.melted, axis=1),
    )
    return result


def _default_output():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        Path("data/local_results")
        / f"{timestamp}_shsh_power_design"
        / "02_different_init"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--iterations", type=int, default=config.DEFAULT_ITERATIONS
    )
    options = parser.parse_args()
    run(
        options.output_dir or _default_output(),
        options.stage1_checkpoint,
        iterations=options.iterations,
    )


if __name__ == "__main__":
    main()
