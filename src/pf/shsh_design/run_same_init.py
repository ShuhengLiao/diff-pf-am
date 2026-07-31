"""Stage 1: recover target descriptors from the same Neper initial structure."""

import argparse
from datetime import datetime
from pathlib import Path

import jax
import numpy as onp

from src.pf.shsh_design import config


def run(
    output_directory,
    iterations=config.DEFAULT_ITERATIONS,
    prepared_target=None,
):
    from src.pf.shsh_design.optimize import run_stage
    from src.pf.shsh_design.problem import initialize_mlp
    from src.pf.shsh_design.workflow import prepare_target

    target = prepared_target or prepare_target()
    parameters = initialize_mlp(jax.random.PRNGKey(0))
    result = run_stage(
        stage_name="same_init",
        target_problem=target.problem,
        candidate_problem=target.problem,
        parameters=parameters,
        output_directory=output_directory,
        iterations=iterations,
        roi=target.roi,
        target_eta=target.eta,
        target_descriptor=target.descriptor,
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
        / "01_same_init"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--iterations", type=int, default=config.DEFAULT_ITERATIONS
    )
    options = parser.parse_args()
    run(
        options.output_dir or _default_output(),
        iterations=options.iterations,
    )


if __name__ == "__main__":
    main()
