"""Run same-initialization and different-initialization SHSH design stages."""

import argparse
from datetime import datetime
from pathlib import Path

from src.pf.shsh_design import config
from src.pf.shsh_design.run_different_init import run as run_different_init
from src.pf.shsh_design.run_same_init import run as run_same_init


def _default_output():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("data/local_results") / f"{timestamp}_shsh_power_design"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--same-iterations", type=int, default=config.DEFAULT_ITERATIONS
    )
    parser.add_argument(
        "--different-iterations",
        type=int,
        default=config.DEFAULT_ITERATIONS,
    )
    options = parser.parse_args()
    from src.pf.shsh_design.workflow import prepare_target

    output_directory = options.output_dir or _default_output()
    same_directory = output_directory / "01_same_init"
    different_directory = output_directory / "02_different_init"

    target = prepare_target()
    run_same_init(
        same_directory,
        iterations=options.same_iterations,
        prepared_target=target,
    )
    run_different_init(
        different_directory,
        same_directory / "checkpoints" / "best.pkl",
        iterations=options.different_iterations,
        prepared_target=target,
    )


if __name__ == "__main__":
    main()
