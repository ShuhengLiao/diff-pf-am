"""Run one arm of the XZ/orthogonal by scheduled/fixed-beta diagnostic."""

import argparse
from pathlib import Path

from src.pf.vgg_design import config
from src.pf.vgg_design.orthogonal_experiment import (
    BETA_MODES,
    OBSERVATIONS,
    run_stage,
)


def _iterations(value):
    parsed = int(value)
    if parsed < len(config.BETA_LEVELS):
        raise argparse.ArgumentTypeError("iterations must be at least 4")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=_iterations, required=True)
    parser.add_argument("--observation", choices=OBSERVATIONS, required=True)
    parser.add_argument("--beta-mode", choices=BETA_MODES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vgg-device", default="cuda")
    parser.add_argument(
        "--microbatch",
        type=int,
        default=config.DEFAULT_MICROBATCH,
    )
    options = parser.parse_args()
    run_stage(
        output_directory=options.output_dir,
        iterations=options.iterations,
        observation=options.observation,
        beta_mode=options.beta_mode,
        vgg_device=options.vgg_device,
        microbatch=options.microbatch,
    )


if __name__ == "__main__":
    main()

