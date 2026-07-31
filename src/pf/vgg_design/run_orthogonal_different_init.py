"""Run seed-1 target versus seed-2 candidate with orthogonal hybrid VGG."""

import argparse
from pathlib import Path

from src.pf.shsh_design.problem import build_forward_problem
from src.pf.vgg_design import config
from src.pf.vgg_design.orthogonal_experiment import run_stage


def _iterations(value):
    parsed = int(value)
    if parsed < len(config.BETA_LEVELS):
        raise argparse.ArgumentTypeError("iterations must be at least 4")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=_iterations, required=True)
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
        observation="orthogonal",
        beta_mode="fixed100",
        stage_name="different_init",
        candidate_problem=build_forward_problem(2),
        vgg_device=options.vgg_device,
        microbatch=options.microbatch,
    )


if __name__ == "__main__":
    main()
