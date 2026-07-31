"""Cold-start VGG power design from the target's seed-1 structure."""

import argparse
from pathlib import Path

from src.pf.vgg_design import config


def run(
    output_directory,
    iterations,
    *,
    vgg_device="cuda",
    microbatch=config.DEFAULT_MICROBATCH,
    prepared_target=None,
):
    from src.pf.vgg_design.experiment import (
        assert_output_available,
        prepare_target,
        run_stage,
    )

    assert_output_available(output_directory)
    target = prepared_target or prepare_target()
    return run_stage(
        stage_name="same_init",
        target=target,
        candidate_problem=target.problem,
        output_directory=output_directory,
        iterations=iterations,
        vgg_device=vgg_device,
        microbatch=microbatch,
    )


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
    run(
        options.output_dir,
        options.iterations,
        vgg_device=options.vgg_device,
        microbatch=options.microbatch,
    )


if __name__ == "__main__":
    main()
