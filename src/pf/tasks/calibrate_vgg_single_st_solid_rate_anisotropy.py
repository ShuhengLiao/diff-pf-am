"""Explore epsilon in single-ST solid-mask VGG calibration with ReLU rate loss."""

from pathlib import Path

from src.pf.calibration.vgg_rate_objective import (
    FIXED_INTERVAL_PENALTY_WEIGHT,
    RATE_INITIAL,
)
from src.pf.tasks.vgg_single_st_solid_rate_common import parse_args, run


DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_single_st_solid_rate_anisotropy_relu_i500"
)
INITIAL_RATE_SCALE = RATE_INITIAL


def main():
    namespace = parse_args(
        DEFAULT_OUT_DIR,
        __doc__,
        default_n_iters=500,
    )
    run(
        namespace,
        initial_rate_scale=INITIAL_RATE_SCALE,
        interval_penalty=True,
        fixed_interval_penalty_weight=FIXED_INTERVAL_PENALTY_WEIGHT,
        solid_only_boundary=True,
        optimize_anisotropy_epsilon=True,
    )


if __name__ == "__main__":
    main()
