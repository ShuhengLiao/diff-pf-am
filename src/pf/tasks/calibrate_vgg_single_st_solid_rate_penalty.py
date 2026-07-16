"""Optimize three parameters with single ST, a solid mask, and a rate penalty."""
from pathlib import Path

from src.pf.tasks.vgg_single_st_solid_rate_common import parse_args, run


DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_single_st_solid_rate_penalty_i300"
)
INITIAL_RATE_SCALE = 1e-2


def main():
    namespace = parse_args(
        DEFAULT_OUT_DIR,
        __doc__,
        include_rate_penalty_weight=True,
    )
    run(
        namespace,
        initial_rate_scale=INITIAL_RATE_SCALE,
        rate_penalty_weight=namespace.rate_penalty_weight,
    )


if __name__ == "__main__":
    main()
