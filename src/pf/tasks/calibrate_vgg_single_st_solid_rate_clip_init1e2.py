"""Run the clip-100 experiment with rate_scale initialized at 1e-2."""
from pathlib import Path

from src.pf.tasks.vgg_single_st_solid_rate_common import parse_args, run


DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_single_st_solid_rate_clip100_init1e2_i300"
)
INITIAL_RATE_SCALE = 1e-2
GRADIENT_CLIP_NORM = 100.0


def main():
    namespace = parse_args(DEFAULT_OUT_DIR, __doc__)
    run(
        namespace,
        initial_rate_scale=INITIAL_RATE_SCALE,
        gradient_clip_norm=GRADIENT_CLIP_NORM,
    )


if __name__ == "__main__":
    main()
