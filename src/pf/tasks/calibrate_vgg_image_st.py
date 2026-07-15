"""Calibrate AM-Bench parameters with hard-forward, soft-backward VGG images."""
from pathlib import Path

from src.pf.tasks.calibrate_vgg_soft_boundary import parse_args, run


DEFAULT_OUT_DIR = Path("data/local_results/pf/vgg_image_st_calibration")


def main():
    namespace = parse_args(default_out_dir=DEFAULT_OUT_DIR, description=__doc__)
    run(namespace, image_st=True)


if __name__ == "__main__":
    main()
