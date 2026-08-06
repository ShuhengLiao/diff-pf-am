"""Run the l_g, sigma_g pure-AC VGG calibration."""

from src.pf.tasks.calibrate_vgg_pure_ac_common import parse_args, run


def main():
    run(parse_args(__doc__), parameterization="lg_sigma")


if __name__ == "__main__":
    main()
