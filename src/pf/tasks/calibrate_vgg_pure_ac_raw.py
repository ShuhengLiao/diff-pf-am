"""Run the raw log(m_g), log(kappa_g) pure-AC VGG control calibration."""

from src.pf.tasks.calibrate_vgg_pure_ac_common import parse_args, run


def main():
    run(parse_args(__doc__), parameterization="raw")


if __name__ == "__main__":
    main()
