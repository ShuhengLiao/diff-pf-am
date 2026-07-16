"""Run single-ST VGG calibration with selectable solid masking."""

from pathlib import Path

from src.pf.tasks.calibrate_vgg_soft_boundary import parse_args, run


DEFAULT_OUT_DIRS = {
    "solid": Path("data/local_results/pf/vgg_single_st_solid_beta_schedule_i300"),
    "none": Path("data/local_results/pf/vgg_single_st_unmasked_beta_schedule_i300"),
}
BETA_SCHEDULE = ((0, 10.0), (50, 20.0), (100, 50.0), (150, 100.0))


def main():
    namespace = parse_args(
        default_out_dir=None,
        description=__doc__,
        include_solid_mask_mode=True,
    )
    if namespace.out_dir is None:
        namespace.out_dir = DEFAULT_OUT_DIRS[namespace.solid_mask_mode]
    run(
        namespace,
        image_st=False,
        boundary_beta_schedule=BETA_SCHEDULE,
        solid_only=namespace.solid_mask_mode == "solid",
        solid_mask_tau=2.5e-4,
    )


if __name__ == "__main__":
    main()
