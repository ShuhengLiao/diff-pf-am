"""Run unmasked-hard double ST with a detached soft solid-mask gradient."""

from pathlib import Path

from src.pf.tasks.calibrate_vgg_soft_boundary import parse_args, run


DEFAULT_OUT_DIR = Path(
    "data/local_results/pf/vgg_double_st_argmax_detached_beta100_i300"
)


def main():
    namespace = parse_args(
        default_out_dir=DEFAULT_OUT_DIR,
        description=__doc__,
    )
    run(
        namespace,
        image_st=True,
        boundary_beta_schedule=((0, 100.0),),
        solid_only=True,
        solid_mask_tau=2.5e-4,
        detach_solid_mask_gradient=True,
        hard_forward_solid_only=False,
    )


if __name__ == "__main__":
    main()
