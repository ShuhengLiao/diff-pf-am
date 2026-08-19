"""Run the native 2 um, 500-update hard-V2 VGG induction."""

import argparse
from pathlib import Path

from src.pf.tasks.stochastic_gradient.hard_v2_real_target_vgg_induction_long import (
    run_long,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_backward_comparison_5um import (
    POC_N_STEPS,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
    EXPECTED_BANK_SHA256,
    SHAPE_ZYX,
    build_2um_problem,
)


def run(output_dir, n_steps=POC_N_STEPS, resume_from=None, *, n_updates=500):
    return run_long(
        output_dir,
        build_2um_problem(),
        resolution="2um",
        expected_shape=SHAPE_ZYX,
        expected_spacing_um=2.0,
        expected_bank_sha256=EXPECTED_BANK_SHA256,
        remat_mode="three_level",
        n_steps=n_steps,
        resume_from=resume_from,
        n_updates=n_updates,
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run 500-update hard-V2 real-target VGG induction at 2 um."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        n_steps=arguments.n_steps,
        resume_from=arguments.resume_from,
    )


if __name__ == "__main__":
    main()
