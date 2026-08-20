"""Run the 100-update 5 um hard-V2 VGG beta continuation POC."""

import argparse
from pathlib import Path

SHAPE_ZYX = (20, 40, 104)
POC_N_STEPS = 14167
N_UPDATES = 100


def run(
    output_dir,
    tesr_path,
    n_steps=POC_N_STEPS,
    resume_from=None,
    *,
    n_updates=N_UPDATES,
    enforce_scientific_q0_gate=True,
):
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem
    from src.pf.tasks.stochastic_gradient import (
        hard_v2_real_target_vgg_beta_continuation as continuation,
    )
    from src.pf.tasks.stochastic_gradient import (
        run_hard_v2_real_target_vgg_induction_20step_5um as induction_20step,
    )

    return continuation.run_continuation(
        output_dir,
        build_poc_problem(tesr_path),
        expected_shape=SHAPE_ZYX,
        expected_spacing_um=5.0,
        expected_bank_sha256=induction_20step.EXPECTED_BANK_SHA256,
        n_steps=n_steps,
        resume_from=resume_from,
        n_updates=n_updates,
        enforce_scientific_q0_gate=enforce_scientific_q0_gate,
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run 5 um hard-V2 VGG beta continuation for 100 updates."
    )
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    parser.add_argument("--resume-from", type=Path)
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        n_steps=arguments.n_steps,
        resume_from=arguments.resume_from,
    )


if __name__ == "__main__":
    main()
