"""Resume Stage V2-4K exactly from global update 50 through update 100."""

from __future__ import annotations

import argparse

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
    LEARNING_RATE,
    POC_N_STEPS,
)


N_UPDATES = 100
ARTIFACT_PREFIX = "beta10_segment_0050_0100"
HISTORY_FILENAME = "beta10_segment_0050_0100_raw.csv"
CHECKPOINT_FILENAME = "vgg_spatial_induction_beta10_latest.npz"
TASK_NAME = "Stage V2-4L beta10 exact Adam resume from update 50 to 100"


def run(
    output_dir,
    tesr_path,
    resume_from,
    n_steps=POC_N_STEPS,
    *,
    sanity_only=False,
):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        run as run_spatial_induction,
    )

    return run_spatial_induction(
        output_dir,
        tesr_path,
        n_steps=n_steps,
        n_updates=N_UPDATES,
        learning_rate=LEARNING_RATE,
        artifact_prefix=ARTIFACT_PREFIX,
        task_name=TASK_NAME,
        snapshot_updates=(),
        boundary_beta=BOUNDARY_BETA,
        expected_normalizers=EXPECTED_NORMALIZERS,
        expected_q0_gradient=None,
        resume_from=resume_from,
        history_filename=HISTORY_FILENAME,
        checkpoint_filename=CHECKPOINT_FILENAME,
        sanity_only=sanity_only,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--n-steps", type=int, default=POC_N_STEPS)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.resume_from,
        n_steps=arguments.n_steps,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
