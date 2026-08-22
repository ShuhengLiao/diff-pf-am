"""Run Stage V2-4S from the exact beta10 update-50 Adam checkpoint."""

from __future__ import annotations

import argparse

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
    LEARNING_RATE,
    POC_N_STEPS,
)


N_UPDATES = 100
MASK_SCHEDULE = (50, 80, 0.5)
EXPECTED_MASK_SCALE = 0.14318110048770905
ARTIFACT_PREFIX = "late_melt_mask_schedule_beta10_5um"
HISTORY_FILENAME = "late_melt_mask_segment_0050_0100.csv"
STITCHED_HISTORY_FILENAME = "late_melt_mask_trajectory_0000_0100.csv"
CHECKPOINT_FILENAME = "late_melt_mask_schedule_latest.npz"
TASK_NAME = "Stage V2-4S late melt-mask beta10 morphology induction"


def run(output_dir, tesr_path, resume_from, prefix_history, *, sanity_only=False):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        run as run_spatial_induction,
    )

    return run_spatial_induction(
        output_dir,
        tesr_path,
        n_steps=POC_N_STEPS,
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
        mask_schedule=MASK_SCHEDULE,
        prefix_history_path=prefix_history,
        stitched_history_filename=STITCHED_HISTORY_FILENAME,
        expected_mask_scale=EXPECTED_MASK_SCALE,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from", required=True)
    parser.add_argument("--prefix-history", required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        arguments.resume_from,
        arguments.prefix_history,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
