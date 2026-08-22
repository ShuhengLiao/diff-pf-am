"""Run Stage V2-4V content-heavy VGG with the late melt-mask schedule."""

from __future__ import annotations

import argparse

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
    LEARNING_RATE,
    POC_N_STEPS,
)


N_UPDATES = 50
MASK_SCHEDULE = (25, 40, 0.5)
EXPECTED_MASK_SCALE = 0.14318110048770905
MORPHOLOGY_WEIGHTS = (0.5, 1.5, 0.0)
ARTIFACT_PREFIX = "content_heavy_vgg_late_mask_beta10_5um"
HISTORY_FILENAME = "content_heavy_vgg_late_mask_trajectory_0000_0050.csv"
CHECKPOINT_FILENAME = "content_heavy_vgg_late_mask_latest.npz"
TASK_NAME = "Stage V2-4V content-heavy VGG plus late melt-mask"


def run(output_dir, tesr_path, *, sanity_only=False):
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
        resume_from=None,
        history_filename=HISTORY_FILENAME,
        checkpoint_filename=CHECKPOINT_FILENAME,
        sanity_only=sanity_only,
        mask_schedule=MASK_SCHEDULE,
        expected_mask_scale=EXPECTED_MASK_SCALE,
        morphology_weights=MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        boundary_monitor_figure=True,
        morphology_anchor_update=25,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
