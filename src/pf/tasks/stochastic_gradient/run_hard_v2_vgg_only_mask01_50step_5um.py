"""Run Stage V2-4U VGG-only induction with fixed mask weight 0.1."""

from __future__ import annotations

import argparse

from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_beta10_50step_5um import (
    BOUNDARY_BETA,
    EXPECTED_NORMALIZERS,
    LEARNING_RATE,
    POC_N_STEPS,
)


N_UPDATES = 50
FIXED_MASK_WEIGHT = 0.1
EXPECTED_MASK_SCALE = 0.14318110048770905
MORPHOLOGY_WEIGHTS = (1.0, 1.0, 0.0)
ARTIFACT_PREFIX = "vgg_only_mask01_from_start_beta10_5um"
HISTORY_FILENAME = "vgg_only_mask01_trajectory_0000_0050.csv"
CHECKPOINT_FILENAME = "vgg_only_mask01_from_start_latest.npz"
TASK_NAME = "Stage V2-4U VGG-only 1:1 plus fixed melt-mask 0.1 from start"


def run(output_dir, tesr_path, *, resume_from=None, sanity_only=False):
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
        fixed_mask_weight=FIXED_MASK_WEIGHT,
        expected_mask_scale=EXPECTED_MASK_SCALE,
        morphology_weights=MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        boundary_monitor_figure=True,
        morphology_anchor_update=20,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from")
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.tesr,
        resume_from=arguments.resume_from,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
