"""Run Stage V2-5A pure-VGG 1:3 induction on the native 2 um grid."""

from __future__ import annotations

import argparse
from pathlib import Path

POC_N_STEPS = 14167
N_UPDATES = 50
LEARNING_RATE = 0.1
BOUNDARY_BETA = 10.0
SHAPE_ZYX = (50, 100, 260)
SPACING_UM = 2.0
EXPECTED_BANK_SHA256 = (
    "c78312d2931b8413ef0369c31fac1b44659e23dda80f64a1db2b992d33f7e20e"
)
ARTIFACT_PREFIX = "pure_vgg_content_heavy_beta10_2um"
TASK_NAME = "Stage V2-5A 2 um pure-VGG 1:3 morphology induction"
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


def _build_problem():
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )

    return build_2um_problem()


def run(output_dir, *, sanity_only=False):
    """Run the frozen fresh-only 2 um experiment."""
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    problem = _build_problem()
    return run_spatial_induction(
        output_dir,
        None,
        n_steps=POC_N_STEPS,
        n_updates=N_UPDATES,
        learning_rate=LEARNING_RATE,
        artifact_prefix=ARTIFACT_PREFIX,
        task_name=TASK_NAME,
        snapshot_updates=(),
        boundary_beta=BOUNDARY_BETA,
        expected_normalizers=None,
        expected_q0_gradient=None,
        resume_from=None,
        sanity_only=sanity_only,
        morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        morphology_anchor_update=None,
        prepared_problem=problem,
        prepared_target_problem=None,
        expected_bank_sha256=EXPECTED_BANK_SHA256,
        monitor_mask_only=True,
        cross_init_outputs=False,
        pure_vgg_outputs=True,
        resolution="2um",
        expected_shape=SHAPE_ZYX,
        expected_spacing_um=SPACING_UM,
        remat_mode="three_level",
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        experiment_metadata={
            "same_initial_grains": True,
            "same_candidate_bank": True,
            "fixed_representative_seed": True,
            "sole_scientific_change": "5um_to_2um",
        },
        history_filename="pure_vgg_content_heavy_beta10_2um_trajectory_0000_0050.csv",
        checkpoint_filename="pure_vgg_content_heavy_beta10_2um_latest.npz",
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage V2-5A 2 um pure-VGG 1:3 induction."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, sanity_only=arguments.sanity_only)


if __name__ == "__main__":
    main()
