"""Run a fresh 30-update 2 um morphology optimization with Adam lr=0.03."""

from __future__ import annotations

import argparse
from pathlib import Path


N_UPDATES = 30
N_STEPS = 14167
LEARNING_RATE = 0.03
BOUNDARY_BETA = 10.0
SHAPE_ZYX = (50, 100, 260)
SPACING_UM = 2.0
PRODUCTION_REMAT_MODE = "two_level"
PRODUCTION_REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64
EXPECTED_BANK_SHA256 = (
    "c78312d2931b8413ef0369c31fac1b44659e23dda80f64a1db2b992d33f7e20e"
)
ARTIFACT_PREFIX = "morphology_observation_beta10_lr003_2um_30step"


def _configure_global_fp32():
    import jax

    jax.config.update("jax_enable_x64", False)
    if jax.config.jax_enable_x64:
        raise RuntimeError("2 um production requires global FP32")


def _build_problem():
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )

    return build_2um_problem()


def run(output_dir, *, sanity_only=False):
    """Run the frozen fresh-only lr=0.03 trajectory without a resume path."""
    _configure_global_fp32()
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    print("precision: global FP32", flush=True)
    print(
        f"remat: {PRODUCTION_REMAT_MODE}/{PRODUCTION_REMAT_CHUNK_STEPS}",
        flush=True,
    )
    return run_spatial_induction(
        output_dir,
        None,
        n_steps=N_STEPS,
        n_updates=N_UPDATES,
        learning_rate=LEARNING_RATE,
        artifact_prefix=ARTIFACT_PREFIX,
        task_name="Fresh 2 um morphology-observation lr=0.03 30-update optimization",
        snapshot_updates=(0, 1, 30),
        boundary_beta=BOUNDARY_BETA,
        resume_from=None,
        sanity_only=sanity_only,
        morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        morphology_anchor_update=None,
        prepared_problem=_build_problem(),
        prepared_target_problem=None,
        expected_bank_sha256=EXPECTED_BANK_SHA256,
        monitor_mask_only=True,
        cross_init_outputs=False,
        pure_vgg_outputs=True,
        resolution="2um",
        expected_shape=SHAPE_ZYX,
        expected_spacing_um=SPACING_UM,
        remat_mode=PRODUCTION_REMAT_MODE,
        remat_chunk_steps=PRODUCTION_REMAT_CHUNK_STEPS,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        vgg_vertical_flip=True,
        retain_update_checkpoints=True,
        experiment_metadata={
            "fresh_only": True,
            "morphology_observation_fix": True,
            "scientific_change": "adam_learning_rate_0p1_to_0p03",
            "style_content_weights": [0.5, 1.5],
            "boundary_monitor_only": True,
            "mask_monitor_only": True,
            "melt_guard_unchanged": True,
            "precision": "global_fp32",
            "remat": "two_level/320",
            "vgg_vertical_flip": True,
            "checkpoint_policy": "rolling_latest_plus_immutable_per_update",
        },
        history_filename=(
            "morphology_observation_beta10_lr003_2um_30step_trajectory_0000_0030.csv"
        ),
        checkpoint_filename=(
            "morphology_observation_beta10_lr003_2um_30step_latest.npz"
        ),
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, sanity_only=arguments.sanity_only)


if __name__ == "__main__":
    main()
