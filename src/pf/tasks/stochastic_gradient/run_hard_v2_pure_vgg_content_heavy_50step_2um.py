"""Run fresh 2 um pure-VGG optimization in the fixed benchmark rectangle."""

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
ARTIFACT_PREFIX = "fixed_rectangle_roi_pure_vgg_beta10_2um"
TASK_NAME = "Fresh 2 um fixed-rectangle pure-VGG 50-update optimization"
FIXED_OBSERVATION_BBOX = (0, 50, 4, 253)
PRODUCTION_REMAT_MODE = "two_level"
PRODUCTION_REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64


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
    """Run the frozen fresh-only fixed-rectangle 2 um experiment."""
    _configure_global_fp32()
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    problem = _build_problem()
    print("precision: global FP32", flush=True)
    print(
        f"remat: {PRODUCTION_REMAT_MODE}/{PRODUCTION_REMAT_CHUNK_STEPS}",
        flush=True,
    )
    print(
        f"fixed observation bbox: {FIXED_OBSERVATION_BBOX}",
        flush=True,
    )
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
        remat_mode=PRODUCTION_REMAT_MODE,
        remat_chunk_steps=PRODUCTION_REMAT_CHUNK_STEPS,
        remat_inner_steps=REMAT_INNER_STEPS,
        remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
        vgg_vertical_flip=True,
        fixed_observation_bbox=FIXED_OBSERVATION_BBOX,
        melt_guard_in_objective=False,
        experiment_metadata={
            "fresh_only": True,
            "fixed_observation_bbox_z0_z1_x0_x1": list(
                FIXED_OBSERVATION_BBOX
            ),
            "fixed_observation_physical_range_um": {
                "x_um": [8.0, 506.0],
                "z_um": [0.0, 100.0],
            },
            "fixed_observation_cell_count": 12450,
            "full_rectangle_support": True,
            "style_content_weights": [0.5, 1.5],
            "melt_guard_monitor_only": True,
            "melt_mask_monitor_only": True,
            "precision": "global_fp32",
            "remat": "two_level/320",
            "vgg_vertical_flip": True,
        },
        history_filename=(
            "fixed_rectangle_roi_pure_vgg_beta10_2um_trajectory_0000_0050.csv"
        ),
        checkpoint_filename=(
            "fixed_rectangle_roi_pure_vgg_beta10_2um_latest.npz"
        ),
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(arguments.output_dir, sanity_only=arguments.sanity_only)


if __name__ == "__main__":
    main()
