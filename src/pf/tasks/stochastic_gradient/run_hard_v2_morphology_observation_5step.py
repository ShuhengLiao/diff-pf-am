"""Run one fresh short morphology-observation check at native resolution."""

from __future__ import annotations

import argparse
from pathlib import Path


FIVE_UM_UPDATES = 5
TWO_UM_UPDATES = 2
N_STEPS = 14167
LEARNING_RATE = 0.1
BOUNDARY_BETA = 10.0


def _build_problem(resolution, tesr_path):
    if resolution == "5um":
        if tesr_path is None:
            raise ValueError("--tesr is required for the 5um run")
        from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import build_poc_problem

        return build_poc_problem(tesr_path)
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )

    return build_2um_problem()


def run(output_dir, resolution, *, tesr_path=None, sanity_only=False):
    """Run the frozen fresh-only comparison without a resume path."""
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        EXPECTED_BANK_SHA256 as EXPECTED_2UM_BANK_SHA256,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_real_target_vgg_induction_20step_5um import (
        EXPECTED_BANK_SHA256 as EXPECTED_5UM_BANK_SHA256,
    )
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    if resolution not in ("5um", "2um"):
        raise ValueError("resolution must be 5um or 2um")
    is_2um = resolution == "2um"
    n_updates = TWO_UM_UPDATES if is_2um else FIVE_UM_UPDATES
    snapshot_updates = (0, 1, n_updates)
    problem = _build_problem(resolution, tesr_path)
    artifact_prefix = f"morphology_observation_beta10_{resolution}"
    return run_spatial_induction(
        output_dir,
        None,
        n_steps=N_STEPS,
        n_updates=n_updates,
        learning_rate=LEARNING_RATE,
        artifact_prefix=artifact_prefix,
        task_name=f"Fresh {resolution} morphology-observation short check",
        snapshot_updates=snapshot_updates,
        boundary_beta=BOUNDARY_BETA,
        resume_from=None,
        sanity_only=sanity_only,
        morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        morphology_anchor_update=None,
        prepared_problem=problem,
        prepared_target_problem=None,
        expected_bank_sha256=(
            EXPECTED_2UM_BANK_SHA256 if is_2um else EXPECTED_5UM_BANK_SHA256
        ),
        monitor_mask_only=True,
        cross_init_outputs=False,
        pure_vgg_outputs=True,
        resolution=resolution,
        expected_shape=(50, 100, 260) if is_2um else (20, 40, 104),
        expected_spacing_um=2.0 if is_2um else 5.0,
        remat_mode="three_level" if is_2um else "two_level",
        remat_inner_steps=32,
        remat_chunks_per_block=64 if is_2um else 16,
        experiment_metadata={
            "fresh_only": True,
            "morphology_observation_fix": True,
        },
        history_filename=(
            f"{artifact_prefix}_trajectory_0000_{n_updates:04d}.csv"
        ),
        checkpoint_filename=f"{artifact_prefix}_latest.npz",
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", choices=("5um", "2um"), required=True)
    parser.add_argument("--tesr", type=Path)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    run(
        arguments.output_dir,
        arguments.resolution,
        tesr_path=arguments.tesr,
        sanity_only=arguments.sanity_only,
    )
