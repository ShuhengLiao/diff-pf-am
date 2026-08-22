"""Run Stage V2-4X cross-initial-structure pure-VGG induction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

POC_N_STEPS = 14167
N_UPDATES = 50
LEARNING_RATE = 0.1
BOUNDARY_BETA = 10.0
NUM_ORIENTATIONS = 30
SHAPE_ZYX = (20, 40, 104)
SPACING_UM = 5.0
ARTIFACT_PREFIX = "cross_init_pure_vgg_beta10_5um"
TASK_NAME = "Stage V2-4X cross-initial-structure pure-VGG induction"


def tesr_contract(path):
    """Validate the frozen 104 x 40 x 20, 5 um Neper raster contract."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"TESR does not exist: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    general = next(
        index for index, line in enumerate(lines) if line.strip() == "**general"
    )
    dimension = int(lines[general + 1].strip())
    shape_xyz = tuple(int(value) for value in lines[general + 2].split())
    spacing_mm = tuple(float(value) for value in lines[general + 3].split())
    expected_xyz = tuple(reversed(SHAPE_ZYX))
    if dimension != 3 or shape_xyz != expected_xyz:
        raise RuntimeError(
            f"TESR {path} must be 3D with shape {expected_xyz}, got "
            f"dimension={dimension}, shape={shape_xyz}"
        )
    spacing_um = tuple(1000.0 * value for value in spacing_mm)
    if not np.allclose(spacing_um, (SPACING_UM,) * 3, rtol=0.0, atol=1.0e-9):
        raise RuntimeError(
            f"TESR {path} must use 5 um spacing, got {spacing_um} um"
        )
    return {
        "path": str(path),
        "shape_xyz": shape_xyz,
        "shape_zyx": SHAPE_ZYX,
        "spacing_um": spacing_um,
    }


def direct_tesr_fields(path):
    """Load the frozen 104 x 40 x 20 raster without any spatial crop."""
    from src.neper_mesh import parse_tesr

    grid_xyz, grain_ids = parse_tesr(path)
    expected_xyz = tuple(reversed(SHAPE_ZYX))
    if tuple(grid_xyz) != expected_xyz:
        raise RuntimeError(
            f"cross-init TESR grid must be {expected_xyz}, got {grid_xyz}"
        )
    grains = np.asarray(grain_ids, dtype=np.int32).reshape(-1)
    rng = np.random.RandomState(0)
    grain_orientations = rng.randint(
        NUM_ORIENTATIONS, size=int(grains.max())
    )
    orientations = grain_orientations[grains - 1]
    return grains, orientations.astype(np.int32)


def validate_crn_contract(initial_problem, target_problem):
    """Confirm the common candidate, threshold, priority and raw draws."""
    initial_bank = initial_problem["bank"]
    target_bank = target_problem["bank"]
    fields = ("site_linear_indices", "threshold_uniform", "priority")
    checks = {
        field: bool(
            np.array_equal(
                np.asarray(getattr(initial_bank, field)),
                np.asarray(getattr(target_bank, field)),
            )
        )
        for field in fields
    }
    sites = np.asarray(initial_bank.site_linear_indices, dtype=np.int32)
    initial_at_site = np.asarray(
        initial_problem["initial_orientation_indices"], dtype=np.int32
    )[sites]
    target_at_site = np.asarray(
        target_problem["initial_orientation_indices"], dtype=np.int32
    )[sites]
    initial_mapped = np.asarray(initial_bank.orientations, dtype=np.int32)
    target_mapped = np.asarray(target_bank.orientations, dtype=np.int32)
    initial_raw = initial_mapped - (initial_mapped > initial_at_site)
    target_raw = target_mapped - (target_mapped > target_at_site)
    checks["random_orientation_source"] = bool(
        np.array_equal(initial_raw, target_raw)
    )
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"cross-init CRN contract failed: {failed}")
    return {
        "candidate_count": int(sites.size),
        "same_candidate_bank": checks["site_linear_indices"],
        "same_threshold_source": checks["threshold_uniform"],
        "same_priority_source": checks["priority"],
        "same_random_orientation_source": checks["random_orientation_source"],
    }


def build_cross_init_problems(initial_tesr, target_tesr):
    """Build frozen A and B problems and enforce their sole-variable contract."""
    from src.pf.tasks.run_ss316l_roi_vgg_poc_5um import (
        build_poc_problem_from_fields,
    )

    initial_contract = tesr_contract(initial_tesr)
    target_contract = tesr_contract(target_tesr)
    initial_grains, initial_orientations = direct_tesr_fields(initial_tesr)
    target_grains, target_orientations = direct_tesr_fields(target_tesr)
    if np.array_equal(initial_grains, target_grains):
        raise RuntimeError("initial and target TESR grain structures must differ")
    initial_problem = build_poc_problem_from_fields(
        initial_grains, initial_orientations
    )
    target_problem = build_poc_problem_from_fields(
        target_grains, target_orientations
    )
    if tuple(initial_problem["shape_zyx"]) != SHAPE_ZYX:
        raise RuntimeError("cross-init optimization problem has the wrong shape")
    crn = validate_crn_contract(initial_problem, target_problem)
    metadata = {
        "initial_tesr": initial_contract,
        "target_tesr": target_contract,
        "crn": crn,
        "sole_changed_input": "initial grain structure A versus B",
    }
    return initial_problem, target_problem, metadata


def run(initial_tesr, target_tesr, output_dir, *, sanity_only=False):
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    initial_problem, target_problem, metadata = build_cross_init_problems(
        initial_tesr, target_tesr
    )
    return run_spatial_induction(
        output_dir,
        initial_tesr,
        n_steps=POC_N_STEPS,
        n_updates=N_UPDATES,
        learning_rate=LEARNING_RATE,
        artifact_prefix=ARTIFACT_PREFIX,
        task_name=TASK_NAME,
        snapshot_updates=(),
        boundary_beta=BOUNDARY_BETA,
        expected_normalizers=None,
        expected_q0_gradient=None,
        sanity_only=sanity_only,
        morphology_weights=CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        morphology_label="VGG",
        morphology_anchor_update=None,
        prepared_problem=initial_problem,
        prepared_target_problem=target_problem,
        expected_bank_sha256=None,
        monitor_mask_only=True,
        cross_init_outputs=True,
        experiment_metadata=metadata,
        history_filename="cross_init_pure_vgg_trajectory_0000_0050.csv",
        checkpoint_filename="cross_init_pure_vgg_latest.npz",
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run Stage V2-4X cross-init pure-VGG induction."
    )
    parser.add_argument("--initial-tesr", required=True)
    parser.add_argument("--target-tesr", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.initial_tesr,
        arguments.target_tesr,
        arguments.output_dir,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
