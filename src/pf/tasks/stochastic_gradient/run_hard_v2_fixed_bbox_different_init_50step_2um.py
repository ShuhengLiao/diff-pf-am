"""Run the fixed-bbox 2 um pure-VGG optimizer from Neper seed 2."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


POC_N_STEPS = 14167
N_UPDATES = 50
LEARNING_RATE = 0.1
BOUNDARY_BETA = 10.0
FULL_SHAPE_ZYX = (50, 100, 300)
SHAPE_ZYX = (50, 100, 260)
SPACING_UM = 2.0
FIXED_OBSERVATION_BBOX = (0, 50, 4, 253)
PRODUCTION_REMAT_MODE = "two_level"
PRODUCTION_REMAT_CHUNK_STEPS = 320
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 64
ARTIFACT_PREFIX = "fixed_bbox_different_init_pure_vgg_beta10_2um"
TASK_NAME = "Fresh 2 um fixed-bbox different-init pure-VGG optimization"


def _configure_global_fp32():
    import jax

    jax.config.update("jax_enable_x64", False)
    if jax.config.jax_enable_x64:
        raise RuntimeError("2 um production requires global FP32")


def tesr_contract(path):
    """Validate the canonical full-domain native 2 um Neper raster."""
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
    expected_xyz = tuple(reversed(FULL_SHAPE_ZYX))
    if dimension != 3 or shape_xyz != expected_xyz:
        raise RuntimeError(
            f"TESR must be 3D with shape {expected_xyz}, got "
            f"dimension={dimension}, shape={shape_xyz}"
        )
    spacing_um = tuple(1000.0 * value for value in spacing_mm)
    if not np.allclose(spacing_um, (SPACING_UM,) * 3, rtol=0.0, atol=1.0e-9):
        raise RuntimeError(f"TESR must use 2 um spacing, got {spacing_um} um")
    return {
        "path": str(path),
        "shape_xyz": shape_xyz,
        "shape_zyx": FULL_SHAPE_ZYX,
        "spacing_um": spacing_um,
    }


def _different_initial_fields(path, num_orientations):
    """Load seed-2 grains, assign the frozen orientation stream, and crop X."""
    from src.neper_mesh import parse_tesr

    contract = tesr_contract(path)
    grid_xyz, grain_ids = parse_tesr(path)
    if tuple(grid_xyz) != tuple(reversed(FULL_SHAPE_ZYX)):
        raise RuntimeError("seed-2 TESR grid changed after contract validation")
    full_grains = np.asarray(grain_ids, dtype=np.int32).reshape(FULL_SHAPE_ZYX)
    rng = np.random.RandomState(0)
    grain_orientations = rng.randint(
        int(num_orientations), size=int(full_grains.max())
    )
    cropped_grains = full_grains[:, :, : SHAPE_ZYX[2]]
    cropped_orientations = grain_orientations[cropped_grains - 1]
    return (
        cropped_grains.reshape(-1).astype(np.int32),
        cropped_orientations.reshape(-1).astype(np.int32),
        contract,
    )


def _remap_bank_for_initial(bank, old_initial, new_initial):
    """Preserve every random draw while excluding each new local orientation."""
    import jax.numpy as jnp

    from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank

    sites = np.asarray(bank.site_linear_indices, dtype=np.int32)
    old_at_site = np.asarray(old_initial, dtype=np.int32)[sites]
    mapped = np.asarray(bank.orientations, dtype=np.int32)
    raw_orientation = mapped - (mapped > old_at_site).astype(np.int32)
    new_at_site = np.asarray(new_initial, dtype=np.int32)[sites]
    new_mapped = raw_orientation + (raw_orientation >= new_at_site).astype(np.int32)
    remapped = CompactSphereBank(
        site_linear_indices=jnp.asarray(sites),
        threshold_uniform=jnp.asarray(np.asarray(bank.threshold_uniform)),
        orientations=jnp.asarray(new_mapped),
        priority=jnp.asarray(np.asarray(bank.priority)),
        proposal_count=int(bank.proposal_count),
        accepted_count=int(bank.accepted_count),
        proposal_density_m3=float(bank.proposal_density_m3),
        reference_proposal_density_m3=float(bank.reference_proposal_density_m3),
        effective_density_m3=float(bank.effective_density_m3),
        minimum_center_spacing_um=float(bank.minimum_center_spacing_um),
    )
    return remapped, raw_orientation


def validate_crn_contract(target_problem, initial_problem, raw_orientation):
    """Confirm that changing Initial did not change any random source."""
    target_bank = target_problem["bank"]
    initial_bank = initial_problem["bank"]
    checks = {
        name: bool(
            np.array_equal(
                np.asarray(getattr(target_bank, name)),
                np.asarray(getattr(initial_bank, name)),
            )
        )
        for name in ("site_linear_indices", "threshold_uniform", "priority")
    }
    sites = np.asarray(initial_bank.site_linear_indices, dtype=np.int32)
    initial_at_site = np.asarray(
        initial_problem["initial_orientation_indices"], dtype=np.int32
    )[sites]
    mapped = np.asarray(initial_bank.orientations, dtype=np.int32)
    recovered_raw = mapped - (mapped > initial_at_site).astype(np.int32)
    checks["raw_orientation_source"] = bool(
        np.array_equal(recovered_raw, np.asarray(raw_orientation, dtype=np.int32))
    )
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"different-init CRN contract failed: {failed}")
    return {
        "candidate_count": int(sites.size),
        "same_sites": checks["site_linear_indices"],
        "same_threshold_source": checks["threshold_uniform"],
        "same_priority_source": checks["priority"],
        "same_raw_orientation_source": checks["raw_orientation_source"],
    }


def build_different_init_problems(initial_tesr):
    """Build seed-2 Initial and the unchanged seed-1 Target problem."""
    from src.pf.allen_cahn import initialization
    from src.pf.gaussian_nucleation.compact_sphere.bank import (
        summarize_compact_sphere_bank,
    )
    from src.pf.ss316l_design.problem import TESR_PATH as TARGET_TESR_PATH
    from src.pf.ss316l_design.roi_vgg_design import bank_sha256
    from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_2um import (
        build_2um_problem,
    )

    target_problem = build_2um_problem()
    num_orientations = int(target_problem["config"].num_orientations)
    grains, orientations, initial_contract = _different_initial_fields(
        initial_tesr, num_orientations
    )
    target_grains = np.asarray(target_problem["grain_ids"], dtype=np.int32)
    if np.array_equal(grains, target_grains):
        raise RuntimeError("seed-2 Initial must differ from the seed-1 Target source")
    initial_problem = dict(target_problem)
    initial_problem["grain_ids"] = grains
    initial_problem["initial_orientation_indices"] = orientations
    initial_problem["initial_eta"] = initialization(orientations, num_orientations)
    initial_bank, raw_orientation = _remap_bank_for_initial(
        target_problem["bank"],
        target_problem["initial_orientation_indices"],
        orientations,
    )
    initial_problem["bank"] = initial_bank
    initial_problem["bank_summary"] = summarize_compact_sphere_bank(initial_bank)
    initial_problem["bank_sha256"] = bank_sha256(initial_bank)
    initial_problem.pop("stencil", None)
    crn = validate_crn_contract(target_problem, initial_problem, raw_orientation)
    metadata = {
        "sole_scientific_change": "initial Neper structure seed 1 to seed 2",
        "initial": {
            **initial_contract,
            "neper_seed": 2,
            "orientation_seed": 0,
        },
        "target": {
            "path": str(Path(TARGET_TESR_PATH).resolve()),
            "neper_seed": 1,
            "orientation_seed": 0,
        },
        "crn": crn,
    }
    return initial_problem, target_problem, metadata


def run(initial_tesr, output_dir, *, sanity_only=False):
    """Run the frozen fresh-only different-init experiment."""
    _configure_global_fp32()
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        CONTENT_HEAVY_VGG_MORPHOLOGY_WEIGHTS,
        run as run_spatial_induction,
    )

    initial_problem, target_problem, metadata = build_different_init_problems(
        initial_tesr
    )
    print("precision: global FP32", flush=True)
    print(
        f"remat: {PRODUCTION_REMAT_MODE}/{PRODUCTION_REMAT_CHUNK_STEPS}",
        flush=True,
    )
    print(f"fixed observation bbox: {FIXED_OBSERVATION_BBOX}", flush=True)
    print("initial: Neper seed 2; target: Neper seed 1", flush=True)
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
        prepared_problem=initial_problem,
        prepared_target_problem=target_problem,
        expected_bank_sha256=None,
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
            **metadata,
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
            "fixed_bbox_different_init_pure_vgg_beta10_2um_trajectory_0000_0050.csv"
        ),
        checkpoint_filename=(
            "fixed_bbox_different_init_pure_vgg_beta10_2um_latest.npz"
        ),
    )


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-tesr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sanity-only", action="store_true")
    return parser.parse_args()


def main():
    arguments = _parse_args()
    run(
        arguments.initial_tesr,
        arguments.output_dir,
        sanity_only=arguments.sanity_only,
    )


if __name__ == "__main__":
    main()
