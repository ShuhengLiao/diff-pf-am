from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.gaussian_nucleation.compact_sphere.bank import CompactSphereBank
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_fixed_bbox_different_init_50step_2um as runner,
)


def _bank(initial):
    sites = np.asarray((0, 2, 4), dtype=np.int32)
    raw = np.asarray((0, 1, 2), dtype=np.int32)
    local = np.asarray(initial, dtype=np.int32)[sites]
    mapped = raw + (raw >= local).astype(np.int32)
    return CompactSphereBank(
        site_linear_indices=jnp.asarray(sites),
        threshold_uniform=jnp.asarray((0.1, 0.2, 0.3)),
        orientations=jnp.asarray(mapped),
        priority=jnp.asarray((0.4, 0.5, 0.6)),
        proposal_count=3,
        accepted_count=3,
        proposal_density_m3=1.0,
        reference_proposal_density_m3=1.0,
        effective_density_m3=1.0,
        minimum_center_spacing_um=2.0,
    )


def test_tesr_contract_requires_native_2um_full_domain(tmp_path):
    path = tmp_path / "raster.tesr"
    path.write_text(
        "**general\n3\n300 100 50\n0.002 0.002 0.002\n",
        encoding="utf-8",
    )
    contract = runner.tesr_contract(path)
    assert contract["shape_zyx"] == (50, 100, 300)
    assert contract["spacing_um"] == (2.0, 2.0, 2.0)
    path.write_text(
        "**general\n3\n120 40 20\n0.005 0.005 0.005\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="shape"):
        runner.tesr_contract(path)


def test_orientation_remap_preserves_raw_random_source():
    old_initial = np.asarray((0, 1, 2, 3, 0), dtype=np.int32)
    new_initial = np.asarray((2, 2, 0, 1, 3), dtype=np.int32)
    old_bank = _bank(old_initial)
    new_bank, raw = runner._remap_bank_for_initial(
        old_bank, old_initial, new_initial
    )
    target_problem = {
        "bank": old_bank,
        "initial_orientation_indices": old_initial,
    }
    initial_problem = {
        "bank": new_bank,
        "initial_orientation_indices": new_initial,
    }
    contract = runner.validate_crn_contract(
        target_problem, initial_problem, raw
    )
    assert all(
        contract[name]
        for name in (
            "same_sites",
            "same_threshold_source",
            "same_priority_source",
            "same_raw_orientation_source",
        )
    )
    sites = np.asarray(new_bank.site_linear_indices)
    assert np.all(np.asarray(new_bank.orientations) != new_initial[sites])


def test_wrapper_changes_only_initial_and_keeps_mainline(monkeypatch):
    initial_problem = {"name": "seed2"}
    target_problem = {"name": "seed1"}
    metadata = {"sole_scientific_change": "initial"}
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(runner, "_configure_global_fp32", lambda: None)
    monkeypatch.setattr(
        runner,
        "build_different_init_problems",
        lambda path: (initial_problem, target_problem, metadata),
    )
    monkeypatch.setattr(f"{module}.run", fake)
    assert runner.run("seed2.tesr", "out") == {"complete": True}
    _, tesr_path, n_steps, settings = calls[0]
    assert tesr_path is None
    assert n_steps == 14167
    assert settings["prepared_problem"] is initial_problem
    assert settings["prepared_target_problem"] is target_problem
    assert settings["n_updates"] == 50
    assert settings["learning_rate"] == 0.1
    assert settings["boundary_beta"] == 10.0
    assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
    assert settings["expected_normalizers"] is None
    assert settings["resume_from"] is None
    assert settings["pure_vgg_outputs"] is True
    assert settings["monitor_mask_only"] is True
    assert settings["resolution"] == "2um"
    assert settings["expected_shape"] == (50, 100, 260)
    assert settings["expected_spacing_um"] == 2.0
    assert settings["remat_mode"] == "two_level"
    assert settings["remat_chunk_steps"] == 320
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["vgg_vertical_flip"] is True
    assert settings["fixed_observation_bbox"] == (0, 50, 4, 253)
    assert settings["melt_guard_in_objective"] is False
    assert settings["expected_bank_sha256"] is None


def test_cli_requires_seed2_initial_and_has_no_resume(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--initial-tesr", "seed2.tesr", "--output-dir", "out"],
    )
    arguments = runner._parse_args()
    assert Path(arguments.initial_tesr).name == "seed2.tesr"
    assert not hasattr(arguments, "resume_from")
