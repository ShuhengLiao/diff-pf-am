"""Focused contract for the production 2 um lr=0.03 runner."""

import os
import subprocess
import sys

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_lr003_30step_2um as runner,
)


def test_runner_uses_fp32_two_level_320_and_retains_update_checkpoints(
    monkeypatch, capsys,
):
    problem = {"shape_zyx": runner.SHAPE_ZYX}
    calls = []

    def fake(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    configured = []
    monkeypatch.setattr(
        runner, "_configure_global_fp32", lambda: configured.append(True)
    )
    monkeypatch.setattr(runner, "_build_problem", lambda: problem)
    monkeypatch.setattr(f"{module}.run", fake)

    assert runner.run("out") == {"complete": True}
    assert configured == [True]
    _, tesr_path, n_steps, settings = calls[0]
    assert tesr_path is None
    assert n_steps == 14167
    assert settings["prepared_problem"] is problem
    assert settings["n_updates"] == 30
    assert settings["learning_rate"] == 0.03
    assert settings["boundary_beta"] == 10.0
    assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
    assert settings["morphology_label"] == "VGG"
    assert settings["monitor_mask_only"] is True
    assert settings["resume_from"] is None
    assert settings["resolution"] == "2um"
    assert settings["expected_shape"] == (50, 100, 260)
    assert settings["expected_spacing_um"] == 2.0
    assert settings["remat_mode"] == "two_level"
    assert settings["remat_chunk_steps"] == 320
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["vgg_vertical_flip"] is True
    assert settings["retain_update_checkpoints"] is True
    assert settings["experiment_metadata"]["precision"] == "global_fp32"
    assert settings["experiment_metadata"]["remat"] == "two_level/320"
    assert settings["experiment_metadata"]["vgg_vertical_flip"] is True
    assert capsys.readouterr().out.splitlines() == [
        "precision: global FP32",
        "remat: two_level/320",
    ]


def test_production_precision_is_fp32_even_if_environment_requested_x64():
    environment = os.environ.copy()
    environment["JAX_ENABLE_X64"] = "1"
    command = (
        "from src.pf.tasks.stochastic_gradient import "
        "run_hard_v2_morphology_observation_lr003_30step_2um as runner; "
        "runner._configure_global_fp32(); "
        "import jax; "
        "assert jax.config.jax_enable_x64 is False"
    )
    subprocess.run(
        [sys.executable, "-c", command],
        check=True,
        env=environment,
    )


def test_checkpoint_configuration_records_production_remat():
    from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
        adam_checkpoint_configuration,
    )

    configuration = adam_checkpoint_configuration(
        n_steps=runner.N_STEPS,
        learning_rate=runner.LEARNING_RATE,
        boundary_beta=runner.BOUNDARY_BETA,
        normalizers=(1.0, 1.0, 1.0),
        remat_mode=runner.PRODUCTION_REMAT_MODE,
        remat_chunk_steps=runner.PRODUCTION_REMAT_CHUNK_STEPS,
    )
    assert configuration["remat_mode"] == "two_level"
    assert configuration["remat_chunk_steps"] == 320
