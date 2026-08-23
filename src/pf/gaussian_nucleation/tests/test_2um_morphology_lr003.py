"""Focused contract for the Stage V2-5D 2 um lr=0.03 runner."""

from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_lr003_30step_2um as runner,
)


def test_runner_changes_only_learning_rate_and_retains_update_checkpoints(
    monkeypatch,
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
    monkeypatch.setattr(runner, "_build_problem", lambda: problem)
    monkeypatch.setattr(f"{module}.run", fake)

    assert runner.run("out") == {"complete": True}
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
    assert settings["remat_mode"] == "three_level"
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["retain_update_checkpoints"] is True
