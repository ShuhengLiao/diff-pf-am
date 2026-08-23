"""Focused contracts for Stage V2-5C 2 um pure-Content optimization."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.pf.tasks.stochastic_gradient import (
    render_cross_init_morphology_forward_states as retained_renderer,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_content_only_morphology_30step_2um as runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS,
    _save_content_only_loss_figure,
    _save_cross_init_forward_states,
    compose_monitor_only_loss,
    compose_morphology_loss,
    endpoint_image_gate,
    normalized_image_components,
    retain_update_checkpoint,
)


def test_content_only_normalization_and_monitor_gradient_exclusion():
    normalizers = (3.0, 12.0, 0.15)
    initial = normalized_image_components(
        3.0,
        12.0,
        0.15,
        normalizers,
        CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS,
    )
    target = normalized_image_components(
        0.0,
        0.0,
        0.0,
        normalizers,
        CONTENT_ONLY_VGG_MORPHOLOGY_WEIGHTS,
    )
    assert initial["image_loss"] == 1.0
    assert target["image_loss"] == 0.0
    assert all(
        endpoint_image_gate(
            1.0, 0.0, normalizers, 0.0, expected_initial=1.0
        ).values()
    )

    def objective(style, content, boundary, mask, guard):
        morphology = compose_morphology_loss(
            0.0 * style + content,
            boundary,
            jnp.asarray(1.0),
            0.0,
        )
        return compose_monitor_only_loss(morphology, guard, mask)[0]

    gradients = jax.grad(objective, argnums=(0, 1, 2, 3, 4))(
        *[jnp.asarray(1.0) for _ in range(5)]
    )
    np.testing.assert_array_equal(
        np.asarray(gradients), np.asarray((0.0, 1.0, 0.0, 0.0, 1.0))
    )


def test_runner_freezes_fresh_2um_30step_contract(monkeypatch):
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
    assert settings["learning_rate"] == 0.1
    assert settings["boundary_beta"] == 10.0
    assert settings["morphology_weights"] == (0.0, 1.0, 0.0)
    assert settings["morphology_label"] == "Content"
    assert settings["monitor_mask_only"] is True
    assert settings["resume_from"] is None
    assert settings["snapshot_updates"] == ()
    assert settings["resolution"] == "2um"
    assert settings["expected_shape"] == (50, 100, 260)
    assert settings["expected_spacing_um"] == 2.0
    assert settings["remat_mode"] == "three_level"
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
    assert settings["retain_update_checkpoints"] is True


def test_update_checkpoints_are_numbered_and_never_overwritten(tmp_path):
    latest = tmp_path / "content_only_beta10_2um_30step_latest.npz"
    latest.write_bytes(b"update-one")
    retained = retain_update_checkpoint(latest, 1)
    assert retained.name == "content_only_beta10_2um_30step_u0001.npz"
    assert retained.read_bytes() == b"update-one"
    with pytest.raises(FileExistsError):
        retain_update_checkpoint(latest, 1)


def test_content_loss_and_four_state_morphology_render_from_archive(tmp_path):
    rows = [
        {
            "update": update,
            "content_hat": 1.0 - 0.01 * update,
            "style_hat": 1.0 + 0.005 * update,
        }
        for update in range(31)
    ]
    loss_path = tmp_path / "loss.png"
    _save_content_only_loss_figure(loss_path, rows)

    shape = (2, 1, 3)
    eta = np.zeros((np.prod(shape), 2), dtype=np.float32)
    eta[:, 0] = 1.0
    eta[2::2, 0] = 0.0
    eta[2::2, 1] = 1.0
    result = {
        "eta": eta,
        "maximum_temperature": np.full(
            np.prod(shape), 1800.0, dtype=np.float32
        ),
    }
    panels = tuple(
        (label, process, result)
        for label, process in (
            ("Initial u0", (190.0, 700.0)),
            ("Scientific Best u17", (220.0, 600.0)),
            ("Final u30", (230.0, 580.0)),
            ("Target", (310.0, 300.0)),
        )
    )
    problem = {
        "shape_zyx": shape,
        "xz_index": 0,
        "config": SimpleNamespace(
            spacing=(0.002, 0.002, 0.002),
            nucleation=SimpleNamespace(liquidus_temperature=1700.0),
        ),
    }
    colors = np.asarray(
        ((0.2, 0.4, 0.8), (0.8, 0.4, 0.2)), dtype=np.float32
    )
    archive_path = tmp_path / "forward_states.npz"
    morphology_path = tmp_path / "morphology.png"
    _save_cross_init_forward_states(
        archive_path,
        problem,
        panels,
        colors,
        state_roles=("initial", "best", "final", "target"),
    )
    retained_renderer.render(
        archive_path,
        morphology_path,
        panels=("initial", "best", "final", "target"),
    )

    with np.load(archive_path, allow_pickle=False) as archive:
        assert int(archive["schema_version"]) == 3
        assert tuple(archive["state_roles"]) == (
            "initial",
            "best",
            "final",
            "target",
        )
        assert archive["eta"].dtype == eta.dtype
        assert archive["eta"].shape == (4, *eta.shape)
    assert loss_path.stat().st_size > 0
    assert morphology_path.stat().st_size > 0
