"""Focused contracts for the shared hard morphology observation mask."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import roi_bounding_box
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_5step as short_runner,
)
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_morphology_observation_30step_2um as thirty_step_runner,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_event_time_poc_5um import (
    _morphology_fields,
    _morphology_observation_masks_from_xz,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_morphology_observation_5step import (
    BOUNDARY_BETA,
    FIVE_UM_UPDATES,
    LEARNING_RATE,
    N_STEPS,
    TWO_UM_UPDATES,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_pv_cet_map_5um import (
    _style_morphology_axis,
)
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_induction_50step_5um import (
    pure_vgg_milestone_update,
)


def test_diffuse_interface_keeps_argmax_identity_and_roi_support():
    eta_xz = np.asarray(
        [[[0.49, 0.48], [0.20, 0.75], [0.80, 0.18]]], dtype=np.float32
    )
    final_temperature_xz = np.full((1, 3), 1600.0, dtype=np.float32)
    maximum_temperature_xz = np.full((1, 3), 1800.0, dtype=np.float32)
    melted, morphology = _morphology_observation_masks_from_xz(
        eta_xz,
        final_temperature_xz,
        maximum_temperature_xz,
        1700.0,
    )
    np.testing.assert_array_equal(melted, np.ones((1, 3), dtype=bool))
    np.testing.assert_array_equal(morphology, np.ones((1, 3), dtype=bool))

    problem = {
        "shape_zyx": (1, 1, 3),
        "xz_index": 0,
        "config": SimpleNamespace(
            nucleation=SimpleNamespace(liquidus_temperature=1700.0)
        ),
    }
    result = {
        "eta": eta_xz.reshape((-1, 2)),
        "temperature": final_temperature_xz.reshape(-1),
        "maximum_temperature": maximum_temperature_xz.reshape(-1),
    }
    colors = np.asarray(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    fields = _morphology_fields(problem, result, colors)
    np.testing.assert_allclose(fields["orientation_rgb"][0, 0], colors[0])
    np.testing.assert_allclose(fields["orientation_rgb"][0, 1], colors[1])


def test_final_liquid_cell_remains_background():
    eta_xz = np.asarray([[[0.8, 0.1], [0.2, 0.7]]], dtype=np.float32)
    final_temperature_xz = np.asarray([[1600.0, 1750.0]], dtype=np.float32)
    maximum_temperature_xz = np.asarray([[1800.0, 1800.0]], dtype=np.float32)
    _, morphology = _morphology_observation_masks_from_xz(
        eta_xz,
        final_temperature_xz,
        maximum_temperature_xz,
        1700.0,
    )
    np.testing.assert_array_equal(morphology, [[True, False]])


def test_padding_and_five_step_contract_remain_frozen():
    roi = np.zeros((5, 7), dtype=bool)
    roi[2, 3] = True
    assert roi_bounding_box(roi, padding=1) == (1, 4, 2, 5)
    assert N_STEPS == 14167
    assert FIVE_UM_UPDATES == 5
    assert TWO_UM_UPDATES == 2
    assert LEARNING_RATE == 0.1
    assert BOUNDARY_BETA == 10.0
    assert pure_vgg_milestone_update(5) == 1
    assert pure_vgg_milestone_update(50) == 25


def test_morphology_axis_has_frame_without_ticks_or_labels():
    figure, axis = plt.subplots()
    try:
        _style_morphology_axis(axis, show_x=True, show_z=True)
        assert axis.get_xticks().size == 0
        assert axis.get_yticks().size == 0
        assert axis.get_xlabel() == ""
        assert axis.get_ylabel() == ""
        assert all(spine.get_visible() for spine in axis.spines.values())
    finally:
        plt.close(figure)


def test_short_runner_freezes_resolution_specific_update_limits(monkeypatch):
    calls = []

    def fake_run(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(
        short_runner, "_build_problem", lambda resolution, tesr_path: {}
    )
    monkeypatch.setattr(f"{module}.run", fake_run)

    assert short_runner.run("five", "5um", tesr_path="raster.tesr") == {
        "complete": True
    }
    assert short_runner.run("two", "2um") == {"complete": True}
    five = calls[0][3]
    two = calls[1][3]
    assert five["n_updates"] == 5
    assert five["snapshot_updates"] == (0, 1, 5)
    assert five["remat_mode"] == "two_level"
    assert two["n_updates"] == 2
    assert two["snapshot_updates"] == (0, 1, 2)
    assert two["remat_mode"] == "three_level"
    assert two["remat_inner_steps"] == 32
    assert two["remat_chunks_per_block"] == 64
    for settings in (five, two):
        assert settings["learning_rate"] == 0.1
        assert settings["boundary_beta"] == 10.0
        assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
        assert settings["monitor_mask_only"] is True
        assert settings["resume_from"] is None


def test_thirty_step_runner_freezes_requested_2um_settings(monkeypatch):
    calls = []

    def fake_run(output_dir, tesr_path, n_steps, **settings):
        calls.append((output_dir, tesr_path, n_steps, settings))
        return {"complete": True}

    module = (
        "src.pf.tasks.stochastic_gradient."
        "run_hard_v2_vgg_spatial_induction_50step_5um"
    )
    monkeypatch.setattr(thirty_step_runner, "_build_problem", lambda: {})
    monkeypatch.setattr(f"{module}.run", fake_run)

    assert thirty_step_runner.run("thirty") == {"complete": True}
    _, tesr_path, n_steps, settings = calls[0]
    assert tesr_path is None
    assert n_steps == 14167
    assert settings["n_updates"] == 30
    assert settings["snapshot_updates"] == (0, 1, 30)
    assert settings["learning_rate"] == 0.1
    assert settings["boundary_beta"] == 10.0
    assert settings["morphology_weights"] == (0.5, 1.5, 0.0)
    assert settings["monitor_mask_only"] is True
    assert settings["resume_from"] is None
    assert settings["resolution"] == "2um"
    assert settings["expected_shape"] == (50, 100, 260)
    assert settings["expected_spacing_um"] == 2.0
    assert settings["remat_mode"] == "three_level"
    assert settings["remat_inner_steps"] == 32
    assert settings["remat_chunks_per_block"] == 64
