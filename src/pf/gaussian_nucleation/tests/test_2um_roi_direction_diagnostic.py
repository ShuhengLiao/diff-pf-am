"""Focused tests for the 2 um ROI direction diagnostic."""

import inspect
from unittest import mock

import numpy as np

from src.pf.ss316l_design.roi_vgg_design import configure_vgg_target
from src.pf.tasks.stochastic_gradient import diagnose_2um_roi_direction as diagnostic
from src.pf.tasks.stochastic_gradient import (
    run_hard_v2_vgg_spatial_induction_50step_5um as common,
)
from src.pf.vgg_design import vgg_bridge


def _masks():
    initial_melted = np.zeros((5, 7), dtype=bool)
    initial_melted[1:5, 1:6] = True
    initial_below = np.ones((5, 7), dtype=bool)
    initial_below[4, 5] = False
    target_melted = np.zeros((5, 7), dtype=bool)
    target_melted[2:4, 2:6] = True
    target_below = np.ones((5, 7), dtype=bool)
    target_below[2, 5] = False
    return initial_melted, initial_below, target_melted, target_below


def test_roi_modes_use_intersection_target_support_and_full_padded_bbox():
    masks = _masks()
    current = diagnostic.build_roi_spec(
        "current_intersection", *masks, padding=1
    )
    target = diagnostic.build_roi_spec("target_melt", *masks, padding=1)
    rectangle = diagnostic.build_roi_spec("target_bbox", *masks, padding=1)

    expected_target = masks[2] & masks[3]
    np.testing.assert_array_equal(target["support"], expected_target)
    np.testing.assert_array_equal(
        current["support"], masks[0] & masks[1] & expected_target
    )
    assert target["bounding_box"] == rectangle["bounding_box"] == (1, 5, 1, 7)
    expected_rectangle = np.zeros_like(expected_target)
    expected_rectangle[1:5, 1:7] = True
    np.testing.assert_array_equal(rectangle["support"], expected_rectangle)


def test_bbox_physical_range_uses_exclusive_cell_edges():
    assert diagnostic.bbox_physical_range_um((3, 50, 7, 250), 2.0) == {
        "x_um": (14.0, 500.0),
        "z_um": (6.0, 100.0),
    }


def test_physical_gradient_and_negative_gradient_direction():
    gradient = diagnostic.physical_gradient((19.0, -70.0), (190.0, 700.0))
    np.testing.assert_allclose(gradient, (0.1, -0.1))
    assert diagnostic.descent_direction(gradient[0]) == "down"
    assert diagnostic.descent_direction(gradient[1]) == "up"


def test_two_um_target_enables_flip_without_changing_five_um_default():
    target = np.arange(12, dtype=np.float32).reshape(3, 4)
    with mock.patch.object(vgg_bridge, "configure") as configured:
        configure_vgg_target(target, device="cpu", vertical_flip=True)
    _, keywords = configured.call_args
    assert keywords["vertical_flip"] is True
    assert inspect.signature(common.run).parameters["vgg_vertical_flip"].default is False


def test_vgg_prepare_flip_moves_first_native_row_to_image_bottom():
    import torch

    boundary = torch.zeros((1, 32, 32), dtype=torch.float32)
    boundary[:, 0, :] = 1.0
    default = vgg_bridge._prepare_images(torch, boundary, (32, 32), "cpu")
    flipped = vgg_bridge._prepare_images(
        torch,
        boundary,
        (32, 32),
        "cpu",
        vertical_flip=True,
    )
    assert float(default[0, 0, 0, 0]) > float(default[0, 0, -1, 0])
    assert float(flipped[0, 0, 0, 0]) < float(flipped[0, 0, -1, 0])
