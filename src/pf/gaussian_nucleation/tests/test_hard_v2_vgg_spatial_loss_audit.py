import jax.numpy as jnp
import numpy as np

from src.pf.ss316l_design.roi_vgg_design import roi_bounding_box
from src.pf.tasks.stochastic_gradient.run_hard_v2_vgg_spatial_loss_audit_5um import (
    _render_soft_boundary,
    boundary_mse,
    case_specs,
    normalize_and_rank,
    split_roi_halves,
)


def _rows():
    return [
        {
            "case_id": "target",
            "power_W": 190.0,
            "velocity_mm_per_s": 300.0,
            "roles": "pv_map+target",
            "style_loss": 0.0,
            "content_loss": 0.0,
            "boundary_mse": 0.0,
            "boundary_mse_left": 0.0,
            "boundary_mse_right": 0.0,
        },
        {
            "case_id": "middle_b",
            "power_W": 250.0,
            "velocity_mm_per_s": 500.0,
            "roles": "pv_map",
            "style_loss": 1.0,
            "content_loss": 2.0,
            "boundary_mse": 3.0,
            "boundary_mse_left": 4.0,
            "boundary_mse_right": 5.0,
        },
        {
            "case_id": "middle_a",
            "power_W": 250.0,
            "velocity_mm_per_s": 400.0,
            "roles": "previous_best",
            "style_loss": 1.0,
            "content_loss": 2.0,
            "boundary_mse": 3.0,
            "boundary_mse_left": 4.0,
            "boundary_mse_right": 5.0,
        },
        {
            "case_id": "initial",
            "power_W": 310.0,
            "velocity_mm_per_s": 700.0,
            "roles": "pv_map+initial",
            "style_loss": 2.0,
            "content_loss": 4.0,
            "boundary_mse": 6.0,
            "boundary_mse_left": 8.0,
            "boundary_mse_right": 10.0,
        },
    ]


def test_case_specs_are_the_fixed_ten_unique_states():
    cases = case_specs()
    assert len(cases) == 10
    assert len({(row["power_W"], row["velocity_mm_per_s"]) for row in cases}) == 10
    assert sum("target" in row["roles"].split("+") for row in cases) == 1
    assert sum("initial" in row["roles"].split("+") for row in cases) == 1
    assert sum("previous_best" in row["roles"].split("+") for row in cases) == 1


def test_normalization_scores_and_stable_tie_break():
    rows = normalize_and_rank(_rows())
    initial = next(row for row in rows if row["case_id"] == "initial")
    target = next(row for row in rows if row["case_id"] == "target")
    middle_a = next(row for row in rows if row["case_id"] == "middle_a")
    middle_b = next(row for row in rows if row["case_id"] == "middle_b")
    assert initial["normalized_style"] == 1.0
    assert initial["normalized_content"] == 1.0
    assert initial["normalized_boundary"] == 1.0
    assert target["score_current_vgg"] == 0.0
    assert target["score_content_heavy"] == 0.0
    assert target["score_boundary"] == 0.0
    assert target["score_hybrid"] == 0.0
    assert middle_a["rank_hybrid"] < middle_b["rank_hybrid"]


def test_boundary_mse_is_plain_pixel_mean_square():
    candidate = np.asarray([[0.0, 1.0], [0.5, 0.0]], dtype=np.float32)
    target = np.zeros_like(candidate)
    assert boundary_mse(candidate, target) == np.mean(candidate.astype(np.float64) ** 2)
    assert boundary_mse(target, target) == 0.0


def test_half_roi_boundaries_exclude_the_cross_midpoint_interface():
    eta = np.zeros((2, 4, 2), dtype=np.float32)
    eta[:, :2, 0] = 1.0
    eta[:, 2:, 1] = 1.0
    roi = np.ones((2, 4), dtype=bool)
    bbox = roi_bounding_box(roi, padding=0)
    left, right, midpoint = split_roi_halves(roi, bbox)
    assert midpoint == 2
    left_image = _render_soft_boundary(eta, left, roi_bounding_box(left, padding=0))
    right_image = _render_soft_boundary(eta, right, roi_bounding_box(right, padding=0))
    combined_image = _render_soft_boundary(eta, roi, bbox)
    assert np.max(left_image) == 0.0
    assert np.max(right_image) == 0.0
    assert np.max(combined_image) > 0.0


def test_render_soft_boundary_uses_beta_100_without_changing_default():
    eta = jnp.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=jnp.float32)
    roi = np.ones((1, 2), dtype=bool)
    image = _render_soft_boundary(eta, roi, (0, 1, 0, 2))
    assert image.shape == (3, 5)
    assert np.max(image) > 0.99
