"""Nonphysical checks for the frozen loss/geometry diagnostic."""

import numpy as np
import jax
import jax.numpy as jnp

from src.pf.tasks.stochastic_gradient.diagnose_bspline_loss_geometry_first_step_2um import (
    geometry_loss,
    power_gate,
    read_arrays,
    save_arrays,
    streaming_maximum,
    temperature_parity,
    terminal_pairing,
)
from src.pf.ss316l_design.roi_vgg_design import melt_soft_mask


def test_saved_weighted_cotangent_is_not_weighted_twice():
    matrix = jnp.asarray([[2., 1.], [-1., 3.]], jnp.float32)
    weighted = jnp.asarray([0.02, -0.03], jnp.float32)
    gradient = jax.grad(lambda p: terminal_pairing(matrix @ p, weighted))(jnp.ones(2))
    np.testing.assert_allclose(gradient, np.asarray(matrix).T @ np.asarray(weighted), atol=1e-8)


def test_dice_keeps_false_melt_inside_rectangle():
    target_t = jnp.asarray([[1800., 1600., 1600.]], jnp.float32)
    target = melt_soft_mask(target_t, tau_K=2.0)
    bbox = (0, 1, 0, 2)
    assert float(geometry_loss(target_t, target, bbox)) == 0
    outside = target_t.at[0, 2].set(1800.)
    assert float(geometry_loss(outside, target, bbox)) == 0
    false_melt = target_t.at[0, 1].set(1800.)
    assert float(geometry_loss(false_melt, target, bbox)) > 0.3


def test_streaming_maximum_includes_initial_and_last_without_history():
    table = jnp.asarray([[5., 1.], [2., 2.], [1., 6.]], jnp.float32)
    maximum, peak = streaming_maximum(lambda step, q: table[step] * q, jnp.ones(2), 2)
    np.testing.assert_array_equal(maximum, [5., 6.])
    np.testing.assert_array_equal(peak, [0, 2])
    derivative = jax.jacfwd(lambda q: streaming_maximum(lambda step, p: table[step] * p, q, 2)[0])(jnp.ones(2))
    np.testing.assert_array_equal(derivative, [[5., 0.], [0., 6.]])


def test_strict_gate_rejects_same_sign_halves_even_if_distance_improves():
    p0 = np.full(134, 190.)
    fit = np.r_[np.full(67, 600.), np.full(67, 100.)]
    assert power_gate(p0, p0 + np.r_[np.full(67, 7.), np.full(67, -7.)], fit)["passed"]
    same_up = power_gate(p0, p0 + 7., fit)
    assert same_up["fit_rms_after_W"] < same_up["fit_rms_before_W"]
    assert not same_up["passed"]
    assert not power_gate(p0, p0 - 7., fit)["passed"]


def test_temperature_ulp_limit_and_archive_dtype(tmp_path):
    reference = np.asarray([300., 1723., 2000.], np.float32)
    within = reference + 8 * np.spacing(reference)
    outside = reference + 32 * np.spacing(reference)
    assert temperature_parity(within, reference)["passed"]
    assert not temperature_parity(outside, reference)["passed"]
    path = tmp_path / "small.npz"
    data = {"gradient": np.ones(12, np.float32), "derived": np.ones(12, np.float64),
            "peak_step": np.array([0, 14167], np.int32), "role": np.asarray("test")}
    save_arrays(path, data)
    loaded = read_arrays(path)
    assert loaded["gradient"].dtype == np.float32 and loaded["derived"].dtype == np.float64
    assert loaded["peak_step"].dtype == np.int32
