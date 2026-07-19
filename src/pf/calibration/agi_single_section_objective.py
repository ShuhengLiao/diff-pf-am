"""Single-section softmax-AGI objective for the current single-ST model."""
import jax
import jax.numpy as np

from src.pf.calibration import boundary
from src.pf.calibration.vgg_rate_objective import (
    interval_parameters_from_q,
    interval_scales_from_q,
    rate_interval_relu_penalty,
)
from src.pf.calibration.vgg_soft_objective import (
    TARGET_AGI_A,
    TARGET_AGI_B,
    align_boundary,
    hard_boundary_metrics,
)


WIDTH_AGI_Z_BAND = (58, 63)
DEPTH_AGI_Y_BAND = (40, 45)
PIXEL_SIZE_UM = 2.0


def single_section_softmax_agi(
    eta,
    melt_pool_mask,
    shape,
    beta,
    x_slice=None,
    width_z_band=WIDTH_AGI_Z_BAND,
    depth_y_band=DEPTH_AGI_Y_BAND,
    pixel_size_um=PIXEL_SIZE_UM,
):
    """Return ``(AGI_a/depth, AGI_b/width)`` on one z-y section."""
    nz, ny, nx, num_orientations = shape
    if x_slice is None:
        x_slice = nx // 2
    field = np.reshape(eta, (nz, ny, nx, num_orientations))[:, :, x_slice, :]
    norm = np.maximum(np.linalg.norm(field, axis=-1, keepdims=True), 1e-3)
    mask = np.asarray(melt_pool_mask, dtype=field.dtype)
    probabilities = jax.nn.softmax(np.asarray(beta, field.dtype) * field / norm, axis=-1)
    probabilities = probabilities * mask[:, :, None]

    boundary_y = 0.5 * np.sum(
        np.abs(probabilities[:, 1:] - probabilities[:, :-1]),
        axis=-1,
    ).sum(axis=1)
    pool_y = mask.sum(axis=1) * np.asarray(pixel_size_um, field.dtype)
    z0, z1 = width_z_band
    agi_b = (pool_y[z0:z1] / np.maximum(boundary_y[z0:z1], 1e-8)).mean()

    boundary_z = 0.5 * np.sum(
        np.abs(probabilities[1:] - probabilities[:-1]),
        axis=-1,
    ).sum(axis=0)
    pool_z = mask.sum(axis=0) * np.asarray(pixel_size_um, field.dtype)
    y0, y1 = depth_y_band
    agi_a = (pool_z[y0:y1] / np.maximum(boundary_z[y0:y1], 1e-8)).mean()
    return agi_a, agi_b


def make_objective(
    problem,
    vgg_bridge,
    target,
    rate_penalty_weight,
    seed=0,
    beta=100.0,
    x_slice=None,
    width_z_band=WIDTH_AGI_Z_BAND,
    depth_y_band=DEPTH_AGI_Y_BAND,
):
    """Build scheduled single-section AGI loss and unmasked diagnostics."""
    simulate = problem["simulate"]
    initial_eta = problem["initial_eta"]
    thermal_parameters = problem["thermal_parameters"]
    config = problem["config"]
    shape = (*config.grid_shape, config.num_orientations)
    if x_slice is None:
        x_slice = config.grid_shape[2] // 2
    rng_key = jax.random.PRNGKey(seed)

    def state_from_q(q, key=rng_key):
        return simulate(
            initial_eta,
            thermal_parameters,
            interval_parameters_from_q(q),
            key,
        )

    def agi_from_eta(eta):
        return single_section_softmax_agi(
            eta,
            problem["melt_pool_mask"],
            shape,
            beta,
            x_slice=x_slice,
            width_z_band=width_z_band,
            depth_y_band=depth_y_band,
        )

    def boundary_maps_from_eta(eta):
        return (
            boundary.soft_boundary_from_eta(
                eta,
                beta=beta,
                mode="softmax",
                x_slice=x_slice,
                shape=shape,
            ),
            boundary.hard_boundary_from_eta(
                eta,
                x_slice=x_slice,
                shape=shape,
            ),
        )

    def objective_with_aux(q):
        q = np.asarray(q)
        physical_parameters = interval_parameters_from_q(q)
        scales = interval_scales_from_q(q)
        final_state = state_from_q(q)
        agi_a, agi_b = agi_from_eta(final_state.eta)
        agi_loss = (agi_b - TARGET_AGI_B) ** 2 + (agi_a - TARGET_AGI_A) ** 2
        lower_violation = jax.nn.relu(-q[2])
        upper_violation = jax.nn.relu(q[2] - 1.0)
        constraint_violation = lower_violation + upper_violation
        penalty_loss = rate_interval_relu_penalty(q[2], rate_penalty_weight)
        total_loss = agi_loss + penalty_loss
        return total_loss, {
            "total_loss": total_loss,
            "objective_agi_loss": agi_loss,
            "rate_penalty_loss": penalty_loss,
            "agi_a": agi_a,
            "agi_b": agi_b,
            "agi_a_error": agi_a - TARGET_AGI_A,
            "agi_b_error": agi_b - TARGET_AGI_B,
            "m_g": physical_parameters.m_g,
            "kappa_g": physical_parameters.kappa_g,
            "rate_scale": physical_parameters.rate_scale,
            "m_g_scale": scales[0],
            "kappa_g_scale": scales[1],
            "rate_scale_scale": scales[2],
            "rate_relative": q[2],
            "constraint_violation": constraint_violation,
            "lower_constraint_violation": lower_violation,
            "upper_constraint_violation": upper_violation,
            "rate_penalty_weight": np.asarray(rate_penalty_weight, dtype=q.dtype),
            "hard_nucleus_fraction": final_state.hard.nucleus_any.mean(),
            "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
            "melted_fraction": final_state.hard.melted_any.mean(),
        }

    def diagnostics(q, key=rng_key):
        final_state = state_from_q(q, key)
        eta = jax.lax.stop_gradient(final_state.eta)
        agi_a, agi_b = agi_from_eta(eta)
        soft_map, hard_map = boundary_maps_from_eta(eta)
        soft_roi = align_boundary(soft_map, target, "linear")
        hard_roi = align_boundary(hard_map, target, "nearest")
        experimental_roi = np.asarray(target["real_roi_np"], dtype=soft_roi.dtype)
        valid = np.asarray(target["mask_roi_np"], dtype=soft_roi.dtype)
        soft_experimental_mse = np.sum(
            (soft_roi - experimental_roi) ** 2 * valid
        ) / np.maximum(np.sum(valid), 1.0)
        hard_nucleus_fraction = final_state.hard.nucleus_any.mean()
        melted_fraction = final_state.hard.melted_any.mean()
        return {
            "agi_a": agi_a,
            "agi_b": agi_b,
            "soft_vgg_loss": vgg_bridge.jax_forward_loss_only(soft_map),
            "hard_vgg_loss": vgg_bridge.jax_forward_loss_only(hard_map),
            "soft_boundary_density": soft_map.mean(),
            "hard_boundary_density": hard_map.mean(),
            "soft_experimental_mse": soft_experimental_mse,
            "soft_hard_mse": np.mean((soft_map - hard_map) ** 2),
            "hard_nucleus_fraction": hard_nucleus_fraction,
            "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
            "melted_fraction": melted_fraction,
            "nucleus_coverage_of_melted_cells": hard_nucleus_fraction
            / np.maximum(melted_fraction, 1.0 / final_state.hard.melted_any.size),
            "orientation_ids": np.argmax(
                eta.reshape(shape)[:, :, x_slice, :],
                axis=-1,
            ),
            "soft_boundary": soft_map,
            "hard_boundary": hard_map,
            "soft_roi": soft_roi,
            "hard_roi": hard_roi,
            **hard_boundary_metrics(hard_roi, target),
        }

    return {
        "objective_with_aux": objective_with_aux,
        "diagnostics": diagnostics,
        "state_from_q": state_from_q,
        "agi_from_eta": agi_from_eta,
        "boundary_maps_from_eta": boundary_maps_from_eta,
    }
