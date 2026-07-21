"""Two-parameter soft-boundary VGG calibration with fixed nucleation rate."""
import jax
import jax.image
import jax.numpy as np

from src.pf.calibration import boundary
from src.pf.calibration import data_alignment
from src.pf.config import ModelParameters


FIXED_RATE_SCALE = 1e-3
BASE_PARAMETERS = ModelParameters(
    m_g=2.4e-4,
    kappa_g=2.77e-9,
    rate_scale=FIXED_RATE_SCALE,
)
MIN_SCALE = 0.05
MAX_SCALE = 20.0
BOUNDARY_BETA = 50.0
TARGET_AGI_A = 9.17
TARGET_AGI_B = 8.94


def initial_q(dtype=np.float32):
    return np.zeros((2,), dtype=dtype)


def scales_from_q(q):
    return np.exp(np.asarray(q))


def parameters_from_q(q):
    scales = scales_from_q(q)
    return ModelParameters(
        m_g=BASE_PARAMETERS.m_g * scales[0],
        kappa_g=BASE_PARAMETERS.kappa_g * scales[1],
        rate_scale=FIXED_RATE_SCALE,
    )


def project_q(q, scale_min=MIN_SCALE, scale_max=MAX_SCALE):
    return np.clip(q, np.log(scale_min), np.log(scale_max))


def align_boundary(boundary_map, target, method):
    values = boundary_map
    if target["flip_surface_up"]:
        values = np.flip(values, axis=0)
    values = jax.image.resize(
        values,
        (data_alignment.SIM_TO_REAL_SIZE, data_alignment.SIM_TO_REAL_SIZE),
        method=method,
        antialias=False,
    )
    values = values[: data_alignment.REAL_SHAPE[0], : data_alignment.REAL_SHAPE[1]]
    r0, r1, c0, c1 = target["bbox"]
    mask = np.asarray(target["mask_roi_np"], dtype=np.float32)
    return values[r0:r1, c0:c1] * mask


def hard_boundary_metrics(hard_roi, target):
    hard = hard_roi > 0.5
    real = np.asarray(target["real_roi_np"]) > 0.5
    valid = np.asarray(target["mask_roi_np"])
    tp = np.sum((hard & real & valid).astype(np.float32))
    fp = np.sum((hard & (~real) & valid).astype(np.float32))
    fn = np.sum(((~hard) & real & valid).astype(np.float32))
    tn = np.sum(((~hard) & (~real) & valid).astype(np.float32))
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / np.maximum(tp + fn, 1.0)
    return {
        "hard_mse": (fp + fn) / np.maximum(np.sum(valid), 1.0),
        "hard_iou": tp / np.maximum(tp + fp + fn, 1.0),
        "hard_precision": precision,
        "hard_recall": recall,
        "hard_f1": 2.0 * precision * recall / np.maximum(precision + recall, 1e-12),
        "hard_tp": tp,
        "hard_fp": fp,
        "hard_fn": fn,
        "hard_tn": tn,
    }


def agi_values(eta, melt_pool_mask, shape, beta=100.0):
    nz, ny, nx, num_orientations = shape
    field = np.reshape(eta, (nz, ny, nx, num_orientations))
    norm = np.maximum(np.linalg.norm(field, axis=-1, keepdims=True), 1e-3)
    mask = np.asarray(melt_pool_mask, dtype=field.dtype)
    probabilities = jax.nn.softmax(beta * field / norm, axis=-1)
    probabilities = probabilities * mask[:, :, None, None]
    boundaries_y = 0.5 * np.sum(
        np.abs(probabilities[:, 1:] - probabilities[:, :-1]), axis=-1
    ).sum(axis=1)
    pool_y = mask.sum(axis=1) * 2.0
    agi_b = (pool_y[58:63, None] / np.maximum(boundaries_y[58:63], 1e-8)).mean()
    boundaries_z = 0.5 * np.sum(
        np.abs(probabilities[1:] - probabilities[:-1]), axis=-1
    ).sum(axis=0)
    pool_z = mask.sum(axis=0) * 2.0
    agi_a = (pool_z[40:45, None] / np.maximum(boundaries_z[40:45], 1e-8)).mean()
    return agi_a, agi_b


def make_objective(
    problem,
    vgg_bridge,
    target,
    seed=0,
    boundary_beta=BOUNDARY_BETA,
    image_st=False,
    solid_only=False,
    solid_mask_tau=2.5e-4,
    detach_solid_mask_gradient=False,
    hard_forward_solid_only=True,
    parameters_from_q_fn=None,
    scales_from_q_fn=None,
    boundary_renderer=boundary.TWO_SIDED_RENDERER,
):
    if parameters_from_q_fn is None:
        parameters_from_q_fn = parameters_from_q
    if scales_from_q_fn is None:
        scales_from_q_fn = scales_from_q
    simulate = problem["simulate"]
    initial_eta = problem["initial_eta"]
    thermal_parameters = problem["thermal_parameters"]
    config = problem["config"]
    rng_key = jax.random.PRNGKey(seed)
    boundary_shape = (*config.grid_shape, config.num_orientations)
    x_slice = config.grid_shape[2] // 2

    def state_from_q(q, key=rng_key):
        return simulate(
            initial_eta, thermal_parameters, parameters_from_q_fn(q), key
        )

    def boundary_maps_from_eta(eta):
        if solid_only:
            soft_map, solid_hard_map = boundary.solid_only_boundary_maps_from_eta(
                eta,
                beta=boundary_beta,
                solid_mask_tau=solid_mask_tau,
                detach_solid_mask_gradient=detach_solid_mask_gradient,
                liquid_q_max=config.nucleation.liquid_q_max,
                x_slice=x_slice,
                shape=boundary_shape,
                boundary_renderer=boundary_renderer,
            )
            if image_st and not hard_forward_solid_only:
                hard_map = boundary.hard_boundary_from_eta(
                    eta,
                    x_slice=x_slice,
                    shape=boundary_shape,
                    boundary_renderer=boundary_renderer,
                )
            else:
                hard_map = solid_hard_map
            return soft_map, hard_map
        return (
            boundary.soft_boundary_from_eta(
                eta,
                beta=boundary_beta,
                mode="softmax",
                x_slice=x_slice,
                shape=boundary_shape,
                boundary_renderer=boundary_renderer,
            ),
            boundary.hard_boundary_from_eta(
                eta,
                x_slice=x_slice,
                shape=boundary_shape,
                boundary_renderer=boundary_renderer,
            ),
        )

    def soft_boundary_from_eta(eta):
        return boundary_maps_from_eta(eta)[0]

    def hard_boundary_from_eta(eta):
        return boundary_maps_from_eta(eta)[1]

    def objective_with_aux(q):
        physical_parameters = parameters_from_q_fn(q)
        final_state = state_from_q(q)
        boundary_soft, boundary_hard = boundary_maps_from_eta(final_state.eta)
        if image_st:
            boundary_objective = boundary.image_st(boundary_hard, boundary_soft)
        else:
            boundary_objective = boundary_soft
        loss = vgg_bridge.vgg_feature_loss(boundary_objective)
        scales = scales_from_q_fn(q)
        hard_nucleus_fraction = final_state.hard.nucleus_any.mean()
        melted_fraction = final_state.hard.melted_any.mean()
        aux = {
            "m_g": physical_parameters.m_g,
            "kappa_g": physical_parameters.kappa_g,
            "rate_scale": physical_parameters.rate_scale,
            "m_g_scale": scales[0],
            "kappa_g_scale": scales[1],
            "soft_boundary_density": boundary_soft.mean(),
            "soft_boundary_min": boundary_soft.min(),
            "soft_boundary_max": boundary_soft.max(),
            "objective_boundary_density": boundary_objective.mean(),
            "objective_boundary_min": boundary_objective.min(),
            "objective_boundary_max": boundary_objective.max(),
            "hard_nucleus_fraction": hard_nucleus_fraction,
            "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
            "melted_fraction": melted_fraction,
            "nucleus_coverage_of_melted_cells": hard_nucleus_fraction
            / np.maximum(melted_fraction, 1.0 / final_state.hard.melted_any.size),
        }
        if scales.shape[0] > 2:
            aux["rate_scale_scale"] = scales[2]
        return loss, aux

    def diagnostics(q, key=rng_key):
        final_state = state_from_q(q, key)
        eta = jax.lax.stop_gradient(final_state.eta)
        soft_map, hard_map = boundary_maps_from_eta(eta)
        soft_roi = align_boundary(soft_map, target, "linear")
        hard_roi = align_boundary(hard_map, target, "nearest")
        experimental_roi = np.asarray(target["real_roi_np"], dtype=soft_roi.dtype)
        valid = np.asarray(target["mask_roi_np"], dtype=soft_roi.dtype)
        soft_experimental_mse = np.sum((soft_roi - experimental_roi) ** 2 * valid) / np.maximum(
            np.sum(valid), 1.0
        )
        agi_a, agi_b = agi_values(
            eta,
            problem["melt_pool_mask"],
            boundary_shape,
        )
        hard_nucleus_fraction = final_state.hard.nucleus_any.mean()
        melted_fraction = final_state.hard.melted_any.mean()
        return {
            "soft_vgg_loss": vgg_bridge.jax_forward_loss_only(soft_map),
            "hard_vgg_loss": vgg_bridge.jax_forward_loss_only(hard_map),
            "soft_boundary_density": soft_map.mean(),
            "hard_boundary_density": hard_map.mean(),
            "soft_experimental_mse": soft_experimental_mse,
            "soft_hard_mse": np.mean((soft_map - hard_map) ** 2),
            "agi_a": agi_a,
            "agi_b": agi_b,
            "hard_nucleus_fraction": hard_nucleus_fraction,
            "soft_nucleus_fraction": final_state.soft.nucleus_occupancy.mean(),
            "melted_fraction": melted_fraction,
            "nucleus_coverage_of_melted_cells": hard_nucleus_fraction
            / np.maximum(melted_fraction, 1.0 / final_state.hard.melted_any.size),
            "orientation_ids": np.argmax(
                eta.reshape(boundary_shape)[:, :, x_slice, :], axis=-1
            ),
            "soft_boundary": soft_map,
            "hard_boundary": hard_map,
            "soft_roi": soft_roi,
            "hard_roi": hard_roi,
            **hard_boundary_metrics(hard_roi, target),
        }

    return {
        "observation_mode": "image_st" if image_st else "soft_image",
        "boundary_renderer": boundary_renderer,
        "objective_with_aux": objective_with_aux,
        "state_from_q": state_from_q,
        "soft_boundary_from_eta": soft_boundary_from_eta,
        "hard_boundary_from_eta": hard_boundary_from_eta,
        "diagnostics": diagnostics,
    }
