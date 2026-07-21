"""Three-parameter single-ST VGG calibration objectives."""
from functools import partial

import jax
import jax.numpy as np

from src.pf.calibration.vgg_soft_objective import (
    BOUNDARY_BETA,
    MAX_SCALE,
    MIN_SCALE,
    make_objective as make_soft_boundary_objective,
)
from src.pf.calibration.boundary import TWO_SIDED_RENDERER
from src.pf.config import ModelParameters


BASE_M_G = 2.4e-4
BASE_KAPPA_G = 2.77e-9
SOLID_MASK_TAU = 2.5e-4
RATE_LOWER_BOUND = 1e-4
RATE_UPPER_BOUND = 1e-2
RATE_INITIAL = 1e-3
RATE_LOG_RATIO = np.log(RATE_UPPER_BOUND / RATE_LOWER_BOUND)
OBSERVED_MAX_VGG_RATE_GRADIENT = 33.6102257
FIXED_INTERVAL_PENALTY_WEIGHT = 400.0


def initial_q(dtype=np.float32):
    return np.zeros((3,), dtype=dtype)


def scales_from_q(q):
    return np.exp(np.asarray(q))


def base_parameters(initial_rate_scale):
    return ModelParameters(
        m_g=BASE_M_G,
        kappa_g=BASE_KAPPA_G,
        rate_scale=float(initial_rate_scale),
    )


def parameters_from_q(q, initial_rate_scale):
    scales = scales_from_q(q)
    return ModelParameters(
        m_g=BASE_M_G * scales[0],
        kappa_g=BASE_KAPPA_G * scales[1],
        rate_scale=float(initial_rate_scale) * scales[2],
    )


def project_q(q, scale_min=MIN_SCALE, scale_max=MAX_SCALE):
    return np.clip(q, np.log(scale_min), np.log(scale_max))


def normalized_rate_penalty(q, weight):
    """Return ``weight * (rate_scale / initial_rate_scale) ** 2``."""
    rate_scale_scale = scales_from_q(q)[2]
    return np.asarray(weight, dtype=rate_scale_scale.dtype) * rate_scale_scale**2


def interval_initial_q(dtype=np.float32):
    return np.asarray([0.0, 0.0, 0.5], dtype=dtype)


def rate_scale_from_relative(rate_relative):
    rate_relative = np.asarray(rate_relative)
    lower = np.asarray(RATE_LOWER_BOUND, dtype=rate_relative.dtype)
    log_ratio = np.asarray(RATE_LOG_RATIO, dtype=rate_relative.dtype)
    return lower * np.exp(rate_relative * log_ratio)


def interval_scales_from_q(q):
    q = np.asarray(q)
    rate_scale = rate_scale_from_relative(q[2])
    return np.stack(
        (np.exp(q[0]), np.exp(q[1]), rate_scale / RATE_INITIAL),
    )


def interval_parameters_from_q(q):
    q = np.asarray(q)
    return ModelParameters(
        m_g=BASE_M_G * np.exp(q[0]),
        kappa_g=BASE_KAPPA_G * np.exp(q[1]),
        rate_scale=rate_scale_from_relative(q[2]),
    )


def project_interval_q(q, scale_min=MIN_SCALE, scale_max=MAX_SCALE):
    """Project only material-parameter log scales; leave rate relative free."""
    q = np.asarray(q)
    projected_material = np.clip(
        q[:2],
        np.log(scale_min),
        np.log(scale_max),
    )
    return np.concatenate((projected_material, q[2:]))


def rate_interval_relu_penalty(rate_relative, weight):
    """Return the dimensionless two-sided linear ReLU range penalty."""
    rate_relative = np.asarray(rate_relative)
    violation = jax.nn.relu(-rate_relative) + jax.nn.relu(rate_relative - 1.0)
    return np.asarray(weight, dtype=rate_relative.dtype) * violation


def calibrated_penalty_weight(rate_gradients, safety_factor=10.0):
    """Choose a fixed wall slope from observed VGG rate gradients."""
    rate_gradients = np.asarray(rate_gradients)
    observed_max = np.max(np.abs(rate_gradients))
    return np.maximum(
        np.asarray(1.0, dtype=rate_gradients.dtype),
        np.asarray(safety_factor, dtype=rate_gradients.dtype) * observed_max,
    )


def make_objective(
    problem,
    vgg_bridge,
    target,
    initial_rate_scale,
    rate_penalty_weight=0.0,
    seed=0,
    boundary_beta=BOUNDARY_BETA,
    solid_only=True,
    boundary_renderer=TWO_SIDED_RENDERER,
):
    """Build the isolated three-parameter single-ST objective."""
    parameterize = partial(
        parameters_from_q,
        initial_rate_scale=float(initial_rate_scale),
    )
    functions = make_soft_boundary_objective(
        problem,
        vgg_bridge,
        target,
        seed=seed,
        boundary_beta=boundary_beta,
        image_st=False,
        solid_only=solid_only,
        solid_mask_tau=SOLID_MASK_TAU,
        detach_solid_mask_gradient=False,
        parameters_from_q_fn=parameterize,
        scales_from_q_fn=scales_from_q,
        boundary_renderer=boundary_renderer,
    )
    vgg_objective_with_aux = functions["objective_with_aux"]

    def objective_with_aux(q):
        vgg_loss, aux = vgg_objective_with_aux(q)
        penalty_loss = normalized_rate_penalty(q, rate_penalty_weight)
        total_loss = vgg_loss + penalty_loss
        return total_loss, {
            **aux,
            "objective_vgg_loss": vgg_loss,
            "rate_penalty_loss": penalty_loss,
            "total_loss": total_loss,
        }

    return {
        **functions,
        "objective_with_aux": objective_with_aux,
    }


def make_interval_objective(
    problem,
    vgg_bridge,
    target,
    rate_penalty_weight,
    seed=0,
    boundary_beta=BOUNDARY_BETA,
    solid_only=True,
    boundary_renderer=TWO_SIDED_RENDERER,
):
    """Build the main three-parameter objective with a range-only penalty."""
    functions = make_soft_boundary_objective(
        problem,
        vgg_bridge,
        target,
        seed=seed,
        boundary_beta=boundary_beta,
        image_st=False,
        solid_only=solid_only,
        solid_mask_tau=SOLID_MASK_TAU,
        detach_solid_mask_gradient=False,
        parameters_from_q_fn=interval_parameters_from_q,
        scales_from_q_fn=interval_scales_from_q,
        boundary_renderer=boundary_renderer,
    )
    vgg_objective_with_aux = functions["objective_with_aux"]

    def objective_with_aux(q):
        q = np.asarray(q)
        vgg_loss, aux = vgg_objective_with_aux(q)
        rate_relative = q[2]
        lower_violation = jax.nn.relu(-rate_relative)
        upper_violation = jax.nn.relu(rate_relative - 1.0)
        constraint_violation = lower_violation + upper_violation
        penalty_loss = rate_interval_relu_penalty(
            rate_relative,
            rate_penalty_weight,
        )
        total_loss = vgg_loss + penalty_loss
        return total_loss, {
            **aux,
            "objective_vgg_loss": vgg_loss,
            "rate_penalty_loss": penalty_loss,
            "total_loss": total_loss,
            "rate_relative": rate_relative,
            "constraint_violation": constraint_violation,
            "lower_constraint_violation": lower_violation,
            "upper_constraint_violation": upper_violation,
            "rate_penalty_weight": np.asarray(
                rate_penalty_weight,
                dtype=rate_relative.dtype,
            ),
        }

    return {
        **functions,
        "objective_with_aux": objective_with_aux,
    }
