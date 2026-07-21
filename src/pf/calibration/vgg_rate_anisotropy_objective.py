"""Four-parameter single-ST solid-mask VGG calibration objective."""

import jax
import jax.numpy as np

from src.pf.calibration.boundary import TWO_SIDED_RENDERER
from src.pf.calibration.vgg_rate_objective import (
    BASE_KAPPA_G,
    BASE_M_G,
    BOUNDARY_BETA,
    MAX_SCALE,
    MIN_SCALE,
    RATE_INITIAL,
    SOLID_MASK_TAU,
    rate_interval_relu_penalty,
    rate_scale_from_relative,
)
from src.pf.calibration.vgg_soft_objective import (
    make_objective as make_soft_boundary_objective,
)
from src.pf.config import ModelParameters


ANISOTROPY_EPSILON_INITIAL = 1.0
ANISOTROPY_EPSILON_MIN = 0.05
ANISOTROPY_EPSILON_MAX = 5.0


def initial_q(dtype=np.float32):
    return np.asarray([0.0, 0.0, 0.5, 0.0], dtype=dtype)


def parameters_from_q(q):
    q = np.asarray(q)
    return ModelParameters(
        m_g=BASE_M_G * np.exp(q[0]),
        kappa_g=BASE_KAPPA_G * np.exp(q[1]),
        rate_scale=rate_scale_from_relative(q[2]),
        anisotropy_epsilon=ANISOTROPY_EPSILON_INITIAL * np.exp(q[3]),
    )


def scales_from_q(q):
    parameters = parameters_from_q(q)
    return np.stack(
        (
            parameters.m_g / BASE_M_G,
            parameters.kappa_g / BASE_KAPPA_G,
            parameters.rate_scale / RATE_INITIAL,
            parameters.anisotropy_epsilon / ANISOTROPY_EPSILON_INITIAL,
        )
    )


def project_q(q):
    """Project material scales and epsilon; leave rate relative unprojected."""
    q = np.asarray(q)
    return np.stack(
        (
            np.clip(q[0], np.log(MIN_SCALE), np.log(MAX_SCALE)),
            np.clip(q[1], np.log(MIN_SCALE), np.log(MAX_SCALE)),
            q[2],
            np.clip(
                q[3],
                np.log(ANISOTROPY_EPSILON_MIN / ANISOTROPY_EPSILON_INITIAL),
                np.log(ANISOTROPY_EPSILON_MAX / ANISOTROPY_EPSILON_INITIAL),
            ),
        )
    )


def make_objective(
    problem,
    vgg_bridge,
    target,
    rate_penalty_weight,
    seed=0,
    boundary_beta=BOUNDARY_BETA,
    solid_only=True,
    boundary_renderer=TWO_SIDED_RENDERER,
):
    """Build the exploratory four-parameter solid-mask objective."""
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
        parameters_from_q_fn=parameters_from_q,
        scales_from_q_fn=scales_from_q,
        boundary_renderer=boundary_renderer,
    )
    vgg_objective_with_aux = functions["objective_with_aux"]

    def objective_with_aux(q):
        q = np.asarray(q)
        vgg_loss, aux = vgg_objective_with_aux(q)
        parameters = parameters_from_q(q)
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
            "anisotropy_epsilon": parameters.anisotropy_epsilon,
            "anisotropy_epsilon_scale": (
                parameters.anisotropy_epsilon / ANISOTROPY_EPSILON_INITIAL
            ),
        }

    return {
        **functions,
        "objective_with_aux": objective_with_aux,
    }
