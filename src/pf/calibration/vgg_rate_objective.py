"""Three-parameter single-ST solid-mask VGG calibration objective."""
from functools import partial

import jax.numpy as np

from src.pf.calibration.vgg_soft_objective import (
    BOUNDARY_BETA,
    MAX_SCALE,
    MIN_SCALE,
    make_objective as make_soft_boundary_objective,
)
from src.pf.config import ModelParameters


BASE_M_G = 2.4e-4
BASE_KAPPA_G = 2.77e-9
SOLID_MASK_TAU = 2.5e-4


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


def make_objective(
    problem,
    vgg_bridge,
    target,
    initial_rate_scale,
    rate_penalty_weight=0.0,
    seed=0,
    boundary_beta=BOUNDARY_BETA,
):
    """Build the isolated three-parameter single-ST solid-mask objective."""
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
        solid_only=True,
        solid_mask_tau=SOLID_MASK_TAU,
        detach_solid_mask_gradient=False,
        parameters_from_q_fn=parameterize,
        scales_from_q_fn=scales_from_q,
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
