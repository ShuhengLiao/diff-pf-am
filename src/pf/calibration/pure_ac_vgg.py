"""Pure isotropic Allen--Cahn forward model and VGG calibration objective."""

import jax
import jax.numpy as jnp
import numpy as np

from src.checkpoint import remat_scan
from src.pf.calibration import boundary, data_alignment
from src.pf.calibration.lg_sigma_reparameterization import (
    decode_lg_sigma,
    normalized_oob_loss,
)
from src.pf.config import ModelParameters


M_G_REF = ModelParameters().m_g
KAPPA_G_REF = ModelParameters().kappa_g
BOUNDARY_BETA = 100.0
SOLID_MASK_TAU = 2.5e-4
BOUNDARY_RENDERER = boundary.EDGE_CENTERED_RENDERER
SOFT_BOUNDARY_DEFINITION = (
    "softmax_beta100_dynamic_solid_only_edge_centered"
)
HARD_BOUNDARY_DEFINITION = "argmax_unmasked_edge_centered"
OOB_WEIGHT = 100.0
RAW_SCALE_MIN = 0.05
RAW_SCALE_MAX = 20.0
PURE_AC_TOTAL_TIME = 1.5e-3


def make_dynamic_l0_isotropic_rhs(config, dtype=jnp.float32):
    """Build the old isotropic AC RHS with a differentiable kinetic prefactor."""
    nz, ny, nx = config.grid_shape
    num_orientations = config.num_orientations
    hx, hy, hz = config.spacing
    material = config.material

    def rhs(eta, temperature, m_g, kappa_g, L0_eff):
        eta = jnp.asarray(eta, dtype=dtype)
        temperature = jnp.reshape(temperature, (-1, 1))
        zeta = 0.5 * (
            1.0
            - jnp.tanh(
                1e2
                * (temperature / material.melting_temperature - 1.0)
            )
        )

        def local_energy(values):
            sum_squares = jnp.sum(values**2, axis=1)
            single = jnp.sum(values**4 / 4.0 - values**2 / 2.0)
            interaction = jnp.sum(sum_squares**2) - jnp.sum(values**4)
            liquid = jnp.sum((1.0 - zeta.reshape(-1)) ** 2 * sum_squares)
            return m_g * (single + interaction + liquid)

        local_gradient = jax.grad(local_energy)(eta)
        field = jnp.reshape(
            eta, (nz, ny, nx, num_orientations)
        )
        minus_x = jnp.concatenate((field[:, :, :1], field[:, :, :-1]), axis=2)
        plus_x = jnp.concatenate((field[:, :, 1:], field[:, :, -1:]), axis=2)
        minus_y = jnp.concatenate((field[:, :1], field[:, :-1]), axis=1)
        plus_y = jnp.concatenate((field[:, 1:], field[:, -1:]), axis=1)
        minus_z = jnp.concatenate((field[:1], field[:-1]), axis=0)
        plus_z = jnp.concatenate((field[1:], field[-1:]), axis=0)
        laplacian = (
            (plus_x - 2.0 * field + minus_x) / hx**2
            + (plus_y - 2.0 * field + minus_y) / hy**2
            + (plus_z - 2.0 * field + minus_z) / hz**2
        ).reshape((-1, num_orientations))
        mobility = L0_eff * jnp.exp(
            -material.Qg / (temperature * material.gas_const)
        )
        return -mobility * (local_gradient - kappa_g * laplacian)

    return rhs


def time_step_for_n_steps(n_steps, *, total_time=PURE_AC_TOTAL_TIME):
    """Return the single explicit-Euler step for a fixed physical horizon."""
    n_steps = int(n_steps)
    total_time = float(total_time)
    if n_steps <= 0 or total_time <= 0.0:
        raise ValueError("n_steps and total_time must be positive")
    return total_time / n_steps


def make_pure_ac_simulator(problem, *, n_steps, chunk):
    """Return the fixed-grid, one-update-per-step pure-AC simulator."""
    n_steps = int(n_steps)
    chunk = int(chunk)
    if n_steps <= 0 or chunk <= 0:
        raise ValueError("n_steps and chunk must be positive")
    if n_steps % chunk != 0:
        raise ValueError(f"n_steps {n_steps} must be divisible by chunk {chunk}")
    if int(problem["n_steps"]) != n_steps or int(problem["chunk"]) != chunk:
        raise ValueError("problem time grid does not match simulator arguments")

    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    initial_eta = problem["initial_eta"]
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = problem["thermal_parameters"]
    rhs = make_dynamic_l0_isotropic_rhs(config, initial_eta.dtype)

    def simulate(m_g, kappa_g, L0_eff):
        temperature0 = jnp.reshape(
            temperature_at_step(0, thermal_parameters), (-1,)
        )

        def step(carry, step_id):
            eta, temperature_prev = carry
            eta_next = eta + config.dt * rhs(
                eta,
                temperature_prev,
                m_g,
                kappa_g,
                L0_eff,
            )
            temperature_next = jnp.reshape(
                temperature_at_step(step_id + 1, thermal_parameters), (-1,)
            )
            return eta_next, temperature_next

        return remat_scan(
            step,
            (initial_eta, temperature0),
            n_steps,
            chunk,
        )

    return simulate


def raw_parameters(q, *, config, lg_ref):
    q = jnp.asarray(q)
    scales = jnp.exp(q)
    return {
        "m_g": jnp.asarray(M_G_REF, dtype=q.dtype) * scales[0],
        "kappa_g": jnp.asarray(KAPPA_G_REF, dtype=q.dtype) * scales[1],
        "L0_eff": jnp.asarray(config.material.L0, dtype=q.dtype),
        "m_g_scale": scales[0],
        "kappa_g_scale": scales[1],
        "lg": jnp.asarray(lg_ref, dtype=q.dtype)
        * jnp.sqrt(scales[1] / scales[0]),
        "lg_over_dx": jnp.asarray(lg_ref / config.spacing[0], dtype=q.dtype)
        * jnp.sqrt(scales[1] / scales[0]),
        "lg_scale": jnp.sqrt(scales[1] / scales[0]),
        "sigma_scale": jnp.sqrt(scales[0] * scales[1]),
    }


def lg_sigma_parameters(q, *, config, lg_ref):
    values = decode_lg_sigma(
        q[0],
        q[1],
        dx=config.spacing[0],
        lg_ref=lg_ref,
        m_g_ref=M_G_REF,
        kappa_g_ref=KAPPA_G_REF,
        L0_ref=config.material.L0,
    )
    return values | {
        "m_g_scale": values["m_g"] / M_G_REF,
        "kappa_g_scale": values["kappa_g"] / KAPPA_G_REF,
    }


def initial_q(parameterization, *, config, lg_ref, dtype=jnp.float32):
    if parameterization == "raw":
        return jnp.zeros((2,), dtype=dtype)
    if parameterization == "lg_sigma":
        return jnp.asarray(
            [jnp.log(lg_ref / config.spacing[0]), 0.0], dtype=dtype
        )
    raise ValueError(f"unknown parameterization {parameterization!r}")


def parameters_from_q(q, *, parameterization, config, lg_ref):
    if parameterization == "raw":
        return raw_parameters(q, config=config, lg_ref=lg_ref)
    if parameterization == "lg_sigma":
        return lg_sigma_parameters(q, config=config, lg_ref=lg_ref)
    raise ValueError(f"unknown parameterization {parameterization!r}")


def boundary_native_shape(config):
    nz, ny, _ = config.grid_shape
    return 2 * nz + 1, 2 * ny + 1


def soft_boundary_from_eta(eta, *, config):
    field = jnp.asarray(eta)
    if field.ndim != 4:
        field = jnp.reshape(
            field, (*config.grid_shape, config.num_orientations)
        )
    values = field[:, :, config.grid_shape[2] // 2, :]
    q = jnp.sum(values**2, axis=-1)
    norm = jnp.sqrt(jnp.sum(values**2, axis=-1, keepdims=True) + 1e-6)
    probabilities = jax.nn.softmax(BOUNDARY_BETA * values / norm, axis=-1)
    soft_solid = jax.nn.sigmoid(
        (q - config.nucleation.liquid_q_max) / SOLID_MASK_TAU
    )
    soft_edge_y = 0.5 * jnp.sum(
        jnp.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    soft_edge_z = 0.5 * jnp.sum(
        jnp.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    soft_edge_y *= soft_solid[:, 1:] * soft_solid[:, :-1]
    soft_edge_z *= soft_solid[1:, :] * soft_solid[:-1, :]
    return boundary.render_boundary_edges(
        soft_edge_y,
        soft_edge_z,
        renderer=BOUNDARY_RENDERER,
    )


def hard_boundary_from_eta(eta, *, config):
    return boundary.hard_boundary_from_eta(
        eta,
        x_slice=config.grid_shape[2] // 2,
        shape=(*config.grid_shape, config.num_orientations),
        boundary_renderer=BOUNDARY_RENDERER,
    )


def boundary_maps_from_eta(eta, *, config):
    return (
        soft_boundary_from_eta(eta, config=config),
        hard_boundary_from_eta(eta, config=config),
    )


def align_boundary(boundary_map, target, method):
    values = boundary_map
    expected_shape = (
        data_alignment.SIM_TO_REAL_SIZE,
        data_alignment.SIM_TO_REAL_SIZE,
    )
    if values.shape != expected_shape:
        raise ValueError(
            f"edge-centered boundary shape {values.shape} does not match "
            f"the expected native shape {expected_shape}"
        )
    if target["flip_surface_up"]:
        values = jnp.flip(values, axis=0)
    if method not in ("linear", "nearest"):
        raise ValueError(f"unsupported alignment method {method!r}")
    values = values[: data_alignment.REAL_SHAPE[0], : data_alignment.REAL_SHAPE[1]]
    r0, r1, c0, c1 = target["bbox"]
    mask = jnp.asarray(target["mask_roi_np"], dtype=values.dtype)
    return values[r0:r1, c0:c1] * mask


def make_objective(
    problem,
    vgg_bridge,
    *,
    parameterization,
    lg_ref,
    reference_vgg_loss,
    n_steps,
    chunk,
):
    """Build the normalized VGG objective without any straight-through path."""
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    simulate = make_pure_ac_simulator(
        problem,
        n_steps=n_steps,
        chunk=chunk,
    )
    reference_vgg_loss = float(reference_vgg_loss)
    if not np.isfinite(reference_vgg_loss) or reference_vgg_loss <= 0.0:
        raise ValueError("reference_vgg_loss must be finite and positive")

    def state_from_q(q):
        values = parameters_from_q(
            q,
            parameterization=parameterization,
            config=config,
            lg_ref=lg_ref,
        )
        return simulate(values["m_g"], values["kappa_g"], values["L0_eff"])

    def objective_with_aux(q):
        values = parameters_from_q(
            q,
            parameterization=parameterization,
            config=config,
            lg_ref=lg_ref,
        )
        eta, _ = simulate(
            values["m_g"], values["kappa_g"], values["L0_eff"]
        )
        soft_boundary = soft_boundary_from_eta(eta, config=config)
        vgg_loss = vgg_bridge.vgg_feature_loss(soft_boundary)
        normalized_vgg_loss = vgg_loss / reference_vgg_loss
        oob_loss = (
            normalized_oob_loss(q[0], q[1])
            if parameterization == "lg_sigma"
            else jnp.asarray(0.0, dtype=q.dtype)
        )
        total_loss = normalized_vgg_loss + OOB_WEIGHT * oob_loss
        aux = {
            **values,
            "vgg_loss": vgg_loss,
            "normalized_vgg_loss": normalized_vgg_loss,
            "oob_loss": oob_loss,
            "soft_boundary_density": jnp.mean(soft_boundary),
        }
        return total_loss, aux

    return {
        "simulate": simulate,
        "state_from_q": state_from_q,
        "objective_with_aux": objective_with_aux,
        "config": config,
    }


def reference_state_and_loss(problem, vgg_bridge, *, n_steps, chunk):
    """Evaluate the common baseline once; the returned loss is a host constant."""
    config = problem["config"]._replace(anisotropy_epsilon=0.0)
    simulate = make_pure_ac_simulator(
        problem, n_steps=n_steps, chunk=chunk
    )
    eta, temperature = jax.jit(simulate)(
        jnp.asarray(M_G_REF),
        jnp.asarray(KAPPA_G_REF),
        jnp.asarray(config.material.L0),
    )
    soft_boundary, hard_boundary = boundary_maps_from_eta(eta, config=config)
    loss = vgg_bridge.jax_forward_loss_only(soft_boundary)
    jax.block_until_ready((eta, temperature, soft_boundary, hard_boundary, loss))
    return {
        "eta": eta,
        "temperature": temperature,
        "soft_boundary": soft_boundary,
        "hard_boundary": hard_boundary,
        "vgg_loss": float(np.asarray(loss)),
    }


def evaluate_state(functions, q, vgg_bridge, target):
    """Evaluate one checkpoint and return full state plus image diagnostics."""
    eta, temperature = jax.jit(functions["state_from_q"])(jnp.asarray(q))
    soft_boundary, hard_boundary = boundary_maps_from_eta(
        eta, config=functions["config"]
    )
    soft_roi = align_boundary(soft_boundary, target, "linear")
    hard_roi = align_boundary(hard_boundary, target, "nearest")
    vgg_loss = vgg_bridge.jax_forward_loss_only(soft_boundary)
    jax.block_until_ready(
        (eta, temperature, soft_boundary, hard_boundary, soft_roi, hard_roi, vgg_loss)
    )
    return {
        "eta": eta,
        "temperature": temperature,
        "soft_boundary": soft_boundary,
        "hard_boundary": hard_boundary,
        "soft_roi": soft_roi,
        "hard_roi": hard_roi,
        "vgg_loss": vgg_loss,
    }


def ever_melted_mask(problem, *, n_steps, chunk):
    """Compute the fixed thermal ever-melted support once."""
    n_steps = int(n_steps)
    chunk = int(chunk)
    config = problem["config"]
    temperature_at_step = problem["temperature_at_step"]
    thermal_parameters = problem["thermal_parameters"]
    initial = jnp.reshape(temperature_at_step(0, thermal_parameters), (-1,))
    initial_mask = initial >= config.material.melting_temperature

    def step(carry, step_id):
        temperature = jnp.reshape(
            temperature_at_step(step_id + 1, thermal_parameters), (-1,)
        )
        return carry | (temperature >= config.material.melting_temperature)

    return jax.jit(
        lambda mask: remat_scan(step, mask, n_steps, chunk)
    )(initial_mask)


def _threshold_crossing(x, values, threshold):
    indices = np.flatnonzero(values <= threshold)
    if indices.size == 0 or indices[0] == 0:
        raise RuntimeError(f"profile does not cross eta={threshold}")
    right = int(indices[0])
    left = right - 1
    fraction = (threshold - values[left]) / (values[right] - values[left])
    return float(x[left] + fraction * (x[right] - x[left]))


def _relax_1d_profile(*, points, step_size, dx, m_g, kappa_g):
    x = np.arange(points, dtype=np.float64) * float(dx)
    center = 0.5 * x[-1]
    initial_width = 4.0 * float(dx)
    eta1 = 1.0 / (1.0 + np.exp((x - center) / initial_width))
    eta = np.stack((eta1, 1.0 - eta1), axis=1)
    eta[0] = (1.0, 0.0)
    eta[-1] = (0.0, 1.0)
    alpha = float(kappa_g) / (float(m_g) * float(dx) ** 2)
    converged = False
    max_update = None
    iterations = 0
    for iterations in range(1, 500001):
        interior = eta[1:-1]
        sum_squares = np.sum(interior**2, axis=1, keepdims=True)
        local_gradient = (
            interior**3
            - interior
            + 4.0 * interior * (sum_squares - interior**2)
        )
        laplacian = eta[2:] - 2.0 * interior + eta[:-2]
        update = float(step_size) * (-local_gradient + alpha * laplacian)
        eta[1:-1] = interior + update
        max_update = float(np.max(np.abs(update)))
        if max_update < 1e-12:
            converged = True
            break
    if not converged:
        raise RuntimeError(
            f"1D interface relaxation did not converge: points={points}, "
            f"step_size={step_size}, max_update={max_update}"
        )
    x09 = _threshold_crossing(x, eta[:, 0], 0.9)
    x01 = _threshold_crossing(x, eta[:, 0], 0.1)
    return {
        "points": int(points),
        "step_size": float(step_size),
        "iterations": int(iterations),
        "max_update": max_update,
        "width": x01 - x09,
        "width_over_dx": (x01 - x09) / float(dx),
        "x": x,
        "eta": eta,
    }


def measure_reference_width(*, dx, m_g=M_G_REF, kappa_g=KAPPA_G_REF):
    """Measure the raw eta1 0.9--0.1 equilibrium width with convergence checks."""
    probes = [
        _relax_1d_profile(
            points=257,
            step_size=0.02,
            dx=dx,
            m_g=m_g,
            kappa_g=kappa_g,
        ),
        _relax_1d_profile(
            points=513,
            step_size=0.02,
            dx=dx,
            m_g=m_g,
            kappa_g=kappa_g,
        ),
        _relax_1d_profile(
            points=513,
            step_size=0.01,
            dx=dx,
            m_g=m_g,
            kappa_g=kappa_g,
        ),
    ]
    width_values = [row["width_over_dx"] for row in probes]
    domain_difference = abs(width_values[1] - width_values[0])
    step_difference = abs(width_values[2] - width_values[1])
    converged = domain_difference < 0.05 and step_difference < 0.05
    measured_over_dx = width_values[-1]
    used_fallback = not (4.0 <= measured_over_dx <= 8.0)
    coordinate_over_dx = 5.0 if used_fallback else measured_over_dx
    return {
        "converged": bool(converged),
        "measured_lg": measured_over_dx * float(dx),
        "measured_lg_over_dx": measured_over_dx,
        "coordinate_lg": coordinate_over_dx * float(dx),
        "coordinate_lg_over_dx": coordinate_over_dx,
        "used_fallback_5dx": bool(used_fallback),
        "coordinate_is_measured_width": bool(not used_fallback),
        "domain_difference_over_dx": domain_difference,
        "step_difference_over_dx": step_difference,
        "probes": [
            {key: value for key, value in row.items() if key not in ("x", "eta")}
            for row in probes
        ],
        "profile_x": probes[-1]["x"],
        "profile_eta": probes[-1]["eta"],
    }
