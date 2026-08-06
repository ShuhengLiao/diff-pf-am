"""Minimal bidirectionally coupled zeta-eta model for isolated CET probes."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.pf.anisotropy import (
    anisotropy_shape_factors,
    normalized_anisotropy_coefficients,
)
from src.pf.orientations import build_orientation_bank


class IndependentZetaParameters(NamedTuple):
    m_p: float
    kappa_p: float
    L_p: float
    gamma_p: float = 1.0


class IndependentZetaState(NamedTuple):
    eta: jax.Array
    zeta: jax.Array
    temperature_prev: jax.Array


class EtaRHSComponents(NamedTuple):
    curvature: jax.Array
    double_well: jax.Array
    grain_competition: jax.Array
    liquid_penalty: jax.Array


def algebraic_phase(temperature, center_temperature_K, beta=100.0):
    temperature = jnp.reshape(jnp.asarray(temperature), (-1,))
    center = jnp.asarray(center_temperature_K, dtype=temperature.dtype)
    return 0.5 * (
        1.0 - jnp.tanh(jnp.asarray(beta, temperature.dtype) * (temperature / center - 1.0))
    )


def _scalar_laplacian(values, grid_shape, spacing):
    nz, ny, nx = (int(value) for value in grid_shape)
    hx, hy, hz = (float(value) for value in spacing)
    field = jnp.reshape(values, (nz, ny, nx))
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
    )
    return jnp.reshape(laplacian, (-1,))


def _eta_laplacian(eta, grid_shape, spacing):
    nz, ny, nx = (int(value) for value in grid_shape)
    hx, hy, hz = (float(value) for value in spacing)
    orientations = eta.shape[1]
    field = jnp.reshape(eta, (nz, ny, nx, orientations))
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
    )
    return jnp.reshape(laplacian, eta.shape)


def isotropic_eta_rhs_components(
    eta,
    temperature,
    solid_phase,
    model_config,
    parameters,
):
    """Decompose the isotropic eta RHS before the external kinetic scale."""
    grid_shape = tuple(int(value) for value in model_config.grid_shape)
    spacing = tuple(float(value) for value in model_config.spacing)
    material = model_config.material
    temperature = jnp.reshape(temperature, (-1,))
    solid_phase = jnp.reshape(solid_phase, (-1,))
    eta_squared = eta**2
    sum_squares = jnp.sum(eta_squared, axis=1, keepdims=True)
    mobility = material.L0 * jnp.exp(
        -material.Qg
        / (
            jnp.maximum(temperature, jnp.asarray(1.0, temperature.dtype))
            * material.gas_const
        )
    )
    prefactor = mobility[:, None]
    return EtaRHSComponents(
        curvature=(
            prefactor
            * parameters.kappa_g
            * _eta_laplacian(eta, grid_shape, spacing)
        ),
        double_well=(
            -prefactor * parameters.m_g * (eta**3 - eta)
        ),
        grain_competition=(
            -prefactor
            * parameters.m_g
            * 4.0
            * eta
            * (sum_squares - eta_squared)
        ),
        liquid_penalty=(
            -prefactor
            * parameters.m_g
            * 2.0
            * (1.0 - solid_phase[:, None]) ** 2
            * eta
        ),
    )


def make_isotropic_eta_rhs(model_config):
    """Return the current isotropic eta RHS with an explicit solid phase input."""
    grid_shape = tuple(int(value) for value in model_config.grid_shape)
    spacing = tuple(float(value) for value in model_config.spacing)
    material = model_config.material

    def rhs(eta, temperature, solid_phase, parameters):
        temperature = jnp.reshape(temperature, (-1,))
        solid_phase = jnp.reshape(solid_phase, (-1,))
        eta_squared = eta**2
        sum_squares = jnp.sum(eta_squared, axis=1, keepdims=True)
        local_gradient = parameters.m_g * (
            eta**3
            - eta
            + 4.0 * eta * (sum_squares - eta_squared)
            + 2.0 * (1.0 - solid_phase[:, None]) ** 2 * eta
        )
        mobility = material.L0 * jnp.exp(
            -material.Qg
            / (
                jnp.maximum(temperature, jnp.asarray(1.0, temperature.dtype))
                * material.gas_const
            )
        )
        return mobility[:, None] * (
            parameters.kappa_g * _eta_laplacian(eta, grid_shape, spacing)
            - local_gradient
        )

    return rhs


def make_orientation_anisotropic_eta_rhs(model_config, dtype=jnp.float32):
    """Apply the existing orientation-wise gradient coefficient to eta."""
    grid_shape = tuple(int(value) for value in model_config.grid_shape)
    spacing = tuple(float(value) for value in model_config.spacing)
    material = model_config.material
    orientation_bank = build_orientation_bank(
        int(model_config.num_orientations), seed=1
    )
    shape_factors = jnp.asarray(
        anisotropy_shape_factors(orientation_bank.euler_angles), dtype=dtype
    )
    fixed = normalized_anisotropy_coefficients(
        shape_factors, model_config.anisotropy_epsilon
    ).astype(dtype)

    def rhs(eta, temperature, solid_phase, parameters):
        temperature = jnp.reshape(temperature, (-1,))
        solid_phase = jnp.reshape(solid_phase, (-1,))
        epsilon = parameters.anisotropy_epsilon
        anisotropy = (
            fixed
            if epsilon is None
            else normalized_anisotropy_coefficients(
                shape_factors, epsilon
            ).astype(eta.dtype)
        )
        eta_squared = eta**2
        sum_squares = jnp.sum(eta_squared, axis=1, keepdims=True)
        local_gradient = parameters.m_g * (
            eta**3
            - eta
            + 4.0 * eta * (sum_squares - eta_squared)
            + 2.0 * (1.0 - solid_phase[:, None]) ** 2 * eta
        )
        mobility = material.L0 * jnp.exp(
            -material.Qg
            / (
                jnp.maximum(temperature, jnp.asarray(1.0, temperature.dtype))
                * material.gas_const
            )
        )
        return mobility[:, None] * (
            parameters.kappa_g
            * _eta_laplacian(eta, grid_shape, spacing)
            * anisotropy[None, :]
            - local_gradient
        )

    return rhs


def zeta_rhs(
    zeta,
    eta,
    temperature,
    model_config,
    model_parameters,
    zeta_parameters,
    center_temperature_K,
    phase_beta=100.0,
):
    zeta = jnp.reshape(zeta, (-1,))
    phi_T = algebraic_phase(
        temperature, center_temperature_K, beta=phase_beta
    ).astype(zeta.dtype)
    eta_sum_squares = jnp.sum(eta**2, axis=1)
    derivative = (
        2.0 * zeta_parameters.m_p * (zeta - phi_T)
        - zeta_parameters.kappa_p
        * _scalar_laplacian(zeta, model_config.grid_shape, model_config.spacing)
        - 2.0
        * model_parameters.m_g
        * zeta_parameters.gamma_p
        * (1.0 - zeta)
        * eta_sum_squares
    )
    return -zeta_parameters.L_p * derivative


def make_independent_zeta_integrator(
    model_config,
    sphere_config,
    center_temperature_K,
    *,
    dynamic,
    phase_beta=100.0,
    orientation_anisotropy=False,
):
    """Integrate eta and zeta synchronously with the compact-sphere substeps."""
    eta_rhs = (
        make_orientation_anisotropic_eta_rhs(model_config)
        if orientation_anisotropy
        else make_isotropic_eta_rhs(model_config)
    )
    substeps = int(sphere_config.ac_substeps)
    dt_sub = float(model_config.dt) / substeps

    def integrate(
        eta,
        zeta,
        temperature_previous,
        temperature_next,
        model_parameters,
        zeta_parameters,
    ):
        previous = jnp.reshape(temperature_previous, (-1,)).astype(eta.dtype)
        current = jnp.reshape(temperature_next, (-1,)).astype(eta.dtype)
        dt_value = jnp.asarray(dt_sub, eta.dtype)
        kinetic_scale = jnp.asarray(model_parameters.kinetic_scale, eta.dtype)

        def one_substep(index, carry):
            eta_value, zeta_value = carry
            fraction = (jnp.asarray(index, eta.dtype) + 0.5) / substeps
            temperature = previous + fraction * (current - previous)
            phase = (
                zeta_value
                if dynamic
                else algebraic_phase(
                    temperature, center_temperature_K, beta=phase_beta
                ).astype(eta.dtype)
            )
            eta_rate = kinetic_scale * eta_rhs(
                eta_value, temperature, phase, model_parameters
            )
            if dynamic:
                zeta_rate = zeta_rhs(
                    zeta_value,
                    eta_value,
                    temperature,
                    model_config,
                    model_parameters,
                    zeta_parameters,
                    center_temperature_K,
                    phase_beta,
                )
                zeta_next = zeta_value + dt_value * zeta_rate
            else:
                zeta_next = algebraic_phase(
                    previous + (fraction + 0.5 / substeps) * (current - previous),
                    center_temperature_K,
                    beta=phase_beta,
                ).astype(eta.dtype)
            return eta_value + dt_value * eta_rate, zeta_next

        return jax.lax.fori_loop(0, substeps, one_substep, (eta, zeta))

    return integrate


def stable_lp_upper_bound(
    model_config,
    sphere_config,
    m_p,
    kappa_p,
    m_g,
    gamma_p=1.0,
    safety=0.5,
):
    """Conservative explicit-Euler bound for zeta with sum(eta_i^2) <= 1."""
    hx, hy, hz = (float(value) for value in model_config.spacing)
    spectral = (
        2.0 * float(m_p)
        + 2.0 * float(m_g) * float(gamma_p)
        + 4.0 * float(kappa_p) * (hx**-2 + hy**-2 + hz**-2)
    )
    dt_sub = float(model_config.dt) / int(sphere_config.ac_substeps)
    return float(safety) * 2.0 / (dt_sub * spectral)


def coupled_free_energy(
    zeta,
    eta,
    temperature,
    model_config,
    model_parameters,
    zeta_parameters,
    center_temperature_K,
    phase_beta=100.0,
):
    """Local coupled energy used to verify the analytical local derivatives."""
    phi_T = algebraic_phase(
        temperature, center_temperature_K, beta=phase_beta
    ).astype(eta.dtype)
    eta_squared = eta**2
    sum_squares = jnp.sum(eta_squared, axis=1)
    single = jnp.sum(eta**4 / 4.0 - eta_squared / 2.0)
    interaction = jnp.sum(sum_squares**2) - jnp.sum(eta**4)
    phase = zeta_parameters.m_p * jnp.sum(
        (1.0 - zeta) ** 2 * phi_T + zeta**2 * (1.0 - phi_T)
    )
    grain = model_parameters.m_g * (
        single
        + interaction
        + zeta_parameters.gamma_p
        * jnp.sum((1.0 - zeta) ** 2 * sum_squares)
    )
    return phase + grain
