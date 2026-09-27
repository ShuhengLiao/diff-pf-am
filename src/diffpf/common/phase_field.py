"""Differentiable anisotropic Allen-Cahn update."""
import jax
import jax.numpy as np

from diffpf.common.model import GaussianModelConfig as ModelConfig, CompactSphereParameters as ModelParameters

def normalized_anisotropy_coefficients(shape_factors, epsilon):
    raw_coefficients = 1.0 + epsilon * np.asarray(shape_factors)
    return raw_coefficients / np.mean(raw_coefficients)


def make_allen_cahn_rhs(config: ModelConfig, dtype=np.float32):
    nz, ny, nx = config.grid_shape
    num_orientations = config.num_orientations
    hx, hy, hz = config.spacing
    material = config.material
    shape_factors = np.asarray(config.orientation_shape_factors, dtype=dtype)
    if shape_factors.shape != (num_orientations,):
        raise ValueError("Frozen orientation shape factors do not match the channels")
    fixed_anisotropy = normalized_anisotropy_coefficients(
        shape_factors, config.anisotropy_epsilon
    ).astype(dtype).reshape((1, 1, 1, num_orientations, 1))

    def rhs(eta, temperature, parameters: ModelParameters):
        temperature = np.reshape(temperature, (-1, 1))
        if parameters.anisotropy_epsilon is None:
            anisotropy = fixed_anisotropy
        else:
            anisotropy = normalized_anisotropy_coefficients(
                shape_factors,
                parameters.anisotropy_epsilon,
            ).astype(dtype).reshape((1, 1, 1, num_orientations, 1))
        zeta = 0.5 * (1.0 - np.tanh(1e2 * (temperature / material.melting_temperature - 1.0)))

        def local_energy(values):
            sum_squares = np.sum(values**2, axis=1)
            single = np.sum(values**4 / 4.0 - values**2 / 2.0)
            interaction = np.sum(sum_squares**2) - np.sum(values**4)
            liquid = np.sum((1.0 - zeta.reshape(-1)) ** 2 * sum_squares)
            return parameters.m_g * (single + interaction + liquid)

        local_gradient = jax.grad(local_energy)(eta)
        field = np.reshape(eta, (nz, ny, nx, num_orientations))
        minus_x = np.concatenate((field[:, :, :1], field[:, :, :-1]), axis=2)
        plus_x = np.concatenate((field[:, :, 1:], field[:, :, -1:]), axis=2)
        minus_y = np.concatenate((field[:, :1], field[:, :-1]), axis=1)
        plus_y = np.concatenate((field[:, 1:], field[:, -1:]), axis=1)
        minus_z = np.concatenate((field[:1], field[:-1]), axis=0)
        plus_z = np.concatenate((field[1:], field[-1:]), axis=0)
        laplacian = np.stack(
            (
                (plus_x - 2.0 * field + minus_x) / hx**2,
                (plus_y - 2.0 * field + minus_y) / hy**2,
                (plus_z - 2.0 * field + minus_z) / hz**2,
            ),
            axis=-1,
        )
        gradient_force = -parameters.kappa_g * anisotropy * laplacian
        gradient_force = np.sum(
            gradient_force.reshape((-1, num_orientations, 3)), axis=-1
        )
        mobility = material.L0 * np.exp(
            -material.Qg / (temperature * material.gas_const)
        )
        return -mobility * (local_gradient + gradient_force)

    return rhs


def allen_cahn_step(eta, temperature, parameters, config, rhs=None):
    rhs = make_allen_cahn_rhs(config, eta.dtype) if rhs is None else rhs
    return eta + config.dt * rhs(eta, temperature, parameters)


def initialization(orientation_indices, num_orientations, dtype=np.float32):
    return jax.nn.one_hot(
        np.asarray(orientation_indices, dtype=np.int32), num_orientations, dtype=dtype
    )
