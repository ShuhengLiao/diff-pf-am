"""Orientation-dependent gradient coefficients used by Allen-Cahn."""
import jax.numpy as np
import numpy as onp
from orix.quaternion import Orientation, symmetry


def generate_uniform_orientations(num_orientations=30):
    """Reproduce the fixed-seed orientation construction in the reference code."""
    rng = onp.random.RandomState(1)
    z = rng.uniform(-1.0, 1.0, int(num_orientations))
    theta = rng.uniform(0.0, 2.0 * onp.pi, int(num_orientations))
    r = onp.sqrt(1.0 - z**2)
    phi1 = onp.mod(onp.arctan2(r * onp.sin(theta), r * onp.cos(theta)), 2.0 * onp.pi)
    phi = onp.arccos(z)
    phi2 = onp.mod(rng.uniform(0.0, 2.0 * onp.pi, int(num_orientations)), 2.0 * onp.pi)
    return onp.stack((phi1, phi, phi2), axis=-1)


def get_001_directions(euler_angles, degrees=False):
    euler_angles = onp.asarray(euler_angles)
    euler_degrees = euler_angles if degrees else onp.degrees(euler_angles)
    orientations = Orientation.from_euler(euler_degrees, symmetry.Oh, degrees=True)
    matrices = onp.asarray(orientations.to_matrix())
    directions = onp.swapaxes(matrices, 1, 2)
    return directions / onp.linalg.norm(directions, axis=-1, keepdims=True)


def get_min_angles_to_xyz(euler_angles, degrees=False, return_by_axis=False):
    directions = get_001_directions(euler_angles, degrees=degrees)
    cosines = onp.abs(onp.einsum("nci,ai->nca", directions, onp.eye(3)))
    angles_by_axis = onp.arccos(onp.clip(cosines, 0.0, 1.0).max(axis=1))
    angles = angles_by_axis.min(axis=1)
    return (angles, angles_by_axis) if return_by_axis else angles


def anisotropy_from_angles(angles, epsilon=1.0):
    angles = np.asarray(angles)
    return 1.0 + epsilon * (np.cos(angles) ** 4 + np.sin(angles) ** 4)


def build_anisotropy_coefficients(num_orientations, epsilon=1.0, dtype=np.float32):
    euler_angles = generate_uniform_orientations(num_orientations)
    angles = get_min_angles_to_xyz(euler_angles)
    coefficients = np.sort(anisotropy_from_angles(angles, epsilon=epsilon))
    return np.asarray(coefficients, dtype=dtype)
