"""Orientation-dependent gradient coefficients used by Allen-Cahn."""
import jax.numpy as np
import numpy as onp

from src.pf.orientations import (
    build_orientation_bank,
    crystal_001_directions_from_euler,
    generate_uniform_euler_angles,
)


def generate_uniform_orientations(num_orientations=30):
    """Reproduce the fixed-seed orientation construction in the reference code."""
    return generate_uniform_euler_angles(num_orientations, seed=1)


def get_001_directions(euler_angles, degrees=False):
    return crystal_001_directions_from_euler(euler_angles, degrees=degrees)


def get_min_angles_to_xyz(euler_angles, degrees=False, return_by_axis=False):
    directions = get_001_directions(euler_angles, degrees=degrees)
    cosines = onp.abs(onp.einsum("nci,ai->nca", directions, onp.eye(3)))
    angles_by_axis = onp.arccos(onp.clip(cosines, 0.0, 1.0).max(axis=1))
    angles = angles_by_axis.min(axis=1)
    return (angles, angles_by_axis) if return_by_axis else angles


def anisotropy_from_angles(angles, epsilon=1.0):
    angles = np.asarray(angles)
    return 1.0 + epsilon * (np.cos(angles) ** 4 + np.sin(angles) ** 4)


def anisotropy_shape_factors(euler_angles, degrees=False):
    """Compute the orientation shape factors without reordering channels."""
    angles = get_min_angles_to_xyz(euler_angles, degrees=degrees)
    angles = np.asarray(angles)
    return np.cos(angles) ** 4 + np.sin(angles) ** 4


def normalized_anisotropy_coefficients(shape_factors, epsilon=1.0):
    """Normalize raw coefficients so their orientation mean is one."""
    raw_coefficients = 1.0 + epsilon * np.asarray(shape_factors)
    return raw_coefficients / np.mean(raw_coefficients)


def build_anisotropy_coefficients(
    num_orientations, epsilon=1.0, dtype=np.float32, seed=1
):
    bank = build_orientation_bank(num_orientations, seed=seed)
    shape_factors = anisotropy_shape_factors(bank.euler_angles)
    coefficients = normalized_anisotropy_coefficients(shape_factors, epsilon)
    return np.asarray(coefficients, dtype=dtype)
