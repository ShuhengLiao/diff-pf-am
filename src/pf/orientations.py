"""Deterministic orientation data shared by the current phase-field workflow."""
from typing import NamedTuple

import numpy as onp
from orix import plot
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d


class OrientationBank(NamedTuple):
    euler_angles: onp.ndarray
    orientation_matrices: onp.ndarray
    crystal_001_directions: onp.ndarray
    ipf_x_colors: onp.ndarray
    ipf_y_colors: onp.ndarray
    ipf_z_colors: onp.ndarray


def _read_only(array):
    array = onp.asarray(array)
    array.setflags(write=False)
    return array


def generate_uniform_euler_angles(num_orientations=30, seed=1):
    """Generate the fixed-seed Euler angles used by the phase-field model."""
    num_orientations = int(num_orientations)
    if num_orientations <= 0:
        raise ValueError("num_orientations must be positive")
    rng = onp.random.RandomState(seed)
    z = rng.uniform(-1.0, 1.0, num_orientations)
    theta = rng.uniform(0.0, 2.0 * onp.pi, num_orientations)
    r = onp.sqrt(1.0 - z**2)
    phi1 = onp.mod(onp.arctan2(r * onp.sin(theta), r * onp.cos(theta)), 2.0 * onp.pi)
    phi = onp.arccos(z)
    phi2 = onp.mod(rng.uniform(0.0, 2.0 * onp.pi, num_orientations), 2.0 * onp.pi)
    return onp.stack((phi1, phi, phi2), axis=-1)


def orientations_from_euler(euler_angles, degrees=False):
    """Construct cubic orix orientations from an Euler-angle array."""
    euler_angles = onp.asarray(euler_angles)
    euler_degrees = euler_angles if degrees else onp.degrees(euler_angles)
    return Orientation.from_euler(euler_degrees, symmetry.Oh, degrees=True)


def crystal_001_directions_from_euler(euler_angles, degrees=False):
    """Return the three crystal <001> axes in sample coordinates."""
    matrices = onp.asarray(orientations_from_euler(euler_angles, degrees).to_matrix())
    directions = onp.swapaxes(matrices, 1, 2)
    return directions / onp.linalg.norm(directions, axis=-1, keepdims=True)


def build_orientation_bank(num_orientations, seed=1):
    """Build one deterministic orientation bank for dynamics and visualization."""
    euler_angles = generate_uniform_euler_angles(num_orientations, seed)
    orientations = orientations_from_euler(euler_angles)
    matrices = onp.asarray(orientations.to_matrix())
    directions = onp.swapaxes(matrices, 1, 2)
    directions = directions / onp.linalg.norm(directions, axis=-1, keepdims=True)

    color_keys = (
        plot.IPFColorKeyTSL(symmetry.Oh, Vector3d((1, 0, 0))),
        plot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 1, 0))),
        plot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 0, 1))),
    )
    ipf_colors = tuple(
        onp.asarray(color_key.orientation2color(orientations))
        for color_key in color_keys
    )
    return OrientationBank(
        euler_angles=_read_only(euler_angles),
        orientation_matrices=_read_only(matrices),
        crystal_001_directions=_read_only(directions),
        ipf_x_colors=_read_only(ipf_colors[0]),
        ipf_y_colors=_read_only(ipf_colors[1]),
        ipf_z_colors=_read_only(ipf_colors[2]),
    )
