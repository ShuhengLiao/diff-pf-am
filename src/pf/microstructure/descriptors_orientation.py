"""Differentiable boundary orientation, misorientation, junction, and curvature."""

from typing import NamedTuple
import math

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.microstructure.edge_fields import EdgeFields2D, smooth_abs
from src.pf.orientations import orientations_from_euler


SOBEL_AXIS1 = jnp.asarray(
    ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0)),
    dtype=jnp.float32,
) / 8.0
SOBEL_AXIS0 = SOBEL_AXIS1.T


class VHAnisotropy(NamedTuple):
    vertical_mass: jax.Array
    horizontal_mass: jax.Array
    normalized_difference: jax.Array


class StructureTensorMoments(NamedTuple):
    c2: jax.Array
    s2: jax.Array
    weight: jax.Array
    moment_real: jax.Array
    moment_imag: jax.Array
    moment_magnitude: jax.Array


class TripleJunctionProxies(NamedTuple):
    probability_e3: jax.Array
    probability_proxy: jax.Array
    edge_degree: jax.Array
    edge_degree_proxy: jax.Array


class CurvatureStatistics(NamedTuple):
    curvature: jax.Array
    interface_weight: jax.Array
    mean_absolute_curvature: jax.Array
    histogram: jax.Array
    bin_centers: jax.Array


class MisorientationStatistics(NamedTuple):
    mean_degrees: jax.Array
    histogram: jax.Array
    bin_centers_degrees: jax.Array
    low_angle_fraction: jax.Array
    high_angle_fraction: jax.Array
    boundary_mass: jax.Array


def vh_face_anisotropy(fields: EdgeFields2D, *, epsilon=1.0e-8):
    vertical = jnp.sum(fields.edge_axis1)
    horizontal = jnp.sum(fields.edge_axis0)
    return VHAnisotropy(
        vertical_mass=vertical,
        horizontal_mass=horizontal,
        normalized_difference=(vertical - horizontal)
        / (vertical + horizontal + epsilon),
    )


def _correlate_reflect(image, kernel):
    image = jnp.asarray(image)
    kernel = jnp.asarray(kernel, dtype=image.dtype)
    radius0 = kernel.shape[0] // 2
    radius1 = kernel.shape[1] // 2
    pad = ((radius0, radius0), (radius1, radius1)) + (
        ((0, 0),) if image.ndim == 3 else ()
    )
    padded = jnp.pad(image, pad, mode="reflect")
    result = jnp.zeros_like(image)
    height, width = image.shape[:2]
    for row in range(kernel.shape[0]):
        for column in range(kernel.shape[1]):
            result = result + kernel[row, column] * padded[
                row : row + height, column : column + width, ...
            ]
    return result


def _gaussian_kernel(sigma, radius, dtype):
    if float(sigma) <= 0.0 or int(radius) < 1:
        raise ValueError("Gaussian sigma and radius must be positive")
    coordinates = jnp.arange(-int(radius), int(radius) + 1, dtype=dtype)
    axis0, axis1 = jnp.meshgrid(coordinates, coordinates, indexing="ij")
    kernel = jnp.exp(
        -(axis0 * axis0 + axis1 * axis1) / (2.0 * float(sigma) ** 2)
    )
    return kernel / jnp.sum(kernel)


def structure_tensor_moments(
    boundary,
    mask,
    spacing,
    *,
    smoothing_sigma,
    tensor_sigma,
    smoothing_radius=None,
    tensor_radius=None,
    epsilon=1.0e-8,
):
    boundary = jnp.asarray(boundary)
    mask = jnp.asarray(mask, dtype=boundary.dtype)
    if boundary.ndim != 2 or mask.shape != boundary.shape:
        raise ValueError("boundary and mask must share one two-dimensional shape")
    if len(spacing) != 2 or any(float(value) <= 0.0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    if smoothing_radius is None:
        smoothing_radius = max(1, int(math.ceil(3.0 * float(smoothing_sigma))))
    if tensor_radius is None:
        tensor_radius = max(1, int(math.ceil(3.0 * float(tensor_sigma))))
    smoothed = _correlate_reflect(
        boundary,
        _gaussian_kernel(smoothing_sigma, smoothing_radius, boundary.dtype),
    )
    gradient0 = _correlate_reflect(smoothed, SOBEL_AXIS0) / float(spacing[0])
    gradient1 = _correlate_reflect(smoothed, SOBEL_AXIS1) / float(spacing[1])
    tensor_kernel = _gaussian_kernel(tensor_sigma, tensor_radius, boundary.dtype)
    j00 = _correlate_reflect(gradient0 * gradient0, tensor_kernel)
    j11 = _correlate_reflect(gradient1 * gradient1, tensor_kernel)
    j01 = _correlate_reflect(gradient0 * gradient1, tensor_kernel)
    # The image gradient is normal to the boundary.  Negating its axial
    # second moment rotates it by 90 degrees, so the reported moment follows
    # the boundary tangent convention used by the hard PCA statistic.
    difference = j00 - j11
    discriminant = jnp.sqrt(difference * difference + 4.0 * j01 * j01 + epsilon)
    c2 = difference / discriminant
    s2 = -2.0 * j01 / discriminant
    trace = j00 + j11
    coherence = discriminant / (trace + epsilon)
    weight = mask * coherence * trace
    total = jnp.sum(weight) + epsilon
    moment_real = jnp.sum(weight * c2) / total
    moment_imag = jnp.sum(weight * s2) / total
    return StructureTensorMoments(
        c2=c2,
        s2=s2,
        weight=weight,
        moment_real=moment_real,
        moment_imag=moment_imag,
        moment_magnitude=(
            jnp.sqrt(moment_real * moment_real + moment_imag * moment_imag + epsilon)
            - jnp.sqrt(jnp.asarray(epsilon, boundary.dtype))
        ),
    )


def triple_junction_proxies(
    fields: EdgeFields2D,
    *,
    probability_scale,
    degree_threshold,
    degree_tau,
):
    if float(probability_scale) <= 0.0 or float(degree_tau) <= 0.0:
        raise ValueError("probability_scale and degree_tau must be positive")
    probabilities = fields.probabilities
    e3 = (
        1.0
        - 3.0 * jnp.sum(probabilities * probabilities, axis=-1)
        + 2.0 * jnp.sum(probabilities**3, axis=-1)
    ) / 6.0
    e3 = jnp.maximum(e3, 0.0)
    from src.pf.microstructure.descriptors_scalar import cell_boundary_likelihood

    boundary = cell_boundary_likelihood(fields)
    probability_proxy = (
        fields.cell_weight
        * boundary
        * (1.0 - jnp.exp(-float(probability_scale) * e3))
    )
    degree = (
        fields.edge_axis1[:-1]
        + fields.edge_axis1[1:]
        + fields.edge_axis0[:, :-1]
        + fields.edge_axis0[:, 1:]
    )
    degree_proxy = jax.nn.sigmoid(
        (degree - float(degree_threshold)) / float(degree_tau)
    )
    return TripleJunctionProxies(
        probability_e3=e3,
        probability_proxy=probability_proxy,
        edge_degree=degree,
        edge_degree_proxy=degree_proxy,
    )


def _central_difference(values, axis, spacing):
    pad = [(0, 0)] * values.ndim
    pad[axis] = (1, 1)
    padded = jnp.pad(values, tuple(pad), mode="reflect")
    high = [slice(None)] * values.ndim
    low = [slice(None)] * values.ndim
    high[axis] = slice(2, None)
    low[axis] = slice(None, -2)
    return (padded[tuple(high)] - padded[tuple(low)]) / (2.0 * float(spacing))


def curvature_statistics(
    fields: EdgeFields2D,
    spacing,
    *,
    bin_centers,
    bandwidth,
    gradient_epsilon=1.0e-6,
    absolute_epsilon=1.0e-6,
    smoothing_sigma=None,
    smoothing_radius=None,
    epsilon=1.0e-8,
):
    if len(spacing) != 2 or any(float(value) <= 0.0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    if float(bandwidth) <= 0.0:
        raise ValueError("bandwidth must be positive")
    probabilities = fields.probabilities
    if smoothing_sigma is not None:
        if float(smoothing_sigma) <= 0.0:
            raise ValueError("smoothing_sigma must be positive when provided")
        if smoothing_radius is None:
            smoothing_radius = max(
                1, int(math.ceil(3.0 * float(smoothing_sigma)))
            )
        probabilities = _correlate_reflect(
            probabilities,
            _gaussian_kernel(
                smoothing_sigma, smoothing_radius, probabilities.dtype
            ),
        )
    gradient0 = _central_difference(probabilities, 0, spacing[0])
    gradient1 = _central_difference(probabilities, 1, spacing[1])
    normal_denominator = jnp.sqrt(
        gradient0 * gradient0 + gradient1 * gradient1 + gradient_epsilon**2
    )
    interface_strength = normal_denominator - gradient_epsilon
    normal0 = gradient0 / normal_denominator
    normal1 = gradient1 / normal_denominator
    curvature = _central_difference(normal0, 0, spacing[0]) + _central_difference(
        normal1, 1, spacing[1]
    )
    weight = fields.cell_weight[..., None] * interface_strength
    absolute = smooth_abs(curvature, absolute_epsilon)
    total = jnp.sum(weight)
    mean_absolute = jnp.sum(weight * absolute) / (total + epsilon)
    centers = jnp.asarray(bin_centers, dtype=probabilities.dtype)
    if centers.ndim != 1 or centers.size < 1:
        raise ValueError("bin_centers must be nonempty and one-dimensional")
    kernels = jnp.exp(
        -0.5 * jnp.square((absolute[..., None] - centers) / float(bandwidth))
    )
    histogram = jnp.sum(weight[..., None] * kernels, axis=(0, 1, 2))
    histogram = histogram / (jnp.sum(histogram) + epsilon)
    return CurvatureStatistics(
        curvature=curvature,
        interface_weight=weight,
        mean_absolute_curvature=mean_absolute,
        histogram=histogram,
        bin_centers=centers,
    )


def cubic_misorientation_matrix(euler_angles, *, degrees=False):
    """Return the cubic-symmetry-reduced pair angle matrix in degrees."""
    orientations = orientations_from_euler(euler_angles, degrees=degrees)
    matrix = orientations[:, None].angle_with(orientations[None, :], degrees=True)
    matrix = onp.asarray(matrix, dtype=onp.float32)
    matrix = 0.5 * (matrix + matrix.T)
    onp.fill_diagonal(matrix, 0.0)
    return matrix


def _face_pair_statistics(probabilities_left, probabilities_right, matrix, kernel, lagb):
    count = probabilities_left.shape[-1]
    off_diagonal = 1.0 - jnp.eye(count, dtype=probabilities_left.dtype)
    pair = (
        probabilities_left[..., :, None]
        * probabilities_right[..., None, :]
        * off_diagonal
    )
    pair = pair / (jnp.sum(pair, axis=(-2, -1), keepdims=True) + 1.0e-8)
    mean = jnp.einsum("...ij,ij->...", pair, matrix)
    histogram = jnp.einsum("...ij,ijm->...m", pair, kernel)
    low = jnp.einsum("...ij,ij->...", pair, lagb)
    return mean, histogram, low


def misorientation_statistics(
    fields: EdgeFields2D,
    misorientation_matrix_degrees,
    *,
    bin_centers_degrees,
    bandwidth_degrees,
    low_angle_cutoff_degrees,
    low_angle_tau_degrees,
    epsilon=1.0e-8,
):
    if float(bandwidth_degrees) <= 0.0 or float(low_angle_tau_degrees) <= 0.0:
        raise ValueError("misorientation bandwidths must be positive")
    probabilities = fields.probabilities
    count = probabilities.shape[-1]
    matrix = jnp.asarray(misorientation_matrix_degrees, probabilities.dtype)
    if matrix.shape != (count, count):
        raise ValueError("misorientation matrix shape must match orientation count")
    centers = jnp.asarray(bin_centers_degrees, probabilities.dtype)
    kernel = jnp.exp(
        -0.5
        * jnp.square(
            (matrix[..., None] - centers) / float(bandwidth_degrees)
        )
    )
    kernel = kernel / (jnp.sum(kernel, axis=-1, keepdims=True) + epsilon)
    lagb = jax.nn.sigmoid(
        (float(low_angle_cutoff_degrees) - matrix)
        / float(low_angle_tau_degrees)
    )
    mean1, hist1, low1 = _face_pair_statistics(
        probabilities[:, :-1], probabilities[:, 1:], matrix, kernel, lagb
    )
    mean0, hist0, low0 = _face_pair_statistics(
        probabilities[:-1], probabilities[1:], matrix, kernel, lagb
    )
    weight1 = fields.edge_axis1
    weight0 = fields.edge_axis0
    total = jnp.sum(weight1) + jnp.sum(weight0)
    mean = (
        jnp.sum(weight1 * mean1) + jnp.sum(weight0 * mean0)
    ) / (total + epsilon)
    histogram = (
        jnp.sum(weight1[..., None] * hist1, axis=(0, 1))
        + jnp.sum(weight0[..., None] * hist0, axis=(0, 1))
    )
    histogram = histogram / (jnp.sum(histogram) + epsilon)
    low = (
        jnp.sum(weight1 * low1) + jnp.sum(weight0 * low0)
    ) / (total + epsilon)
    return MisorientationStatistics(
        mean_degrees=mean,
        histogram=histogram,
        bin_centers_degrees=centers,
        low_angle_fraction=low,
        high_angle_fraction=jnp.where(total > epsilon, 1.0 - low, 0.0),
        boundary_mass=total,
    )
