"""End-to-end SS316L process design with fixed-ROI VGG and melt-mask losses."""

from __future__ import annotations

import hashlib
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name

from src.pf.calibration import boundary
from src.pf.gaussian_nucleation.compact_sphere.solver import (
    make_compact_sphere_stepper,
)
from src.pf.ss316l_design.grid_config import TRACK_LENGTH_MM
from src.pf.ss316l_design.parameters import (
    ABSORBED_POWER_FRACTION,
    AMBIENT_TEMPERATURE_K,
    DENSITY_KG_PER_MM3,
    DT_S,
    FULL_GRID_SHAPE_ZYX,
    HEAT_AXES_MM,
    HEAT_CAPACITY_J_PER_KG_K,
    LASER_START_X_MM,
    LIQUIDUS_TEMPERATURE_K,
    NUM_ORIENTATIONS,
    THERMAL_DIFFUSIVITY_MM2_PER_S,
)
from src.pf.ss316l_design.problem import build_grid_case
from src.pf.vgg_design import config as vgg_config
from src.pf.vgg_design import vgg_bridge


TARGET_POWER_W = 250.0
TARGET_VELOCITY_MM_PER_S = 300.0
GAUSSIAN_MEAN_UNDERCOOLING_K = 48.0
GAUSSIAN_STD_UNDERCOOLING_K = 3.0
GAUSSIAN_DENSITY_M3 = 7.2e15
GAUSSIAN_REFERENCE_DENSITY_M3 = 9.6e15
GAUSSIAN_RADIUS_UM = 2.0
GAUSSIAN_BANK_SEED = 0

PLANE = "xz"
FIXED_AXIS = "y"
THERMAL_INTEGRAL_STEPS = 134
COOLING_TIME_S = 5.0e-3
TARGET_LASER_STEPS = int(
    round(TRACK_LENGTH_MM / TARGET_VELOCITY_MM_PER_S / DT_S)
)
COOLING_STEPS = int(round(COOLING_TIME_S / DT_S))
N_STEPS = TARGET_LASER_STEPS + COOLING_STEPS
REMAT_INNER_STEPS = 32
REMAT_CHUNKS_PER_BLOCK = 32
REMAT_BLOCK_STEPS = REMAT_INNER_STEPS * REMAT_CHUNKS_PER_BLOCK

MELT_MASK_TAU_K = 2.0
OVERFLOW_TEMPERATURE_SCALE_K = 10.0
OVERFLOW_WEIGHT = 10.0
BOUNDARY_BETA = 100.0
NORMALIZATION_EPSILON = 1.0e-12
SOFT_DICE_EPSILON = 1.0e-8

INITIAL_PROCESS_POINTS = (
    (160.0, 300.0),
    (190.0, 400.0),
    (460.0, 1100.0),
)


def process_from_log_parameters(log_parameters):
    """Map dimensionless log parameters to positive power and velocity."""
    values = jnp.asarray(log_parameters)
    if values.shape != (2,):
        raise ValueError("log_parameters must have shape (2,)")
    return jnp.stack(
        (
            TARGET_POWER_W * jnp.exp(values[0]),
            TARGET_VELOCITY_MM_PER_S * jnp.exp(values[1]),
        ),
    ).astype(values.dtype)


def log_parameters_from_process(power_W, velocity_mm_per_s):
    """Return the exact inverse of :func:`process_from_log_parameters`."""
    power = float(power_W)
    velocity = float(velocity_mm_per_s)
    if power <= 0.0 or velocity <= 0.0:
        raise ValueError("power and velocity must be positive")
    return jnp.log(
        jnp.asarray(
            (power / TARGET_POWER_W, velocity / TARGET_VELOCITY_MM_PER_S),
            dtype=jnp.float32,
        )
    )


def xz_center_index(shape_zyx=FULL_GRID_SHAPE_ZYX):
    """Return the fixed transverse-y center index for an XZ observation."""
    if len(shape_zyx) != 3:
        raise ValueError("shape_zyx must contain (Nz, Ny, Nx)")
    return int(shape_zyx[1]) // 2


def xz_center_slice(values, shape_zyx=FULL_GRID_SHAPE_ZYX):
    """Extract an XZ plane by fixing physical transverse y at Ny // 2."""
    nz, ny, nx = (int(value) for value in shape_zyx)
    array = jnp.asarray(values)
    trailing = array.shape[1:]
    expected_cells = nz * ny * nx
    if array.shape[0] != expected_cells:
        raise ValueError(
            f"leading cell dimension {array.shape[0]} does not match {expected_cells}"
        )
    reshaped = array.reshape((nz, ny, nx) + trailing)
    return reshaped[:, ny // 2, ...]


def artificial_boundary_indices(shape_zyx=FULL_GRID_SHAPE_ZYX):
    """Return unique lateral/bottom cells, excluding the physical top surface."""
    nz, ny, nx = (int(value) for value in shape_zyx)
    zz, yy, xx = np.indices((nz, ny, nx))
    mask = (
        (xx == 0)
        | (xx == nx - 1)
        | (yy == 0)
        | (yy == ny - 1)
        | (zz == 0)
    )
    return np.flatnonzero(mask.reshape(-1)).astype(np.int32)


def emission_schedule_from_process(
    process_inputs,
    integral_steps=THERMAL_INTEGRAL_STEPS,
    *,
    dtype=jnp.float32,
    fixed_velocity_mm_per_s=None,
):
    """Return power, emission time, and source position for one process.

    A two-value input preserves the established constant-process quadrature.
    A one-dimensional power schedule uses that same constant-velocity
    quadrature when ``fixed_velocity_mm_per_s`` is supplied.
    A ``(integral_steps, 2)`` input supplies midpoint power and velocity on a
    uniform time grid.  The variable-velocity source position is the midpoint
    cumulative integral of velocity, normalized so the scan still spans the
    fixed track length.
    """
    count = int(integral_steps)
    if count <= 0:
        raise ValueError("integral_steps must be positive")
    process = jnp.asarray(process_inputs, dtype=dtype)
    fractions = (jnp.arange(count, dtype=dtype) + 0.5) / count
    if process.shape == (2,):
        power_W = jnp.broadcast_to(process[0], (count,))
        velocity_mm_per_s = process[1]
    elif process.shape == (count,):
        if fixed_velocity_mm_per_s is None:
            raise ValueError(
                "a power schedule requires fixed_velocity_mm_per_s"
            )
        power_W = process
        velocity_mm_per_s = jnp.asarray(
            fixed_velocity_mm_per_s, dtype=dtype
        )
    else:
        power_W = None
        velocity_mm_per_s = None
    if power_W is not None:
        laser_on_time_s = TRACK_LENGTH_MM / velocity_mm_per_s
        emission_dt = laser_on_time_s / count
        emission = fractions * laser_on_time_s
        source_x = LASER_START_X_MM + fractions * TRACK_LENGTH_MM
        return power_W, emission, source_x, emission_dt
    if process.shape != (count, 2):
        raise ValueError(
            "process must have shape (2,), (integral_steps,), or "
            "(integral_steps, 2)"
        )
    power_W = process[:, 0]
    velocity = process[:, 1]
    velocity_sum = jnp.sum(velocity)
    emission_dt = TRACK_LENGTH_MM / velocity_sum
    emission = (jnp.arange(count, dtype=dtype) + 0.5) * emission_dt
    midpoint_distance = (
        jnp.cumsum(velocity) - jnp.asarray(0.5, dtype=dtype) * velocity
    ) * emission_dt
    source_x = LASER_START_X_MM + midpoint_distance
    return power_W, emission, source_x, emission_dt


def make_differentiable_temperature(
    centroids,
    integral_steps=THERMAL_INTEGRAL_STEPS,
    *,
    kernel="dense",
    shape_zyx=None,
    fixed_velocity_mm_per_s=None,
):
    """Return production Goldak temperature for scalar or scheduled controls.

    ``kernel="separable"`` is an algebraic reordering of the same fixed
    emission quadrature.  It evaluates the Cartesian x/y/z factors separately
    and contracts them with a matrix multiplication instead of materializing
    one dense ``(cells, emissions)`` exponential.
    """
    points = jnp.asarray(centroids)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("centroids must have shape (cells, 3)")
    count = int(integral_steps)
    if count <= 0:
        raise ValueError("integral_steps must be positive")
    if kernel not in ("dense", "separable"):
        raise ValueError("kernel must be 'dense' or 'separable'")
    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]
    axis_x, axis_y, axis_z = HEAT_AXES_MM
    coefficient = 2.0 / (
        DENSITY_KG_PER_MM3
        * HEAT_CAPACITY_J_PER_KG_K
        * (jnp.pi / 3.0) ** 1.5
    )

    if kernel == "separable":
        if shape_zyx is None:
            raise ValueError("shape_zyx is required for the separable kernel")
        nz, ny, nx = (int(value) for value in shape_zyx)
        if nz * ny * nx != points.shape[0]:
            raise ValueError("shape_zyx does not match the centroid count")
        structured = points.reshape((nz, ny, nx, 3))
        x_coordinates = structured[0, 0, :, 0]
        y_coordinates = structured[0, :, 0, 1]
        z_coordinates = structured[:, 0, 0, 2]

    def temperature_at_step(step, process_inputs):
        power_W, emission, source_x, emission_dt = (
            emission_schedule_from_process(
                process_inputs,
                count,
                dtype=points.dtype,
                fixed_velocity_mm_per_s=fixed_velocity_mm_per_s,
            )
        )
        time_s = jnp.asarray(step, dtype=points.dtype) * DT_S
        lag = jnp.maximum(time_s - emission, 0.0)
        active = emission <= time_s
        psi_x = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_x**2
        psi_y = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_y**2
        psi_z = 12.0 * THERMAL_DIFFUSIVITY_MM2_PER_S * lag + axis_z**2
        denominator = jnp.sqrt(psi_x * psi_y * psi_z)
        if kernel == "dense":
            exponent = -3.0 * (
                (source_x[None, :] - x) ** 2 / psi_x[None, :]
                + (0.1 - y) ** 2 / psi_y[None, :]
                + (0.1 - z) ** 2 / psi_z[None, :]
            )
            integrand = (
                ABSORBED_POWER_FRACTION
                * power_W[None, :]
                * active[None, :]
                * jnp.exp(exponent)
                / denominator[None, :]
            )
            integral = jnp.sum(integrand, axis=1)
        else:
            x_kernel = jnp.exp(
                -3.0
                * (source_x[None, :] - x_coordinates[:, None]) ** 2
                / psi_x[None, :]
            )
            y_kernel = jnp.exp(
                -3.0
                * (0.1 - y_coordinates[:, None]) ** 2
                / psi_y[None, :]
            )
            z_kernel = jnp.exp(
                -3.0
                * (0.1 - z_coordinates[:, None]) ** 2
                / psi_z[None, :]
            )
            zy_kernel = (
                z_kernel[:, None, :]
                * y_kernel[None, :, :]
                / denominator[None, None, :]
            ).reshape((nz * ny, count))
            weighted_x = (
                x_kernel
                * (
                    ABSORBED_POWER_FRACTION
                    * power_W
                    * active
                )[None, :]
            )
            integral = jnp.matmul(
                zy_kernel,
                weighted_x.T,
                precision=jax.lax.Precision.HIGHEST,
            ).reshape((-1,))
        temperature = AMBIENT_TEMPERATURE_K + coefficient * integral * emission_dt
        return jnp.minimum(temperature, 2000.0)[:, None]

    return temperature_at_step


def melt_soft_mask(maximum_temperature_xz, tau_K=MELT_MASK_TAU_K):
    """Convert peak XZ temperature to a differentiable liquidus mask."""
    tau = jnp.asarray(tau_K, dtype=jnp.asarray(maximum_temperature_xz).dtype)
    return jax.nn.sigmoid(
        (jnp.asarray(maximum_temperature_xz) - LIQUIDUS_TEMPERATURE_K) / tau
    )


def soft_dice_loss(candidate, target, epsilon=SOFT_DICE_EPSILON):
    """Squared-denominator soft Dice loss with an exact identity value of zero."""
    left = jnp.asarray(candidate)
    right = jnp.asarray(target, dtype=left.dtype)
    if left.shape != right.shape:
        raise ValueError("candidate and target masks must have the same shape")
    eps = jnp.asarray(epsilon, dtype=left.dtype)
    numerator = 2.0 * jnp.sum(left * right) + eps
    denominator = jnp.sum(left**2) + jnp.sum(right**2) + eps
    return 1.0 - numerator / denominator


def overflow_relu_loss(maximum_boundary_temperature):
    """Penalize melting on artificial lateral and bottom boundaries."""
    values = jnp.asarray(maximum_boundary_temperature)
    excess = jax.nn.relu(
        (values - LIQUIDUS_TEMPERATURE_K) / OVERFLOW_TEMPERATURE_SCALE_K
    )
    return jnp.mean(excess**2)


def roi_bounding_box(roi_mask, padding=1):
    """Return an exclusive cell-centered `(z0, z1, x0, x1)` ROI crop."""
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.ndim != 2 or not np.any(mask):
        raise ValueError("roi_mask must be a nonempty two-dimensional mask")
    rows, columns = np.nonzero(mask)
    pad = int(padding)
    if pad < 0:
        raise ValueError("padding must be nonnegative")
    return (
        max(0, int(rows.min()) - pad),
        min(mask.shape[0], int(rows.max()) + 1 + pad),
        max(0, int(columns.min()) - pad),
        min(mask.shape[1], int(columns.max()) + 1 + pad),
    )


def edge_centered_crop_slices(bounding_box):
    """Map a cell-centered bounding box to the doubled edge-centered grid."""
    z0, z1, x0, x1 = (int(value) for value in bounding_box)
    if not (0 <= z0 < z1 and 0 <= x0 < x1):
        raise ValueError("invalid bounding_box")
    return slice(2 * z0, 2 * z1 + 1), slice(2 * x0, 2 * x1 + 1)


def _orientation_probabilities(eta_xz, beta=BOUNDARY_BETA):
    values = jnp.asarray(eta_xz)
    epsilon = jnp.asarray(vgg_config.BOUNDARY_EPSILON, dtype=values.dtype)
    norms = jnp.sqrt(
        jnp.maximum(
            jnp.sum(values * values, axis=-1, keepdims=True),
            epsilon * epsilon,
        )
    )
    return jax.nn.softmax(jnp.asarray(beta, dtype=values.dtype) * values / norms, axis=-1)


def roi_soft_boundary(eta_xz, fixed_roi, bounding_box, beta=BOUNDARY_BETA):
    """Render only grain edges whose two adjacent cells lie in the fixed ROI."""
    probabilities = _orientation_probabilities(eta_xz, beta=beta)
    roi = jnp.asarray(fixed_roi, dtype=probabilities.dtype)
    if probabilities.shape[:2] != roi.shape:
        raise ValueError("fixed_roi shape does not match eta_xz")
    edge_x = 0.5 * jnp.sum(
        jnp.abs(probabilities[:, 1:, :] - probabilities[:, :-1, :]), axis=-1
    )
    edge_z = 0.5 * jnp.sum(
        jnp.abs(probabilities[1:, :, :] - probabilities[:-1, :, :]), axis=-1
    )
    edge_x *= roi[:, 1:] * roi[:, :-1]
    edge_z *= roi[1:, :] * roi[:-1, :]
    rendered = boundary.render_boundary_edges(
        edge_x,
        edge_z,
        renderer=boundary.EDGE_CENTERED_RENDERER,
    )
    z_slice, x_slice = edge_centered_crop_slices(bounding_box)
    # TODO: extend ROI-VGG objective to xy-plane information.
    return rendered[z_slice, x_slice]


def roi_eta_boundary(eta_xz, fixed_roi, bounding_box):
    """Render occupancy-weighted orientation disagreement without softmax."""
    values = jnp.asarray(eta_xz)
    epsilon = jnp.asarray(vgg_config.BOUNDARY_EPSILON, dtype=values.dtype)
    raw_norms = jnp.linalg.norm(values, axis=-1, keepdims=True)
    unit = values / jnp.maximum(raw_norms, epsilon)
    occupancy = jnp.clip(raw_norms[..., 0] / epsilon, 0.0, 1.0)
    roi = jnp.asarray(fixed_roi, dtype=values.dtype)
    if values.shape[:2] != roi.shape:
        raise ValueError("fixed_roi shape does not match eta_xz")

    edge_x = occupancy[:, 1:] * occupancy[:, :-1] * jnp.clip(
        1.0 - jnp.sum(unit[:, 1:, :] * unit[:, :-1, :], axis=-1),
        0.0,
        1.0,
    )
    edge_z = occupancy[1:, :] * occupancy[:-1, :] * jnp.clip(
        1.0 - jnp.sum(unit[1:, :, :] * unit[:-1, :, :], axis=-1),
        0.0,
        1.0,
    )
    edge_x *= roi[:, 1:] * roi[:, :-1]
    edge_z *= roi[1:, :] * roi[:-1, :]
    rendered = boundary.render_boundary_edges(
        edge_x,
        edge_z,
        renderer=boundary.EDGE_CENTERED_RENDERER,
    )
    z_slice, x_slice = edge_centered_crop_slices(bounding_box)
    return rendered[z_slice, x_slice]


def roi_eta_boundary_15um(eta_xz, fixed_roi, bounding_box):
    """Average eta-direct boundaries over a fixed 15 um center span."""
    rendered = roi_eta_boundary(eta_xz, fixed_roi, bounding_box)
    padded = jnp.pad(rendered, ((3, 3), (3, 3)), mode="edge")
    summed = jax.lax.reduce_window(
        padded,
        jnp.asarray(0.0, dtype=rendered.dtype),
        jax.lax.add,
        window_dimensions=(7, 7),
        window_strides=(1, 1),
        padding="VALID",
    )
    return summed / jnp.asarray(49.0, dtype=rendered.dtype)


def roi_hard_boundary(orientation_ids_xz, fixed_roi, bounding_box):
    """Hard argmax counterpart of :func:`roi_soft_boundary` for diagnostics."""
    ids = jnp.asarray(orientation_ids_xz)
    roi = jnp.asarray(fixed_roi, dtype=bool)
    if ids.shape != roi.shape:
        raise ValueError("fixed_roi shape does not match orientation_ids_xz")
    edge_x = ((ids[:, 1:] != ids[:, :-1]) & roi[:, 1:] & roi[:, :-1]).astype(
        jnp.float32
    )
    edge_z = ((ids[1:, :] != ids[:-1, :]) & roi[1:, :] & roi[:-1, :]).astype(
        jnp.float32
    )
    rendered = boundary.render_boundary_edges(
        edge_x,
        edge_z,
        renderer=boundary.EDGE_CENTERED_RENDERER,
    )
    z_slice, x_slice = edge_centered_crop_slices(bounding_box)
    return rendered[z_slice, x_slice]


def bank_sha256(bank):
    """Return a stable digest for the fixed common-random-number bank."""
    digest = hashlib.sha256()
    for name in (
        "site_linear_indices",
        "threshold_uniform",
        "orientations",
        "priority",
    ):
        values = np.ascontiguousarray(np.asarray(getattr(bank, name)))
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    for value in (
        bank.proposal_count,
        bank.accepted_count,
        bank.proposal_density_m3,
        bank.reference_proposal_density_m3,
        bank.effective_density_m3,
        bank.minimum_center_spacing_um,
    ):
        digest.update(repr(value).encode("ascii"))
    return digest.hexdigest()


def build_roi_vgg_problem(grid="full", *, thermal_kernel="dense"):
    """Build the fixed Phase-3 SS316L problem without changing legacy defaults."""
    case = build_grid_case(
        TARGET_POWER_W,
        TARGET_VELOCITY_MM_PER_S,
        GAUSSIAN_BANK_SEED,
        GAUSSIAN_DENSITY_M3,
        grid=grid,
        radius_um=GAUSSIAN_RADIUS_UM,
        reference_density_m3=GAUSSIAN_REFERENCE_DENSITY_M3,
    )
    varied = dict(case)
    varied["parameters"] = case["parameters"]._replace(
        mean_undercooling_K=GAUSSIAN_MEAN_UNDERCOOLING_K,
        std_undercooling_K=GAUSSIAN_STD_UNDERCOOLING_K,
    )
    shape = tuple(int(value) for value in case["config"].grid_shape)
    varied.update(
        {
            "shape_zyx": shape,
            "plane": PLANE,
            "fixed_axis": FIXED_AXIS,
            "xz_index": xz_center_index(shape),
            "n_steps": N_STEPS,
            "thermal_integral_steps": THERMAL_INTEGRAL_STEPS,
            "cooling_time_s": COOLING_TIME_S,
            "temperature_for_process": make_differentiable_temperature(
                case["centroids"],
                THERMAL_INTEGRAL_STEPS,
                kernel=thermal_kernel,
                shape_zyx=shape,
            ),
            "thermal_kernel": thermal_kernel,
            "artificial_boundary_indices": jnp.asarray(
                artificial_boundary_indices(shape)
            ),
            "bank_sha256": bank_sha256(case["bank"]),
        }
    )
    return varied


def _three_level_remat_scan(
    step,
    initial,
    n_steps=N_STEPS,
    *,
    inner_steps=REMAT_INNER_STEPS,
    chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
    prevent_cse=True,
):
    total_steps = int(n_steps)
    inner_steps = int(inner_steps)
    chunks_per_block = int(chunks_per_block)
    if inner_steps <= 0 or chunks_per_block <= 0:
        raise ValueError("rematerialization sizes must be positive")
    block_size = inner_steps * chunks_per_block
    block_steps = (total_steps // block_size) * block_size
    remaining = total_steps - block_steps
    chunk_steps = (remaining // inner_steps) * inner_steps

    def one(carry, step_id):
        return step(carry, step_id), None
    one = jax.checkpoint(one, prevent_cse=prevent_cse)

    def inner_chunk(carry, first_step):
        return jax.lax.scan(
            one,
            carry,
            first_step + jnp.arange(inner_steps, dtype=jnp.int32),
            unroll=1,
        )
    inner_chunk = jax.checkpoint(inner_chunk, prevent_cse=prevent_cse)

    def block(carry, first_step):
        return jax.lax.scan(
            inner_chunk,
            carry,
            first_step
            + jnp.arange(
                0, block_size, inner_steps, dtype=jnp.int32
            ),
        )
    block = jax.checkpoint(block, prevent_cse=prevent_cse)

    result = initial
    if block_steps:
        result, _ = jax.lax.scan(
            block,
            result,
            jnp.arange(0, block_steps, block_size, dtype=jnp.int32),
        )
    if chunk_steps:
        result, _ = jax.lax.scan(
            inner_chunk,
            result,
            jnp.arange(
                block_steps,
                block_steps + chunk_steps,
                inner_steps,
                dtype=jnp.int32,
            ),
        )
    if block_steps + chunk_steps < total_steps:
        result, _ = jax.lax.scan(
            one,
            result,
            jnp.arange(
                block_steps + chunk_steps, total_steps, dtype=jnp.int32
            ),
        )
    return result


def _two_level_remat_scan(
    step,
    initial,
    n_steps=N_STEPS,
    *,
    chunk_steps=178,
    checkpoint_step=True,
    prevent_cse=True,
    offload_outer_state=False,
):
    total_steps = int(n_steps)
    chunk_steps = int(chunk_steps)
    if chunk_steps <= 0:
        raise ValueError("chunk_steps must be positive")
    covered_steps = (total_steps // chunk_steps) * chunk_steps

    def one(carry, step_id):
        return step(carry, step_id), None

    if checkpoint_step:
        one = jax.checkpoint(one, prevent_cse=prevent_cse)

    def chunk(carry, first_step):
        if offload_outer_state:
            carry = jax.tree_util.tree_map(
                lambda value: checkpoint_name(value, "outer_state"), carry
            )
        return jax.lax.scan(
            one,
            carry,
            first_step + jnp.arange(chunk_steps, dtype=jnp.int32),
        )

    policy = None
    if offload_outer_state:
        policy = jax.checkpoint_policies.save_and_offload_only_these_names(
            names_which_can_be_saved=[],
            names_which_can_be_offloaded=["outer_state"],
            offload_src="device",
            offload_dst="pinned_host",
        )
    chunk = jax.checkpoint(
        chunk, prevent_cse=prevent_cse, policy=policy
    )
    result = initial
    if covered_steps:
        result, _ = jax.lax.scan(
            chunk,
            result,
            jnp.arange(0, covered_steps, chunk_steps, dtype=jnp.int32),
        )
    if covered_steps < total_steps:
        result, _ = jax.lax.scan(
            one,
            result,
            jnp.arange(covered_steps, total_steps, dtype=jnp.int32),
        )
    return result


def make_process_forward(
    problem,
    *,
    use_remat=True,
    n_steps=None,
    remat_levels=3,
    remat_inner_steps=REMAT_INNER_STEPS,
    remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
    remat_chunk_steps=178,
    remat_prevent_cse=True,
    remat_offload_outer_state=False,
    fused_scatter=False,
    return_lifecycle=False,
    return_full_state=False,
    initial_state=None,
    step_offset=0,
    stepper_factory=make_compact_sphere_stepper,
):
    """Return a JAX forward mapping log-process parameters to XZ observables."""
    shape = tuple(int(value) for value in problem["shape_zyx"])
    if int(prod(shape)) != int(problem["initial_eta"].shape[0]):
        raise ValueError("problem shape does not match initial_eta")
    steps = int(problem["n_steps"] if n_steps is None else n_steps)
    step_offset = int(step_offset)
    if steps <= 0:
        raise ValueError("n_steps must be positive")
    if step_offset < 0:
        raise ValueError("step_offset must be nonnegative")
    initialize, phase_step = stepper_factory(
        problem["config"],
        problem["bank"],
        problem["sphere_config"],
        fused_scatter=fused_scatter,
    )
    temperature_at_step = problem["temperature_for_process"]
    boundary_indices = problem["artificial_boundary_indices"]
    parameters = problem["parameters"]
    initial_eta = jnp.asarray(problem["initial_eta"])

    def forward(log_parameters):
        process = process_from_log_parameters(log_parameters)
        if initial_state is None:
            initial_temperature = temperature_at_step(step_offset, process)
            state = initialize(initial_eta, initial_temperature)
            initial_flat = jnp.reshape(initial_temperature, (-1,))
        else:
            state = jax.tree_util.tree_map(
                lambda value: jax.lax.stop_gradient(jnp.asarray(value)),
                initial_state,
            )
            initial_flat = jnp.reshape(state.temperature_prev, (-1,))
        carry = (
            state,
            xz_center_slice(initial_flat, shape),
            initial_flat[boundary_indices],
        )

        def one_step(value, step_id):
            state_value, maximum_xz, maximum_boundary = value
            temperature = temperature_at_step(
                step_offset + step_id + 1, process
            )
            state_next, _ = phase_step(state_value, temperature, parameters)
            flat = jnp.reshape(temperature, (-1,))
            return (
                state_next,
                jnp.maximum(maximum_xz, xz_center_slice(flat, shape)),
                jnp.maximum(maximum_boundary, flat[boundary_indices]),
            )

        if use_remat:
            if int(remat_levels) == 3:
                final_state, maximum_xz, maximum_boundary = (
                    _three_level_remat_scan(
                        one_step,
                        carry,
                        steps,
                        inner_steps=remat_inner_steps,
                        chunks_per_block=remat_chunks_per_block,
                        prevent_cse=remat_prevent_cse,
                    )
                )
            elif int(remat_levels) == 2:
                final_state, maximum_xz, maximum_boundary = (
                    _two_level_remat_scan(
                        one_step,
                        carry,
                        steps,
                        chunk_steps=remat_chunk_steps,
                        prevent_cse=remat_prevent_cse,
                        offload_outer_state=remat_offload_outer_state,
                    )
                )
            else:
                raise ValueError("remat_levels must be 2 or 3")
        else:
            (final_state, maximum_xz, maximum_boundary), _ = jax.lax.scan(
                lambda value, step_id: (one_step(value, step_id), None),
                carry,
                jnp.arange(steps, dtype=jnp.int32),
            )
        eta_xz = xz_center_slice(final_state.eta, shape)
        q_xz = jnp.sum(eta_xz**2, axis=-1)
        soft_melt = melt_soft_mask(maximum_xz)
        result = {
            "process": process,
            "eta_xz": eta_xz,
            "q_xz": q_xz,
            "orientation_ids_xz": jnp.argmax(eta_xz, axis=-1),
            "maximum_temperature_xz": maximum_xz,
            "maximum_boundary_temperature": maximum_boundary,
            "melt_mask_soft_xz": soft_melt,
            "melt_mask_hard_xz": maximum_xz >= LIQUIDUS_TEMPERATURE_K,
            "overflow_loss": overflow_relu_loss(maximum_boundary),
        }
        if return_lifecycle:
            result.update(
                {
                    "hard_armed": final_state.hard.armed,
                    "hard_fired": final_state.hard.fired,
                    "hard_captured": final_state.hard.captured,
                    "soft_armed": final_state.soft.armed,
                    "soft_activation": final_state.soft.activation,
                    "soft_captured": final_state.soft.captured,
                }
            )
        if return_full_state:
            result["eta_final"] = final_state.eta
        return result

    return forward


def frozen_normalization_scales(vgg_losses, mask_losses):
    """Compute one shared detached median scale for each primary objective."""
    vgg_values = np.asarray(vgg_losses, dtype=np.float64)
    mask_values = np.asarray(mask_losses, dtype=np.float64)
    if vgg_values.ndim != 1 or mask_values.ndim != 1:
        raise ValueError("loss collections must be one-dimensional")
    if vgg_values.size == 0 or vgg_values.shape != mask_values.shape:
        raise ValueError("loss collections must share one nonempty shape")
    if not np.all(np.isfinite(vgg_values)) or not np.all(np.isfinite(mask_values)):
        raise ValueError("normalization losses must be finite")
    return {
        "vgg": float(max(np.median(vgg_values), NORMALIZATION_EPSILON)),
        "mask": float(max(np.median(mask_values), NORMALIZATION_EPSILON)),
    }


def configure_vgg_target(
    target_boundary,
    device="cpu",
    *,
    vertical_flip=False,
    preprocessing="current",
):
    """Configure the existing fixed-target VGG bridge for one XZ section."""
    target = np.asarray(target_boundary, dtype=np.float32)
    if target.ndim != 2:
        raise ValueError("target_boundary must be two-dimensional")
    vgg_bridge.configure(
        target[None, ...],
        device=device,
        input_shape=vgg_config.VGG_INPUT_SHAPE,
        microbatch=1,
        vertical_flip=vertical_flip,
        preprocessing=preprocessing,
    )


def make_multiobjective(
    problem,
    target,
    scales,
    *,
    use_remat=True,
    n_steps=None,
    auxiliary="full",
    remat_levels=3,
    remat_inner_steps=REMAT_INNER_STEPS,
    remat_chunks_per_block=REMAT_CHUNKS_PER_BLOCK,
    remat_chunk_steps=178,
    remat_prevent_cse=True,
    remat_offload_outer_state=False,
    fused_scatter=False,
    stepper_factory=make_compact_sphere_stepper,
    vgg_backend=vgg_bridge,
):
    """Return the normalized Phase-3 loss and auditable auxiliary fields."""
    if auxiliary not in ("full", "lean"):
        raise ValueError("auxiliary must be 'full' or 'lean'")
    forward = make_process_forward(
        problem,
        use_remat=use_remat,
        n_steps=n_steps,
        remat_levels=remat_levels,
        remat_inner_steps=remat_inner_steps,
        remat_chunks_per_block=remat_chunks_per_block,
        remat_chunk_steps=remat_chunk_steps,
        remat_prevent_cse=remat_prevent_cse,
        remat_offload_outer_state=remat_offload_outer_state,
        fused_scatter=fused_scatter,
        stepper_factory=stepper_factory,
    )
    fixed_roi = jnp.asarray(target["roi_mask_xz"], dtype=jnp.float32)
    target_melt = jnp.asarray(target["melt_mask_soft_xz"], dtype=jnp.float32)
    bounding_box = tuple(int(value) for value in target["roi_bounding_box"])
    vgg_scale = jax.lax.stop_gradient(
        jnp.asarray(scales["vgg"], dtype=jnp.float32)
    )
    mask_scale = jax.lax.stop_gradient(
        jnp.asarray(scales["mask"], dtype=jnp.float32)
    )

    def objective(log_parameters):
        result = forward(log_parameters)
        rendered = roi_soft_boundary(
            result["eta_xz"], fixed_roi, bounding_box, beta=BOUNDARY_BETA
        )
        vgg_raw, (vgg_style, vgg_content) = vgg_backend.vgg_loss_with_aux(
            rendered[None, ...]
        )
        mask_raw = soft_dice_loss(result["melt_mask_soft_xz"], target_melt)
        vgg_normalized = vgg_raw / vgg_scale
        mask_normalized = mask_raw / mask_scale
        total = (
            vgg_normalized
            + mask_normalized
            + OVERFLOW_WEIGHT * result["overflow_loss"]
        )
        scalar_auxiliary = {
            "process": result["process"],
            "vgg_roi_loss_raw": vgg_raw,
            "vgg_roi_loss_normalized": vgg_normalized,
            "vgg_style_loss": vgg_style,
            "vgg_content_loss": vgg_content,
            "mask_loss_raw": mask_raw,
            "mask_loss_normalized": mask_normalized,
            "overflow_loss": result["overflow_loss"],
        }
        if auxiliary == "lean":
            return total, scalar_auxiliary
        full_auxiliary = {
            **scalar_auxiliary,
            "boundary_soft_roi": rendered,
            "melt_mask_soft_xz": result["melt_mask_soft_xz"],
            "melt_mask_hard_xz": result["melt_mask_hard_xz"],
            "orientation_ids_xz": result["orientation_ids_xz"],
            "q_xz": result["q_xz"],
            "maximum_temperature_xz": result["maximum_temperature_xz"],
        }
        return total, full_auxiliary

    return objective


def target_from_forward_result(problem, result):
    """Freeze one production forward result as the common target contract."""
    host = jax.device_get(result)
    hard_melt = np.asarray(host["melt_mask_hard_xz"], dtype=bool)
    bounding_box = roi_bounding_box(hard_melt, padding=1)
    eta_xz = np.asarray(host["eta_xz"], dtype=np.float32)
    orientation_ids = np.asarray(host["orientation_ids_xz"], dtype=np.int16)
    target = {
        "eta_xz": eta_xz,
        "q_xz": np.asarray(host["q_xz"], dtype=np.float32),
        "orientation_ids_xz": orientation_ids,
        "maximum_temperature_xz": np.asarray(
            host["maximum_temperature_xz"], dtype=np.float32
        ),
        "maximum_boundary_temperature": np.asarray(
            host["maximum_boundary_temperature"], dtype=np.float32
        ),
        "melt_mask_soft_xz": np.asarray(
            host["melt_mask_soft_xz"], dtype=np.float32
        ),
        "melt_mask_hard_xz": hard_melt,
        "roi_mask_xz": hard_melt,
        "roi_bounding_box": np.asarray(bounding_box, dtype=np.int32),
        "overflow_loss": np.asarray(host["overflow_loss"], dtype=np.float32),
    }
    target["boundary_soft_roi"] = np.asarray(
        roi_soft_boundary(
            jnp.asarray(eta_xz),
            jnp.asarray(hard_melt),
            bounding_box,
            beta=BOUNDARY_BETA,
        ),
        dtype=np.float32,
    )
    target["boundary_hard_roi"] = np.asarray(
        roi_hard_boundary(
            jnp.asarray(orientation_ids), jnp.asarray(hard_melt), bounding_box
        ),
        dtype=np.float32,
    )
    target["bank_site_linear_indices"] = np.asarray(
        problem["bank"].site_linear_indices, dtype=np.int32
    )
    target["bank_threshold_uniform"] = np.asarray(
        problem["bank"].threshold_uniform, dtype=np.float32
    )
    target["bank_orientations"] = np.asarray(
        problem["bank"].orientations, dtype=np.int32
    )
    target["bank_priority"] = np.asarray(
        problem["bank"].priority, dtype=np.float32
    )
    return target


def target_metadata(problem, target):
    """Return JSON-safe provenance for the frozen target artifacts."""
    return {
        "complete": True,
        "plane": PLANE,
        "fixed_axis": FIXED_AXIS,
        "index": int(problem["xz_index"]),
        "array_convention": "(z, y, x, orientation)",
        "grid_shape_zyx": list(problem["shape_zyx"]),
        "num_orientations": NUM_ORIENTATIONS,
        "target_power_W": TARGET_POWER_W,
        "target_velocity_mm_per_s": TARGET_VELOCITY_MM_PER_S,
        "n_steps": N_STEPS,
        "dt_s": DT_S,
        "cooling_time_s": COOLING_TIME_S,
        "thermal_integral_steps": THERMAL_INTEGRAL_STEPS,
        "thermal_kernel": problem.get("thermal_kernel", "dense"),
        "rematerialization": {
            "levels": 3,
            "inner_steps": REMAT_INNER_STEPS,
            "chunks_per_block": REMAT_CHUNKS_PER_BLOCK,
            "block_steps": REMAT_BLOCK_STEPS,
            "forward_semantics_changed": False,
        },
        "gaussian": {
            "mean_undercooling_K": GAUSSIAN_MEAN_UNDERCOOLING_K,
            "std_undercooling_K": GAUSSIAN_STD_UNDERCOOLING_K,
            "density_m3": GAUSSIAN_DENSITY_M3,
            "reference_density_m3": GAUSSIAN_REFERENCE_DENSITY_M3,
            "radius_um": GAUSSIAN_RADIUS_UM,
            "bank_seed": GAUSSIAN_BANK_SEED,
            "bank_sha256": problem["bank_sha256"],
            **problem["bank_summary"],
        },
        "roi_bounding_box_z0_z1_x0_x1": [
            int(value) for value in target["roi_bounding_box"]
        ],
        "roi_cell_count": int(np.count_nonzero(target["roi_mask_xz"])),
        "target_overflow_loss": float(target["overflow_loss"]),
        "vgg": {
            "beta": BOUNDARY_BETA,
            "input_shape": list(vgg_config.VGG_INPUT_SHAPE),
            "style_layers": list(vgg_config.STYLE_LAYERS),
            "content_layers": list(vgg_config.CONTENT_LAYERS),
            "style_weight": vgg_config.STYLE_WEIGHT,
            "content_weight": vgg_config.CONTENT_WEIGHT,
            "boundary_renderer": boundary.EDGE_CENTERED_RENDERER,
        },
        "mask": {"tau_K": MELT_MASK_TAU_K, "loss": "soft_dice"},
        "overflow": {
            "temperature_scale_K": OVERFLOW_TEMPERATURE_SCALE_K,
            "weight": OVERFLOW_WEIGHT,
            "included_faces": ["x_min", "x_max", "y_min", "y_max", "z_min"],
            "excluded_physical_surface": "z_max",
        },
    }
