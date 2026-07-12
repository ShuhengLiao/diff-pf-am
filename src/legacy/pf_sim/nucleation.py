"""Forward-only stochastic, finite-kernel nucleation for phase-field experiments."""
import itertools

import jax
import jax.numpy as np

BOLTZMANN = 1.380649e-23
PLANCK = 6.62607015e-34
GAS_CONST = 8.31446261815324

# Radius-one Euclidean ball on a cubic grid: center plus six face neighbours.
KERNEL_OFFSETS = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
# Two such kernels overlap exactly when their centers have Manhattan distance <= 2.
CONFLICT_OFFSETS = tuple(offset for offset in itertools.product(range(-2, 3), repeat=3)
                         if sum(abs(component) for component in offset) <= 2)


def nucleation_probability(T, nc_args):
    """Classical heterogeneous probability per cell and time step.

    ``N_atom`` is retained as the reference model's effective site prefactor. The
    reference configuration labels it as an interface quantity, while this model
    still uses the inherited ``dx**3`` factor; it is therefore not asserted to be
    a calibrated volume atom density.
    """
    T_eff = np.minimum(np.asarray(T), 2000.0)
    T_eff = np.maximum(T_eff, 1.0)
    undercooling = np.maximum(nc_args["Tl"] - T_eff, 1e-12)
    theta = (nc_args["theta"] / 180.0) * np.pi
    f_theta = 0.25 * (2.0 + np.cos(theta)) * (1.0 - np.cos(theta))**2
    d_gv = nc_args["Lm"] * undercooling / nc_args["Tl"]
    d_gv_hom = 16.0 * np.pi * nc_args["sigma_p"]**3 / (3.0 * d_gv**2)

    log_a = (
        np.log(BOLTZMANN)
        + np.log(T_eff)
        + np.log(nc_args["N_atom"])
        - np.log(PLANCK)
        - nc_args["Qd"] / (GAS_CONST * T_eff)
    )
    log_j = log_a - d_gv_hom * f_theta / (BOLTZMANN * T_eff)
    log_events = log_j + np.log(nc_args["dt"]) + 3.0 * np.log(nc_args["dx"])
    events = np.exp(np.minimum(log_events, 80.0))
    return -np.expm1(-events)


def _shift_no_wrap(values, offset, fill_value):
    """Shift a 3-D grid by ``offset`` with constant padding, never periodic wrap."""
    dz, dy, dx = offset
    nz, ny, nx = values.shape
    padded = np.pad(values, ((2, 2), (2, 2), (2, 2)), constant_values=fill_value)
    return padded[2 - dz:2 - dz + nz, 2 - dy:2 - dy + ny, 2 - dx:2 - dx + nx]


def suppress_overlapping_seeds(proposed_seed_mark, priority, grid_shape):
    """Keep one deterministic-priority seed in every radius-one-kernel conflict set."""
    proposed = np.reshape(proposed_seed_mark, grid_shape)
    priority = np.reshape(priority, grid_shape)
    linear_index = np.reshape(np.arange(proposed.size, dtype=np.int32), grid_shape)
    active_priority = np.where(proposed, priority, -np.inf)
    active_index = np.where(proposed, linear_index, -np.ones_like(linear_index))

    survives = proposed
    for offset in CONFLICT_OFFSETS:
        other_priority = _shift_no_wrap(active_priority, offset, -np.inf)
        other_index = _shift_no_wrap(active_index, offset, -1)
        wins_tie = (priority == other_priority) & (linear_index >= other_index)
        survives = survives & ((priority > other_priority) | wins_tie)
    return np.reshape(survives, (-1,))


def expand_seed_kernels(eta, seed_mark, seed_oris, melted_any, nucleus_any, grid_shape):
    """Assign non-overlapping radius-one kernels without changing unmolten material.

    ``seed_mark`` is assumed to have already passed same-step overlap suppression.
    The returned truncated mark identifies centers whose 7-cell kernel was clipped
    by the domain, an unmolten voxel, or a previously assigned nucleus.
    """
    seed_grid = np.reshape(seed_mark, grid_shape)
    ori_grid = np.reshape(seed_oris, grid_shape)
    eligible_grid = np.reshape(melted_any & (~nucleus_any), grid_shape)
    current_ori_grid = np.reshape(np.argmax(eta, axis=1), grid_shape)

    kernel_grid = np.zeros(grid_shape, dtype=bool)
    assigned_ori_grid = current_ori_grid
    kernel_size_at_seed = np.zeros(grid_shape, dtype=np.int32)
    for offset in KERNEL_OFFSETS:
        shifted_seed = _shift_no_wrap(seed_grid, offset, False)
        shifted_ori = _shift_no_wrap(ori_grid, offset, 0)
        assigned_here = shifted_seed & eligible_grid
        kernel_grid = kernel_grid | assigned_here
        assigned_ori_grid = np.where(assigned_here, shifted_ori, assigned_ori_grid)
        kernel_size_at_seed = kernel_size_at_seed + _shift_no_wrap(
            assigned_here.astype(np.int32), tuple(-component for component in offset), 0,
        )

    truncated_seed_grid = seed_grid & (kernel_size_at_seed < len(KERNEL_OFFSETS))
    kernel_mark = np.reshape(kernel_grid, (-1,))
    eta_kernel = jax.nn.one_hot(np.reshape(assigned_ori_grid, (-1,)), eta.shape[1], dtype=eta.dtype)
    eta_next = np.where(kernel_mark[:, None], eta_kernel, eta)
    return eta_next, kernel_mark, np.reshape(truncated_seed_grid, (-1,))


def apply_nucleation(
    eta,
    T_prev,
    T_crt,
    rng_key,
    melted_any,
    seed_any,
    nucleus_any,
    nc_args,
    num_oris,
    grid_shape,
):
    """Apply stochastic seed events and their non-overlapping finite kernels.

    ``seed_any`` records physical seed centers; ``nucleus_any`` records every cell
    claimed by an expanded nucleus and prevents later centers within that region.
    """
    T_prev_flat = np.reshape(T_prev, (-1,))
    T_crt_flat = np.reshape(T_crt, (-1,))
    melted_any_next = melted_any | (T_crt_flat >= nc_args["Tl"])

    undercooling = nc_args["Tl"] - T_crt_flat
    candidate_mark = (
        (T_crt_flat < T_prev_flat)
        & (undercooling > 0.0)
        & (undercooling <= nc_args["max_undercooling"])
        & melted_any_next
        & (~nucleus_any)
    )

    Pn = np.reshape(nucleation_probability(T_crt_flat, nc_args), (-1,))
    key_rand, key_priority, key_ori, rng_key_next = jax.random.split(rng_key, 4)
    random_matrix = jax.random.uniform(key_rand, T_crt_flat.shape)
    priority = jax.random.uniform(key_priority, T_crt_flat.shape)
    proposed_seed_mark = candidate_mark & (Pn > random_matrix)
    seed_mark = suppress_overlapping_seeds(proposed_seed_mark, priority, grid_shape)

    current_ori = np.argmax(eta, axis=1)
    raw_oris = jax.random.randint(key_ori, T_crt_flat.shape, 0, num_oris - 1)
    seed_oris = raw_oris + (raw_oris >= current_ori).astype(raw_oris.dtype)
    eta_next, kernel_mark, truncated_seed_mark = expand_seed_kernels(
        eta,
        seed_mark,
        seed_oris,
        melted_any_next,
        nucleus_any,
        grid_shape,
    )
    seed_any_next = seed_any | seed_mark
    nucleus_any_next = nucleus_any | kernel_mark
    return (
        eta_next,
        rng_key_next,
        seed_mark,
        kernel_mark,
        truncated_seed_mark,
        melted_any_next,
        seed_any_next,
        nucleus_any_next,
        Pn,
        candidate_mark,
    )
