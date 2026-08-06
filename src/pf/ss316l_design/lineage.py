"""Passive hard-forward lineage propagation for SS316L CET diagnostics."""
import jax.numpy as jnp


GRAIN_Q_MIN = 0.5


def owner_orientation_table(grain_ids, initial_orientations, stencil):
    """Build owner orientations for initial grains and Gaussian sites."""
    grains = jnp.asarray(grain_ids, dtype=jnp.int32)
    orientations = jnp.asarray(initial_orientations, dtype=jnp.int32)
    maximum_initial_owner = int(jnp.max(grains))
    site_owner_ids = (
        maximum_initial_owner
        + 1
        + jnp.arange(stencil.num_padded_sites, dtype=jnp.int32)
    )
    table = jnp.full(
        (maximum_initial_owner + 1 + stencil.num_padded_sites,),
        -1,
        dtype=jnp.int32,
    )
    table = table.at[grains].set(orientations)
    table = table.at[site_owner_ids].set(stencil.orientations)
    return table, site_owner_ids, maximum_initial_owner


def _shift_with_zero(field, axis, offset):
    padding = [(0, 0)] * field.ndim
    slices = [slice(None)] * field.ndim
    if offset < 0:
        padding[axis] = (0, 1)
        slices[axis] = slice(1, None)
    else:
        padding[axis] = (1, 0)
        slices[axis] = slice(None, -1)
    return jnp.pad(field, padding, constant_values=0)[tuple(slices)]


def propagate_lineage(
    owner,
    ambiguous,
    owner_orientation,
    dominant_orientation,
    previous_solid,
    current_solid,
    reset_owner,
    grid_shape,
):
    """Propagate unique six-neighbor owners and conservatively mark collisions."""
    shape = tuple(int(value) for value in grid_shape)
    owner_previous = jnp.reshape(owner, shape)
    ambiguous_previous = jnp.reshape(ambiguous, shape)
    dominant = jnp.reshape(dominant_orientation, shape)
    previous = jnp.reshape(previous_solid, shape)
    current = jnp.reshape(current_solid, shape)
    reset = jnp.reshape(reset_owner, shape)

    owner_previous = jnp.where(reset, 0, owner_previous)
    ambiguous_previous = jnp.where(reset, False, ambiguous_previous)
    valid_retained = (
        current
        & (owner_previous > 0)
        & (owner_orientation[owner_previous] == dominant)
    )
    retained = jnp.where(valid_retained, owner_previous, 0)
    ambiguous_next = current & ambiguous_previous

    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    candidates = []
    ambiguous_neighbors = []
    for axis in range(3):
        for offset in (-1, 1):
            neighbor_owner = _shift_with_zero(owner_previous, axis, offset)
            neighbor_solid = _shift_with_zero(previous, axis, offset)
            neighbor_ambiguous = _shift_with_zero(
                ambiguous_previous, axis, offset
            )
            neighbor_orientation = jnp.where(
                neighbor_owner > 0,
                owner_orientation[neighbor_owner],
                -1,
            )
            valid = (
                (neighbor_owner > 0)
                & neighbor_solid
                & (neighbor_orientation == dominant)
            )
            candidates.append(jnp.where(valid, neighbor_owner, sentinel))
            ambiguous_neighbors.append(neighbor_solid & neighbor_ambiguous)
    stacked = jnp.stack(candidates, axis=0)
    minimum = jnp.min(stacked, axis=0)
    maximum = jnp.max(jnp.where(stacked == sentinel, 0, stacked), axis=0)
    has_owner = minimum != sentinel
    multiple = has_owner & (minimum != maximum)
    touches_ambiguous = jnp.any(jnp.stack(ambiguous_neighbors, axis=0), axis=0)
    needs_owner = current & (retained == 0) & ~ambiguous_next
    new_ambiguous = needs_owner & (multiple | touches_ambiguous)
    assigned = needs_owner & has_owner & ~new_ambiguous
    owner_next = jnp.where(assigned, minimum, retained)
    ambiguous_next = ambiguous_next | new_ambiguous
    owner_next = jnp.where(ambiguous_next | ~current, 0, owner_next)
    return jnp.reshape(owner_next, (-1,)), jnp.reshape(ambiguous_next, (-1,))


def nucleus_owner_seed(
    event_hard,
    write_hard,
    q_after,
    stencil,
    site_owner_ids,
):
    """Return actual solid core owner IDs for non-overlapping implanted sites."""
    target = stencil.target_cell_indices
    valid = stencil.target_valid & (stencil.kernel_weights > 0.0)
    written = write_hard[target] & (q_after[target] >= GRAIN_Q_MIN)
    active = event_hard[:, None] & valid & written
    candidate = jnp.where(active, site_owner_ids[:, None], 0)
    seeded = jnp.zeros((stencil.num_cells,), dtype=jnp.int32)
    return seeded.at[jnp.ravel(target)].max(jnp.ravel(candidate))


def implanted_sites(event_hard, write_hard, stencil):
    """Mark fired sites that wrote at least one supported cell."""
    written = write_hard[stencil.target_cell_indices] & stencil.target_valid
    return event_hard & jnp.any(written, axis=1)
