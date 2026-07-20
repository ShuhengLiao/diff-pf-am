"""Host-side lineage IDs for hard nucleation diagnostics."""
import colorsys

import numpy as np
from scipy import ndimage


BACKGROUND_ID = -1
FIRST_MERGED_GROUP_ID = -2
UNTRACKED_ID = 0


def assign_seed_ids(seed_step, seed_orientation, grid_shape):
    """Assign deterministic IDs by birth step and then x-fastest linear index."""
    seed_step = np.asarray(seed_step, dtype=np.int32).reshape(-1)
    seed_orientation = np.asarray(seed_orientation, dtype=np.int32).reshape(-1)
    if seed_step.size != int(np.prod(grid_shape)):
        raise ValueError("seed_step size does not match grid_shape")
    seed_indices = np.flatnonzero(seed_step >= 0)
    order = np.lexsort((seed_indices, seed_step[seed_indices]))
    seed_indices = seed_indices[order]
    seed_ids = np.arange(1, seed_indices.size + 1, dtype=np.int32)
    id_grid = np.zeros(seed_step.size, dtype=np.int32)
    id_grid[seed_indices] = seed_ids
    z, y, x = np.unravel_index(seed_indices, grid_shape)
    table = np.column_stack(
        (
            seed_ids,
            seed_step[seed_indices],
            seed_orientation[seed_indices],
            z,
            y,
            x,
            seed_indices,
        )
    ).astype(np.int32, copy=False)
    return id_grid.reshape(grid_shape), table


def expand_nucleus_ids(seed_id_grid, seed_step, nucleus_step):
    """Map every initial cube27 nucleus cell back to its accepted seed ID."""
    seed_id_grid = np.asarray(seed_id_grid, dtype=np.int32)
    seed_step = np.asarray(seed_step, dtype=np.int32).reshape(seed_id_grid.shape)
    nucleus_step = np.asarray(nucleus_step, dtype=np.int32).reshape(
        seed_id_grid.shape
    )
    nucleus_ids = np.zeros(seed_id_grid.shape, dtype=np.int32)
    nz, ny, nx = seed_id_grid.shape
    for z, y, x in np.argwhere(seed_id_grid > 0):
        seed_id = int(seed_id_grid[z, y, x])
        birth_step = int(seed_step[z, y, x])
        for dz in (-1, 0, 1):
            zz = z + dz
            if not 0 <= zz < nz:
                continue
            for dy in (-1, 0, 1):
                yy = y + dy
                if not 0 <= yy < ny:
                    continue
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if not 0 <= xx < nx:
                        continue
                    if nucleus_step[zz, yy, xx] != birth_step:
                        continue
                    previous = int(nucleus_ids[zz, yy, xx])
                    if previous not in (0, seed_id):
                        raise ValueError("overlapping accepted nuclei have different IDs")
                    nucleus_ids[zz, yy, xx] = seed_id
    return nucleus_ids


def initialize_lineage_tracking(orientation, solid):
    """Initialize pre-existing solid as background rather than new-grain lineage."""
    orientation = np.asarray(orientation, dtype=np.int16)
    solid = np.asarray(solid, dtype=bool)
    if orientation.shape != solid.shape:
        raise ValueError("orientation and solid must have matching shapes")
    owner = np.where(solid, BACKGROUND_ID, UNTRACKED_ID).astype(np.int32)
    return {
        "owner": owner,
        "orientation": orientation.copy(),
        "solid": solid.copy(),
        "groups": {},
        "group_ids": {},
        "next_group_id": FIRST_MERGED_GROUP_ID,
    }


def _source_members(values, groups):
    members = set()
    includes_background = False
    for value in np.unique(values):
        value = int(value)
        if value > 0:
            members.add(value)
        elif value == BACKGROUND_ID:
            includes_background = True
        elif value <= FIRST_MERGED_GROUP_ID:
            group = groups[value]
            members.update(group["seed_ids"])
            includes_background |= group["includes_background"]
    return members, includes_background


def update_lineage_ids(
    state,
    orientation,
    solid,
    new_nucleus_ids,
    previous_invalid=None,
):
    """Propagate seed IDs through same-orientation connected solid components.

    A component becomes a merged group when it contains multiple seed lineages or
    one seed lineage plus surviving pre-existing material of the same orientation.
    """
    orientation = np.asarray(orientation, dtype=np.int16)
    solid = np.asarray(solid, dtype=bool)
    new_nucleus_ids = np.asarray(new_nucleus_ids, dtype=np.int32)
    if previous_invalid is None:
        previous_invalid = np.zeros(solid.shape, dtype=bool)
    previous_invalid = np.asarray(previous_invalid, dtype=bool)
    if not (
        orientation.shape == solid.shape == new_nucleus_ids.shape
        == previous_invalid.shape == state["owner"].shape
    ):
        raise ValueError("all lineage grids must have matching shapes")
    previous_owner = state["owner"]
    previous_orientation = state["orientation"]
    previous_solid = state["solid"]
    owner = np.zeros(orientation.shape, dtype=np.int32)
    structure = ndimage.generate_binary_structure(3, 1)

    for orientation_id in np.unique(orientation[solid]):
        mask = solid & (orientation == orientation_id)
        components, _ = ndimage.label(mask, structure=structure)
        for component_id, component_slice in enumerate(
            ndimage.find_objects(components), start=1
        ):
            if component_slice is None:
                continue
            component = components[component_slice] == component_id
            same_previous_orientation = (
                previous_solid[component_slice]
                & (previous_orientation[component_slice] == orientation_id)
                & (~previous_invalid[component_slice])
            )
            previous_values = previous_owner[component_slice][
                component & same_previous_orientation
            ]
            members, includes_background = _source_members(
                previous_values, state["groups"]
            )
            members.update(
                int(value)
                for value in np.unique(new_nucleus_ids[component_slice][component])
                if value > 0
            )

            if not members:
                component_owner = BACKGROUND_ID
            elif len(members) == 1 and not includes_background:
                component_owner = next(iter(members))
            else:
                key = (tuple(sorted(members)), bool(includes_background))
                component_owner = state["group_ids"].get(key)
                if component_owner is None:
                    component_owner = state["next_group_id"]
                    state["next_group_id"] -= 1
                    state["group_ids"][key] = component_owner
                    state["groups"][component_owner] = {
                        "seed_ids": list(key[0]),
                        "includes_background": key[1],
                    }
            owner_view = owner[component_slice]
            owner_view[component] = component_owner

    state["owner"] = owner
    state["orientation"] = orientation.copy()
    state["solid"] = solid.copy()
    return owner


def classify_seed_status(owner, groups, seed_table, frame_step):
    """Return per-seed status codes: 0 unborn, 1 active, 2 merged, 3 vanished."""
    owner = np.asarray(owner, dtype=np.int32)
    seed_table = np.asarray(seed_table, dtype=np.int32)
    active_ids = set(int(value) for value in np.unique(owner) if value > 0)
    active_groups = set(
        int(value)
        for value in np.unique(owner)
        if value <= FIRST_MERGED_GROUP_ID
    )
    merged_ids = set()
    for group_id in active_groups:
        merged_ids.update(groups[group_id]["seed_ids"])
    status = np.zeros(seed_table.shape[0], dtype=np.uint8)
    for row_index, row in enumerate(seed_table):
        seed_id, birth_step = int(row[0]), int(row[1])
        if birth_step > frame_step:
            status[row_index] = 0
        elif seed_id in active_ids:
            status[row_index] = 1
        elif seed_id in merged_ids:
            status[row_index] = 2
        else:
            status[row_index] = 3
    return status


def stable_seed_rgb(seed_ids):
    """Return stable visually separated uint8 RGB colors for positive seed IDs."""
    seed_ids = np.asarray(seed_ids, dtype=np.int64)
    flat = seed_ids.reshape(-1)
    rgb = np.zeros((flat.size, 3), dtype=np.uint8)
    positive = flat > 0
    if not np.any(positive):
        return rgb.reshape(seed_ids.shape + (3,))
    unique_ids = np.unique(flat[positive])
    lookup = np.zeros((int(unique_ids[-1]) + 1, 3), dtype=np.uint8)
    for seed_id in unique_ids:
        hue = (0.6180339887498949 * seed_id) % 1.0
        color = colorsys.hsv_to_rgb(hue, 0.68, 0.92)
        lookup[seed_id] = np.round(255.0 * np.asarray(color)).astype(np.uint8)
    rgb[positive] = lookup[flat[positive]]
    return rgb.reshape(seed_ids.shape + (3,))
