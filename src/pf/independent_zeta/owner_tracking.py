"""Retrospective unique nucleus ownership for independent CET probes."""
import numpy as np
from scipy import ndimage


SIX_CONNECTED = ndimage.generate_binary_structure(3, 1)


def descendant_mask_from_summary(
    dominant,
    solid,
    dominant_eta2_control_delta,
    fired,
    stencil,
):
    """Reproduce orientation-difference descendants from reduced frame fields."""
    dominant = np.asarray(dominant, dtype=np.int16)
    solid = np.asarray(solid, dtype=bool)
    delta = np.asarray(dominant_eta2_control_delta)
    fired = np.asarray(fired, dtype=bool)
    if not (
        dominant.shape == solid.shape == delta.shape and dominant.ndim == 3
    ):
        raise ValueError("frame fields must be matching 3D arrays")
    count = int(stencil.num_sites)
    fired_indices = np.flatnonzero(fired[:count])
    orientations = np.asarray(stencil.orientations[:count], dtype=np.int16)
    targets = np.asarray(stencil.target_cell_indices[:count], dtype=np.int32)
    valid = np.asarray(stencil.target_valid[:count], dtype=bool)
    descendants = np.zeros(dominant.shape, dtype=bool)
    flat_size = dominant.size
    for orientation in np.unique(orientations[fired_indices]):
        site_indices = fired_indices[orientations[fired_indices] == orientation]
        candidate = solid & (dominant == orientation) & (delta > 0.05)
        labels, _ = ndimage.label(candidate, structure=SIX_CONNECTED)
        source_labels = []
        for site_index in site_indices:
            site_targets = targets[site_index][valid[site_index]]
            site_targets = site_targets[
                (site_targets >= 0) & (site_targets < flat_size)
            ]
            source_labels.extend(labels.reshape(-1)[site_targets].tolist())
        source_labels = np.unique(np.asarray(source_labels, dtype=np.int32))
        source_labels = source_labels[source_labels > 0]
        descendants |= np.isin(labels, source_labels)
    return descendants


def unique_nucleus_owner_map(descendants, dominant, fired, stencil):
    """Partition descendants among fired embryos with deterministic unique IDs.

    IDs are one-based stencil site indices.  Within a same-orientation connected
    descendant component, cells are assigned to the nearest written support
    source.  Ties follow the lower one-based site ID through stable source order.
    """
    descendants = np.asarray(descendants, dtype=bool)
    dominant = np.asarray(dominant, dtype=np.int16)
    fired = np.asarray(fired, dtype=bool)
    if descendants.shape != dominant.shape or descendants.ndim != 3:
        raise ValueError("descendants and dominant must be matching 3D arrays")
    count = int(stencil.num_sites)
    fired_indices = np.flatnonzero(fired[:count])
    orientations = np.asarray(stencil.orientations[:count], dtype=np.int16)
    targets = np.asarray(stencil.target_cell_indices[:count], dtype=np.int32)
    valid = np.asarray(stencil.target_valid[:count], dtype=bool)
    weights = np.asarray(stencil.kernel_weights[:count], dtype=np.float64)
    owner = np.zeros(descendants.shape, dtype=np.int32)

    for orientation in np.unique(orientations[fired_indices]):
        orientation_sites = fired_indices[
            orientations[fired_indices] == orientation
        ]
        mask = descendants & (dominant == orientation)
        components, component_count = ndimage.label(mask, structure=SIX_CONNECTED)
        source_ids = np.zeros(mask.size, dtype=np.int32)
        source_weights = np.full(mask.size, -np.inf, dtype=np.float64)
        mask_flat = mask.reshape(-1)
        for site_index in orientation_sites:
            site_id = int(site_index) + 1
            site_valid = valid[site_index]
            site_targets = targets[site_index][site_valid]
            site_weights = weights[site_index][site_valid]
            inside = mask_flat[site_targets]
            site_targets = site_targets[inside]
            site_weights = site_weights[inside]
            better = site_weights > source_weights[site_targets]
            tied_lower_id = (
                (site_weights == source_weights[site_targets])
                & (
                    (source_ids[site_targets] == 0)
                    | (site_id < source_ids[site_targets])
                )
            )
            update = better | tied_lower_id
            source_weights[site_targets[update]] = site_weights[update]
            source_ids[site_targets[update]] = site_id
        source_ids = source_ids.reshape(mask.shape)

        for component_id, component_slice in enumerate(
            ndimage.find_objects(components), start=1
        ):
            if component_slice is None or component_id > component_count:
                continue
            component = components[component_slice] == component_id
            component_sources = source_ids[component_slice] * component
            if not np.any(component_sources > 0):
                continue
            nearest_indices = ndimage.distance_transform_edt(
                component_sources == 0,
                return_distances=False,
                return_indices=True,
            )
            nearest_owner = component_sources[tuple(nearest_indices)]
            owner_view = owner[component_slice]
            owner_view[component] = nearest_owner[component]
    return owner


def owner_event_step_grid(owner, event_step):
    owner = np.asarray(owner, dtype=np.int32)
    event_step = np.asarray(event_step, dtype=np.int32).reshape(-1)
    output = np.full(owner.shape, -1, dtype=np.int32)
    positive = owner > 0
    if np.any(positive):
        indices = owner[positive] - 1
        if int(indices.max()) >= event_step.size:
            raise ValueError("owner ID exceeds event-step table")
        output[positive] = event_step[indices]
    return output
