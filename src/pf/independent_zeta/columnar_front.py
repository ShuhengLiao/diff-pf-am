"""Morphology gates for no-nucleation columnar-front controls."""
import numpy as np
from scipy import ndimage

from src.pf.independent_zeta.operational_cet import (
    SIX_CONNECTED,
    substrate_connected_columnar_mask,
)


MIN_FRONT_ADVANCE_UM = 30.0
MIN_VOLUME_WEIGHTED_ASPECT_RATIO = 2.5
MIN_VOLUME_WEIGHTED_ALIGNMENT = 0.8
MIN_SOURCE_CONNECTED_FRACTION = 0.95
MIN_DIRECTLY_ROOTED_FRACTION = 0.5


def _neighboring_mask(mask):
    mask = np.asarray(mask, dtype=bool)
    result = np.zeros(mask.shape, dtype=bool)
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower = tuple(lower)
        upper = tuple(upper)
        result[lower] |= mask[upper]
        result[upper] |= mask[lower]
    return result


def _weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0 or np.sum(weights) <= 0.0:
        return 0.0
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))
    return float(values[order[min(index, values.size - 1)]])


def front_frame_metrics(solid, ever_liquid, spacing_zyx_um):
    solid = np.asarray(solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    spacing = tuple(float(value) for value in spacing_zyx_um)
    if solid.shape != ever_liquid.shape or solid.ndim != 3:
        raise ValueError("solid and ever-liquid fields must be matching 3D arrays")
    track_solid = solid & ever_liquid
    source_solid = solid & ~ever_liquid
    columnar = substrate_connected_columnar_mask(
        solid, ever_liquid, np.zeros(solid.shape, dtype=bool)
    )
    track_count = int(np.count_nonzero(track_solid))
    columnar_count = int(np.count_nonzero(columnar))
    if np.any(source_solid) and columnar_count:
        distance = ndimage.distance_transform_edt(
            ~source_solid, sampling=spacing
        )
        front_p95 = float(np.percentile(distance[columnar], 95.0))
        front_max = float(np.max(distance[columnar]))
    else:
        front_p95 = 0.0
        front_max = 0.0
    return {
        "track_solid_cell_count": track_count,
        "source_connected_cell_count": columnar_count,
        "source_connected_fraction": float(
            columnar_count / max(track_count, 1)
        ),
        "isolated_track_solid_fraction": float(
            (track_count - columnar_count) / max(track_count, 1)
        ),
        "front_distance_p95_um": front_p95,
        "front_distance_max_um": front_max,
    }


def columnar_morphology_metrics(
    solid,
    ever_liquid,
    dominant_orientation,
    spacing_zyx_um,
):
    solid = np.asarray(solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    dominant = np.asarray(dominant_orientation)
    spacing = np.asarray(spacing_zyx_um, dtype=float)
    if not (
        solid.shape == ever_liquid.shape == dominant.shape
        and solid.ndim == 3
        and spacing.shape == (3,)
    ):
        raise ValueError("columnar morphology fields must be matching 3D arrays")

    frame = front_frame_metrics(solid, ever_liquid, spacing)
    source_solid = solid & ~ever_liquid
    columnar = substrate_connected_columnar_mask(
        solid, ever_liquid, np.zeros(solid.shape, dtype=bool)
    )
    source_neighbor = _neighboring_mask(source_solid)
    if np.any(source_solid):
        distance = ndimage.distance_transform_edt(
            ~source_solid, sampling=tuple(spacing)
        )
    else:
        distance = np.zeros(solid.shape, dtype=float)

    component_rows = []
    rooted_cells = 0
    for orientation in np.unique(dominant[columnar]):
        mask = columnar & (dominant == orientation)
        labels, count = ndimage.label(mask, structure=SIX_CONNECTED)
        source_labels = np.unique(labels[mask & source_neighbor])
        source_labels = source_labels[source_labels > 0]
        for label in source_labels:
            component = labels == label
            coordinates = np.argwhere(component).astype(float) * spacing[None, :]
            source_coordinates = (
                np.argwhere(component & source_neighbor).astype(float)
                * spacing[None, :]
            )
            cell_count = int(coordinates.shape[0])
            rooted_cells += cell_count
            centered = coordinates - np.mean(coordinates, axis=0, keepdims=True)
            covariance = centered.T @ centered / max(cell_count, 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)[::-1]
            axes = eigenvectors[:, order]
            projections = centered @ axes
            extents = np.ptp(projections, axis=0) + float(np.min(spacing))
            aspect_ratio = float(extents[0] / max(extents[1], extents[2]))
            source_center = np.mean(source_coordinates, axis=0)
            component_center = np.mean(coordinates, axis=0)
            growth = component_center - source_center
            growth_norm = float(np.linalg.norm(growth))
            alignment = (
                float(abs(np.dot(axes[:, 0], growth / growth_norm)))
                if growth_norm > 0.0
                else 0.0
            )
            component_rows.append(
                {
                    "orientation": int(orientation),
                    "cell_count": cell_count,
                    "aspect_ratio": aspect_ratio,
                    "alignment": alignment,
                    "major_extent_um": float(extents[0]),
                    "maximum_transverse_extent_um": float(
                        max(extents[1], extents[2])
                    ),
                    "maximum_advance_um": float(np.max(distance[component])),
                }
            )

    weights = [row["cell_count"] for row in component_rows]
    aspect = _weighted_median(
        [row["aspect_ratio"] for row in component_rows], weights
    )
    alignment = _weighted_median(
        [row["alignment"] for row in component_rows], weights
    )
    rooted_fraction = float(rooted_cells / max(frame["track_solid_cell_count"], 1))
    gates = {
        "front_advance": frame["front_distance_p95_um"] >= MIN_FRONT_ADVANCE_UM,
        "aspect_ratio": aspect >= MIN_VOLUME_WEIGHTED_ASPECT_RATIO,
        "alignment": alignment >= MIN_VOLUME_WEIGHTED_ALIGNMENT,
        "source_connectivity": (
            frame["source_connected_fraction"] >= MIN_SOURCE_CONNECTED_FRACTION
        ),
        "direct_rooting": rooted_fraction >= MIN_DIRECTLY_ROOTED_FRACTION,
    }
    return {
        **frame,
        "directly_rooted_component_count": len(component_rows),
        "directly_rooted_cell_count": rooted_cells,
        "directly_rooted_fraction": rooted_fraction,
        "volume_weighted_median_aspect_ratio": aspect,
        "volume_weighted_median_alignment": alignment,
        "gates": gates,
        "pass": bool(all(gates.values())),
    }, component_rows


def owner_columnar_morphology_metrics(
    owner,
    solid,
    ever_liquid,
    spacing_zyx_um,
    *,
    minimum_component_cells=32,
    minimum_aspect_ratio=2.5,
    minimum_penetration_um=30.0,
    minimum_long_volume_fraction=0.5,
):
    """Measure unique propagated owners without scanning once per grain."""
    owner = np.asarray(owner)
    solid = np.asarray(solid, dtype=bool)
    ever_liquid = np.asarray(ever_liquid, dtype=bool)
    spacing = np.asarray(spacing_zyx_um, dtype=float)
    if not (
        owner.shape == solid.shape == ever_liquid.shape
        and owner.ndim == 3
        and spacing.shape == (3,)
    ):
        raise ValueError("owner morphology fields must be matching 3D arrays")
    track_solid = solid & ever_liquid
    connected = track_solid & (owner > 0)
    track_count = int(np.count_nonzero(track_solid))
    connected_count = int(np.count_nonzero(connected))
    depth = ndimage.distance_transform_edt(
        ever_liquid, sampling=tuple(spacing)
    )
    coordinates_index = np.argwhere(connected)
    owner_ids = owner[connected].astype(np.int64)
    order = np.argsort(owner_ids, kind="stable")
    coordinates_index = coordinates_index[order]
    owner_ids = owner_ids[order]
    unique, starts, counts = np.unique(
        owner_ids, return_index=True, return_counts=True
    )
    rows = []
    long_cells = 0
    for owner_id, start, count in zip(unique, starts, counts):
        cell_count = int(count)
        if cell_count < int(minimum_component_cells):
            continue
        indices = coordinates_index[start : start + count]
        coordinates = indices.astype(float) * spacing[None, :]
        centered = coordinates - np.mean(coordinates, axis=0)
        covariance = centered.T @ centered / max(cell_count, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        principal = int(np.argmax(eigenvalues))
        second = float(np.partition(eigenvalues, -2)[-2])
        aspect_ratio = float(
            np.sqrt(float(eigenvalues[principal]) / max(second, 1.0e-12))
        )
        major_axis = eigenvectors[:, principal]
        projection = coordinates @ major_axis
        penetration = float(np.max(depth[tuple(indices.T)]))
        long_columnar = bool(
            aspect_ratio >= float(minimum_aspect_ratio)
            and penetration >= float(minimum_penetration_um)
        )
        if long_columnar:
            long_cells += cell_count
        rows.append(
            {
                "owner_id": int(owner_id),
                "cell_count": cell_count,
                "aspect_ratio": aspect_ratio,
                "major_extent_um": float(np.ptp(projection)),
                "maximum_penetration_um": penetration,
                "long_columnar": long_columnar,
            }
        )
    weights = [row["cell_count"] for row in rows]
    median_aspect = _weighted_median(
        [row["aspect_ratio"] for row in rows], weights
    )
    summary = {
        "track_solid_cell_count": track_count,
        "fusion_connected_cell_count": connected_count,
        "fusion_connected_fraction": float(
            connected_count / max(track_count, 1)
        ),
        "maximum_front_penetration_um": (
            float(np.max(depth[connected])) if connected_count else 0.0
        ),
        "source_connected_grain_count": len(rows),
        "long_columnar_grain_count": int(
            sum(row["long_columnar"] for row in rows)
        ),
        "long_columnar_volume_fraction": float(
            long_cells / max(track_count, 1)
        ),
        "source_volume_weighted_median_aspect_ratio": median_aspect,
    }
    summary["morphological_columnar_pass"] = bool(
        summary["fusion_connected_fraction"] >= 0.95
        and summary["maximum_front_penetration_um"]
        >= float(minimum_penetration_um)
        and summary["long_columnar_grain_count"] >= 3
        and summary["long_columnar_volume_fraction"]
        >= float(minimum_long_volume_fraction)
    )
    return summary, rows, connected
