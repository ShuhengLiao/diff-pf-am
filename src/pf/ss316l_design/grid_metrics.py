"""NumPy statistics for the SS316L phase-two hard-argmax atlas."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage


AXES = {"x": 2, "y": 1, "z": 0}
CHORD_EDGES_UM = np.concatenate((np.arange(0.0, 302.0, 2.0), [np.inf]))
DOMAIN_CELL_EDGES = np.concatenate(
    (np.asarray([0.5]), np.geomspace(1.5, 1.0e6, 81), [np.inf])
)
ASPECT_EDGES = np.concatenate((np.linspace(1.0, 20.0, 77), [np.inf]))
ELONGATION_EDGES = np.concatenate((np.linspace(0.0, 12.0, 97), [np.inf]))
ALIGNMENT_EDGES = np.linspace(0.0, 1.0, 51)
G_EDGES_K_PER_M = np.concatenate((np.geomspace(1.0e4, 1.0e9, 101), [np.inf]))
R_EDGES_M_PER_S = np.concatenate((np.geomspace(1.0e-5, 10.0, 121), [np.inf]))
GR_EDGES = np.concatenate((np.geomspace(1.0e5, 1.0e12, 141), [np.inf]))


def _finite(values):
    values = np.asarray(values, dtype=np.float64)
    return values[np.isfinite(values)]


def _quantiles(values, prefix):
    values = _finite(values)
    result = {f"{prefix}_count": int(values.size)}
    for name, quantile in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
        result[f"{prefix}_{name}"] = (
            float(np.quantile(values, quantile)) if values.size else math.nan
        )
    result[f"{prefix}_mean"] = float(np.mean(values)) if values.size else math.nan
    return result


def normalized_histogram(values, edges, weights=None):
    """Return a fixed-bin probability mass function with finite normalization."""
    values = np.asarray(values, dtype=np.float64)
    keep = np.isfinite(values)
    values = values[keep]
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)[keep]
    counts, _ = np.histogram(values, bins=np.asarray(edges), weights=weights)
    total = float(np.sum(counts))
    return counts.astype(np.float64) / total if total > 0.0 else counts.astype(np.float64)


def masked_run_lengths(labels, roi, axis, spacing_um):
    """Return same-ID chord lengths along one physical axis inside ``roi``."""
    labels = np.asarray(labels)
    roi = np.asarray(roi, dtype=bool)
    if labels.shape != roi.shape or labels.ndim != 3:
        raise ValueError("labels and roi must be same-shape 3-D arrays")
    moved_labels = np.moveaxis(labels, int(axis), -1).reshape(-1, labels.shape[int(axis)])
    moved_roi = np.moveaxis(roi, int(axis), -1).reshape(-1, roi.shape[int(axis)])
    runs = []
    for line_labels, line_roi in zip(moved_labels, moved_roi):
        start = None
        previous = None
        for index, valid in enumerate(line_roi):
            label = line_labels[index]
            if not valid:
                if start is not None:
                    runs.append(index - start)
                    start = None
                previous = None
            elif start is None or label != previous:
                if start is not None:
                    runs.append(index - start)
                start = index
                previous = label
            else:
                previous = label
        if start is not None:
            runs.append(line_roi.size - start)
    return np.asarray(runs, dtype=np.float64) * float(spacing_um)


def boundary_edge_statistics(labels, roi):
    """Count orientation-changing edges in each direction inside a region."""
    labels = np.asarray(labels)
    roi = np.asarray(roi, dtype=bool)
    result = {}
    for name, axis in AXES.items():
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        first = tuple(first)
        second = tuple(second)
        eligible = roi[first] & roi[second]
        count = int(np.count_nonzero(eligible))
        changed = int(np.count_nonzero(eligible & (labels[first] != labels[second])))
        result[f"boundary_{name}_eligible_edge_count"] = count
        result[f"boundary_{name}_edge_count"] = changed
        result[f"boundary_{name}_density"] = changed / count if count else math.nan
    return result


def x_boundary_profiles(labels, roi, spacing_xyz_um, bin_width_um=20.0):
    """Return per-x-bin boundary densities for all three edge directions."""
    labels = np.asarray(labels)
    roi = np.asarray(roi, dtype=bool)
    hx = float(spacing_xyz_um[0])
    domain_length = labels.shape[2] * hx
    edges = np.arange(0.0, domain_length + float(bin_width_um), float(bin_width_um))
    centers = 0.5 * (edges[:-1] + edges[1:])
    output = {"x_profile_edges_um": edges, "x_profile_centers_um": centers}
    for name, axis in AXES.items():
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        first = tuple(first)
        second = tuple(second)
        eligible = roi[first] & roi[second]
        changed = eligible & (labels[first] != labels[second])
        x_count = eligible.shape[2]
        x_um = (np.arange(x_count, dtype=np.float64) + 0.5) * hx
        if axis == 2:
            x_um += 0.5 * hx
        bin_ids = np.clip(np.digitize(x_um, edges) - 1, 0, centers.size - 1)
        eligible_per_x = np.sum(eligible, axis=(0, 1))
        changed_per_x = np.sum(changed, axis=(0, 1))
        total = np.bincount(bin_ids, weights=eligible_per_x, minlength=centers.size)
        different = np.bincount(bin_ids, weights=changed_per_x, minlength=centers.size)
        density = np.divide(
            different,
            total,
            out=np.full_like(different, np.nan, dtype=np.float64),
            where=total > 0,
        )
        output[f"boundary_{name}_profile"] = density
        output[f"boundary_{name}_profile_eligible"] = total
    return output


def domain_statistics(labels, roi, spacing_xyz_um, minimum_shape_cells=8):
    """Return 26-connected same-ID domain sizes and interior-domain shapes."""
    labels = np.asarray(labels)
    roi = np.asarray(roi, dtype=bool)
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    roi_boundary = roi & ~ndimage.binary_erosion(roi, structure=structure, border_value=0)
    spacing_zyx = np.asarray(spacing_xyz_um, dtype=np.float64)[::-1]
    voxel_volume = float(np.prod(spacing_zyx))
    cell_counts = []
    equivalent_diameters = []
    vertical_elongation = []
    aspect_ratio = []
    vertical_alignment = []
    shape_cell_counts = []
    excluded_boundary_count = 0
    for orientation in np.unique(labels[roi]):
        components, count = ndimage.label(roi & (labels == orientation), structure=structure)
        sizes = np.bincount(components.reshape(-1), minlength=count + 1)
        objects = ndimage.find_objects(components)
        for component_id, bounds in enumerate(objects, start=1):
            if bounds is None:
                continue
            cells = int(sizes[component_id])
            cell_counts.append(cells)
            equivalent_diameters.append(
                (6.0 * cells * voxel_volume / np.pi) ** (1.0 / 3.0)
            )
            local = components[bounds] == component_id
            touches_boundary = bool(np.any(roi_boundary[bounds] & local))
            if cells < int(minimum_shape_cells) or touches_boundary:
                excluded_boundary_count += int(touches_boundary)
                continue
            offsets = np.asarray([axis.start for axis in bounds], dtype=np.int64)
            coordinates = np.argwhere(local) + offsets
            physical = (coordinates + 0.5) * spacing_zyx
            centered = physical - np.mean(physical, axis=0, keepdims=True)
            covariance = centered.T @ centered / cells
            covariance += np.diag(spacing_zyx**2 / 12.0)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            longest = int(np.argmax(eigenvalues))
            positive = eigenvalues[eigenvalues > 1.0e-12]
            aspect = math.sqrt(float(eigenvalues[longest] / np.min(positive)))
            extents = (np.max(coordinates, axis=0) - np.min(coordinates, axis=0) + 1) * spacing_zyx
            horizontal = math.sqrt(float(extents[1] * extents[2]))
            vertical_elongation.append(float(extents[0] / horizontal))
            aspect_ratio.append(aspect)
            vertical_alignment.append(abs(float(eigenvectors[0, longest])))
            shape_cell_counts.append(cells)
    return {
        "domain_cell_counts": np.asarray(cell_counts, dtype=np.float64),
        "domain_equivalent_diameter_um": np.asarray(equivalent_diameters, dtype=np.float64),
        "shape_domain_cell_counts": np.asarray(shape_cell_counts, dtype=np.float64),
        "domain_vertical_elongation": np.asarray(vertical_elongation, dtype=np.float64),
        "domain_aspect_ratio": np.asarray(aspect_ratio, dtype=np.float64),
        "domain_vertical_alignment": np.asarray(vertical_alignment, dtype=np.float64),
        "domain_boundary_excluded_count": int(excluded_boundary_count),
    }


def _weighted_mean(values, weights):
    values = _finite(values)
    if values.size == 0:
        return math.nan
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights[np.isfinite(np.asarray(weights, dtype=np.float64))]
    if weights.size != values.size or np.sum(weights) <= 0.0:
        return math.nan
    return float(np.average(values, weights=weights))


def compute_region_statistics(
    labels,
    roi,
    spacing_xyz_um,
    *,
    region_name,
    bin_width_um=20.0,
):
    """Compute scalar summaries and fixed-bin distributions for one ROI."""
    labels = np.asarray(labels)
    roi = np.asarray(roi, dtype=bool)
    prefix = str(region_name)
    summary = {f"{prefix}_cell_count": int(np.count_nonzero(roi))}
    arrays = {}
    chord_means = {}
    for name, axis in AXES.items():
        # Spacing is xyz while NumPy axes are zyx.
        spacing_index = {"x": 0, "y": 1, "z": 2}[name]
        lengths = masked_run_lengths(labels, roi, axis, spacing_xyz_um[spacing_index])
        count_mean = float(np.mean(lengths)) if lengths.size else math.nan
        length_mean = _weighted_mean(lengths, lengths)
        chord_means[name] = length_mean
        summary.update(_quantiles(lengths, f"{prefix}_chord_{name}_um"))
        summary[f"{prefix}_chord_{name}_count_weighted_mean_um"] = count_mean
        summary[f"{prefix}_chord_{name}_length_weighted_mean_um"] = length_mean
        arrays[f"{prefix}_chord_{name}_edges_um"] = CHORD_EDGES_UM
        arrays[f"{prefix}_chord_{name}_count_pmf"] = normalized_histogram(lengths, CHORD_EDGES_UM)
        arrays[f"{prefix}_chord_{name}_length_pmf"] = normalized_histogram(
            lengths, CHORD_EDGES_UM, weights=lengths
        )
    horizontal = math.sqrt(chord_means["x"] * chord_means["y"])
    summary[f"{prefix}_columnarity_chord_ratio"] = (
        chord_means["z"] / horizontal if horizontal > 0.0 else math.nan
    )
    summary.update(
        {f"{prefix}_{key}": value for key, value in boundary_edge_statistics(labels, roi).items()}
    )
    profile = x_boundary_profiles(labels, roi, spacing_xyz_um, bin_width_um)
    arrays.update({f"{prefix}_{key}": value for key, value in profile.items()})
    domains = domain_statistics(labels, roi, spacing_xyz_um)
    summary[f"{prefix}_domain_count"] = int(domains["domain_cell_counts"].size)
    summary[f"{prefix}_shape_domain_count"] = int(domains["shape_domain_cell_counts"].size)
    summary[f"{prefix}_domain_boundary_excluded_count"] = int(domains["domain_boundary_excluded_count"])
    summary.update(_quantiles(domains["domain_cell_counts"], f"{prefix}_domain_cells"))
    summary.update(_quantiles(domains["domain_equivalent_diameter_um"], f"{prefix}_domain_diameter_um"))
    summary.update(_quantiles(domains["domain_vertical_elongation"], f"{prefix}_domain_vertical_elongation"))
    summary.update(_quantiles(domains["domain_aspect_ratio"], f"{prefix}_domain_aspect_ratio"))
    summary.update(_quantiles(domains["domain_vertical_alignment"], f"{prefix}_domain_vertical_alignment"))
    arrays[f"{prefix}_domain_cell_edges"] = DOMAIN_CELL_EDGES
    arrays[f"{prefix}_domain_cell_pmf"] = normalized_histogram(domains["domain_cell_counts"], DOMAIN_CELL_EDGES)
    arrays[f"{prefix}_domain_diameter_um"] = domains["domain_equivalent_diameter_um"]
    arrays[f"{prefix}_domain_vertical_elongation"] = domains["domain_vertical_elongation"]
    arrays[f"{prefix}_domain_aspect_ratio"] = domains["domain_aspect_ratio"]
    arrays[f"{prefix}_domain_vertical_alignment"] = domains["domain_vertical_alignment"]
    arrays[f"{prefix}_domain_vertical_elongation_edges"] = ELONGATION_EDGES
    arrays[f"{prefix}_domain_vertical_elongation_pmf"] = normalized_histogram(
        domains["domain_vertical_elongation"], ELONGATION_EDGES
    )
    arrays[f"{prefix}_domain_aspect_edges"] = ASPECT_EDGES
    arrays[f"{prefix}_domain_aspect_pmf"] = normalized_histogram(
        domains["domain_aspect_ratio"], ASPECT_EDGES
    )
    arrays[f"{prefix}_domain_vertical_alignment_edges"] = ALIGNMENT_EDGES
    arrays[f"{prefix}_domain_vertical_alignment_pmf"] = normalized_histogram(
        domains["domain_vertical_alignment"], ALIGNMENT_EDGES
    )
    return summary, arrays


def thermal_crossing_statistics(g, r, g_over_r, roi, region_name):
    roi = np.asarray(roi, dtype=bool)
    values = {
        "G_K_per_m": np.asarray(g)[roi],
        "R_m_per_s": np.asarray(r)[roi],
        "G_over_R_K_s_per_m2": np.asarray(g_over_r)[roi],
    }
    summary = {}
    arrays = {}
    edges = {
        "G_K_per_m": G_EDGES_K_PER_M,
        "R_m_per_s": R_EDGES_M_PER_S,
        "G_over_R_K_s_per_m2": GR_EDGES,
    }
    for name, value in values.items():
        key = f"{region_name}_{name}"
        summary.update(_quantiles(value, key))
        arrays[f"{key}_edges"] = edges[name]
        arrays[f"{key}_pmf"] = normalized_histogram(value, edges[name])
    return summary, arrays


def build_common_core(ever_liquid_masks, centroids, shape_zyx, steady_x_mm):
    masks = [np.asarray(mask, dtype=bool).reshape(shape_zyx) for mask in ever_liquid_masks]
    if not masks:
        raise ValueError("at least one ever-liquid mask is required")
    common = np.logical_and.reduce(masks)
    x = np.asarray(centroids)[:, 0].reshape(shape_zyx)
    common &= (x >= float(steady_x_mm[0])) & (x <= float(steady_x_mm[1]))
    core = ndimage.binary_erosion(
        common,
        structure=ndimage.generate_binary_structure(3, 1),
        iterations=1,
        border_value=0,
    )
    if not np.any(core):
        raise RuntimeError("the 30-case common ever-liquid core is empty after erosion")
    return core


def fixed_slice_indices(common_core, count=5):
    """Choose deterministic interior x/y indices spanning the common core."""
    common = np.asarray(common_core, dtype=bool)
    occupied_y = np.flatnonzero(np.any(common, axis=(0, 2)))
    occupied_x = np.flatnonzero(np.any(common, axis=(0, 1)))
    if occupied_y.size < count or occupied_x.size < count:
        raise RuntimeError("common core is too small for fixed XZ/YZ slices")

    def select(indices):
        positions = np.linspace(0, indices.size - 1, int(count) + 2)[1:-1]
        return indices[np.rint(positions).astype(np.int64)]

    return select(occupied_y).astype(np.int32), select(occupied_x).astype(np.int32)


def compact_argmax_slices(labels, xz_y_indices, yz_x_indices):
    labels = np.asarray(labels, dtype=np.uint8)
    xz = np.stack([labels[:, int(index), :] for index in xz_y_indices])
    yz = np.stack([labels[:, :, int(index)] for index in yz_x_indices])
    return xz.astype(np.uint8), yz.astype(np.uint8)
