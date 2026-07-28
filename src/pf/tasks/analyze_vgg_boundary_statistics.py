"""Compare experimental, best, and final hard-boundary morphology statistics."""
import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import scipy.ndimage as ndi

from src.pf.calibration import boundary as boundary_ops
from src.pf.calibration import data_alignment


matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHOD_KEYS = ("experimental", "best", "final")
METHOD_COLORS = ("black", "tab:blue", "tab:orange")
ANGLE_CENTERS_DEG = np.arange(0, 180, 30, dtype=np.int32)
ANGLE_OFFSETS_DEG = np.arange(-2, 3, dtype=np.int32)
CHORD_MAX_UM = 80
PIXEL_SIZE_UM = 1.0
ORIENTATION_BIN_WIDTH_DEG = 5
ORIENTATION_WINDOW_RADIUS = 3
WIDTH_AGI_DEPTH_FRACTIONS = (0.52, 0.59)
DEPTH_AGI_WIDTH_FRACTIONS = (0.36, 0.43)
EXPERIMENTAL_MEAN_AGI_UM = np.asarray([8.94, 9.17], dtype=np.float64)


def hard_boundary_from_ids(
    ids,
    boundary_renderer=boundary_ops.TWO_SIDED_RENDERER,
):
    """Build a hard boundary with the renderer recorded by calibration."""
    return np.asarray(
        boundary_ops.hard_boundary_from_ids(
            ids,
            boundary_renderer=boundary_renderer,
        ),
        dtype=bool,
    )


def _state_boundary_renderer(state):
    if "boundary_renderer" not in state:
        return boundary_ops.TWO_SIDED_RENDERER
    value = np.asarray(state["boundary_renderer"]).item()
    if isinstance(value, bytes):
        value = value.decode()
    renderer = str(value)
    if renderer not in boundary_ops.BOUNDARY_RENDERERS:
        raise ValueError(
            f"unknown boundary renderer {renderer!r}; expected one of "
            f"{boundary_ops.BOUNDARY_RENDERERS}"
        )
    return renderer


def _matched_boundary_renderer(best_state, final_state):
    best_renderer = _state_boundary_renderer(best_state)
    final_renderer = _state_boundary_renderer(final_state)
    if best_renderer != final_renderer:
        raise ValueError(
            "best/final boundary renderer mismatch: "
            f"{best_renderer!r} != {final_renderer!r}"
        )
    return best_renderer


def align_hard_boundary(boundary, bbox, mask_roi, flip_surface_up):
    values = np.asarray(boundary, dtype=np.float32)
    if flip_surface_up:
        values = values[::-1]
    zoom = data_alignment.SIM_TO_REAL_SIZE / values.shape[0]
    values = ndi.zoom(values, zoom, order=0, prefilter=False)
    values = values[: data_alignment.REAL_SHAPE[0], : data_alignment.REAL_SHAPE[1]]
    values = data_alignment.crop(values, bbox)
    if values.shape != mask_roi.shape:
        raise ValueError(
            f"aligned boundary shape {values.shape} != mask shape {mask_roi.shape}"
        )
    return (values > 0.5) & mask_roi


def count_true_runs(values):
    values = np.asarray(values, dtype=bool).reshape(-1)
    if not values.size:
        return 0
    return int(np.count_nonzero(values & ~np.r_[False, values[:-1]]))


def _line_extent(height, width, direction, normal, offset):
    dr, dc = direction
    nr, nc = normal
    extents = []
    if abs(dr) > 1e-12:
        for row in (0.0, float(height - 1)):
            t = (row - nr * offset) / dr
            col = nc * offset + dc * t
            if -1e-7 <= col <= width - 1 + 1e-7:
                extents.append(t)
    if abs(dc) > 1e-12:
        for col in (0.0, float(width - 1)):
            t = (col - nc * offset) / dc
            row = nr * offset + dr * t
            if -1e-7 <= row <= height - 1 + 1e-7:
                extents.append(t)
    if len(extents) < 2:
        return None
    return min(extents), max(extents)


def mask_segments_for_angle(mask, angle_deg):
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    theta = np.deg2rad(float(angle_deg) % 180.0)
    direction = np.array([np.sin(theta), np.cos(theta)], dtype=float)
    normal = np.array([-direction[1], direction[0]], dtype=float)
    corners = np.array(
        [[0, 0], [0, width - 1], [height - 1, 0], [height - 1, width - 1]],
        dtype=float,
    )
    offsets = corners @ normal
    segments = []
    for offset in np.arange(np.floor(offsets.min()) - 1, np.ceil(offsets.max()) + 2):
        extent = _line_extent(height, width, direction, normal, float(offset))
        if extent is None:
            continue
        t0, t1 = extent
        ts = np.arange(np.ceil(t0), np.floor(t1) + 1, dtype=float)
        if ts.size < 2:
            continue
        coords = normal[None, :] * float(offset) + ts[:, None] * direction[None, :]
        rows = np.clip(np.rint(coords[:, 0]).astype(int), 0, height - 1)
        cols = np.clip(np.rint(coords[:, 1]).astype(int), 0, width - 1)
        keep_unique = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
        rows = rows[keep_unique]
        cols = cols[keep_unique]
        in_mask = mask[rows, cols]
        start = None
        for index, value in enumerate(np.r_[in_mask, False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                if index - start >= 2:
                    segments.append((rows[start:index], cols[start:index]))
                start = None
    return segments


def chord_lengths_for_angle(boundary, mask, angle_deg, pixel_size_um=PIXEL_SIZE_UM):
    boundary = np.asarray(boundary, dtype=bool)
    lengths = []
    for rows, cols in mask_segments_for_angle(mask, angle_deg):
        samples = boundary[rows, cols]
        padded = np.r_[False, samples, False]
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        stops = np.flatnonzero(padded[:-1] & ~padded[1:])
        centers = 0.5 * (starts + stops - 1.0)
        cuts = np.r_[-0.5, centers, samples.size - 0.5]
        segment_lengths = np.diff(cuts) * pixel_size_um
        lengths.extend(segment_lengths[segment_lengths > 0.0].tolist())
    return np.asarray(lengths, dtype=np.float64)


def chord_pdf(lengths, max_um=CHORD_MAX_UM):
    lengths = np.asarray(lengths, dtype=np.float64)
    if not lengths.size:
        return np.zeros(max_um, dtype=np.float64)
    bins = np.clip(np.ceil(lengths).astype(np.int64), 1, max_um)
    counts = np.bincount(bins, minlength=max_um + 1)[1 : max_um + 1]
    return counts / counts.sum()


def directional_cld(boundary, mask):
    grouped = []
    for center in ANGLE_CENTERS_DEG:
        angle_pdfs = []
        for offset in ANGLE_OFFSETS_DEG:
            lengths = chord_lengths_for_angle(
                boundary,
                mask,
                int((center + offset) % 180),
            )
            pdf = chord_pdf(lengths)
            if pdf.sum() > 0.0:
                angle_pdfs.append(pdf)
        if angle_pdfs:
            group = np.mean(np.stack(angle_pdfs), axis=0)
            group /= group.sum()
        else:
            group = np.zeros(CHORD_MAX_UM, dtype=np.float64)
        grouped.append(group)
    pdf = np.stack(grouped)
    return pdf, np.cumsum(pdf, axis=-1)


def _line_agi(boundary, mask, indices, axis, pixel_size_um):
    values = []
    for index in indices:
        line_mask = mask[index] if axis == 1 else mask[:, index]
        valid_length = int(np.count_nonzero(line_mask))
        if valid_length < 2:
            continue
        line_boundary = boundary[index] if axis == 1 else boundary[:, index]
        intercepts = count_true_runs(line_boundary & line_mask)
        values.append(valid_length * pixel_size_um / max(intercepts, 1))
    return float(np.mean(values)) if values else 0.0


def spatial_agi_profile(
    boundary,
    mask,
    measurement_axis,
    window_lines=5,
    pixel_size_um=PIXEL_SIZE_UM,
):
    """Return a pooled mean-intercept profile along the orthogonal position axis.

    ``measurement_axis="x"`` measures horizontal intercepts and returns one value
    for each valid mask row. ``measurement_axis="y"`` measures vertical
    intercepts and returns one value for each valid mask column. Each value pools
    the valid length and boundary-run count over an odd, centered line window.
    """
    boundary = np.asarray(boundary, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if boundary.ndim != 2 or mask.ndim != 2:
        raise ValueError("boundary and mask must both be two-dimensional")
    if boundary.shape != mask.shape:
        raise ValueError(
            f"boundary shape {boundary.shape} != mask shape {mask.shape}"
        )
    if measurement_axis not in ("x", "y"):
        raise ValueError("measurement_axis must be 'x' or 'y'")
    if (
        not isinstance(window_lines, (int, np.integer))
        or window_lines <= 0
        or window_lines % 2 == 0
    ):
        raise ValueError("window_lines must be a positive odd integer")
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")

    horizontal = measurement_axis == "x"
    position_count = boundary.shape[0] if horizontal else boundary.shape[1]
    line_valid_pixels = mask.sum(axis=1 if horizontal else 0)
    indices = np.flatnonzero(line_valid_pixels >= 2)
    half_window = window_lines // 2
    agi_um = np.full(indices.size, np.nan, dtype=np.float64)
    valid_lengths_um = np.zeros(indices.size, dtype=np.float64)
    intercept_counts = np.zeros(indices.size, dtype=np.int64)

    for output_index, center in enumerate(indices):
        start = max(0, int(center) - half_window)
        stop = min(position_count, int(center) + half_window + 1)
        for line_index in range(start, stop):
            line_mask = mask[line_index] if horizontal else mask[:, line_index]
            valid_pixels = int(np.count_nonzero(line_mask))
            if valid_pixels < 2:
                continue
            line_boundary = (
                boundary[line_index] if horizontal else boundary[:, line_index]
            )
            valid_lengths_um[output_index] += valid_pixels * pixel_size_um
            intercept_counts[output_index] += count_true_runs(
                line_boundary & line_mask
            )
        if intercept_counts[output_index] > 0:
            agi_um[output_index] = (
                valid_lengths_um[output_index]
                / intercept_counts[output_index]
            )

    return {
        "indices": indices.astype(np.int64, copy=False),
        "agi_um": agi_um,
        "valid_lengths_um": valid_lengths_um,
        "intercept_counts": intercept_counts,
    }


def band_agi(boundary, mask, pixel_size_um=PIXEL_SIZE_UM):
    boundary = np.asarray(boundary, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if not rows.size or not cols.size:
        return np.zeros(2, dtype=np.float64)
    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())
    surface = row_min if mask[row_min].sum() >= mask[row_max].sum() else row_max
    row_sign = 1 if surface == row_min else -1
    row_band = sorted(
        int(round(surface + row_sign * fraction * (row_max - row_min)))
        for fraction in WIDTH_AGI_DEPTH_FRACTIONS
    )
    col_band = [
        int(round(col_min + fraction * (col_max - col_min)))
        for fraction in DEPTH_AGI_WIDTH_FRACTIONS
    ]
    width_agi = _line_agi(
        boundary,
        mask,
        range(row_band[0], row_band[1] + 1),
        axis=1,
        pixel_size_um=pixel_size_um,
    )
    depth_agi = _line_agi(
        boundary,
        mask,
        range(col_band[0], col_band[1] + 1),
        axis=0,
        pixel_size_um=pixel_size_um,
    )
    return np.asarray([width_agi, depth_agi], dtype=np.float64)


def thin_boundary(boundary):
    """Return a one-pixel Zhang-Suen skeleton without an extra dependency."""
    image = np.pad(np.asarray(boundary, dtype=np.uint8), 1, mode="edge")
    changed = True
    while changed:
        changed = False
        for first_step in (True, False):
            center = image[1:-1, 1:-1]
            p2 = image[:-2, 1:-1]
            p3 = image[:-2, 2:]
            p4 = image[1:-1, 2:]
            p5 = image[2:, 2:]
            p6 = image[2:, 1:-1]
            p7 = image[2:, :-2]
            p8 = image[1:-1, :-2]
            p9 = image[:-2, :-2]
            neighbors = (p2, p3, p4, p5, p6, p7, p8, p9)
            neighbor_count = sum(neighbors)
            transitions = sum(
                ((left == 0) & (right == 1)).astype(np.uint8)
                for left, right in zip(neighbors, (*neighbors[1:], neighbors[0]))
            )
            if first_step:
                preserve_a = p2 * p4 * p6 == 0
                preserve_b = p4 * p6 * p8 == 0
            else:
                preserve_a = p2 * p4 * p8 == 0
                preserve_b = p2 * p6 * p8 == 0
            remove = (
                (center == 1)
                & (neighbor_count >= 2)
                & (neighbor_count <= 6)
                & (transitions == 1)
                & preserve_a
                & preserve_b
            )
            if np.any(remove):
                center[remove] = 0
                changed = True
    return image[1:-1, 1:-1].astype(bool)


def global_boundary_intercept_density(
    boundary,
    mask,
    pixel_size_um=PIXEL_SIZE_UM,
):
    boundary = thin_boundary(np.asarray(boundary, dtype=bool) & mask)
    mask = np.asarray(mask, dtype=bool)
    intercepts = 0
    sampled_pixels = 0
    for row in range(mask.shape[0]):
        line_mask = mask[row]
        sampled_pixels += int(line_mask.sum())
        intercepts += count_true_runs(boundary[row] & line_mask)
    for col in range(mask.shape[1]):
        line_mask = mask[:, col]
        sampled_pixels += int(line_mask.sum())
        intercepts += count_true_runs(boundary[:, col] & line_mask)
    sampled_length = sampled_pixels * pixel_size_um
    return float(intercepts / sampled_length) if sampled_length > 0.0 else 0.0


def boundary_orientation_pdf(
    boundary,
    mask,
    bin_width_deg=ORIENTATION_BIN_WIDTH_DEG,
    window_radius=ORIENTATION_WINDOW_RADIUS,
):
    """Estimate the axial local-tangent distribution of a binary boundary."""
    skeleton = thin_boundary(np.asarray(boundary, dtype=bool) & mask)
    height, width = skeleton.shape
    angles = []
    weights = []
    for row, col in np.argwhere(skeleton):
        row0 = max(0, row - window_radius)
        row1 = min(height, row + window_radius + 1)
        col0 = max(0, col - window_radius)
        col1 = min(width, col + window_radius + 1)
        local = np.argwhere(skeleton[row0:row1, col0:col1]).astype(float)
        if local.shape[0] < 3:
            continue
        local[:, 0] += row0
        local[:, 1] += col0
        centered = local - local.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered / local.shape[0]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[-1] <= 0.0 or eigenvalues[-1] < 2.0 * eigenvalues[0]:
            continue
        tangent = eigenvectors[:, -1]
        angle = float(np.rad2deg(np.arctan2(tangent[0], tangent[1])) % 180.0)
        theta = np.deg2rad(angle)
        arc_length_weight = 1.0 / max(abs(np.sin(theta)), abs(np.cos(theta)))
        angles.append(angle)
        weights.append(arc_length_weight)

    edges = np.arange(0.0, 180.0 + bin_width_deg, bin_width_deg)
    if not angles:
        return edges[:-1] + 0.5 * bin_width_deg, np.zeros(edges.size - 1)
    counts, _ = np.histogram(angles, bins=edges, weights=weights)
    pdf = counts.astype(np.float64)
    pdf /= pdf.sum()
    return edges[:-1] + 0.5 * bin_width_deg, pdf


def _orientation_summary(bin_centers_deg, pdf):
    if pdf.sum() <= 0.0:
        return {
            "peak_orientation_deg": 0.0,
            "principal_orientation_deg": 0.0,
            "axial_resultant": 0.0,
        }
    doubled_angles = np.deg2rad(2.0 * bin_centers_deg)
    moment = np.sum(pdf * np.exp(1j * doubled_angles))
    return {
        "peak_orientation_deg": float(bin_centers_deg[np.argmax(pdf)]),
        "principal_orientation_deg": float(
            (0.5 * np.rad2deg(np.angle(moment))) % 180.0
        ),
        "axial_resultant": float(abs(moment)),
    }


def _mean_softmax_agi_from_diagnostics(diagnostics):
    return np.asarray(
        [diagnostics["agi_b"], diagnostics["agi_a"]],
        dtype=np.float64,
    )


def _load_mean_softmax_agi(result_dir, state, state_path, kind):
    if "agi_a" in state and "agi_b" in state:
        return _mean_softmax_agi_from_diagnostics(state)

    state_report = result_dir / "reports" / f"{state_path.stem}.json"
    if state_report.exists():
        with state_report.open() as stream:
            report = json.load(stream)
        diagnostics = report.get("diagnostics", {})
        if "agi_a" in diagnostics and "agi_b" in diagnostics:
            return _mean_softmax_agi_from_diagnostics(diagnostics)

    calibration_report = result_dir / "reports" / "calibration.json"
    if calibration_report.exists():
        with calibration_report.open() as stream:
            report = json.load(stream)
        diagnostics = report.get(kind, {}).get("diagnostics", {})
        if "agi_a" in diagnostics and "agi_b" in diagnostics:
            return _mean_softmax_agi_from_diagnostics(diagnostics)

    raise FileNotFoundError(
        f"could not find 100-section mean softmax AGI for {kind}; expected "
        "agi_a/agi_b in the state NPZ or its JSON diagnostics report"
    )


def _iteration_from_state(state, path, result_dir, default_label):
    if "selection_iteration" in state:
        return int(np.asarray(state["selection_iteration"]))
    match = re.search(r"_i(\d+)$", path.stem)
    if match:
        return int(match.group(1))
    history_path = result_dir / "numpy" / "parameter_history.npz"
    if history_path.exists():
        with np.load(history_path) as history:
            if default_label == "final":
                return int(history["iteration"][-1])
            return int(history["iteration"][np.argmin(history["total_loss"])])
    return None


def _resolve_state_path(result_dir, supplied, kind):
    if supplied is not None:
        return Path(supplied)
    standard = result_dir / "numpy" / f"{kind}_state_summary.npz"
    if standard.exists():
        return standard
    matches = sorted((result_dir / "numpy").glob(f"{kind}_state_summary_i*.npz"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"could not resolve {kind} state; expected {standard} or exactly one iteration file"
    )


def _quantile_from_pdf(pdf, probability):
    cdf = np.cumsum(pdf)
    if not pdf.size or cdf[-1] <= 0.0:
        return 0.0
    return float(np.searchsorted(cdf, probability, side="left") + 1)


def _save_cld_figure(path, pdf, labels):
    centers_um = np.arange(1, CHORD_MAX_UM + 1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for angle_index, (axis, angle) in enumerate(zip(axes.flat, ANGLE_CENTERS_DEG)):
        for method_index, (label, color) in enumerate(zip(labels, METHOD_COLORS)):
            axis.plot(centers_um, pdf[method_index, angle_index], label=label, color=color)
        axis.set_title(f"{int(angle)}°")
        axis.set_xlim(1, CHORD_MAX_UM)
        axis.set_ylim(0.0, max(float(pdf[:, angle_index].max()) * 1.08, 1e-6))
        axis.grid(alpha=0.25)
        axis.set_xlabel("chord length (µm)")
        axis.set_ylabel("CLD probability")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_orientation_figure(path, orientation_pdf, bin_centers_deg, labels):
    angles = np.deg2rad(bin_centers_deg)
    angles = np.concatenate([angles, angles + np.pi])
    bar_width = np.deg2rad(ORIENTATION_BIN_WIDTH_DEG * 0.9)
    full_pdf = np.concatenate([orientation_pdf, orientation_pdf], axis=1) * 0.5
    radial_max = max(float(full_pdf.max()) * 1.12, 1e-6)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4),
        subplot_kw={"projection": "polar"},
    )
    for method_index, axis in enumerate(axes):
        axis.bar(
            angles,
            full_pdf[method_index],
            width=bar_width,
            color=METHOD_COLORS[method_index],
            alpha=0.8,
            edgecolor="none",
        )
        axis.set_theta_zero_location("E")
        axis.set_theta_direction(-1)
        axis.set_ylim(0.0, radial_max)
        axis.set_title(labels[method_index], pad=18)
        axis.grid(alpha=0.3)
    fig.suptitle("boundary orientation distribution (axial: 0° = 180°)")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_agi_figure(path, agi, labels):
    x = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(6, 4))
    bars_width = axis.bar(x - width / 2, agi[:, 0], width, label="width AGI")
    bars_depth = axis.bar(x + width / 2, agi[:, 1], width, label="depth AGI")
    axis.set_ylabel("AGI (µm)")
    axis.set_title("local band AGI")
    axis.set_xticks(x, labels)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars_width, fmt="%.2f", padding=2, fontsize=8)
    axis.bar_label(bars_depth, fmt="%.2f", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_softmax_agi_figure(path, agi, labels, title):
    x = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(6, 4))
    bars_width = axis.bar(x - width / 2, agi[:, 0], width, label="width AGI")
    bars_depth = axis.bar(x + width / 2, agi[:, 1], width, label="depth AGI")
    axis.set_ylabel("AGI (µm)")
    axis.set_title(title)
    axis.set_xticks(x, labels)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars_width, fmt="%.2f", padding=2, fontsize=8)
    axis.bar_label(bars_depth, fmt="%.2f", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def analyze_and_save(
    result_dir,
    best_state_path=None,
    final_state_path=None,
    bbox=data_alignment.DEFAULT_BBOX,
    overwrite=False,
    softmax_agi_scope="mean_100_sections",
):
    result_dir = Path(result_dir)
    if softmax_agi_scope not in ("mean_100_sections", "single_section"):
        raise ValueError(f"unknown softmax AGI scope {softmax_agi_scope!r}")
    bbox = tuple(int(value) for value in bbox)
    best_state_path = _resolve_state_path(result_dir, best_state_path, "best")
    final_state_path = _resolve_state_path(result_dir, final_state_path, "final")
    with np.load(best_state_path) as saved:
        best_state = {key: saved[key] for key in saved.files}
    with np.load(final_state_path) as saved:
        final_state = {key: saved[key] for key in saved.files}
    boundary_renderer = _matched_boundary_renderer(best_state, final_state)

    real_full, exp0, mask_roi, _ = data_alignment.load_real_and_mask(bbox)
    experimental = (data_alignment.crop(real_full, bbox) > 0.5) & mask_roi
    flip_surface_up = bool(exp0[0].sum() < exp0[-1].sum())
    best_native_boundary = hard_boundary_from_ids(
        best_state["orientation_ids"],
        boundary_renderer=boundary_renderer,
    )
    final_native_boundary = hard_boundary_from_ids(
        final_state["orientation_ids"],
        boundary_renderer=boundary_renderer,
    )
    best = align_hard_boundary(
        best_native_boundary,
        bbox,
        mask_roi,
        flip_surface_up,
    )
    final = align_hard_boundary(
        final_native_boundary,
        bbox,
        mask_roi,
        flip_surface_up,
    )
    boundaries = np.stack([experimental, best, final])
    best_iteration = _iteration_from_state(
        best_state, best_state_path, result_dir, "best"
    )
    final_iteration = _iteration_from_state(
        final_state, final_state_path, result_dir, "final"
    )
    labels = (
        "Experimental",
        f"Best i{best_iteration}",
        f"Final i{final_iteration}",
    )
    mean_softmax_agi = np.stack(
        [
            EXPERIMENTAL_MEAN_AGI_UM,
            _load_mean_softmax_agi(
                result_dir, best_state, best_state_path, "best"
            ),
            _load_mean_softmax_agi(
                result_dir, final_state, final_state_path, "final"
            ),
        ]
    )

    pdf_rows = []
    cdf_rows = []
    agi_rows = []
    density_rows = []
    orientation_rows = []
    for boundary_map in boundaries:
        pdf, cdf = directional_cld(boundary_map, mask_roi)
        pdf_rows.append(pdf)
        cdf_rows.append(cdf)
        agi_rows.append(band_agi(boundary_map, mask_roi))
        density_rows.append(global_boundary_intercept_density(boundary_map, mask_roi))
        orientation_bin_centers_deg, orientation_pdf = boundary_orientation_pdf(
            boundary_map, mask_roi
        )
        orientation_rows.append(orientation_pdf)
    pdf = np.stack(pdf_rows)
    cdf = np.stack(cdf_rows)
    measured_binary_agi = np.stack(agi_rows)
    agi = measured_binary_agi.copy()
    agi[0] = EXPERIMENTAL_MEAN_AGI_UM
    density = np.asarray(density_rows)
    orientation_pdf = np.stack(orientation_rows)

    figures_dir = result_dir / "figures"
    numpy_dir = result_dir / "numpy"
    reports_dir = result_dir / "reports"
    cld_figure = figures_dir / "boundary_cld_best_final.png"
    agi_figure = figures_dir / "boundary_agi_best_final.png"
    if softmax_agi_scope == "single_section":
        softmax_agi_figure = figures_dir / "single_section_softmax_agi_best_final.png"
        softmax_agi_title = "single-section softmax AGI"
    else:
        softmax_agi_figure = figures_dir / "mean_softmax_agi_best_final.png"
        softmax_agi_title = "100-section mean softmax AGI"
    orientation_figure = figures_dir / "boundary_orientation_best_final.png"
    numpy_path = numpy_dir / "boundary_statistics_best_final.npz"
    report_path = reports_dir / "boundary_statistics_best_final.json"
    outputs = (
        cld_figure,
        agi_figure,
        softmax_agi_figure,
        orientation_figure,
        numpy_path,
        report_path,
    )
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"outputs exist; pass --overwrite: {existing}")
    figures_dir.mkdir(parents=True, exist_ok=True)
    numpy_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _save_cld_figure(cld_figure, pdf, labels)
    _save_agi_figure(agi_figure, agi, labels)
    _save_softmax_agi_figure(
        softmax_agi_figure,
        mean_softmax_agi,
        labels,
        softmax_agi_title,
    )
    _save_orientation_figure(
        orientation_figure,
        orientation_pdf,
        orientation_bin_centers_deg,
        labels,
    )
    np.savez(
        numpy_path,
        method_keys=np.asarray(METHOD_KEYS),
        method_labels=np.asarray(labels),
        boundary_renderer=np.asarray(boundary_renderer),
        boundary_native_shapes=np.asarray(
            (best_native_boundary.shape, final_native_boundary.shape),
            dtype=np.int64,
        ),
        iterations=np.asarray([-1, best_iteration, final_iteration], dtype=np.int32),
        angle_centers_deg=ANGLE_CENTERS_DEG,
        angle_offsets_deg=ANGLE_OFFSETS_DEG,
        bin_centers_um=np.arange(1, CHORD_MAX_UM + 1),
        boundary_maps=boundaries.astype(np.uint8),
        mask_roi=mask_roi.astype(np.uint8),
        cld_pdf=pdf,
        cld_cdf=cdf,
        agi_um=agi,
        measured_binary_agi_um=measured_binary_agi,
        mean_softmax_agi_um=mean_softmax_agi,
        softmax_agi_um=mean_softmax_agi,
        softmax_agi_scope=np.asarray(softmax_agi_scope),
        global_boundary_intercept_density_per_um=density,
        boundary_orientation_bin_centers_deg=orientation_bin_centers_deg,
        boundary_orientation_pdf=orientation_pdf,
    )

    methods = {}
    for method_index, (key, label) in enumerate(zip(METHOD_KEYS, labels)):
        directions = {}
        for angle_index, angle in enumerate(ANGLE_CENTERS_DEG):
            directions[str(int(angle))] = {
                "p50_um": _quantile_from_pdf(pdf[method_index, angle_index], 0.5),
                "p90_um": _quantile_from_pdf(pdf[method_index, angle_index], 0.9),
                "cdf_l2_vs_experimental": float(
                    np.mean((cdf[method_index, angle_index] - cdf[0, angle_index]) ** 2)
                ),
            }
        methods[key] = {
            "label": label,
            "agi_width_um": float(agi[method_index, 0]),
            "agi_depth_um": float(agi[method_index, 1]),
            "agi_absolute_error_vs_experimental_um": np.abs(
                agi[method_index] - agi[0]
            ).tolist(),
            "global_boundary_intercept_density_per_um": float(density[method_index]),
            "boundary_density_absolute_error_vs_experimental_per_um": float(
                abs(density[method_index] - density[0])
            ),
            "mean_directional_cdf_l2_vs_experimental": float(
                np.mean((cdf[method_index] - cdf[0]) ** 2)
            ),
            "boundary_orientation": _orientation_summary(
                orientation_bin_centers_deg,
                orientation_pdf[method_index],
            ),
            "directions": directions,
        }
    report = {
        "comparison": list(METHOD_KEYS),
        "boundary_renderer": boundary_renderer,
        "definitions": {
            "pixel_size_um": PIXEL_SIZE_UM,
            "cld_angle_centers_deg": ANGLE_CENTERS_DEG.tolist(),
            "cld_angle_offsets_deg": ANGLE_OFFSETS_DEG.tolist(),
            "cld_direction_period_deg": 180,
            "cld_max_um": CHORD_MAX_UM,
            "cld_plot_quantity": "discrete chord-length probability, not cumulative CDF",
            "cld_binning": (
                "ceil(length_um) gives integer 1--80 um bins; lengths above 80 um "
                "are accumulated in the 80 um overflow bin"
            ),
            "boundary_run_collapse": "each contiguous boundary band counts as one intercept",
            "width_agi_depth_fractions": list(WIDTH_AGI_DEPTH_FRACTIONS),
            "depth_agi_width_fractions": list(DEPTH_AGI_WIDTH_FRACTIONS),
            "agi_experimental_default_um": {
                "width": float(EXPERIMENTAL_MEAN_AGI_UM[0]),
                "depth": float(EXPERIMENTAL_MEAN_AGI_UM[1]),
            },
            "agi_experimental_default_source": "AM-Bench Step-2 targets",
            "agi_experimental_binary_measurement_retained_as": (
                "measured_binary_agi_um in the NPZ report"
            ),
            "boundary_density": (
                "horizontal plus vertical boundary-run intercepts divided by total "
                "valid sampled length"
            ),
            "boundary_density_preprocessing": (
                "binary boundary is reduced to a one-pixel Zhang-Suen skeleton so "
                "line thickness does not change the intercept count"
            ),
            "boundary_orientation": (
                "local tangent from PCA in a 7-by-7 skeleton neighborhood; axial "
                "angles use 0 deg horizontal and 90 deg vertical"
            ),
            "boundary_orientation_bin_width_deg": ORIENTATION_BIN_WIDTH_DEG,
            "input": "experimental, best hard, and final hard binary boundaries only",
            "boundary_renderer": boundary_renderer,
            "boundary_native_shapes": {
                "best": list(best_native_boundary.shape),
                "final": list(final_native_boundary.shape),
            },
        },
        "iterations": {
            "experimental": None,
            "best": best_iteration,
            "final": final_iteration,
        },
        "measured_experimental_binary_agi": {
            "width_um": float(measured_binary_agi[0, 0]),
            "depth_um": float(measured_binary_agi[0, 1]),
            "used_as_plot_default": False,
        },
        "mean_softmax_agi": {
            key: {
                "label": label,
                "width_agi_b_um": float(mean_softmax_agi[index, 0]),
                "depth_agi_a_um": float(mean_softmax_agi[index, 1]),
            }
            for index, (key, label) in enumerate(zip(METHOD_KEYS, labels))
        },
        "softmax_agi_scope": softmax_agi_scope,
        "methods": methods,
        "periodicity_check_max_abs_cdf_0_vs_180": {
            key: float(
                np.max(
                    np.abs(
                        directional_cld(boundaries[index], mask_roi)[1][0]
                        - np.mean(
                            np.stack(
                                [
                                    chord_pdf(
                                        chord_lengths_for_angle(
                                            boundaries[index],
                                            mask_roi,
                                            int((180 + offset) % 180),
                                        )
                                    )
                                    for offset in ANGLE_OFFSETS_DEG
                                ]
                            ),
                            axis=0,
                        ).cumsum()
                    )
                )
            )
            for index, key in enumerate(METHOD_KEYS)
        },
        "inputs": {
            "best_state": str(best_state_path),
            "final_state": str(final_state_path),
        },
        "outputs": {
            "cld_figure": str(cld_figure),
            "agi_figure": str(agi_figure),
            "softmax_agi_figure": str(softmax_agi_figure),
            "mean_softmax_agi_figure": (
                str(softmax_agi_figure)
                if softmax_agi_scope == "mean_100_sections"
                else None
            ),
            "orientation_figure": str(orientation_figure),
            "numpy": str(numpy_path),
        },
    }
    with report_path.open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--best-state", type=Path)
    parser.add_argument("--final-state", type=Path)
    parser.add_argument(
        "--bbox",
        type=int,
        nargs=4,
        default=data_alignment.DEFAULT_BBOX,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--softmax-agi-scope",
        choices=("mean_100_sections", "single_section"),
        default="mean_100_sections",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    report = analyze_and_save(
        args.result_dir,
        best_state_path=args.best_state,
        final_state_path=args.final_state,
        bbox=args.bbox,
        overwrite=args.overwrite,
        softmax_agi_scope=args.softmax_agi_scope,
    )
    print(json.dumps(report["methods"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
