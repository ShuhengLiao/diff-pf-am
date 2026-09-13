"""Independent NumPy references for binary microstructure validation.

These routines deliberately do not call the differentiable descriptor backend.
They are diagnostic oracles for one-hot orientation IDs and binary boundary
images, not production loss functions.
"""

import numpy as np


def hard_face_fields(orientation_ids, roi_mask=None):
    orientation_ids = np.asarray(orientation_ids)
    if orientation_ids.ndim != 2:
        raise ValueError("orientation_ids must be two-dimensional")
    if roi_mask is None:
        roi = np.ones(orientation_ids.shape, dtype=bool)
    else:
        roi = np.asarray(roi_mask, dtype=bool)
        if roi.shape != orientation_ids.shape:
            raise ValueError("roi_mask shape must match orientation_ids")
    valid_axis1 = roi[:, 1:] & roi[:, :-1]
    valid_axis0 = roi[1:, :] & roi[:-1, :]
    return {
        "cell_weight": roi.astype(np.float64),
        "edge_axis1": (
            (orientation_ids[:, 1:] != orientation_ids[:, :-1]) & valid_axis1
        ).astype(np.float64),
        "edge_axis0": (
            (orientation_ids[1:, :] != orientation_ids[:-1, :]) & valid_axis0
        ).astype(np.float64),
        "valid_axis1": valid_axis1.astype(np.float64),
        "valid_axis0": valid_axis0.astype(np.float64),
    }


def hard_intercept_statistics(orientation_ids, roi_mask, spacing):
    if len(spacing) != 2 or any(float(value) <= 0.0 for value in spacing):
        raise ValueError("spacing must contain two positive values")
    fields = hard_face_fields(orientation_ids, roi_mask)
    count0 = fields["edge_axis0"].sum()
    count1 = fields["edge_axis1"].sum()
    cells = fields["cell_weight"].sum()
    length0 = cells * float(spacing[0])
    length1 = cells * float(spacing[1])
    return {
        "count_axis0": count0,
        "count_axis1": count1,
        "length_axis0": length0,
        "length_axis1": length1,
        "density": (count0 + count1) / (length0 + length1)
        if length0 + length1 > 0.0
        else 0.0,
        "agi_axis0": length0 / count0 if count0 > 0.0 else 0.0,
        "agi_axis1": length1 / count1 if count1 > 0.0 else 0.0,
        "valid_axis0": count0 > 0.0,
        "valid_axis1": count1 > 0.0,
    }


def _box_sum_1d(values, window):
    radius = window // 2
    padded = np.pad(np.asarray(values), (radius, radius))
    return sum(padded[offset : offset + values.size] for offset in range(window))


def hard_pooled_agi_profiles(orientation_ids, roi_mask, spacing, *, window=5):
    if not isinstance(window, int) or window <= 0 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    fields = hard_face_fields(orientation_ids, roi_mask)
    length0 = _box_sum_1d(
        fields["cell_weight"].sum(axis=0) * float(spacing[0]), window
    )
    count0 = _box_sum_1d(fields["edge_axis0"].sum(axis=0), window)
    length1 = _box_sum_1d(
        fields["cell_weight"].sum(axis=1) * float(spacing[1]), window
    )
    count1 = _box_sum_1d(fields["edge_axis1"].sum(axis=1), window)
    return {
        "length_axis0": length0,
        "count_axis0": count0,
        "agi_axis0": np.divide(
            length0, count0, out=np.zeros_like(length0), where=count0 > 0.0
        ),
        "valid_axis0": count0 > 0.0,
        "length_axis1": length1,
        "count_axis1": count1,
        "agi_axis1": np.divide(
            length1, count1, out=np.zeros_like(length1), where=count1 > 0.0
        ),
        "valid_axis1": count1 > 0.0,
    }


def _box_sum_2d(values, window):
    radius = window // 2
    values = np.asarray(values)
    padded = np.pad(values, ((radius, radius), (radius, radius)))
    result = np.zeros_like(values, dtype=np.float64)
    for offset0 in range(window):
        for offset1 in range(window):
            result += padded[
                offset0 : offset0 + values.shape[0],
                offset1 : offset1 + values.shape[1],
            ]
    return result


def hard_local_agi_maps(orientation_ids, roi_mask, spacing, *, window=5):
    fields = hard_face_fields(orientation_ids, roi_mask)
    cells = fields["cell_weight"]
    edge0 = fields["edge_axis0"]
    edge1 = fields["edge_axis1"]
    mass0 = 0.5 * (
        np.pad(edge0, ((0, 1), (0, 0)))
        + np.pad(edge0, ((1, 0), (0, 0)))
    )
    mass1 = 0.5 * (
        np.pad(edge1, ((0, 0), (0, 1)))
        + np.pad(edge1, ((0, 0), (1, 0)))
    )
    pooled_cells = _box_sum_2d(cells, window)
    count0 = _box_sum_2d(mass0, window)
    count1 = _box_sum_2d(mass1, window)
    length0 = pooled_cells * float(spacing[0])
    length1 = pooled_cells * float(spacing[1])
    return {
        "length_axis0": length0,
        "count_axis0": count0,
        "agi_axis0": np.divide(
            length0, count0, out=np.zeros_like(length0), where=count0 > 0.0
        ),
        "length_axis1": length1,
        "count_axis1": count1,
        "agi_axis1": np.divide(
            length1, count1, out=np.zeros_like(length1), where=count1 > 0.0
        ),
        "valid": (count0 > 0.0) & (count1 > 0.0),
    }


def hard_edge_degree(orientation_ids, roi_mask=None):
    fields = hard_face_fields(orientation_ids, roi_mask)
    return (
        fields["edge_axis1"][:-1]
        + fields["edge_axis1"][1:]
        + fields["edge_axis0"][:, :-1]
        + fields["edge_axis0"][:, 1:]
    )


def _sample_binary_lines(values, geometry):
    values = np.asarray(values, dtype=bool)
    rows = np.rint(np.asarray(geometry.coordinates_axis0)).astype(np.int64)
    columns = np.rint(np.asarray(geometry.coordinates_axis1)).astype(np.int64)
    rows = np.clip(rows, 0, values.shape[0] - 1)
    columns = np.clip(columns, 0, values.shape[1] - 1)
    return values[rows, columns]


def hard_directional_lineal_path(boundary, support, geometry, distances):
    """Boolean window enumeration using the supplied static line geometry."""
    boundary_samples = _sample_binary_lines(boundary, geometry)
    support_samples = _sample_binary_lines(support, geometry)
    lengths = np.asarray(geometry.lengths)
    steps = np.asarray(geometry.sample_spacing)
    distances = np.asarray(distances, dtype=np.float64)
    angle_values = []
    for angle_index, step in enumerate(steps):
        max_samples = boundary_samples.shape[-1]
        discrete = []
        for lag in range(1, max_samples):
            eligible_count = 0
            free_count = 0
            for line_index, line_length in enumerate(lengths[angle_index]):
                for start in range(max(0, int(line_length) - lag)):
                    stop = start + lag + 1
                    eligible = support_samples[
                        angle_index, line_index, start:stop
                    ].all()
                    if eligible:
                        eligible_count += 1
                        free_count += not boundary_samples[
                            angle_index, line_index, start:stop
                        ].any()
            discrete.append(
                free_count / eligible_count if eligible_count > 0 else 0.0
            )
        if discrete:
            lag_distances = float(step) * np.arange(1, max_samples)
            values = np.interp(distances, lag_distances, discrete)
            values[distances > lag_distances[-1]] = 0.0
        else:
            values = np.zeros_like(distances)
        angle_values.append(values)
    angle_values = np.asarray(angle_values)
    groups = np.asarray(geometry.group_indices)
    return angle_values, angle_values[groups].mean(axis=1)


def _hard_chord_lengths(boundary, support, geometry, angle_index):
    boundary_samples = _sample_binary_lines(boundary, geometry)[angle_index]
    support_samples = _sample_binary_lines(support, geometry)[angle_index]
    lengths = np.asarray(geometry.lengths)[angle_index]
    step = float(np.asarray(geometry.sample_spacing)[angle_index])
    chords = []
    for line_index, line_length in enumerate(lengths):
        count = int(line_length)
        if count < 2:
            continue
        eligible = support_samples[line_index, :count]
        start = None
        for index, value in enumerate(np.r_[eligible, False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                if index - start >= 2:
                    samples = boundary_samples[line_index, start:index]
                    padded = np.r_[False, samples, False]
                    run_starts = np.flatnonzero(~padded[:-1] & padded[1:])
                    run_stops = np.flatnonzero(padded[:-1] & ~padded[1:])
                    centers = 0.5 * (run_starts + run_stops - 1.0)
                    cuts = np.r_[-0.5, centers, samples.size - 0.5]
                    chords.extend((np.diff(cuts) * step).tolist())
                start = None
    return np.asarray(chords, dtype=np.float64)


def _gaussian_histogram(lengths, centers, bandwidth, *, length_weighted):
    histogram = np.zeros(centers.size, dtype=np.float64)
    for length in lengths:
        if length >= centers[-1]:
            kernel = np.zeros_like(centers)
            kernel[-1] = 1.0
        else:
            kernel = np.exp(-0.5 * ((length - centers) / bandwidth) ** 2)
            kernel /= kernel.sum()
        histogram += kernel * (length if length_weighted else 1.0)
    total = histogram.sum()
    return histogram / total if total > 0.0 else histogram


def hard_directional_cld(
    boundary,
    support,
    geometry,
    bin_centers,
    *,
    bandwidth=1.0,
):
    """Run-collapsed hard chords with Gaussian bins and explicit overflow."""
    centers = np.asarray(bin_centers, dtype=np.float64)
    count = []
    length = []
    for angle_index in range(np.asarray(geometry.angles_degrees).size):
        chords = _hard_chord_lengths(boundary, support, geometry, angle_index)
        count.append(
            _gaussian_histogram(
                chords, centers, float(bandwidth), length_weighted=False
            )
        )
        length.append(
            _gaussian_histogram(
                chords, centers, float(bandwidth), length_weighted=True
            )
        )
    count = np.asarray(count)
    length = np.asarray(length)
    groups = np.asarray(geometry.group_indices)
    grouped_count = count[groups].mean(axis=1)
    grouped_length = length[groups].mean(axis=1)
    grouped_count /= np.where(
        grouped_count.sum(axis=1, keepdims=True) > 0.0,
        grouped_count.sum(axis=1, keepdims=True),
        1.0,
    )
    grouped_length /= np.where(
        grouped_length.sum(axis=1, keepdims=True) > 0.0,
        grouped_length.sum(axis=1, keepdims=True),
        1.0,
    )
    return {
        "angle_count_pdf": count,
        "angle_length_pdf": length,
        "grouped_count_pdf": grouped_count,
        "grouped_length_pdf": grouped_length,
        "grouped_count_cdf": np.cumsum(grouped_count, axis=-1),
        "grouped_length_cdf": np.cumsum(grouped_length, axis=-1),
    }


def hard_axis_cld(
    orientation_ids,
    roi_mask,
    spacing,
    bin_centers,
    *,
    bandwidth=1.0,
):
    """Exact axis chords from binary face fields on a full rectangular ROI.

    Raw chords retain ROI-endpoint segments and use the units of ``spacing``.
    Existing histogram outputs remain available under ``axis0`` / ``axis1``.
    """
    fields = hard_face_fields(orientation_ids, roi_mask)
    roi = fields["cell_weight"].astype(bool)
    if not roi.all():
        raise ValueError("hard_axis_cld currently requires a full rectangular ROI")
    centers = np.asarray(bin_centers, dtype=np.float64)
    outputs = []
    raw_chords = []
    for axis in (0, 1):
        if axis == 1:
            edges = fields["edge_axis1"]
            cell_count = roi.shape[1]
        else:
            edges = fields["edge_axis0"].T
            cell_count = roi.shape[0]
        chords = []
        for line in edges:
            cuts = np.r_[0.0, np.flatnonzero(line) + 1.0, float(cell_count)]
            chords.extend((np.diff(cuts) * float(spacing[axis])).tolist())
        chord_array = np.asarray(chords, dtype=np.float64)
        raw_chords.append(chord_array)
        outputs.append(
            (
                _gaussian_histogram(
                    chord_array, centers, bandwidth, length_weighted=False
                ),
                _gaussian_histogram(
                    chord_array, centers, bandwidth, length_weighted=True
                ),
            )
        )
    return {"axis0": outputs[0], "axis1": outputs[1],
            "raw_chords_axis0": raw_chords[0], "raw_chords_axis1": raw_chords[1]}


def hard_masked_correlations(field, mask, *, radius=None):
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 2:
        field = field[..., None]
    mask = np.asarray(mask, dtype=np.float64)
    height, width, channels = field.shape
    pairs = [
        (channel_from, channel_to)
        for channel_from in range(channels)
        for channel_to in range(channel_from + 1)
    ]
    values = np.zeros((len(pairs), 2 * height - 1, 2 * width - 1))
    overlap = np.zeros((2 * height - 1, 2 * width - 1))
    for output0, delta0 in enumerate(range(-(height - 1), height)):
        for output1, delta1 in enumerate(range(-(width - 1), width)):
            left0 = slice(max(0, delta0), min(height, height + delta0))
            right0 = slice(max(0, -delta0), min(height, height - delta0))
            left1 = slice(max(0, delta1), min(width, width + delta1))
            right1 = slice(max(0, -delta1), min(width, width - delta1))
            valid = mask[left0, left1] * mask[right0, right1]
            denominator = valid.sum()
            overlap[output0, output1] = denominator
            if denominator == 0.0:
                continue
            for pair_index, (channel_from, channel_to) in enumerate(pairs):
                values[pair_index, output0, output1] = np.sum(
                    field[left0, left1, channel_from]
                    * field[right0, right1, channel_to]
                    * valid
                ) / denominator
    if radius is not None:
        center0, center1 = height - 1, width - 1
        window = (
            slice(center0 - radius, center0 + radius + 1),
            slice(center1 - radius, center1 + radius + 1),
        )
        values = values[(slice(None), *window)]
        overlap = overlap[window]
    return values, np.asarray(pairs, dtype=np.int64), overlap


def _shift_with_valid(values, mask, offset):
    delta0, delta1 = offset
    height, width = mask.shape
    source0 = slice(max(0, delta0), min(height, height + delta0))
    target0 = slice(max(0, -delta0), min(height, height - delta0))
    source1 = slice(max(0, delta1), min(width, width + delta1))
    target1 = slice(max(0, -delta1), min(width, width - delta1))
    shifted = np.zeros_like(values)
    shifted[target0, target1] = values[source0, source1]
    shifted_mask = np.zeros_like(mask)
    shifted_mask[target0, target1] = mask[source0, source1]
    return shifted, mask * shifted_mask


def hard_three_point_variogram(field, mask, offsets):
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 2:
        field = field[..., None]
    mask = np.asarray(mask, dtype=np.float64)
    increments = []
    validities = []
    for offset in offsets:
        shifted, valid = _shift_with_valid(field, mask, offset)
        increments.append(np.abs(shifted - field) * valid[..., None])
        validities.append(valid)
    increments = np.stack(increments, axis=-1)
    validities = np.stack(validities, axis=-1)
    flattened = np.moveaxis(increments, 2, 0).reshape(
        field.shape[-1], field.shape[0] * field.shape[1], -1
    )
    valid_flat = validities.reshape(field.shape[0] * field.shape[1], -1)
    numerator = np.einsum("cri,crj->cij", flattened, flattened)
    denominator = np.einsum("ri,rj->ij", valid_flat, valid_flat)
    return np.divide(
        0.5 * numerator,
        denominator[None],
        out=np.zeros_like(numerator),
        where=denominator[None] > 0.0,
    )


def hard_mean_variation(field, mask):
    field = np.asarray(field, dtype=np.float64)
    if field.ndim == 2:
        field = field[..., None]
    mask = np.asarray(mask, dtype=np.float64)
    valid0 = mask[1:] * mask[:-1]
    valid1 = mask[:, 1:] * mask[:, :-1]
    numerator = (
        np.abs(field[1:] - field[:-1]) * valid0[..., None]
    ).sum(axis=(0, 1)) + (
        np.abs(field[:, 1:] - field[:, :-1]) * valid1[..., None]
    ).sum(axis=(0, 1))
    denominator = valid0.sum() + valid1.sum()
    return numerator / denominator if denominator > 0.0 else np.zeros(field.shape[-1])
