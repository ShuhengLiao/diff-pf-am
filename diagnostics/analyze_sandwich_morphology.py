"""Sandwich hard CLD and spatial AGI from the retained native XZ reference.

Run with python -m diagnostics.analyze_sandwich_morphology. Statistics use
native cell faces; the doubled lattice is used only for boundary display and
the optional boundary-tangent diagnostic, never as a set of PF cells.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from figures.icces_figs.plot_style import apply_relative_frame_style
from src.pf.calibration.boundary import render_boundary_edges, EDGE_CENTERED_RENDERER
from src.pf.tasks.analyze_vgg_boundary_statistics import boundary_orientation_pdf
from src.pf.tasks.microstructure_binary_reference import (
    hard_axis_cld, hard_face_fields, hard_intercept_statistics, hard_local_agi_maps,
)


STATES = ('Target', 'u0', 'u97', 'u100')
LABELS = ('Target', 'Initial u0', 'Best u97')
COLORS = ('#202020', '#2878ad', '#c65d21')
WINDOW = 5
SPACING = (2., 2.)  # Array axis0=z, axis1=x; micrometres.


def valid_strips(mask):
    """Split the already established vertical seam mask into rectangles."""
    if not np.array_equal(mask, np.broadcast_to(mask[0], mask.shape)):
        raise ValueError('This adapter expects the retained vertical seam exclusions')
    changes = np.diff(np.r_[False, mask[0], False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def native_chords(ids, mask):
    raw = {axis: [] for axis in (0, 1)}
    # Required by the existing API; these historical Gaussian PDFs are unused.
    centers = np.arange(2., max(ids.shape) * max(SPACING) + 2., 2.)
    for lo, hi in valid_strips(mask):
        result = hard_axis_cld(ids[:, lo:hi], mask[:, lo:hi], SPACING, centers, bandwidth=2.)
        for axis in (0, 1):
            raw[axis].append(result[f'raw_chords_axis{axis}'])
    return {axis: np.concatenate(values) for axis, values in raw.items()}


def spatial_profiles(ids, mask):
    # One binary-reference route for both directions: native face counts,
    # its established 5x5 local pooling, then length/count pooling over z.
    local = hard_local_agi_maps(ids, mask, SPACING, window=WINDOW)
    columns = np.flatnonzero(mask.any(axis=0))
    result = {}
    for axis in (0, 1):
        length = local[f'length_axis{axis}'].sum(axis=0)[columns]
        count = local[f'count_axis{axis}'].sum(axis=0)[columns]
        if np.any(count <= 0):
            raise ValueError('Undefined AGI: a retained profile window has no intercepts')
        result[axis] = dict(length=length, count=count, agi=length / count)
    return columns, result


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, axes, path):
    fig.tight_layout()
    apply_relative_frame_style(axes)
    fig.savefig(path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def run(reference, output):
    with np.load(reference, allow_pickle=False) as a:
        labels = a['labels_xz']
        mask = a['valid_texture_mask']
        x_all = a['x_centers_um']
        seams = a['segment_boundaries_px'][1:-1]
        np.testing.assert_array_equal(a['states'], STATES)
        np.testing.assert_array_equal(a['shape_zyx'], [50, 100, 260])
        np.testing.assert_allclose(a['spacing_mm'], [.002] * 3, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(labels[0], a['target_orientation_label_xz'])
    if labels.shape != (4, 50, 260) or mask.sum() != 12750:
        raise ValueError('Unexpected native geometry or common mask')
    if output.exists():
        raise FileExistsError(output)
    for sub in ('figures', 'numpy', 'csv'):
        (output / sub).mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'axes.grid': False,
                         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                         'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
                         'mathtext.fallback': 'stix', 'xtick.direction': 'in', 'ytick.direction': 'in'})
    data = dict(schema_version=np.int32(1), states=np.asarray(STATES), labels_xz=labels,
                valid_mask=mask, spacing_xz_um=np.asarray([2., 2.]), extent_xz_um=np.asarray([0., 520., 0., 100.]),
                seams_x_um=seams, window_cells=np.int32(WINDOW), window_um=np.float64(10),
                source_reference=np.asarray(str(reference.resolve())),
                cld_definition=np.asarray('hard_axis_cld raw native face chords; domain/seam endpoint segments retained; equal chord weights'),
                agi_definition=np.asarray('hard_local_agi_maps window=5; sum length and face count over z, then divide; no endpoint correction'),
                boundary_angle_definition=np.asarray('local boundary tangent from boundary_orientation_pdf; not grain axis or crystal orientation'))
    chords, profiles, boundaries, globals_, angles = [], [], [], [], []
    for state, ids in zip(STATES, labels, strict=True):
        fields = hard_face_fields(ids, mask)
        assert not fields['edge_axis1'][~fields['valid_axis1'].astype(bool)].any()
        rendered = np.asarray(render_boundary_edges(fields['edge_axis1'], fields['edge_axis0'], EDGE_CENTERED_RENDERER)) > 0
        boundaries.append(rendered)
        chords.append(native_chords(ids, mask))
        columns, profile = spatial_profiles(ids, mask)
        profiles.append(profile)
        globals_.append(hard_intercept_statistics(ids, mask, SPACING))
        # Categorical mapping of the native mask to the display lattice only.
        zi = np.clip((np.arange(101) - 1) // 2, 0, 49)
        xi = np.clip((np.arange(521) - 1) // 2, 0, 259)
        display_mask = mask[zi[:, None], xi[None, :]]
        theta, angle_pdf = boundary_orientation_pdf(rendered, display_mask)
        angles.append(angle_pdf)
    x = x_all[columns]
    data.update(x_um=x, profile_native_x_columns=columns, hard_boundary_display=np.stack(boundaries),
                boundary_angle_deg=theta, boundary_angle_pmf=np.stack(angles))
    cld_rows, profile_rows, agi_rows = [], [], []
    for axis, direction in ((1, 'x'), (0, 'z')):
        longest = max(c[axis].max() for c in chords)
        bins = np.arange(0., 2. * np.ceil(longest / 2.) + 4., 2.)
        data[f'cld_bin_edges_{direction}_um'] = bins
        pmfs = []
        agi = np.stack([p[axis]['agi'] for p in profiles])
        data[f'agi_{direction}_um'] = agi
        data[f'agi_{direction}_pooled_length_um'] = np.stack([p[axis]['length'] for p in profiles])
        data[f'agi_{direction}_intercept_count'] = np.stack([p[axis]['count'] for p in profiles])
        for index, state in enumerate(STATES):
            lengths = chords[index][axis]
            data[f'{state}_chords_{direction}_um'] = lengths
            count, _ = np.histogram(lengths, bins=bins)
            assert count.sum() == lengths.size
            pmfs.append(count / count.sum())
            cld_rows.append(dict(state=state, direction=direction, chord_count=lengths.size,
                                 median_um=np.median(lengths), mean_um=np.mean(lengths),
                                 p10_um=np.percentile(lengths, 10), p90_um=np.percentile(lengths, 90),
                                 max_um=lengths.max()))
            agi_rows.append(dict(state=state, direction=direction, profile_mean_um=agi[index].mean(),
                                 global_intercept_um=globals_[index][f'agi_axis{axis}'],
                                 left_profile_mean_um=agi[index, x < seams[0]].mean(),
                                 center_profile_mean_um=agi[index, (x >= seams[0]) & (x < seams[1])].mean(),
                                 right_profile_mean_um=agi[index, x >= seams[1]].mean()))
        data[f'cld_pmf_{direction}'] = np.stack(pmfs)
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        for index in range(3):
            values, counts = np.unique(chords[index][axis], return_counts=True)
            ax.step(np.r_[0., values], np.r_[0., np.cumsum(counts) / counts.sum()], where='post',
                    color=COLORS[index], label=LABELS[index], linewidth=1.7)
        ax.set(xlabel='Chord length (µm)', ylabel='Cumulative probability', xlim=(0, bins[-1]), ylim=(0, 1.02))
        ax.legend(frameon=False)
        save(fig, [ax], output / 'figures' / f'cld_cdf_{direction}.png')
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        for index in range(3):
            ax.stairs(pmfs[index], bins, color=COLORS[index], label=LABELS[index], linewidth=1.5)
        ax.set(xlabel='Chord length (µm)', ylabel='Probability per bin', xlim=(0, bins[-1]), ylim=(0, None))
        ax.legend(frameon=False)
        save(fig, [ax], output / 'figures' / f'cld_hist_{direction}.png')
        fig, ax = plt.subplots(figsize=(8.4, 3.8))
        # Leave actual seam exclusions as gaps instead of connecting across them.
        for index in range(3):
            for section, (lo, hi) in enumerate(valid_strips(mask)):
                chosen = (columns >= lo) & (columns < hi)
                ax.plot(x[chosen], agi[index, chosen], color=COLORS[index], linewidth=1.4,
                        label=LABELS[index] if section == 0 else None)
        for seam in seams:
            ax.axvline(seam, color='.7', linewidth=.7, linestyle='--', zorder=0)
        ax.set(xlabel='x (µm)', ylabel=f'AGI$_{{{direction}}}$ (µm)', xlim=(0, 520), ylim=(0, None))
        ax.legend(frameon=False, ncol=3)
        save(fig, [ax], output / 'figures' / f'spatial_agi_{direction}.png')
    for index, state in enumerate(STATES):
        profile_rows.extend(dict(state=state, x_um=position, agi_x_um=profiles[index][1]['agi'][j],
                                 agi_z_um=profiles[index][0]['agi'][j]) for j, position in enumerate(x))
    fig, axes = plt.subplots(1, 3, figsize=(15, 2.35))
    for ax, boundary, label in zip(axes, boundaries[:3], LABELS, strict=True):
        ax.imshow(1 - boundary.astype(float), cmap='gray', vmin=0, vmax=1, origin='lower',
                  extent=(0, 520, 0, 100), interpolation='nearest', aspect='equal')
        ax.set(title=label, xlabel='x (µm)', ylabel='z (µm)', xticks=(0, 260, 520), yticks=(0, 50, 100))
    save(fig, axes, output / 'figures/morphology_boundary_comparison.png')
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    for index in range(3):
        ax.plot(theta, angles[index], color=COLORS[index], label=LABELS[index], linewidth=1.5)
    ax.set(xlabel='Boundary tangent angle (°)', ylabel='Probability per bin', xlim=(0, 180), ylim=(0, None))
    ax.legend(frameon=False)
    save(fig, [ax], output / 'figures/boundary_angle.png')
    for key, value in data.items():
        if np.asarray(value).dtype.kind in 'fc' and not np.isfinite(value).all():
            raise ValueError(f'Nonfinite output: {key}')
    np.savez_compressed(output / 'numpy/morphology_statistics.npz', **data)
    write_csv(output / 'csv/cld_summary.csv', cld_rows)
    write_csv(output / 'csv/spatial_agi_profiles.csv', profile_rows)
    write_csv(output / 'csv/agi_summary.csv', agi_rows)
    for row in cld_rows + agi_rows:
        print(row)
    print('Output:', output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.output_dir)
