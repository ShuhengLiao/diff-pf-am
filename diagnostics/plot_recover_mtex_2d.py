"""Render MTEX-exported Recover data locally; no grain reconstruction or PCA.

Use --check-only after MATLAB's check stage, then run without it after analyze.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

STATES = ('Target', 'u0', 'u54')
TITLES = ('Target', 'Initial u0', 'Best u54')
COLORS = ('black', '#0072B2', '#E69F00')


def read_csv(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')


def clip_segments_x(segments, lower, upper):
    """Clip only the display to donor construction strips, never the shapes."""
    delta = segments[:,1] - segments[:,0]
    dx = delta[:,0]
    parallel = np.abs(dx) < 1e-12
    left = np.divide(lower-segments[:,0,0], dx, out=np.zeros_like(dx), where=~parallel)
    right = np.divide(upper-segments[:,0,0], dx, out=np.ones_like(dx), where=~parallel)
    start = np.maximum(np.minimum(left, right), 0)
    end = np.minimum(np.maximum(left, right), 1)
    valid = (start <= end) & (~parallel | ((segments[:,0,0]>=lower) & (segments[:,0,0]<=upper)))
    return np.stack((segments[:,0]+start[:,None]*delta,
                     segments[:,0]+end[:,None]*delta), axis=1)[valid]


def configure_style():
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 12, 'axes.labelsize': 13,
        'axes.grid': False, 'axes.edgecolor': 'black', 'axes.linewidth': .8,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': False, 'ytick.right': False,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'mathtext.fallback': 'stix',
    })


def save(fig, directory, name, prefix="recover"):
    path = directory / f'{prefix}_mtex_{name}.png'
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path, dpi=600, facecolor='white')
    plt.close(fig)


def plot_maps(boundaries, directory, properties=None, states=STATES, titles=TITLES, prefix="recover"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.5), layout='constrained')
    for ax, state, title in zip(axes, states, titles):
        b = boundaries[boundaries['state'] == state]
        segments = np.column_stack([b[k] for k in ('x1_um','z1_um','x2_um','z2_um')])
        segments = segments.reshape(-1, 2, 2)
        if 'display_x_min_um' in b.dtype.names:
            segments = clip_segments_x(segments, b['display_x_min_um'], b['display_x_max_um'])
            if state == 'Target':
                for seam in np.unique(b['display_x_max_um']):
                    if 0 < seam < 520:
                        ax.axvline(seam, color='.6', linestyle=':', linewidth=.7)
        ax.add_collection(LineCollection(segments, colors='black', linewidths=.6))
        if properties is not None:
            p = properties[(properties['state'] == state) & (properties['selected'] == 1)]
            center = np.column_stack((p['centroid_x_um'], p['centroid_z_um']))
            half_axis = np.column_stack((p['long_half_axis_x_um'], p['long_half_axis_z_um']))
            segments = np.stack((center-half_axis, center+half_axis), axis=1)
            if 'display_x_min_um' in p.dtype.names:
                segments = clip_segments_x(segments, p['display_x_min_um'], p['display_x_max_um'])
            ax.add_collection(LineCollection(segments, colors='#0072B2', linewidths=.85))
        ax.set(xlim=(0,520), ylim=(0,100), xlabel='x (µm)', ylabel='z (µm)', title=title)
        ax.set_aspect('equal')
    save(fig, directory, 'grain_check' if properties is None else 'long_axis_map', prefix)


def run(output_dir, check_only=False):
    configure_style()
    meta = json.loads((output_dir/'input/metadata.json').read_text())
    states = tuple(meta['states'])
    titles = ('Target', 'Initial u0', f'Best {states[-1]}')
    prefix = meta.get('case', 'recover')
    csv_dir = output_dir / 'csv'
    figures = output_dir / 'figures'
    figures.mkdir(exist_ok=True)
    boundaries = read_csv(csv_dir / f'{prefix}_mtex_boundaries.csv')
    if check_only:
        plot_maps(boundaries, figures, states=states, titles=titles, prefix=prefix)
        return
    all_properties = read_csv(csv_dir / f'{prefix}_mtex_grain_properties.csv')
    p = all_properties[all_properties['selected'] == 1]
    summary = read_csv(csv_dir / f'{prefix}_mtex_summary.csv')
    groups = [p[p['state'] == state] for state in states]
    for i, (state, group) in enumerate(zip(states, groups)):
        row = summary[summary['state'] == state][0]
        assert len(group) == row['grain_count']
        values = group['mtex_ar']
        np.testing.assert_allclose([np.median(values), np.mean(values), np.quantile(values,.9)],
                                   [row['mtex_median_ar'], row['mtex_mean_ar'], row['mtex_p90_ar']])
    for field, xlabel, name in (
        ('mtex_ar', '2D grain aspect ratio', 'aspect_ratio_hist'),
        ('mtex_diameter_um', 'Equivalent diameter (µm)', 'equivalent_diameter_hist'),
    ):
        edges = np.linspace(p[field].min(), p[field].max(), 21)
        fig, ax = plt.subplots(figsize=(6.4,4.3), layout='constrained')
        for group, color, title in zip(groups, COLORS, titles):
            probability = np.histogram(group[field], edges)[0] / len(group)
            np.testing.assert_allclose(probability.sum(), 1)
            ax.stairs(probability, edges, color=color, label=title, linewidth=1.5)
        ax.set(xlabel=xlabel, ylabel='Probability per bin', xlim=(edges[0],edges[-1]))
        ax.legend(frameon=False)
        save(fig, figures, name, prefix)
    fig, ax = plt.subplots(figsize=(6.4,4.3), layout='constrained')
    for group, color, title in zip(groups, COLORS, titles):
        values = np.sort(group['mtex_ar'])
        ax.step(np.r_[1,values], np.r_[0,np.arange(1,len(values)+1)/len(values)],
                where='post', color=color, label=title, linewidth=1.5)
    ax.set(xlabel='2D grain aspect ratio', ylabel='Cumulative probability',
           xlim=(1,p['mtex_ar'].max()), ylim=(0,1))
    ax.legend(frameon=False, loc='lower right')
    save(fig, figures, 'aspect_ratio_cdf', prefix)
    plot_maps(boundaries, figures, all_properties, states, titles, prefix)
    edges = np.arange(0,181,10)
    probabilities = []
    for state, group in zip(states, groups):
        weight = group['mtex_area_um2'] * (group['mtex_ar']-1)
        probability = np.histogram(group['long_axis_deg_from_x'], edges, weights=weight)[0]/weight.sum()
        np.testing.assert_allclose(probability.sum(), 1)
        row = summary[summary['state'] == state][0]
        np.testing.assert_allclose(probability.max(), row['spo_peak_probability'])
        probabilities.append(probability)
    fig, axes = plt.subplots(1,3,figsize=(12,4.2), subplot_kw={'projection':'polar'}, layout='constrained')
    limit = np.ceil(np.max(probabilities)*50)/100
    for ax, probability, color, title in zip(axes, probabilities, COLORS, titles):
        # Antipodal copies share the weight: displayed probabilities sum to 1.
        ax.bar(np.radians(np.arange(0,360,10)), np.tile(probability,2)/2,
               width=np.radians(10), align='edge', color=color, alpha=.65,
               edgecolor='black', linewidth=.5)
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.set(ylim=(0,limit), title=title)
        ax.set_rticks([.05, .10, .15])
        ax.set_rlabel_position(22.5)
        ax.grid(False)
    save(fig, figures, 'spo_rose', prefix)
    print(f'Saved six 600 dpi figures (including the check-stage map) in {figures}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(args.output_dir, args.check_only)
