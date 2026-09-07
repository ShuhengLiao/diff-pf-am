"""Offline figures for the single frozen 600/100 W continuation."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from src.pf.tasks.stochastic_gradient import run_local_wd_density_10step_2um as wd
from src.pf.tasks.stochastic_gradient.resume_old_local_wd_density_2um import validate_full
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure
from src.pf.tasks.stochastic_gradient.plot_normalized_bspline_roi_design_50step_2um import _morphology_fields


def analyze(output):
    import matplotlib.pyplot as plt
    summary = json.loads((output / 'reports/summary.json').read_text())
    assert summary['complete'] and summary['completed_updates'] == 50
    states = [wd.read(output / 'numpy' / f'u{u:02d}.npz') for u in range(51)]
    with (output / 'reports/independent_metrics.csv').open() as f:
        metrics = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert [int(m['update']) for m in metrics] == list(range(51))
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    figure_style()
    x = np.arange(51)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for key, label, color in [('total_loss', 'Total', '#202124'), ('wd_normalized', 'WD', '#2166AC'), ('density_normalized', 'Density', '#D55E00')]:
        ax.plot(x, [float(s[key]) for s in states], color=color, lw=1.6, label=label)
    ax.set(xlabel='Update', ylabel='Normalized loss', xlim=(0, 50))
    ax.legend(frameon=False)
    save_figure(fig, [ax], figures / 'loss.png')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, key, label in zip(axes, ['target_melt_iou', 'geometry_dice_loss', 'boundary_mse'], ['Melt IoU', 'Soft melt Dice loss', 'Boundary MSE']):
        ax.plot(x, [m[key] for m in metrics], color='#2166AC', lw=1.6)
        ax.set(xlabel='Update', ylabel=label, xlim=(0, 50))
    save_figure(fig, axes, figures / 'independent_metrics.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, label in [('P_front_mean_W', 'Front mean'), ('P_back_mean_W', 'Back mean'), ('tail_minimum_last10_W', 'Last 10 bins: minimum')]:
        axes[0].plot(x, [m[key] for m in metrics], lw=1.6, label=label)
    axes[0].set(xlabel='Update', ylabel='Power (W)', xlim=(0, 50), ylim=(0, 700))
    axes[0].legend(frameon=False)
    for key, label in [('q_zero_count', 'q = 0'), ('power_zero_count', 'Power = 0')]:
        axes[1].plot(x, [m[key] for m in metrics], lw=1.6, label=label)
    axes[1].set(xlabel='Update', ylabel='Count at lower bound', xlim=(0, 50))
    axes[1].legend(frameon=False)
    save_figure(fig, axes, figures / 'power_statistics.png')
    best = int(summary['best_update'])
    chosen = list(dict.fromkeys([0, 10, 20, 30, 40, 50, best]))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    tau = np.linspace(0, 1, 134)
    for u, s in enumerate(states):
        if u not in chosen:
            ax.plot(tau, s['power_W'], color='#B0B0B0', alpha=.4, lw=.6)
    for u in chosen:
        ax.plot(tau, states[u]['power_W'], lw=1.6, label=f'u{u}' + (' (best)' if u == best else ''))
    ax.set(xlabel='Normalized scan time', ylabel='Power (W)', xlim=(0, 1), ylim=(0, 700))
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, [ax], figures / 'power_trajectory.png')
    fig, axes = plt.subplots(2, 4, figsize=(17, 4.5))
    names = ['target', 'u00', 'u10', 'u20', 'u30', 'u40', 'u50', 'best']
    for ax, name in zip(axes.ravel(), names):
        a = validate_full(output / 'numpy' / f'morphology_{name}.npz')
        fields = _morphology_fields(a, 0)
        extent = (0, 520, 0, 100)
        for key in ('orientation_rgb', 'boundary_rgba'):
            ax.imshow(fields[key], origin='lower', interpolation='nearest', extent=extent, aspect='equal')
        ax.set(xlim=(0, 520), ylim=(0, 100), xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)', xticks=(0, 250, 500), yticks=(0, 50, 100))
        ax.set_title(str(a['labels'][0]), fontsize=10, pad=7)
        del a
    save_figure(fig, axes, figures / 'morphology.png')
    selected = {str(u): dict(total_loss=float(states[u]['total_loss']), **metrics[u]) for u in chosen}
    wd.base._atomic_json(output / 'reports/comparison.json', dict(best_update=best, selected_states=selected,
        u10_to_best_loss_change=float(states[best]['total_loss'] - states[10]['total_loss']),
        best_iou_update=int(np.argmax([m['target_melt_iou'] for m in metrics])),
        best_dice_loss_update=int(np.argmin([m['geometry_dice_loss'] for m in metrics])),
        best_boundary_mse_update=int(np.argmin([m['boundary_mse'] for m in metrics]))))
    print(json.dumps(dict(postprocess_complete=True, figures=str(figures))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    analyze(parser.parse_args().output_dir)
