"""Offline Recover time curves and saved Initial/Best/Target XZ morphology."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
import numpy as np

COLORS = dict(gradient='#22A7B8', bo='#454F56', ga='#90999F')
LABELS = dict(gradient='Gradient', bo='BO', ga='GA')
BUDGET = 50400.
WD0 = 15.696443557739258


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ('Arial', 'Helvetica', 'DejaVu Sans') if f in fonts)
    plt.rcParams.update({'font.family': family, 'font.size': 7,
        'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'legend.fontsize': 6.5, 'axes.linewidth': .8, 'axes.edgecolor': '#30363B',
        'text.color': '#30363B', 'axes.labelcolor': '#30363B',
        'xtick.color': '#30363B', 'ytick.color': '#30363B',
        'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.grid': False,
        'xtick.top': False, 'ytick.right': False, 'pdf.fonttype': 42,
        'svg.fonttype': 'none', 'mathtext.fontset': 'custom', 'mathtext.rm': family,
        'mathtext.it': f'{family}:italic', 'mathtext.bf': f'{family}:bold',
        'mathtext.fallback': 'stix', 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def history_curve(folder):
    config = json.loads((folder / 'summary.json').read_text())
    models = read_rows(folder / 'models.csv')
    limit = int(next(r['evaluation'] for r in models if int(r['model_update']) == 50))
    offset = config['compile_seconds']
    rows = [r for r in read_rows(folder / 'evaluations.csv')
            if int(r['evaluation']) <= limit and float(r['wall_seconds']) + offset <= BUDGET]
    return ([0.] + [float(r['wall_seconds']) + offset for r in rows] + [BUDGET],
            [1.] + [float(r['raw_wd']) / WD0 for r in rows] + [float(rows[-1]['raw_wd']) / WD0])


def run_curve(folder):
    rows = [r for r in read_rows(folder / 'evaluations.csv') if r['within_budget'] == 'True']
    x = [0.] + [float(r['wall_seconds']) for r in rows]
    y = [1.] + [float(r['normalized_loss']) for r in rows]
    summary = folder / 'summary.json'
    if summary.exists() and json.loads(summary.read_text())['stop_reason'] == 'wall_time_budget_reached':
        x.append(BUDGET)
        y.append(min(y))
    return x, y


def save(fig, stem):
    fig.savefig(stem.with_suffix('.png'), dpi=600)
    fig.savefig(stem.with_suffix('.pdf'))
    plt.close(fig)


def morphology(run, target, out):
    paths = [run / 'numpy/initial_xz.npz', run / 'numpy/best_xz.npz', target]
    if not all(p.exists() for p in paths):
        return
    fig, axes = plt.subplots(3, 1, figsize=(100 / 25.4, 79 / 25.4))
    fig.subplots_adjust(left=.12, right=.98, bottom=.12, top=.96, hspace=.32)
    for ax, path, label in zip(axes, paths, ('Initial', 'Best', 'Target')):
        with np.load(path, allow_pickle=False) as data:
            eta = data['eta_xz']
            ids = eta.argmax(axis=-1)
            temperature = data['maximum_temperature_xz']
            melted = temperature >= float(data['liquidus_temperature'])
            colors = data['colors']
        nz, nx = ids.shape
        rgb = np.ones((nz, nx, 3))
        rgb[melted] = colors[ids[melted]]
        ax.imshow(rgb, extent=(0, 520, 0, 100), origin='lower', interpolation='nearest')
        z, x = np.nonzero(ids[:, :-1] != ids[:, 1:])
        vertical = np.stack([np.column_stack(((x + 1) * 520 / nx, z * 100 / nz)),
                             np.column_stack(((x + 1) * 520 / nx, (z + 1) * 100 / nz))], axis=1)
        z, x = np.nonzero(ids[:-1] != ids[1:])
        horizontal = np.stack([np.column_stack((x * 520 / nx, (z + 1) * 100 / nz)),
                               np.column_stack(((x + 1) * 520 / nx, (z + 1) * 100 / nz))], axis=1)
        ax.add_collection(LineCollection(np.concatenate([vertical, horizontal]), colors='black', linewidths=.3))
        ax.set(xlim=(0, 520), ylim=(0, 100), ylabel='$z$ (μm)', xticks=(0, 260, 520), yticks=(0, 100))
        ax.text(.01, 1.05, label, transform=ax.transAxes, fontsize=6.5)
    axes[-1].set_xlabel('$x$ (μm)')
    save(fig, out / 'morphology')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', default=[])
    parser.add_argument('--history', type=Path)
    parser.add_argument('--target', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    curves = []
    if args.history:
        curves.append(('gradient', *history_curve(args.history)))
    for run in args.run:
        method = json.loads((run / 'config.json').read_text())['method']
        curves.append((method, *run_curve(run)))
    fig, ax = plt.subplots(figsize=(90 / 25.4, 65 / 25.4))
    fig.subplots_adjust(left=.18, right=.97, bottom=.18, top=.96)
    plot_rows = []
    for method, seconds, losses in curves:
        best = np.minimum.accumulate(losses)
        ax.step(np.asarray(seconds) / 3600, best, where='post', color=COLORS[method],
                label=LABELS[method], linewidth=1., linestyle='--' if method == 'ga' else '-')
        plot_rows.extend(dict(method=method, wall_seconds=t, best_normalized_loss=float(v))
                         for t, v in zip(seconds, best))
    ax.set(xlabel='Wall time (h)', ylabel='Best normalized loss', xlim=(0, 14))
    ax.legend(frameon=False)
    save(fig, args.output / 'loss_walltime')
    with (args.output / 'loss_walltime.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method', 'wall_seconds', 'best_normalized_loss'])
        writer.writeheader()
        writer.writerows(plot_rows)
    if len(args.run) == 1 and args.target:
        morphology(args.run[0], args.target, args.output)


if __name__ == '__main__':
    main()
