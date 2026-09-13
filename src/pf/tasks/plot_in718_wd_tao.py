"""Offline IN718 TAO figures and descriptive metrics from retained YZ states."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.tasks.analyze_in718_nucleation_baseline import boundary_metrics
from src.pf.vgg_design.local_wd_density_loss import LocalWassersteinDensity


def panel(ax, image, title, *, q=False):
    extent = (0, 200, 200, 0) if q else (21.5, 178.5, 150.5, -.5)
    artist = ax.imshow(image, origin='upper', extent=extent, interpolation='nearest',
        cmap='viridis' if q else 'gray_r', vmin=0, vmax=1)
    ax.set(xlabel='y (µm)', ylabel='Depth (µm)', xlim=(22, 178), ylim=(150, 0))
    ax.text(0, 1.03, title, transform=ax.transAxes, ha='left', va='bottom')
    return artist


def style(axes):
    for ax in np.asarray(axes, dtype=object).flat:
        ax.tick_params(direction='in', top=False, right=False)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#202020')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--previous-run', type=Path)
    args = parser.parse_args()
    root = args.run
    config = json.loads((root/'config.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    with (root/'models.csv').open() as stream:
        history = list(csv.DictReader(stream))
    with np.load(config['frozen_config']['fixed_inputs'], allow_pickle=False) as saved:
        mask = saved['mask'].copy()
        target = saved['target_boundary'].copy()
    out = root/'preview'
    out.mkdir(exist_ok=False)
    (out/'figures').mkdir()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next(name for name in ('Arial', 'Helvetica', 'DejaVu Sans') if name in installed)
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'axes.labelsize': 14,
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font+':italic',
        'mathtext.bf': font+':bold', 'mathtext.fallback': 'stix',
        'axes.grid': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    visual = LocalWassersteinDensity(target[None],
        scales=dict(wd0=config['WD0'], density0=1.), density_enabled=False, vertical_flip=False)
    arrays = dict(target_boundary=target, mask=mask, bbox=np.asarray(case.BBOX, np.int32))
    experiment_metrics, _ = boundary_metrics(target, mask)
    rows = []
    for role in ('initial', 'best', 'final'):
        with np.load(root/'numpy'/f'{role}.npz', allow_pickle=False) as saved:
            eta = saved['eta_yz'].copy()
            iteration, u = int(saved['iteration']), saved['u'].copy()
            logged_raw = float(saved['raw_wd'])
            gradient_u = saved['gradient_u'].copy()
            assert str(saved['role']) == role and int(saved['schema_version']) == 1
        if eta.shape != (100, 100, 30) or eta.dtype != np.float32 or not np.isfinite(eta).all():
            raise ValueError('Invalid retained eta_YZ')
        soft = np.asarray(case.observation(eta, mask, beta=50))
        hard = np.asarray(case.observation(eta, mask, hard=True))
        q = np.sum(eta*eta, axis=-1)[::-1]
        metrics, _ = boundary_metrics(hard, mask)
        raw = float(visual.evaluate(soft[None], need_grad=False)['wd_raw'])
        np.testing.assert_allclose(raw, logged_raw, rtol=1e-6, atol=1e-7)
        point = next(row for row in history if int(row['model_update']) == iteration)
        metrics.update(role=role, iteration=iteration, u=u.tolist(), raw_wd=raw,
            gradient_u=gradient_u.tolist(), interior=bool(np.all((u > 0) & (u < 1))),
            normalized_loss=raw/config['WD0'], m_g=float(point['m_g']),
            kappa_g=float(point['kappa_g']), m_ratio=float(point['m_ratio']),
            kappa_ratio=float(point['kappa_ratio']),
            counts={name: int(point[name]) for name in
                    ('candidates', 'eligible', 'resolved', 'fired', 'blocked')},
            q_full_yz=dict(min=float(q.min()), median=float(np.median(q)), max=float(q.max()),
                           below_0p1_fraction=float(np.mean(q < .1))),
            wd_input=dict(shape=list(soft.shape), dtype=str(soft.dtype),
                          minimum=float(soft.min()), maximum=float(soft.max()), pixel_spacing_um=1.))
        rows.append(metrics)
        arrays.update({f'{role}_soft': soft, f'{role}_hard': hard, f'{role}_q': q})
    np.savez_compressed(out/'wd_inputs_and_q.npz', **arrays)
    for kind, filename in [('soft', 'wd_inputs_beta50.png'), ('hard', 'hard_boundaries.png')]:
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.), layout='constrained')
        for ax, image, label in zip(axes, [target]+[arrays[f'{r}_{kind}'] for r in
                ('initial', 'best', 'final')], ('Experiment', 'Initial', 'Best', 'Final')):
            panel(ax, image, label)
        style(axes)
        fig.savefig(out/'figures'/filename, dpi=600)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8., 4.), layout='constrained')
    for ax, role in zip(axes, ('initial', 'best')):
        artist = panel(ax, arrays[f'{role}_q'], role.title(), q=True)
    fig.colorbar(artist, ax=list(axes), shrink=.85, label=r'$q=\sum_i\eta_i^2$')
    style(axes)
    fig.savefig(out/'figures/q_initial_best.png', dpi=600)
    plt.close(fig)
    iteration = np.array([int(r['model_update']) for r in history])
    wd = np.array([float(r['raw_wd']) for r in history])
    fig, axes = plt.subplots(2, 2, figsize=(9., 7.), layout='constrained')
    values = [wd, np.minimum.accumulate(wd),
              [float(r['m_ratio']) for r in history], [float(r['kappa_ratio']) for r in history]]
    for ax, values, label in zip(axes.flat, values,
            ('Raw WD', 'Best-so-far WD', r'$m_g/m_0$', r'$\kappa_g/\kappa_0$')):
        ax.plot(iteration, values, color='#245D8B', lw=1.6, marker='o' if len(history)<6 else None)
        ax.set(xlabel='Accepted iteration', ylabel=label)
    style(axes)
    fig.savefig(out/'figures/calibration_history.png', dpi=600)
    plt.close(fig)
    result = dict(completed=True, source=str(root.resolve()), beta=50, denominator=config['WD0'],
        rows=rows, experiment_metrics=experiment_metrics, summary=summary,
        best_improvement_percent=100*(1-rows[1]['raw_wd']/rows[0]['raw_wd']),
        historical_probe=dict(m_g=.0008892260957509279, kappa_g=7.642268484708836e-10,
                              raw_wd=11.83349895477295),
        metric_definition='Existing fixed-mask hard-boundary pooled intercepts, descriptive only',
        full_pf_F=0, full_pf_G=0)
    if args.previous_run is not None:
        previous = json.loads((args.previous_run/'preview/metrics.json').read_text())
        assert previous['denominator'] == config['WD0'] and previous['beta'] == 50
        result['previous_bound_solution'] = previous['rows'][1]
        result['previous_run'] = str(args.previous_run.resolve())
        result['first_accepted'] = history[1] if len(history) > 1 else None
        with np.load(args.previous_run/'preview/wd_inputs_and_q.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['mask'], mask)
            np.testing.assert_array_equal(saved['target_boundary'], target)
            old_image = saved['best_soft'].copy()
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.), layout='constrained')
        for ax, image, label in zip(axes, (target, arrays['initial_soft'], old_image, arrays['best_soft']),
                ('Experiment', 'Initial', 'Previous bounds', 'New Best')):
            panel(ax, image, label)
        style(axes)
        fig.savefig(out/'figures/comparison_previous_bounds.png', dpi=600)
        plt.close(fig)
    case.write_json(out/'metrics.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
