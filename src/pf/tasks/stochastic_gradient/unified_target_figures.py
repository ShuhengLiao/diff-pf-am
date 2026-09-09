"""Offline figures for the two unified full-domain designs."""
from pathlib import Path

import numpy as np

EXTENT = (0., 520., 0., 100.)


def style():
    import matplotlib as mpl
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Arial', 'Helvetica', 'Liberation Sans') if f in available), 'DejaVu Sans')
    mpl.rcParams.update({'font.family': font, 'font.size': 10, 'axes.labelsize': 11,
        'axes.grid': False, 'axes.facecolor': 'white', 'figure.facecolor': 'white',
        'axes.edgecolor': '#222222', 'text.color': '#222222', 'axes.labelcolor': '#222222',
        'xtick.color': '#222222', 'ytick.color': '#222222', 'lines.linewidth': 1.6,
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font + ':italic',
        'mathtext.cal': font, 'mathtext.bf': font + ':bold', 'mathtext.fallback': 'stix',
        'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def save(fig, axes, path):
    import matplotlib.pyplot as plt
    from figures.icces_figs.plot_style import apply_relative_frame_style

    fig.tight_layout(pad=.7)
    apply_relative_frame_style(axes)
    fig.savefig(path, dpi=600, facecolor='white', bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def morphology(ax, state, label):
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER

    eta = state['eta_xz']
    ids = eta.argmax(-1)
    assert ids.shape == (50, 260)
    rgb = np.ones((*ids.shape, 3), np.float32)
    melted = state['maximum_temperature_xz'] >= state['liquidus_temperature']
    rgb[melted] = state['colors'][ids[melted]]
    ax.imshow(rgb, origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
    edges = np.asarray(hard_boundary_from_ids(ids, boundary_renderer=EDGE_CENTERED_RENDERER))
    assert edges.shape == (101, 521)
    black = np.zeros((*edges.shape, 4), np.float32)
    black[..., 3] = edges
    ax.imshow(black, origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
    ax.set(xlim=(0, 520), ylim=(0, 100), xticks=(0, 260, 520), yticks=(0, 50, 100),
           xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)')
    ax.set_title(label, loc='left', fontsize=11, pad=7)


def plot_results(run, args):
    import matplotlib.pyplot as plt

    paths = sorted((args.output_dir/'numpy').glob('w[0-9][0-9].npz'))
    if not paths:
        return
    style()
    states = [run.mirror.read(p) for p in paths]
    if any('maximum_temperature_xz' not in s for s in states):
        raise RuntimeError('Accepted state has incomplete thermal archive')
    assert [int(s['update']) for s in states] == list(range(len(states)))
    best = int(np.argmin([float(s['wd_raw']) for s in states]))
    target = run.mirror.read(args.target_archive)
    dest = args.output_dir/'figures'
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.35))
    for ax, state, label in zip(axes, (states[0], states[best], target),
            ('Original Init', f'LBFGSB Best ({args.task[0]}{best})', 'Target'), strict=True):
        morphology(ax, state, label)
    save(fig, axes, dest/'ipf_comparison.png')
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.5))
    for ax, key, label in zip(axes, ('wd_raw', 'wd_normalized'), ('WD', r'WD / WD$_0$'), strict=True):
        ax.plot(range(len(states)), [float(s[key]) for s in states], marker='o', markersize=3)
        ax.set(xlabel='Accepted update', ylabel=label)
    save(fig, axes, dest/'loss.png')
    control = run.mirror.read(args.output_dir/'numpy/controller.npz')
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i in sorted({0, best, len(states)-1} | set(range(10, len(states), 10))):
        roles = [name for name, index in [('Initial', 0), ('Best', best), ('Final', len(states)-1)] if index == i]
        label = f'{args.task[0]}{i}' + (' (' + ', '.join(roles) + ')' if roles else '')
        ax.plot(control['basis_tau'], states[i]['power_W'], label=label)
    ax.set(xlabel='Normalized scan time', ylabel='Power (W)', xlim=(0, 1), ylim=(0, 800))
    ax.legend(frameon=False, ncol=2, fontsize=9)
    save(fig, [ax], dest/'power.png')


def plot_initial_power(controls, power, path):
    import matplotlib.pyplot as plt

    style()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(controls['basis_tau'], np.full(134, 150.), color='#222222', label='150 W reference')
    ax.plot(controls['basis_tau'], power, '--', color='#2679ac', label='100D initial')
    ax.set(xlabel='Normalized scan time', ylabel='Power (W)', xlim=(0, 1), ylim=(140, 160))
    ax.legend(frameon=False)
    save(fig, [ax], path)
