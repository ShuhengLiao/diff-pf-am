"""Offline task figures and a compact four-task TAO comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from mirror_d1_evaluator import write_csv, write_json
from unified_target_figures import style, save, morphology, EXTENT


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k].copy() for k in data.files}


def horizon_summary(models):
    losses = {int(r['model_update']):float(r['raw_wd']) for r in models}
    before = min(v for i,v in losses.items() if i <= 50)
    best_update = min(losses, key=losses.get)
    best = losses[best_update]
    reached_50 = 50 in losses
    return dict(wd_u50=losses.get(50), wd_u100=losses.get(100),
        best_0_50=before if reached_50 else None, best_0_100=best,
        actual_final_update=max(losses), late_best_improved=reached_50 and best < before,
        late_improvement_raw=before-best if reached_50 else None,
        late_improvement_percent=100*(before-best)/before if reached_50 and before else None)


def plot_task(out, task, target_path):
    import matplotlib.pyplot as plt
    from src.pf.calibration.boundary import hard_boundary_from_ids, EDGE_CENTERED_RENDERER

    out = Path(out)
    summary = json.loads((out/'summary.json').read_text())
    prefix = summary.get('state_prefix', 'u')
    models = list(csv.DictReader((out/'models.csv').open()))
    extended = summary.get('max_model_updates', 50) > 50
    horizon = horizon_summary(models) if extended else None
    trials = [r for r in csv.DictReader((out/'evaluations.csv').open())
              if r['kind'] == 'F' and r['cache_hit'] == 'False']
    style()
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.4))
    x = np.array([int(r['model_update'] if extended else r['evaluation']) for r in models])
    for ax, key, label in zip(axes, ('raw_wd','normalized_wd'), ('Raw WD', 'WD / WD$_0$'), strict=True):
        wd = np.array([float(r[key]) for r in models])
        if not extended:
            ax.scatter([int(r['evaluation']) for r in trials], [float(r[key]) for r in trials],
                       color='#999999', alpha=.4, s=12, label='F-only trial')
        ax.plot(x, wd, 'o-', color='#2679ac', markersize=3, label='TAO model')
        ax.step(x, np.minimum.accumulate(wd), where='post', color='#222222', linestyle='--', label='Model best')
        ax.set(xlabel='Model update' if extended else 'Production call (F + G)', ylabel=label)
        if extended:
            ax.axvline(50, color='#888888', linestyle=':', label='u50')
            ax.set_xlim(0, summary['max_model_updates'])
        ax.legend(frameon=False, fontsize=8)
    save(fig, axes, out/'figures/wd_trajectory.png')
    fresh_sketch = task == 'sketch' and summary.get('fresh_target', False)
    if extended and not horizon['late_best_improved'] and not fresh_sketch:
        return

    initial = read(out/f'numpy/{prefix}00.npz')
    best = read(out/f'numpy/{prefix}{summary["best_update"]:02d}.npz')
    target = read(target_path)
    fig, axes = plt.subplots(1, 3, figsize=(14, 2.35))
    for ax, data, label in zip(axes[:2], (initial,best),
            ('Restart r0' if prefix == 'r' else 'Initial',
             'Designed Best' if fresh_sketch else 'TAO Best'), strict=True):
        if task == 'sandwich' and prefix != 'r':
            ids = data['eta_xz'].argmax(-1)
            ax.imshow(data['colors'][ids], origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
            edges = np.asarray(hard_boundary_from_ids(ids, boundary_renderer=EDGE_CENTERED_RENDERER))
            rgba = np.zeros((*edges.shape,4), np.float32); rgba[...,3] = edges
            ax.imshow(rgba, origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
            ax.set_title(label, loc='left', fontsize=11)
        else:
            morphology(ax, data, label)
    ax = axes[2]
    if task in ('sketch','sandwich'):
        img = 1-target['boundary'] if task == 'sketch' else target['morphology_rgb_feathered']
        ax.imshow(img, cmap='gray' if task == 'sketch' else None, vmin=0, vmax=1,
                  origin='lower', extent=EXTENT, interpolation='nearest', aspect='equal')
        ax.set_title('Target V4' if fresh_sketch else 'Target', loc='left', fontsize=11)
    else:
        morphology(ax, target, 'Target')
    for ax in axes:
        ax.set(xlim=(0,520), ylim=(0,100), xticks=(0,260,520), yticks=(0,50,100), xlabel=r'$x$ (µm)', ylabel=r'$z$ (µm)')
    save(fig, axes, out/'figures/ipf_comparison.png')
    if extended:
        return
    control = read(out/'numpy/controller.npz')
    final = len(models)-1
    indices = sorted({0, final, summary['best_update']} | set(range(10,final+1,10)))
    fig, ax = plt.subplots(figsize=(7,3.5))
    for i in indices:
        state = read(out/f'numpy/{prefix}{i:02d}.npz')
        roles = [s for s,j in [('Initial',0),('Best',summary['best_update']),('Final',final)] if i == j]
        ax.plot(control['basis_tau'], state['power_W'], label=f'{prefix}{i}'+(' ('+', '.join(roles)+')' if roles else ''))
    ax.set(xlabel='Normalized scan time', ylabel='Power (W)', xlim=(0,1), ylim=(0,800))
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, [ax], out/'figures/power.png')


def compare_suite(root):
    import matplotlib.pyplot as plt
    manifest=json.loads((root/'reports/submission.json').read_text())
    if manifest.get('max_updates', 50) > 50:
        rows=[]
        for job in manifest['jobs']:
            out=root/job['task']/'output'
            s=json.loads((out/'summary.json').read_text())
            models=list(csv.DictReader((out/'models.csv').open()))
            h=horizon_summary(models)
            rows.append(dict(task=job['task'], continuation_method=job['continuation_method'],
                initial=s['initial_raw_wd'], wd_u50=h['wd_u50'], best_0_50=h['best_0_50'],
                wd_u100=h['wd_u100'], final=s['current_raw_wd'],
                final_update=h['actual_final_update'], best_0_100=h['best_0_100'],
                best_update=min(models,key=lambda r:float(r['raw_wd']))['model_update'],
                late_improvement_raw=h['late_improvement_raw'],
                late_improvement_percent=h['late_improvement_percent'],
                F=s['F'], G=s['G'], seconds=s['wall_seconds'],
                thermal_only=s.get('thermal_only'), thermal_seconds=s.get('thermal_seconds'),
                stop_reason=s['stop_reason'], native_reason=s['native']['reason_name']))
        write_csv(root/'comparison.csv', rows)
        write_json(root/'comparison.json', rows)
        return
    references={j['task']:j['baseline_reference'] for j in manifest['jobs']}
    rows=[]
    for task in ('sketch','sandwich','recover','mirror'):
        s=json.loads((root/task/'output/summary.json').read_text())
        rows.append(dict(task=task, initial=s['initial_raw_wd'], best=s['model_best_raw_wd'],
            final=s['current_raw_wd'], best_update=s['best_update'], improvement=s['improvement_percent'],
            F=s['F'], G=s['G'], cache_hits=s['cache_hits'], seconds=s['wall_seconds'], stop_reason=s['stop_reason'],
            baseline_best=references[task]['best_raw_wd'],
            baseline_zero_displacement_records=references[task]['zero_displacement_records']))
    write_csv(root/'comparison.csv', rows); write_json(root/'comparison.json', rows)
    style(); fig,ax=plt.subplots(figsize=(9,3.6)); x=np.arange(4)
    for offset,key,label,color in [(-.24,'initial','Initial','#999999'),(0,'best','TAO Best','#2679ac'),(.24,'final','TAO Final','#444444')]:
        ax.bar(x+offset,[r[key] for r in rows],width=.24,label=label,color=color)
    ax.set(xticks=x,xticklabels=[r['task'].title() for r in rows],ylabel='Raw WD')
    ax.legend(frameon=False); (root/'figures').mkdir(exist_ok=True)
    save(fig,[ax],root/'figures/overview.png')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--task',choices=('sketch','sandwich','recover','mirror'))
    p.add_argument('--target',type=Path)
    a=p.parse_args()
    if a.suite_root:
        compare_suite(a.suite_root)
    else:
        plot_task(a.output_dir,a.task,a.target)
