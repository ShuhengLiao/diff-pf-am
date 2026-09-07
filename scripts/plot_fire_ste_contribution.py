"""Export the requested gradient, power-direction, and Fit-cosine comparisons."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import figure_style, save_figure

MODES = ('time','fire','joint')
LABELS = ('Time-only','Fire difference','Joint')
COLORS = ('#0072B2','#D55E00','#009E73')


def write_csv(path, rows):
    if path.exists():
        raise FileExistsError(path)
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=tuple(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot(root):
    figure_style()
    import matplotlib.pyplot as plt
    entries = []
    for path in sorted(root.glob('*/reports/run.json')):
        report = json.loads(path.read_text())
        with np.load(path.parent.parent/'numpy/decomposition.npz',allow_pickle=False) as archive:
            arrays = {k:archive[k] for k in archive.files}
        entries.append((path.parent.parent,report,arrays))
    if not entries:
        raise ValueError('no accepted gradient decompositions')
    limits = {}
    for prefix in ('g_', 'dP_'):
        values = np.concatenate([a[prefix+mode] for _,_,a in entries for mode in MODES])
        lo,hi = float(values.min()),float(values.max())
        padding = .08 * (hi-lo if hi>lo else 1.)
        limits[prefix] = (lo-padding,hi+padding)
    reports = root/'reports'
    reports.mkdir(exist_ok=True)
    summary,components,gradient_rows,power_rows,forward_rows = [],[],[],[],[]
    for directory,report,a in entries:
        state = report['case']['state']
        summary.extend(report['rows'])
        components.append(dict(state=state,**report['component_cosines']))
        for i in range(len(a['q'])):
            gradient_rows.append(dict(state=state,component=i+1,
                **{f'g_{mode}':float(a[f'g_{mode}'][i]) for mode in MODES},
                **{f'sign_{mode}':int(a[f'sign_{mode}'][i]) for mode in MODES}))
        for i in range(len(a['dP_time'])):
            power_rows.append(dict(state=state,bin=i+1,power_scale_W=float(a['scale']),
                **{f'dP_{mode}':float(a[f'dP_{mode}'][i]) for mode in MODES}))
        figures = directory/'figures'
        figures.mkdir(exist_ok=True)
        for prefix,xlabel,ylabel,name in (
                ('g_','Control point',r'$q$ gradient','q_gradients.png'),
                ('dP_','Power bin','Power direction (W)','power_directions.png')):
            destination = figures/name
            if destination.exists():
                raise FileExistsError(destination)
            fig,ax = plt.subplots(figsize=(5.0,2.8))
            for mode,label,color in zip(MODES,LABELS,COLORS,strict=True):
                values = a[prefix+mode]
                x = np.arange(1,len(values)+1)
                ax.plot(x,values,color=color,label=label,
                        linewidth=2.2 if mode=='time' else 1.4,
                        linestyle='--' if mode=='time' else '-',
                        marker='o' if prefix=='g_' and mode=='time' else None,
                        markersize=4,markerfacecolor='white')
            xlim = (.8,len(values)+.2) if prefix=='g_' else (1,len(values))
            ax.set(xlabel=xlabel,ylabel=ylabel,xlim=xlim,ylim=limits[prefix])
            if prefix=='g_':
                ax.set_xticks([1,3,5,7,9,12])
            ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.19),fontsize=8)
            save_figure(fig,[ax],destination)
        for path in sorted((directory/'reports').glob('forward_*.json')):
            forward_rows.extend(dict(state=state,**row) for row in json.loads(path.read_text()))
    fit = [entry for entry in entries if entry[1]['case']['kind']!='mirror']
    if fit:
        folder = root/'figures'
        folder.mkdir(exist_ok=True)
        destination = folder/'fit_cosines.png'
        if destination.exists():
            raise FileExistsError(destination)
        fig,axes = plt.subplots(1,2,figsize=(6.0,2.8),sharey=True)
        for ax,key,xlabel in zip(axes,('fit_cosine','power_fit_cosine'),('q space','Power space'),strict=True):
            x = np.arange(len(fit))
            for j,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS,strict=True)):
                values=[next(r[key] for r in entry[1]['rows'] if r['mode']==mode) for entry in fit]
                values=[np.nan if value is None else value for value in values]
                ax.bar(x+(j-1)*.23,values,width=.21,color=color,label=label)
            ax.set_xticks(x,[e[1]['case']['state'].replace('w',' W') for e in fit])
            ax.set(xlabel=xlabel,ylim=(-1.05,1.05))
        axes[0].set_ylabel('Cosine with Fit')
        axes[0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(0,1.2),fontsize=8)
        save_figure(fig,axes,destination)
    write_csv(reports/'gradient_summary.csv',summary)
    write_csv(reports/'component_cosines.csv',components)
    write_csv(reports/'q_gradients.csv',gradient_rows)
    write_csv(reports/'power_directions.csv',power_rows)
    if forward_rows:
        write_csv(reports/'directional_forwards.csv',forward_rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    plot(p.parse_args().root)
