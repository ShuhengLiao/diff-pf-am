"""One post-plateau trajectory comparison, without simulation fields."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from mirror_d1_evaluator import write_csv
from unified_target_figures import style, save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reference-models',type=Path,required=True)
    a=p.parse_args()
    import matplotlib.pyplot as plt
    style()
    fig,ax=plt.subplots(figsize=(7,4))
    rows=[]
    for m,color in zip((1,2,3),('#2679ac','#de8f05','#029e73')):
        out=a.root/f'm{m}'/'output'
        s=json.loads((out/'summary.json').read_text())
        models=list(csv.DictReader((out/'models.csv').open()))
        x=np.array([int(r['model_update']) for r in models])
        y=np.array([float(r['raw_wd']) for r in models])
        ax.plot(x,y,'o-',color=color,markersize=4,label=f'm={m} (fresh)')
        crossed=np.flatnonzero(y<=22.874683380126953*.99)
        if len(crossed):
            i=crossed[0];ax.scatter(x[i],y[i],marker='*',s=115,color=color,zorder=4)
        rows.append(dict(m=m,initial_wd=s['initial_raw_wd'],best_wd=s['model_best_raw_wd'],
            best_update=s['best_update'],final_wd=s['current_raw_wd'],F=s['F'],G=s['G'],
            stop_reason=s['stop_reason']))
    reference=list(csv.DictReader(a.reference_models.open()))[25:37]
    y=np.array([float(r['raw_wd']) for r in reference])
    ax.plot(np.arange(11),y[:11],color='#666666',label='m=5 (existing continuation)')
    ax.plot([10,11],y[10:12],'--o',color='#999999',markersize=4,label='Existing m=5, update +11')
    ax.axhline(22.874683380126953*.99,color='#999999',linestyle=':',label='1% decrease threshold')
    ax.set(xlabel='Model updates after u25',ylabel='Raw WD',xlim=(-.1,11.2),xticks=range(12))
    ax.legend(frameon=False,fontsize=8)
    (a.root/'figures').mkdir(exist_ok=True)
    save(fig,[ax],a.root/'figures/trajectory.png')
    write_csv(a.root/'comparison.csv',rows)


if __name__=='__main__':
    main()
