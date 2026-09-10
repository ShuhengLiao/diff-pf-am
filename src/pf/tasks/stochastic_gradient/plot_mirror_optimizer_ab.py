"""One offline WD trajectory and a small numerical comparison for Mirror A/B."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mirror_d1_evaluator import write_json
from unified_target_figures import style, save


def compare(root):
    import matplotlib.pyplot as plt

    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    comparison = {}
    for ax, task, label in zip(axes, ('tao', 'mma'), ('TAO BQNLS', 'NLopt MMA'), strict=True):
        output = root/task/'output'
        summary = json.loads((output/'summary.json').read_text())
        assert summary['finished']
        with (output/'models.csv').open() as stream:
            models = list(csv.DictReader(stream))
        with (output/'evaluations.csv').open() as stream:
            events = list(csv.DictReader(stream))
        x = np.array([int(m['evaluation']) for m in models])
        wd = np.array([float(m['raw_wd']) for m in models])
        trials = [r for r in events if r['kind'] == 'F' and r['cache_hit'] == 'False']
        ax.scatter([int(r['evaluation']) for r in trials], [float(r['raw_wd']) for r in trials],
                   s=15, color='#999999', alpha=.65, label='F-only trial', zorder=2)
        ax.plot(x, wd, 'o-', color='#2679ac', markersize=4,
                label=f'{label} model ({summary["F"]}F, {summary["G"]}G)', zorder=3)
        ax.step(x, np.minimum.accumulate(wd), where='post', color='#222222',
                linestyle='--', label='Model best', zorder=4)
        ax.set(xlabel='Production call (F + G)', ylabel='Raw WD')
        ax.legend(frameon=False, fontsize=8)
        recovered = False
        for i in range(2, len(wd)):
            if wd[i] > wd[i-1] and wd[i-1] < wd[0] and np.any(wd[i+1:] < wd[:i].min()):
                recovered = True
        comparison[task] = dict(summary,
            model_improvement_percent=100*(wd[0]-wd.min())/wd[0],
            evaluated_improvement_percent=100*(wd[0]-summary['evaluated_best_raw_wd'])/wd[0],
            nonmonotone_recovery=recovered,
            model_strictly_decreasing=bool(np.all(np.diff(wd) < 0)))
    (root/'figures').mkdir(exist_ok=True)
    save(fig, axes, root/'figures/wd_trajectory.png')
    write_json(root/'comparison.json', comparison)
    return comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    compare(parser.parse_args().root)
