"""Extract small plotting archives from retained results. NumPy only; never runs PF."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def projection(path, expected=None):
    with np.load(path, allow_pickle=False) as a:
        shape = tuple(a['shape_zyx'])
        index = int(a['xz_index'])
        if 'eta_xz' in a:
            eta = a['eta_xz']
        else:
            eta = a['eta'].reshape((*shape, -1))[:, index]
        if eta.shape[:2] != (50, 260) or not np.isfinite(eta).all():
            raise ValueError(f'Invalid native XZ: {path}')
        np.testing.assert_allclose(a['spacing_mm'], [.002]*3, atol=1e-10, rtol=0)
        if expected is not None:
            key = 'candidate_updates' if 'candidate_updates' in a else 'update'
            if int(np.asarray(a[key]).reshape(-1)[0]) != int(expected['update']):
                raise ValueError(f'Morphology/update mismatch: {path}')
            key = 'power_schedules_W' if 'power_schedules_W' in a else 'power_W'
            np.testing.assert_array_equal(np.asarray(a[key]).reshape(-1), expected['power_W'])
        color_key = 'colors' if 'colors' in a else 'orientation_colors'
        return {'dominant': eta.argmax(-1), 'colors': a[color_key],
                'eta_dtype': np.asarray(str(eta.dtype)), 'source': np.asarray(str(path))}


def collect(args):
    run = args.run_dir
    summary = json.loads((run/'reports/summary.json').read_text())
    paths = sorted((run/'numpy').glob('u[0-9][0-9].npz'))
    states = [read(p) for p in paths]
    updates = np.array([int(s['update']) for s in states])
    np.testing.assert_array_equal(updates, np.arange(len(states)))
    totals = np.array([float(s['total_loss']) for s in states])
    if not np.isfinite(totals).all():
        raise ValueError('Nonfinite trajectory')
    best = int(totals.argmin())
    if best != summary['best_update']:
        raise ValueError('Summary best disagrees with minimum total')
    if summary['complete'] and updates[-1] != summary['completed_updates']:
        raise ValueError('Incomplete terminal archive')
    result = {'schema_version': np.int32(1), 'updates': updates, 'best': np.int32(best),
              'complete': np.bool_(summary['complete']), 'source_run': np.asarray(str(run)),
              'total_loss': totals, 'power_W': np.stack([s['power_W'] for s in states]),
              'q': np.stack([s['q'] for s in states]), 'source_states': np.asarray([str(p) for p in paths])}
    for key in ['wd_normalized','density_normalized','boundary_mse']:
        if all(key in s for s in states):
            result[key] = np.array([float(s[key]) for s in states])
    # Recover has MSE in its independent metrics, rather than its lightweight states.
    metrics = run/'reports/independent_metrics.csv'
    if 'boundary_mse' not in result and metrics.exists():
        import csv
        rows = list(csv.DictReader(metrics.open()))
        np.testing.assert_array_equal([int(r['update']) for r in rows], updates)
        result['boundary_mse'] = np.array([float(r['boundary_mse']) for r in rows])
    for role,u in [('init',0),('best',best),('final',int(updates[-1]))]:
        name = 'best' if role == 'best' else f'u{u:02d}'
        path = args.morphology_dir/f'{args.morphology_prefix}{name}.npz'
        if role == 'best' and not path.exists():
            path = args.morphology_dir/f'{args.morphology_prefix}u{u:02d}.npz'
        if role == 'final' and not path.exists() and not summary['complete']:
            result['final_projection_missing'] = np.bool_(True)
            continue
        p = projection(path,states[u])
        for key,value in p.items():
            result[f'{role}_{key}'] = value
    if args.target:
        with np.load(args.target,allow_pickle=False) as a:
            if 'dominant_roi' in a:
                result['target_dominant'] = a['dominant_roi']
                result['target_colors'] = a['colors']
                result['target_source'] = np.asarray(str(args.target))
            else:
                for key,value in projection(args.target).items():
                    result[f'target_{key}'] = value
    result['power_semantics'] = np.asarray('Saved power_W: 134 active thermal-solver power samples; no spline refitting')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**result)
    print(json.dumps({'output':str(args.output),'complete':bool(result['complete']),'best':best,
                      'final':int(updates[-1]),'best_total':totals[best],'final_total':totals[-1]}),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--morphology-dir',type=Path,required=True)
    p.add_argument('--morphology-prefix',default='')
    p.add_argument('--target',type=Path)
    p.add_argument('--output',type=Path,required=True)
    collect(p.parse_args())
