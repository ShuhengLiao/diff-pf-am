"""Recover completed optimization archives from retained eta; never run PF."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.pf.tasks.stochastic_gradient import run_bspline_dists_region_vgg_10step_2um as runner
from src.pf.tasks.stochastic_gradient.analyze_bspline_dists_region_vgg_2um import export_morphology_metadata
from src.pf.ss316l_design.problem import _cell_centers
from src.pf.ss316l_design.roi_vgg_design import make_differentiable_temperature
from src.pf.tasks.screen_ss316l_design_x_domain import FULL_SHAPE_ZYX, _crop_flat


def recover(ab_root, run_root):
    base = runner.geometry.read_arrays(ab_root / 'runs/01_gpu0_rectangular/numpy/morphology_forward_states.npz')
    summary = json.loads((run_root / 'reports/summary.json').read_text())
    cfg = summary['configuration']
    counts = summary['counts']
    if summary['completed_updates'] != 10 or counts['value_gradient_completed'] != 10 or counts['terminal_forward_completed'] != 1:
        raise RuntimeError('STOP: optimization did not reach its terminal state')
    output = run_root / 'numpy/morphology_forward_states.npz'
    if output.exists():
        raise FileExistsError(output)
    target = runner.geometry.read_arrays(Path(cfg['target']['path']))
    shape = tuple(base['shape_zyx']); index = int(base['xz_index'])
    points = _crop_flat(_cell_centers(FULL_SHAPE_ZYX), FULL_SHAPE_ZYX, shape)
    temperature = make_differentiable_temperature(points, 134, kernel='separable', shape_zyx=shape, fixed_velocity_mm_per_s=700.)
    thermal = jax.jit(lambda power: runner.streaming_temperature_maximum(temperature, power, cfg['physics']['n_steps']))
    best = int(summary['best_update']); updates = (0, best, 10)
    retained_paths = {0: 'initial_eta.npz', best: 'best_eta.npz', 10: 'final_eta.npz'}
    states, checks = {}, {}
    for i in dict.fromkeys(updates):
        small = runner.geometry.read_arrays(run_root / f'numpy/u{i:02d}.npz')
        retained = runner.geometry.read_arrays(run_root / 'numpy' / retained_paths[i])
        if any(not np.array_equal(small[k], retained[k]) for k in ('q', 'power_W', 'update')):
            raise RuntimeError('STOP: actual eta association mismatch')
        eta = retained['eta']
        boundary = runner.boundary_from_xz(eta.reshape((*shape, -1))[:, index], tuple(cfg['loss']['fixed_bbox']), cfg['loss']['boundary_beta'])
        error = float(np.max(np.abs(boundary - small['boundary'])))
        if error > 1e-6:
            raise RuntimeError(f'STOP: retained eta boundary mismatch {i}: {error}')
        cache = run_root / f'numpy/recovered_temperature_u{i:02d}.npz'
        if i == 0:
            if not np.array_equal(base['candidate_q'][0], small['q']) or not np.allclose(base['power_schedules_W'][0], small['power_W'], rtol=0, atol=1e-4):
                raise RuntimeError('STOP: Initial temperature association mismatch')
            maximum = base['maximum_temperature'][0]
        elif cache.exists():
            saved = runner.geometry.read_arrays(cache)
            if not np.array_equal(saved['power_W'], small['power_W']):
                raise RuntimeError('STOP: thermal cache association mismatch')
            maximum = saved['maximum_temperature']
        else:
            maximum = np.asarray(thermal(jnp.asarray(small['power_W']))).reshape(base['maximum_temperature'][0].shape)
            runner.geometry.save_arrays(cache, {'maximum_temperature': maximum, 'power_W': small['power_W']})
        check = runner.geometry.temperature_parity(maximum.reshape(shape)[:, index], small['maximum_temperature_xz'])
        if not check['passed']:
            raise RuntimeError(f'STOP: thermal parity failed {i}: {check}')
        checks[str(i)] = {'boundary_max_abs': error, 'thermal': check}
        states[i] = (eta, maximum, small)
        print(json.dumps({'recovered_update': i, 'checks': checks[str(i)]}), flush=True)
    values = dict(base)
    values.update(eta=np.stack([states[i][0] for i in updates] + [target['eta']]),
                  maximum_temperature=np.stack([states[i][1] for i in updates] + [target['maximum_temperature']]),
                  labels=np.asarray(['Initial u0', f'Best u{best}', 'Final u10', 'Target']),
                  candidate_updates=np.asarray(updates, np.int32),
                  candidate_q=np.stack([states[i][2]['q'] for i in updates]),
                  candidate_control_values_W=np.stack([states[i][2]['q'] for i in updates]) * np.float32(700),
                  power_schedules_W=np.stack([states[i][2]['power_W'] for i in updates] + [target['P_active']]).astype(np.float32),
                  eta_source=np.asarray('actual optimization forward auxiliary output'),
                  temperature_sources=np.asarray(['matched retained Initial archive' if i == 0 else 'original thermal model from actual FP32 power; no PF' for i in updates] + ['frozen target archive']))
    runner.geometry.save_arrays(output, values)
    runner.normalized.load_morphology_archive(output)
    export_morphology_metadata(output, run_root / 'numpy/morphology_metadata.npz')
    report = {'complete': True, 'original_status': summary['status'], 'original_error': summary.get('error'),
              'pf_forward_calls': 0, 'checks': checks, 'archive': str(output),
              'fixes': ['JIT boundary read-back, same 1e-6 tolerance', 'restore flat Tmax shape with unchanged dtype and values']}
    runner.base._atomic_json(run_root / 'reports/archive_recovery.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ab-root', required=True)
    parser.add_argument('--run-root', required=True)
    args = parser.parse_args()
    recover(Path(args.ab_root), Path(args.run_root))
