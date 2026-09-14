"""Fixed kappa/m forward probes and one unprojected material-gradient evaluation."""
import argparse
import json
from pathlib import Path
import time

from petsc4py import PETSc  # Preserve the production library import order.
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.tasks.benchmark_in718_calibration import make_objective
from src.pf.tasks.check_in718_material_gradient import coordinate_gradients, health_record
from src.pf.tasks.analyze_in718_nucleation_baseline import boundary_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-run', type=Path, required=True)
    parser.add_argument('--final-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    previous = json.loads((args.previous_run/'config.json').read_text())
    summary = json.loads((args.previous_run/'summary.json').read_text())
    final_summary = json.loads((args.final_run/'summary.json').read_text())
    config, denominator = previous['frozen_config'], previous['WD0']
    assert config == final_summary['frozen_config']
    assert denominator == final_summary['WD0'] == 26.3300838470459
    best = np.asarray(summary['best']['material'], np.float32)
    with np.load(args.final_run/'numpy/final.npz', allow_pickle=False) as saved:
        final_u = saved['u'].copy()
    import csv
    with (args.final_run/'models.csv').open() as stream:
        final_row = list(csv.DictReader(stream))[-1]
    final_material = np.asarray([final_row['m_g'], final_row['kappa_g']], np.float32)
    out = args.output
    out.mkdir(exist_ok=False)
    objective, _, _, _, _, _, mask = make_objective(config, denominator, retain_yz=True)
    mask = np.asarray(mask)
    forward = jax.jit(objective).lower(jnp.asarray(best)).compile()
    rows = []
    result = dict(completed=False, denominator=denominator, frozen_config=config,
                  runtime=case.runtime_metadata(), previous_run=str(args.previous_run),
                  final_run=str(args.final_run), common_kappa_over_m=float(best[1])/float(best[0]),
                  F_only=0, F_plus_G=0, rows=rows)

    def save():
        case.write_json(out/'results.json', result)

    def record(name, material, eta, raw, health, seconds, reused=False):
        assert eta.shape == (100, 100, 30) and eta.dtype == np.float32
        assert np.isfinite(eta).all()
        hard = np.asarray(case.observation(eta, mask, hard=True))
        metrics, _ = boundary_metrics(hard, mask)
        q = np.sum(eta*eta, axis=-1)
        metrics.update(point=name, material=material.tolist(),
            ratios=(material / np.asarray([case.M0, case.K0], np.float32)).tolist(),
            actual_kappa_over_m=float(material[1])/float(material[0]), raw_wd=raw,
            q_median=float(np.median(q)), q_below_0p1=float(np.mean(q < .1)),
            counts=health['counts'], seconds=seconds, reused=reused)
        np.savez_compressed(out/f'{name}.npz', eta_yz=eta, material=material, hard=hard,
                            **{k: np.asarray(v) for k,v in health.items() if k != 'counts'})
        return metrics

    old_metrics = json.loads((args.previous_run/'preview/metrics.json').read_text())['rows'][1]
    for index, scale in enumerate((.5, 1., 1.5, 2.), 1):
        # Scale the exact archived FP32 pair together; cast only at the callable boundary.
        material = (best.astype(np.float64)*scale).astype(np.float32)
        if scale == 1.:
            with np.load(args.previous_run/'numpy/best.npz', allow_pickle=False) as saved:
                eta = saved['eta_yz'].copy()
            row = record(f'P{index}', material, eta, old_metrics['raw_wd'],
                         {'counts': old_metrics['counts']}, 0., reused=True)
        else:
            tick = time.monotonic()
            value, aux = jax.device_get(jax.block_until_ready(forward(jnp.asarray(material))))
            seconds = time.monotonic()-tick
            eta = aux.pop('eta_yz')
            row = record(f'P{index}', material, eta, float(value)*denominator,
                         health_record(aux), seconds)
            result['F_only'] += 1
        rows.append(row)
        save()
        print(json.dumps(row), flush=True)
    print('Compiling one Final F+G', flush=True)
    grad_fn = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(jnp.asarray(final_material)).compile()
    tick = time.monotonic()
    (value, aux), gm = jax.device_get(jax.block_until_ready(grad_fn(jnp.asarray(final_material))))
    seconds = time.monotonic()-tick
    eta = aux.pop('eta_yz')
    gs, gu = coordinate_gradients(final_material, gm, ((.25,16.),(.125,4.)))
    assert np.isfinite(gm).all()
    # Tangent-cone box projection, evaluated in FP64 without subtracting tiny g from u.
    projected = np.asarray(gu, np.float64).copy()
    projected[(final_u <= 0) & (projected > 0)] = 0
    projected[(final_u >= 1) & (projected < 0)] = 0
    result['final'] = record('Final', final_material, eta, float(value)*denominator,
                             health_record(aux), seconds)
    result['final'].update(physical_gradient=gm.tolist(), log_relative_gradient=gs.tolist(),
        optimizer_gradient_before_projection=gu.tolist(),
        box_projected_gradient_analytical=projected.tolist(),
        projection_note='Sign-based tangent-cone formula, not a native TAO getter; no TAO solve',
        u=final_u.tolist())
    result.update(F_plus_G=1, completed=True, wall_seconds=time.monotonic()-started)
    save()
    print(json.dumps(result['final']), flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.pf.tasks.plot_in718_wd_tao import style
    fig, ax = plt.subplots(figsize=(5.2,3.8), layout='constrained')
    ax.plot([r['ratios'][0] for r in rows], [r['raw_wd'] for r in rows], 'o-', color='#245D8B')
    ax.set(xlabel=r'$m_g/m_0$', ylabel='Raw WD', xticks=[4,8,12,16])
    style([ax])
    fig.savefig(out/'constant_ratio_wd.png', dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    main()
