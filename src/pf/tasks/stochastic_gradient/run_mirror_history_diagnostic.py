"""Fresh BQNLS from the frozen Mirror u25, varying only LMVM capacity."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from mirror_d1_evaluator import Evaluator, write_json
from run_full_domain_tao import small_checkpoint
from run_mirror_tao_diagnostic import solve_tao


def build_plateau_evaluator(a):
    """Compile the frozen u25 production and seed its exact-q32 cache."""
    a.production_code = a.source_run/'production'
    a.input_dir = a.source_run/'inputs'
    a.source_dir = a.source_run/'source'
    sys.path.insert(0, str(a.production_code.resolve()))
    from petsc4py import PETSc
    import jax
    import jax.numpy as jnp
    assert PETSc.Sys.getVersion() == (3, 25, 5)
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    run = importlib.import_module('src.pf.tasks.stochastic_gradient.run_mirror_morphology_design_2um')
    assert Path(run.__file__).resolve().is_relative_to(a.production_code.resolve())
    from unified_full_domain import validate_target, make_visual, build_experiment
    from run_unified_full_domain_lbfgsb import compiled_call
    saved = run.mirror.read(a.plateau_state)
    config = json.loads((a.source_run/'output/reports/config.json').read_text())
    q, grad = saved['q'], saved['gradient_q']
    assert int(saved['update']) == 25
    assert q.shape == grad.shape == (100,) and q.dtype == grad.dtype == np.float32
    assert np.isfinite(grad).all() and np.all((q >= 0) & (q <= 1))
    value, raw = float(saved['total_loss']), float(saved['wd_raw'])
    assert raw == 22.874683380126953 and value == 0.8557562828063965
    assert config['physics'] == run.reference.PHYSICS
    assert config['controller']['mapping'] == 'P=800*(B@q)'
    assert config['loss']['formula'] == 'WD_full/WD0_full'
    wd0 = config['loss']['WD0_full']
    assert wd0 == 26.730371475219727
    target_path = a.source_run/'mirror_target_full_domain_0_520.npz'
    target = run.mirror.read(target_path)
    validate_target(target)
    assert str(target['task']) == 'mirror'
    a.output_dir.mkdir(parents=True, exist_ok=False)
    visual = make_visual(run, target, a.output_dir/'normalization.json')
    visual.freeze_scales(dict(wd0=wd0, density0=1.))
    visual.freeze_count = 1
    print(json.dumps(dict(stage='compiling', m=a.history_size, initial_raw_wd=raw,
                          starting_F=0, starting_G=0)), flush=True)
    before = time.monotonic()
    exp = build_experiment(run, a, target, visual)
    compile_seconds = time.monotonic()-before

    def evaluate(x, need_gradient):
        result, _ = compiled_call(run.base._run_compiled,
            exp['gradient_compiled' if need_gradient else 'forward_compiled'], jnp.asarray(x))
        result = jax.device_get(result)
        (f, aux), g = result if need_gradient else (result, None)
        assert aux['boundary_full'].shape == (101, 521) and visual.freeze_count == 1
        for key in run.reference.HEALTH:
            assert bool(aux[key]) if key == 'finite' else np.all(aux[key] == 0), key
        assert np.isfinite([f, aux['wd_raw']]).all()
        if need_gradient:
            assert g.shape == (100,) and g.dtype == np.float32 and np.isfinite(g).all()
            return float(f), float(aux['wd_raw']), g
        return float(f), float(aux['wd_raw'])

    e = Evaluator(lambda x:evaluate(x, False), lambda x:evaluate(x, True),
                  q, value, raw, grad, a.output_dir, max_f=None, max_g=None)
    e.metadata.update(task='mirror_u25_history', m=a.history_size, WD0=wd0,
        plateau_update=25, checkpoint=str(a.plateau_state), target=str(target_path),
        experiment_commit=a.experiment_commit, production_import=str(run.__file__),
        physics=config['physics'], controller=config['controller'], loss=config['loss'],
        starting_F=0, starting_G=0, compile_seconds=compile_seconds,
        escape_threshold_raw_wd=raw*.99, thermal_only=0)
    return e


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--plateau-state', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--history-size', type=int, choices=(1, 2, 3), required=True)
    p.add_argument('--experiment-commit', required=True)
    a = p.parse_args()
    e = build_plateau_evaluator(a)
    q = e.points[0]["q"]
    raw = e.points[0]["raw_wd"]
    previous = q.copy()
    best, best_update, first_escape = raw, 0, None

    def on_model(evaluator, row):
        nonlocal previous, best, best_update, first_escape
        point = evaluator.points[row['point_id']]
        i = row['model_update']
        changed = not np.array_equal(point['q'], previous)
        assert i == 0 or changed
        previous = point['q'].copy()
        if point['raw_wd'] < best:
            best, best_update = point['raw_wd'], i
        if first_escape is None and point['raw_wd'] <= raw*.99:
            first_escape = i
        row.update(q32_changed=changed, best_raw_wd=best, best_update=best_update)
        small_checkpoint(a.output_dir/f'checkpoints/d{i:02d}.npz', point)
        evaluator.metadata.update(best_update=best_update, first_escape_update=first_escape)
        write_json(a.output_dir/'progress.json', row)

    summary, _ = solve_tao(e, max_updates=10, on_model=on_model,
                           lmvm_history_size=a.history_size)
    write_json(a.output_dir/'complete.json', dict(stop_reason=summary['stop_reason']))


if __name__ == '__main__':
    main()
