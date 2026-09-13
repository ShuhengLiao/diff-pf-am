"""One continuous two-material IN718 production BQNLS solve after its FD gate."""
import argparse
import json
from pathlib import Path
import sys
import time

from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np

from src.pf.calibration import in718_wd as case
from src.pf.tasks.benchmark_in718_calibration import make_objective
from src.pf.tasks.check_in718_material_gradient import (
    coordinate_gradients, health_record, material_from_u, read_configuration,
)

# The existing production driver uses sibling imports when launched as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent/'stochastic_gradient'))
from mirror_d1_evaluator import Evaluator, write_json
from run_mirror_tao_diagnostic import solve_tao


def save_yz(path, eta, u, value, raw_wd, gradient, role, iteration):
    eta = np.asarray(eta)
    if eta.shape != (100, 100, 30) or eta.dtype != np.float32:
        raise ValueError('Unexpected center YZ shape/dtype')
    np.savez_compressed(path, eta_yz=eta, u=np.asarray(u, np.float32),
        value=np.float32(value), raw_wd=np.float32(raw_wd),
        gradient_u=np.asarray(gradient, np.float32), role=np.asarray(role),
        iteration=np.int32(iteration), schema_version=np.int32(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'preview-config', 'gate', 'reference-yz', 'output-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text())
    if not gate['completed'] or not gate['passed']:
        raise RuntimeError('Material gradient gate did not pass')
    config, denominator = read_configuration(args.config, args.preview_config)
    assert config == gate['config'] and denominator == gate['denominator']
    assert PETSc.Sys.getVersion() == (3, 25, 5)
    assert not jax.config.jax_enable_x64 and jax.devices()[0].platform == 'gpu'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out/'numpy').mkdir()
    runtime = case.runtime_metadata()
    objective, _, _, visual, _, _, _ = make_objective(config, denominator, retain_yz=True)
    def forward_only(material):
        value, aux = objective(material)
        return value, {k: v for k, v in aux.items() if k != 'eta_yz'}
    p0 = jnp.asarray(gate['reference']['material'], jnp.float32)
    compile_started = time.monotonic()
    print(json.dumps(dict(stage='compile_F_started')), flush=True)
    compiled_f = jax.jit(forward_only).lower(p0).compile()
    print(json.dumps(dict(stage='compile_FG_started')), flush=True)
    compiled_g = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(p0).compile()
    compile_seconds = time.monotonic()-compile_started
    q0 = np.array([.5, .5], np.float32)
    np.testing.assert_array_equal(material_from_u(q0), p0)
    reference = gate['reference']
    _, g0 = coordinate_gradients(p0, reference['gradient'])
    with np.load(args.reference_yz, allow_pickle=False) as saved:
        eta0 = saved['eta_yz'].copy()
    payloads = {q0.tobytes(): dict(eta_yz=eta0, health=health_record(reference['aux']))}
    call_seconds = dict(F=0., G=0.)

    def evaluate(u, need_gradient):
        material = material_from_u(u)
        start = time.monotonic()
        result = jax.device_get(jax.block_until_ready(
            (compiled_g if need_gradient else compiled_f)(material)))
        seconds = time.monotonic()-start
        (value, aux), physical_gradient = result if need_gradient else (result, None)
        eta = aux.pop('eta_yz', None)
        health = health_record(aux)
        value = float(value)
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite WD; stop without rerun')
        raw = value*denominator
        kind = 'G' if need_gradient else 'F'
        call_seconds[kind] += seconds
        print(json.dumps(dict(stage='material_evaluation_completed', kind=kind,
            u=np.asarray(u).tolist(), material=np.asarray(material).tolist(),
            seconds=seconds, raw_wd=raw, counts=health['counts'])), flush=True)
        if need_gradient:
            _, gradient = coordinate_gradients(material, physical_gradient)
            if not np.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite material gradient; stop without rerun')
            _, cached = evaluator.find(u)
            if cached is not None and not np.isclose(value, cached['value'], rtol=1e-6, atol=1e-7):
                raise RuntimeError('F-only and F+G losses disagree at the same FP32 point')
            payloads[np.asarray(u, np.float32).tobytes()] = dict(eta_yz=eta, health=health)
            return value, raw, gradient
        return value, raw

    evaluator = Evaluator(lambda u: evaluate(u, False), lambda u: evaluate(u, True),
        q0, reference['value'], reference['value']*denominator, g0,
        output=out, max_f=None, max_g=None)
    evaluator.points[0].update(gradient_value=reference['value'],
        gradient_raw_wd=reference['value']*denominator)
    evaluator.metadata.update(task='in718_material_calibration', WD0=denominator,
        experiment_commit=args.code_commit, runtime=runtime, physics=config['physics'],
        frozen_config=config, beta=50, compile_seconds=compile_seconds,
        reference_gradient_reused=True, reference_gradient_source=gate['reference_gradient_source'],
        gate_source=str(args.gate), gate_F_only=gate['F_only'], gate_G=gate['G'],
        initial_material_gradient_physical=reference['gradient'],
        initial_gradient_u=g0.tolist(), q0_source=str(args.reference_yz),
        production_import=case.__file__,
        controller=dict(dof=2, mapping='s=log(0.25)+u*log(16); material=reference*exp(s)',
                        reference=[case.M0, case.K0], ratio_bounds=[.25, 4.]),
        count_convention='F counts F-only; G counts F+G; total PF forwards=F+G; gate separate',
        history_persisted=False)
    write_json(out/'config.json', evaluator.metadata)
    best = dict(raw_wd=float('inf'), iteration=0)
    accepted = []

    def on_model(e, row):
        point = e.points[row['point_id']]
        u = point['q']
        payload = payloads[u.tobytes()]
        material = np.asarray(material_from_u(u))
        ratios = material/np.array([case.M0, case.K0], np.float32)
        iteration = row['model_update']
        row.update(u_m=float(u[0]), u_kappa=float(u[1]), m_g=float(material[0]),
            kappa_g=float(material[1]), m_ratio=float(ratios[0]), kappa_ratio=float(ratios[1]),
            gradient_u_m=float(point['gradient'][0]),
            gradient_u_kappa=float(point['gradient'][1]), **payload['health']['counts'])
        save_yz(out/'numpy'/f'accepted_{iteration:03d}.npz', payload['eta_yz'], u,
            point['value'], point['raw_wd'], point['gradient'], 'accepted', iteration)
        if iteration == 0:
            save_yz(out/'numpy/initial.npz', payload['eta_yz'], u, point['value'],
                point['raw_wd'], point['gradient'], 'initial', iteration)
        if point['raw_wd'] < best['raw_wd']:
            best.update(raw_wd=point['raw_wd'], iteration=iteration,
                        material=material.tolist(), ratios=ratios.tolist())
            save_yz(out/'numpy/best.npz', payload['eta_yz'], u, point['value'],
                point['raw_wd'], point['gradient'], 'best', iteration)
        progress = dict(stage='running', accepted_iteration=iteration,
            F_only=e.f_count, G=e.g_count, wall_seconds=row['wall_seconds'], best=best)
        if iteration == 15:
            eta = dict(measured_at_iteration=15, F_only=e.f_count, G=e.g_count,
                elapsed_seconds=row['wall_seconds'],
                remaining_seconds_estimate=row['wall_seconds']/15*(300-15))
            write_json(out/'eta.json', eta)
            print(json.dumps(dict(stage='eta_updated', **eta)), flush=True)
        write_json(out/'progress.json', progress)
        accepted.append(row.copy())

    def finish(summary, stage):
        final_row = accepted[-1] if accepted else dict(point_id=0, model_update=0)
        final = evaluator.points[final_row['point_id']]
        payload = payloads[final['q'].tobytes()]
        save_yz(out/'numpy/final.npz', payload['eta_yz'], final['q'], final['value'],
            final['raw_wd'], final['gradient'], 'final', final_row['model_update'])
        summary.update(best=best if np.isfinite(best['raw_wd']) else None,
            total_pf_forwards=evaluator.f_count+evaluator.g_count,
            total_pf_gradients=evaluator.g_count, evaluation_seconds=call_seconds,
            gate_F_only=gate['F_only'], gate_G=gate['G'], history_persisted=False)
        write_json(out/'summary.json', summary)
        write_json(out/'progress.json', dict(stage=stage, summary=summary))
        print(json.dumps(dict(stage=stage, **summary)), flush=True)

    try:
        summary, _ = solve_tao(evaluator, max_updates=300, on_model=on_model)
    except Exception:
        if (out/'summary.json').is_file():
            finish(json.loads((out/'summary.json').read_text()), 'failed')
        raise
    finish(summary, 'finished')


if __name__ == '__main__':
    main()
