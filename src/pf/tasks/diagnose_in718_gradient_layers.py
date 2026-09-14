"""Offline renderer gradients, two material VJPs and three inward forwards."""
import argparse
import csv
import json
from pathlib import Path
import time
from petsc4py import PETSc
import jax
import jax.numpy as jnp
import numpy as np
from src.pf.calibration import in718_wd as case
from src.pf.tasks.benchmark_in718_calibration import make_objective
from src.pf.tasks.check_in718_material_gradient import health_record


def norms(a):
    a = np.asarray(a, np.float64)
    return dict(l2=float(np.linalg.norm(a)), max_abs=float(np.max(np.abs(a))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--best-run', type=Path, required=True)
    p.add_argument('--final-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    started = time.monotonic()
    cfg = json.loads((args.best_run/'config.json').read_text())
    other = json.loads((args.final_run/'config.json').read_text())
    assert cfg['frozen_config'] == other['frozen_config']
    dref = cfg['WD0']
    objective, _, _, visual, _, _, mask = make_objective(cfg['frozen_config'], dref, retain_yz=True)
    args.output.mkdir(exist_ok=False)
    report = dict(completed=False, runtime=case.runtime_metadata(), frozen_config=cfg['frozen_config'],
        denominator=dref, best_run=str(args.best_run), final_run=str(args.final_run),
        image=[], material=[], inward=[], F_only=0, F_plus_G=0)
    def save():
        case.write_json(args.output/'results.json', report)
    states = {}
    for name, root, role in [('Best', args.best_run, 'best'), ('Final', args.final_run, 'final')]:
        with np.load(root/'numpy'/f'{role}.npz', allow_pickle=False) as z:
            eta = z['eta_yz'].copy()
            iteration = int(z['iteration'])
        with (root/'models.csv').open() as f:
            row = next(r for r in csv.DictReader(f) if int(r['model_update']) == iteration)
        material = np.asarray([row['m_g'],row['kappa_g']], np.float32)
        states[name] = material, eta, float(row['raw_wd'])
        for beta in (20.,50.,100.):
            boundary, pullback = jax.vjp(lambda e: case.observation(e, mask, beta=beta), jnp.asarray(eta))
            scored = visual.evaluate(np.asarray(boundary)[None], need_grad=True)
            gb = np.asarray(scored['gradient'][0])*np.float32(dref)
            ge = np.asarray(pullback(jnp.asarray(gb))[0])
            assert np.isfinite(gb).all() and np.isfinite(ge).all()
            item = dict(role=name, beta=beta, raw_wd=float(scored['wd_raw']),
                dWD_dBoundary=norms(gb), dWD_dEta=norms(ge))
            report['image'].append(item)
            print(json.dumps(dict(stage='image', **item)), flush=True)
            save()
    seed = jnp.asarray(states['Best'][0])
    f = jax.jit(objective).lower(seed).compile()
    g = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(seed).compile()
    for name, (material, saved_eta, saved_raw) in states.items():
        tick = time.monotonic()
        (value, aux), gm = jax.device_get(jax.block_until_ready(g(jnp.asarray(material))))
        seconds = time.monotonic()-tick
        eta = aux.pop('eta_yz')
        health = health_record(aux)
        assert np.isfinite(gm).all()
        np.testing.assert_allclose(eta, saved_eta, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(float(value)*dref, saved_raw, rtol=1e-6, atol=1e-7)
        item = dict(role=name, material=material.tolist(), raw_wd=float(value)*dref,
            physical_gradient=gm.tolist(), log_relative_gradient=(material*gm).tolist(),
            health=health, seconds=seconds)
        report['material'].append(item)
        report['F_plus_G'] += 1
        print(json.dumps(dict(stage='material', **item)), flush=True)
        save()
    base = np.asarray([case.M0,case.K0],np.float32)
    for name, ratios in [('F1',(15.,.125)),('F2',(16.,.14)),('F3',(15.,.14))]:
        material = base*np.asarray(ratios,np.float32)
        tick = time.monotonic()
        value, aux = jax.device_get(jax.block_until_ready(f(jnp.asarray(material))))
        seconds = time.monotonic()-tick
        eta = aux.pop('eta_yz')
        health = health_record(aux)
        old = report['material'][1]['health']
        changes = {k: np.flatnonzero(np.asarray(health[k]) != np.asarray(old[k])).tolist()
                   for k in ('eligible','resolved','fired','blocked')}
        item = dict(point=name, ratios=ratios, material=material.tolist(), raw_wd=float(value)*dref,
                    health=health, event_changes_vs_Final=changes, seconds=seconds)
        np.savez_compressed(args.output/f'{name}.npz', eta_yz=eta, material=material)
        report['inward'].append(item)
        report['F_only'] += 1
        print(json.dumps(dict(stage='inward', **item)), flush=True)
        save()
    report.update(completed=True, wall_seconds=time.monotonic()-started)
    save()


if __name__ == '__main__':
    main()
