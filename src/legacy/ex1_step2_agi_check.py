'''
Example 1 step-2 pure-AGI parameter-gradient sanity check.

This mirrors the q-space sanity gate used by the pure-SAM trial, but uses the
original AGI calibration loss from ex1_step2_grain.py.
'''
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as np
import numpy as onp


G = None
DEFAULT_N_STEPS = 7500
OUT_REPORT = 'data/figures/agi_param_check_report.json'
PARAM_NAMES = ('m_g_scale', 'kappa_g_scale')


def log(msg):
    print(f'[ex1_step2_agi_check] {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='Pure-AGI q-space parameter-gradient sanity check.')
    p.add_argument('--n-steps', type=int, default=DEFAULT_N_STEPS)
    p.add_argument('--chunk', type=int, default=75)
    p.add_argument('--eps', type=float, default=1e-2)
    p.add_argument('--report-out', default=OUT_REPORT)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def require_overwrite(paths, overwrite):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            'Output file(s) already exist; pass --overwrite to replace them:\n'
            + '\n'.join(existing)
        )


def ensure_parent_dirs(paths):
    for path in paths:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)


def finite_list(xs):
    return [float(x) if onp.isfinite(x) else None for x in xs]


def setup_objective(n_steps, chunk):
    log(f'building Example 1 AGI objective: n_steps={n_steps} chunk={chunk}')
    _, centroids, y0, mask = G.build()
    get_T = G.make_get_T(centroids, *G.CASES[0])
    simulate = G.make_simulate(G.make_rhs(get_T), y0, n_steps, chunk)
    agi_loss = G.make_agi_loss(mask)

    def full_params_from_q(q):
        p2 = np.exp(q)
        return np.array([p2[0], p2[1], *G.THERMAL])

    def objective_with_aux(q):
        p2 = np.exp(q)
        eta = simulate(full_params_from_q(q))
        loss, (agi_b, agi_a) = agi_loss(eta)
        aux = {
            'agi_a': agi_a,
            'agi_b': agi_b,
            'm_g_scale': p2[0],
            'kappa_g_scale': p2[1],
        }
        return loss, aux

    return objective_with_aux


def loss_only(vg, q):
    (loss, _), _ = vg(q)
    return float(loss)


def run_check(vg, q0, eps):
    t0 = time.time()
    log('sanity: compiling/running initial full-chain AGI value_and_grad at q=log([1,1])')
    (loss0, aux0), grad0 = vg(q0)
    loss0_f = float(loss0)
    grad_np = onp.asarray(grad0, dtype=onp.float64)
    grad_norm = float(onp.linalg.norm(grad_np))
    log(f'sanity: L0={loss0_f:.8g} grad_q={grad_np.tolist()} grad_norm={grad_norm:.8g}')
    checks = []
    nontriv = max(1e-10, 1e-6 * grad_norm)
    passed = bool(onp.isfinite(loss0_f) and onp.all(onp.isfinite(grad_np)) and grad_norm > 0)

    for i, name in enumerate(PARAM_NAMES):
        if abs(grad_np[i]) <= nontriv:
            checks.append({
                'kind': 'coordinate',
                'name': name,
                'skipped': True,
                'reason': 'gradient component is below nontrivial threshold',
            })
            continue
        q_try = onp.asarray(q0, dtype=onp.float32).copy()
        q_try[i] += -eps * onp.sign(grad_np[i])
        log(f'sanity: evaluating coordinate {name} perturbation q_delta={q_try - onp.asarray(q0)}')
        l_try = loss_only(vg, np.array(q_try))
        ok = bool(onp.isfinite(l_try) and l_try < loss0_f)
        log(f'sanity: coordinate {name} loss={l_try:.8g} delta={l_try - loss0_f:.8g} pass={ok}')
        passed = passed and ok
        checks.append({
            'kind': 'coordinate',
            'name': name,
            'skipped': False,
            'q_delta': finite_list(q_try - onp.asarray(q0)),
            'loss': float(l_try),
            'delta_loss': float(l_try - loss0_f),
            'pass': ok,
        })

    if grad_norm > 0 and onp.all(onp.isfinite(grad_np)):
        q_try = onp.asarray(q0, dtype=onp.float32) - eps * grad_np / grad_norm
        log(f'sanity: evaluating whole negative-gradient perturbation q_delta={q_try - onp.asarray(q0)}')
        l_try = loss_only(vg, np.array(q_try))
        ok = bool(onp.isfinite(l_try) and l_try < loss0_f)
        log(f'sanity: whole negative-gradient loss={l_try:.8g} delta={l_try - loss0_f:.8g} pass={ok}')
        passed = passed and ok
        checks.append({
            'kind': 'whole_negative_gradient',
            'q_delta': finite_list(q_try - onp.asarray(q0)),
            'loss': float(l_try),
            'delta_loss': float(l_try - loss0_f),
            'pass': ok,
        })

    return {
        'pass': bool(passed),
        'loss0': loss0_f,
        'grad_q': finite_list(grad_np),
        'grad_q_norm': grad_norm,
        'aux0': {k: float(v) for k, v in aux0.items()},
        'eps': float(eps),
        'checks': checks,
        'elapsed_s': float(time.time() - t0),
    }


def main():
    global G
    ns = parse_args()
    from src.reference_code.vgg_st import phase_field_model as G_local
    G = G_local

    if ns.n_steps % ns.chunk != 0:
        raise SystemExit(f'--n-steps {ns.n_steps} must be divisible by --chunk {ns.chunk}')
    require_overwrite([ns.report_out], ns.overwrite)
    ensure_parent_dirs([ns.report_out])

    objective = setup_objective(ns.n_steps, ns.chunk)
    vg = jax.jit(jax.value_and_grad(objective, has_aux=True))
    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))
    result = run_check(vg, q0, ns.eps)
    report = {
        'config': {
            'loss_mode': 'pure_agi',
            'start_scales': [1.0, 1.0],
            'n_steps': ns.n_steps,
            'chunk': ns.chunk,
            'eps': ns.eps,
        },
        'sanity': result,
        'pass': bool(result['pass']),
    }
    with open(ns.report_out, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f'saved {ns.report_out}')
    if not report['pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
