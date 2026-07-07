'''
Example 1 -- Step 5: pure-SAM parameter optimization trial.

This script does not modify the existing AGI calibration path. It first checks
the full parameter-to-SAM-loss gradient chain at q=log([1, 1]); only if that
sanity gate passes does it run a short pure-SAM Adam trend trial.
'''
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as np
import numpy as onp
import optax

import src.sam_bridge as SAM
import src.soft_boundary as SB


G = None
DEFAULT_N_STEPS = 7500
OUT_PARAMS = 'data/numpy/sam_opt_pure_params.npy'
OUT_LOSS = 'data/numpy/sam_opt_pure_loss.npy'
OUT_REPORT = 'data/figures/sam_opt_pure_report.json'
OUT_TREND = 'data/figures/sam_opt_pure_trend.png'
PARAM_NAMES = ('m_g_scale', 'kappa_g_scale')


def log(msg):
    print(f'[ex1_step5_sam_opt] {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='Pure-SAM Example 1 parameter optimization trial.')
    p.add_argument('--n-iters', type=int, default=20)
    p.add_argument('--n-steps', type=int, default=DEFAULT_N_STEPS)
    p.add_argument('--chunk', type=int, default=75)
    p.add_argument('--lr', type=float, default=2e-2)
    p.add_argument('--eps', type=float, default=1e-2,
                   help='q-space perturbation for the full-chain gradient sanity gate.')
    p.add_argument('--scale-min', type=float, default=0.05)
    p.add_argument('--scale-max', type=float, default=20.0)
    p.add_argument('--sam-checkpoint', default=os.environ.get('SAM_CHECKPOINT', SAM.G.DEFAULT_CHECKPOINT))
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--image-size', type=int, default=512)
    p.add_argument('--bands', type=int, default=8)
    p.add_argument('--sam-loss-head', choices=SAM.LOSS_HEADS, default='patch_l2')
    p.add_argument('--pca-basis', default='')
    p.add_argument('--pca-k', type=int, default=16)
    p.add_argument('--params-out', default=OUT_PARAMS)
    p.add_argument('--loss-out', default=OUT_LOSS)
    p.add_argument('--report-out', default=OUT_REPORT)
    p.add_argument('--trend-out', default=OUT_TREND)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument(
        '--skip-sanity',
        action='store_true',
        help='Skip the full-chain parameter-gradient sanity gate and start Adam immediately.',
    )
    p.add_argument(
        '--force-opt-after-sanity-fail',
        action='store_true',
        help='Run Adam even if the full-chain sanity gate fails; record the failed gate in the report.',
    )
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


def setup_model(n_steps, chunk):
    log(f'building Example 1 model: n_steps={n_steps} chunk={chunk}')
    poly, centroids, y0, mask = G.build()
    get_T = G.make_get_T(centroids, *G.CASES[0])
    simulate = G.make_simulate(G.make_rhs(get_T), y0, n_steps, chunk)
    agi_loss = G.make_agi_loss(mask)

    def full_params_from_q(q):
        p2 = np.exp(q)
        return np.array([p2[0], p2[1], *G.THERMAL])

    def eta_from_q(q):
        return simulate(full_params_from_q(q))

    def boundary_from_eta(eta):
        return SB.soft_boundary_from_eta(
            eta,
            beta=50.0,
            mode='softmax',
            x_slice=G.Nx // 2,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )

    def objective_with_aux(q):
        eta = eta_from_q(q)
        b = boundary_from_eta(eta)
        sam_loss = SAM.sam_feature_loss(b)
        agi_val, (agi_b, agi_a) = agi_loss(eta)
        p2 = np.exp(q)
        aux = {
            'agi_loss': agi_val,
            'agi_a': agi_a,
            'agi_b': agi_b,
            'boundary_density': np.mean(b),
            'm_g_scale': p2[0],
            'kappa_g_scale': p2[1],
        }
        return sam_loss, aux

    return objective_with_aux, eta_from_q, boundary_from_eta


def aux_to_row(iteration, loss, aux, grad_q, elapsed):
    return {
        'iter': int(iteration),
        'sam_loss': float(loss),
        'agi_loss': float(aux['agi_loss']),
        'agi_a': float(aux['agi_a']),
        'agi_b': float(aux['agi_b']),
        'm_g_scale': float(aux['m_g_scale']),
        'kappa_g_scale': float(aux['kappa_g_scale']),
        'boundary_density': float(aux['boundary_density']),
        'grad_q_norm': float(onp.linalg.norm(onp.asarray(grad_q))) if grad_q is not None else None,
        'grad_q': finite_list(onp.asarray(grad_q)) if grad_q is not None else None,
        'elapsed_s': float(elapsed),
    }


def loss_only(vg, q):
    (loss, _), _ = vg(q)
    return float(loss)


def sanity_gate(vg, q0, eps):
    t0 = time.time()
    log('sanity: compiling/running initial full-chain value_and_grad at q=log([1,1])')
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


def scales_in_range(q, scale_min, scale_max):
    p = onp.exp(onp.asarray(q, dtype=onp.float64))
    return bool(onp.all(onp.isfinite(p)) and onp.all(p >= scale_min) and onp.all(p <= scale_max))


def run_optimization(vg, ns):
    log(f'optimization: starting pure-SAM Adam n_iters={ns.n_iters} lr={ns.lr}')
    q = np.log(np.array([1.0, 1.0], dtype=np.float32))
    opt = optax.adam(ns.lr)
    opt_state = opt.init(q)
    rows = []
    stopped_reason = None
    t0 = time.time()

    for it in range(ns.n_iters):
        (loss, aux), grad = vg(q)
        loss_f = float(loss)
        grad_np = onp.asarray(grad)
        rows.append(aux_to_row(it, loss_f, aux, grad_np, time.time() - t0))
        log(
            f"iter {it:03d}: L_SAM={loss_f:.8g} "
            f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
            f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g} "
            f"dens={float(aux['boundary_density']):.6g} grad_norm={float(onp.linalg.norm(grad_np)):.6g}"
        )

        if not onp.isfinite(loss_f) or not onp.all(onp.isfinite(grad_np)):
            stopped_reason = 'nonfinite loss or gradient'
            log(f'optimization: stopping early: {stopped_reason}')
            break
        updates, opt_state = opt.update(grad, opt_state)
        q = optax.apply_updates(q, updates)
        if not scales_in_range(q, ns.scale_min, ns.scale_max):
            stopped_reason = 'parameter scale outside safety range'
            log(f'optimization: stopping early: {stopped_reason}; q={onp.asarray(q).tolist()}')
            break

    log('optimization: evaluating final state')
    (loss, aux), _ = vg(q)
    rows.append(aux_to_row(len(rows), float(loss), aux, None, time.time() - t0))
    log(
        f"final: L_SAM={float(loss):.8g} "
        f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
        f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g}"
    )
    return q, rows, stopped_reason


def aligned_sim_boundary(b_np):
    cache = SAM._ensure_cache()
    torch = cache['torch']
    b = torch.as_tensor(onp.array(b_np, dtype=onp.float32, copy=True), dtype=torch.float32, device=cache['device'])
    sim_roi, _, _ = SAM.G.prepare_sim(
        torch,
        b,
        cache['exp0'],
        cache['mask_roi'],
        SAM._CONFIG.bbox,
        SAM._CONFIG.image_size,
        cache['device'],
    )
    return sim_roi.detach().cpu().numpy()


def save_outputs(ns, report, rows, eta_from_q, boundary_from_eta, q_final):
    log('saving numpy outputs')
    params = onp.array([[r['m_g_scale'], r['kappa_g_scale']] for r in rows], dtype=float)
    losses = onp.array([r['sam_loss'] for r in rows], dtype=float)
    onp.save(ns.params_out, params)
    onp.save(ns.loss_out, losses)

    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))
    log('saving trend figure: evaluating initial/final boundaries')
    eta0 = eta_from_q(q0)
    etaf = eta_from_q(q_final)
    b0 = onp.asarray(boundary_from_eta(eta0))
    bf = onp.asarray(boundary_from_eta(etaf))
    bf_hard = onp.asarray(SB.hard_boundary_from_eta(
        etaf,
        x_slice=G.Nx // 2,
        shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
    ))
    real_roi = SAM._ensure_cache()['real_roi_np']
    init_roi = aligned_sim_boundary(b0)
    final_roi = aligned_sim_boundary(bf)
    final_hard_roi = aligned_sim_boundary(bf_hard)

    report = dict(report)
    report['outputs'] = {
        'params': ns.params_out,
        'loss': ns.loss_out,
        'report': ns.report_out,
        'trend': ns.trend_out,
    }
    with open(ns.report_out, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)

    save_trend_png(ns.trend_out, rows, real_roi, init_roi, final_roi, final_hard_roi)


def save_trend_png(path, rows, real_roi, init_roi, final_roi, final_hard_roi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    it = onp.array([r['iter'] for r in rows], dtype=float)
    sam = onp.array([r['sam_loss'] for r in rows], dtype=float)
    agi_a = onp.array([r['agi_a'] for r in rows], dtype=float)
    agi_b = onp.array([r['agi_b'] for r in rows], dtype=float)
    mg = onp.array([r['m_g_scale'] for r in rows], dtype=float)
    kg = onp.array([r['kappa_g_scale'] for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes[0, 0].plot(it, sam, marker='o')
    axes[0, 0].set_title('SAM loss')
    axes[0, 0].set_xlabel('iteration')
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(it, agi_a, marker='o', label='AGI_a')
    axes[0, 1].plot(it, agi_b, marker='o', label='AGI_b')
    axes[0, 1].axhline(9.17, color='tab:blue', ls='--', alpha=0.5)
    axes[0, 1].axhline(8.94, color='tab:orange', ls='--', alpha=0.5)
    axes[0, 1].set_title('AGI monitor')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    axes[0, 2].plot(it, mg, marker='o', label='m_g')
    axes[0, 2].plot(it, kg, marker='o', label='kappa_g')
    axes[0, 2].set_title('parameter scales')
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.25)

    dens = onp.array([r['boundary_density'] for r in rows], dtype=float)
    axes[0, 3].plot(it, dens, marker='o')
    axes[0, 3].set_title('soft-boundary density')
    axes[0, 3].grid(alpha=0.25)

    for ax, title, img in zip(
        axes[1, :],
        ['B_real_aligned', 'initial B_sim_soft', 'final B_sim_soft', 'final B_sim_hard'],
        [real_roi, init_roi, final_roi, final_hard_roi],
    ):
        ax.imshow(img, origin='upper', cmap='gray', vmin=0., vmax=1.)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def main():
    global G
    ns = parse_args()
    import src.ex1_step2_grain as G_local
    G = G_local

    outputs = [ns.params_out, ns.loss_out, ns.report_out, ns.trend_out]
    require_overwrite(outputs, ns.overwrite)
    ensure_parent_dirs(outputs)

    if ns.n_steps % ns.chunk != 0:
        raise SystemExit(f'--n-steps {ns.n_steps} must be divisible by --chunk {ns.chunk}')

    SAM.configure(
        sam_checkpoint=ns.sam_checkpoint,
        device=ns.device,
        image_size=ns.image_size,
        bands=ns.bands,
        loss_head=ns.sam_loss_head,
        pca_basis=ns.pca_basis,
        pca_k=ns.pca_k,
    )
    log('loading SAM bridge cache')
    SAM._ensure_cache()

    objective_with_aux, eta_from_q, boundary_from_eta = setup_model(ns.n_steps, ns.chunk)
    vg = jax.jit(jax.value_and_grad(objective_with_aux, has_aux=True))
    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))

    report = {
        'config': {
            'n_iters': ns.n_iters,
            'n_steps': ns.n_steps,
            'chunk': ns.chunk,
            'lr': ns.lr,
            'eps': ns.eps,
            'scale_min': ns.scale_min,
            'scale_max': ns.scale_max,
            'loss_mode': 'pure_sam',
            'start_scales': [1.0, 1.0],
            'sam_checkpoint': ns.sam_checkpoint,
            'device': SAM._ensure_cache()['device'],
            'sam_loss_head': ns.sam_loss_head,
            'pca_basis': ns.pca_basis,
            'pca_k': ns.pca_k,
            'pca_metadata': SAM._ensure_cache().get('pca_metadata', {}),
            'skip_sanity': ns.skip_sanity,
            'force_opt_after_sanity_fail': ns.force_opt_after_sanity_fail,
        },
    }

    if ns.skip_sanity:
        log('sanity: skipped because --skip-sanity was passed')
        sanity = {'pass': True, 'skipped': True, 'reason': '--skip-sanity'}
    else:
        sanity = sanity_gate(vg, q0, ns.eps)
    report['sanity'] = sanity
    if not sanity['pass']:
        if not ns.force_opt_after_sanity_fail:
            log('sanity: failed; skipping Adam optimization and writing partial outputs')
            report['pass'] = False
            report['stopped_reason'] = 'sanity gate failed'
            rows = [aux_to_row(0, sanity['loss0'], sanity['aux0'], onp.array(sanity['grad_q']), sanity['elapsed_s'])]
            save_outputs(ns, report, rows, eta_from_q, boundary_from_eta, q0)
            raise SystemExit(1)
        log('sanity: failed; continuing because --force-opt-after-sanity-fail was passed')
        report['sanity_override'] = True

    q_final, rows, stopped_reason = run_optimization(vg, ns)
    report['history'] = rows
    report['stopped_reason'] = stopped_reason or ('sanity gate failed but override was used' if not sanity['pass'] else None)
    report['pass'] = bool(stopped_reason is None and sanity['pass'])
    save_outputs(ns, report, rows, eta_from_q, boundary_from_eta, q_final)

    print(f'saved {ns.params_out}')
    print(f'saved {ns.loss_out}')
    print(f'saved {ns.report_out}')
    print(f'saved {ns.trend_out}')
    if stopped_reason:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
