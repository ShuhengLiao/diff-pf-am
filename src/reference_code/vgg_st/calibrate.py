'''
Reference: VGG straight-through style/content phase-field parameter calibration.

This script keeps the phase-field calibration setup fixed to AM-Bench case 0
and evaluates a frozen VGG19 feature loss on a hard argmax grain-boundary map.
The backward pass uses the soft-boundary surrogate Jacobian:

    B_st = stop_gradient(B_hard - B_soft) + B_soft

The objective is VGG-only; AGI, hard-boundary metrics, and the soft-forward VGG
loss are reported as diagnostics.
'''
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.image
import jax.numpy as np
import numpy as onp
import optax

from src.reference_code.vgg_st import data_alignment as PRE
from src.reference_code.vgg_st import soft_boundary as SB
from src.reference_code.vgg_st import vgg_bridge as VGG


G = None
DEFAULT_N_STEPS = 7500
DEFAULT_BBOX = PRE.DEFAULT_BBOX
OUT_PARAMS = 'data/numpy/vgg_st_opt_params.npy'
OUT_LOSS = 'data/numpy/vgg_st_opt_loss.npy'
OUT_REPORT = 'data/figures/vgg_st_opt_report.json'
OUT_TREND = 'data/figures/vgg_st_opt_trend.png'
PARAM_NAMES = ('m_g_scale', 'kappa_g_scale')


def log(msg):
    print(f'[ex1_step5_vgg_st_opt] {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='VGG straight-through style/content Example 1 parameter optimization trial.')
    p.add_argument('--n-iters', type=int, default=100)
    p.add_argument('--n-steps', type=int, default=DEFAULT_N_STEPS)
    p.add_argument('--chunk', type=int, default=75)
    p.add_argument('--lr', type=float, default=2e-2)
    p.add_argument('--eps', type=float, default=1e-2,
                   help='q-space perturbation for the full-chain gradient sanity gate.')
    p.add_argument('--scale-min', type=float, default=0.05)
    p.add_argument('--scale-max', type=float, default=20.0)
    p.add_argument('--bbox', type=int, nargs=4, default=DEFAULT_BBOX)
    p.add_argument('--vgg-model', choices=['vgg19'], default='vgg19')
    p.add_argument('--vgg-device', choices=['cpu', 'cuda', 'mps', 'auto'], default='cpu')
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--style-layers', nargs='*', default=list(VGG.DEFAULT_STYLE_LAYERS))
    p.add_argument('--content-layers', nargs='*', default=list(VGG.DEFAULT_CONTENT_LAYERS))
    p.add_argument('--style-weight', type=float, default=1.0)
    p.add_argument('--content-weight', type=float, default=0.05)
    p.add_argument('--no-feature-mask', action='store_true')
    p.add_argument('--params-out', default=OUT_PARAMS)
    p.add_argument('--loss-out', default=OUT_LOSS)
    p.add_argument('--report-out', default=OUT_REPORT)
    p.add_argument('--trend-out', default=OUT_TREND)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--skip-sanity', action='store_true')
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


def setup_model(n_steps, chunk, bbox):
    log(f'building Example 1 VGG-ST objective: n_steps={n_steps} chunk={chunk}')
    poly, centroids, y0, mask = G.build()
    get_T = G.make_get_T(centroids, *G.CASES[0])
    simulate = G.make_simulate(G.make_rhs(get_T), y0, n_steps, chunk)
    agi_loss = G.make_agi_loss(mask)
    target = VGG.target_metadata()
    real_roi = np.asarray(target['real_roi_np'], dtype=np.float32)
    mask_roi = np.asarray(target['mask_roi_np'])
    mask_float = mask_roi.astype(np.float32)
    valid_count = np.maximum(mask_float.sum(), 1.)
    flip_surface_up = target['flip_surface_up']
    r0, r1, c0, c1 = tuple(bbox)

    def full_params_from_q(q):
        p2 = np.exp(q)
        return np.array([p2[0], p2[1], *G.THERMAL])

    def eta_from_q(q):
        return simulate(full_params_from_q(q))

    def soft_boundary_from_eta(eta):
        return SB.soft_boundary_from_eta(
            eta,
            beta=50.0,
            mode='softmax',
            x_slice=G.Nx // 2,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )

    def hard_boundary_from_eta(eta):
        return SB.hard_boundary_from_eta(
            eta,
            x_slice=G.Nx // 2,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )

    def align_boundary(boundary, method):
        b = boundary
        if flip_surface_up:
            b = np.flip(b, axis=0)
        b = jax.image.resize(
            b,
            (PRE.SIM_TO_REAL_SIZE, PRE.SIM_TO_REAL_SIZE),
            method=method,
            antialias=False,
        )
        b = b[:PRE.REAL_SHAPE[0], :PRE.REAL_SHAPE[1]]
        b = b[r0:r1, c0:c1]
        return b * mask_float

    def boundary_metrics(hard_roi):
        hard = hard_roi > 0.5
        real = real_roi > 0.5
        valid = mask_roi
        tp = np.sum((hard & real & valid).astype(np.float32))
        fp = np.sum((hard & (~real) & valid).astype(np.float32))
        fn = np.sum(((~hard) & real & valid).astype(np.float32))
        tn = np.sum(((~hard) & (~real) & valid).astype(np.float32))
        mse = np.sum(((hard.astype(np.float32) - real.astype(np.float32)) ** 2) * mask_float) / valid_count
        precision = tp / np.maximum(tp + fp, 1.)
        recall = tp / np.maximum(tp + fn, 1.)
        f1 = 2. * precision * recall / np.maximum(precision + recall, 1e-12)
        iou = tp / np.maximum(tp + fp + fn, 1.)
        return {
            'hard_mse': mse,
            'hard_iou': iou,
            'hard_precision': precision,
            'hard_recall': recall,
            'hard_f1': f1,
            'hard_tp': tp,
            'hard_fp': fp,
            'hard_fn': fn,
            'hard_tn': tn,
        }

    def objective_with_aux(q):
        eta = eta_from_q(q)
        b_soft = soft_boundary_from_eta(eta)
        b_hard = hard_boundary_from_eta(eta)
        b_st = jax.lax.stop_gradient(b_hard - b_soft) + b_soft
        hard_vgg_loss = VGG.vgg_feature_loss(b_st)
        soft_vgg_loss = jax.lax.stop_gradient(
            VGG.jax_forward_loss_only(jax.lax.stop_gradient(b_soft))
        )
        soft_roi = align_boundary(b_soft, 'linear')
        hard_roi = align_boundary(b_hard, 'nearest')
        agi_val, (agi_b, agi_a) = agi_loss(eta)
        p2 = np.exp(q)
        aux = {
            'hard_vgg_loss': hard_vgg_loss,
            'soft_vgg_loss': soft_vgg_loss,
            'agi_loss': agi_val,
            'agi_a': agi_a,
            'agi_b': agi_b,
            'soft_density': np.sum(soft_roi * mask_float) / valid_count,
            'hard_density': np.sum(hard_roi * mask_float) / valid_count,
            'm_g_scale': p2[0],
            'kappa_g_scale': p2[1],
            **boundary_metrics(hard_roi),
        }
        return hard_vgg_loss, aux

    return objective_with_aux, eta_from_q, soft_boundary_from_eta, hard_boundary_from_eta, align_boundary, target


def aux_to_row(iteration, loss, aux, grad_q, elapsed):
    return {
        'iter': int(iteration),
        'hard_vgg_loss': float(loss),
        'soft_vgg_loss': float(aux['soft_vgg_loss']),
        'agi_loss': float(aux['agi_loss']),
        'agi_a': float(aux['agi_a']),
        'agi_b': float(aux['agi_b']),
        'm_g_scale': float(aux['m_g_scale']),
        'kappa_g_scale': float(aux['kappa_g_scale']),
        'soft_density': float(aux['soft_density']),
        'hard_density': float(aux['hard_density']),
        'hard_mse': float(aux['hard_mse']),
        'hard_iou': float(aux['hard_iou']),
        'hard_precision': float(aux['hard_precision']),
        'hard_recall': float(aux['hard_recall']),
        'hard_f1': float(aux['hard_f1']),
        'hard_tp': float(aux['hard_tp']),
        'hard_fp': float(aux['hard_fp']),
        'hard_fn': float(aux['hard_fn']),
        'hard_tn': float(aux['hard_tn']),
        'grad_q_norm': float(onp.linalg.norm(onp.asarray(grad_q))) if grad_q is not None else None,
        'grad_q': finite_list(onp.asarray(grad_q)) if grad_q is not None else None,
        'elapsed_s': float(elapsed),
    }


def loss_only(vg, q):
    (loss, _), _ = vg(q)
    return float(loss)


def sanity_gate(vg, q0, eps, target):
    t0 = time.time()
    log('sanity: compiling/running initial full-chain VGG-ST value_and_grad at q=log([1,1])')
    (loss0, aux0), grad0 = vg(q0)
    loss0_f = float(loss0)
    soft_loss0_f = float(aux0['soft_vgg_loss'])
    grad_np = onp.asarray(grad0, dtype=onp.float64)
    grad_norm = float(onp.linalg.norm(grad_np))
    log(
        f'sanity: hard_L0={loss0_f:.8g} soft_L0={soft_loss0_f:.8g} '
        f'grad_q={grad_np.tolist()} grad_norm={grad_norm:.8g}'
    )
    checks = []
    base_pass = bool(
        onp.isfinite(loss0_f)
        and onp.isfinite(soft_loss0_f)
        and onp.all(onp.isfinite(grad_np))
        and grad_norm > 0
        and tuple(target['real_roi_np'].shape) == tuple(target['mask_roi_np'].shape)
        and int(target['mask_roi_np'].sum()) > 0
    )
    whole_negative_gradient_pass = False
    neg_grad_hard_delta = float('nan')
    nontriv = max(1e-10, 1e-6 * grad_norm)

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
        log(f'sanity: coordinate {name} hard_loss={l_try:.8g} delta={l_try - loss0_f:.8g} pass={ok}')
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
        neg_grad_hard_delta = float(l_try - loss0_f)
        whole_negative_gradient_pass = ok
        log(f'sanity: whole negative-gradient hard_loss={l_try:.8g} delta={neg_grad_hard_delta:.8g} pass={ok}')
        checks.append({
            'kind': 'whole_negative_gradient',
            'q_delta': finite_list(q_try - onp.asarray(q0)),
            'loss': float(l_try),
            'delta_loss': float(l_try - loss0_f),
            'pass': ok,
        })

    out = {
        'pass': bool(base_pass and whole_negative_gradient_pass),
        'loss0': loss0_f,
        'hard_vgg_loss0': loss0_f,
        'soft_vgg_loss0': soft_loss0_f,
        'grad_q': finite_list(grad_np),
        'grad_q_norm': grad_norm,
        'neg_grad_hard_delta': neg_grad_hard_delta,
        'aux0': {k: float(v) for k, v in aux0.items()},
        'eps': float(eps),
        'checks': checks,
        'real_roi_shape': list(target['real_roi_np'].shape),
        'mask_valid_pixels': int(target['mask_roi_np'].sum()),
        'elapsed_s': float(time.time() - t0),
    }
    log(f"sanity: roi_shape={out['real_roi_shape']} mask_valid_pixels={out['mask_valid_pixels']} pass={out['pass']}")
    return out


def run_preflight(vg, q0, target):
    log('preflight: compiling/running initial full-chain VGG-ST value_and_grad at q=log([1,1])')
    t0 = time.time()
    (loss, aux), grad = vg(q0)
    grad_np = onp.asarray(grad, dtype=onp.float64)
    soft_loss = float(aux['soft_vgg_loss'])
    out = {
        'pass': bool(
            onp.isfinite(float(loss))
            and onp.isfinite(soft_loss)
            and onp.all(onp.isfinite(grad_np))
            and float(onp.linalg.norm(grad_np)) > 0
            and tuple(target['real_roi_np'].shape) == tuple(target['mask_roi_np'].shape)
            and int(target['mask_roi_np'].sum()) > 0
        ),
        'loss0': float(loss),
        'hard_vgg_loss0': float(loss),
        'soft_vgg_loss0': soft_loss,
        'grad_q': finite_list(grad_np),
        'grad_q_norm': float(onp.linalg.norm(grad_np)),
        'aux0': {k: float(v) for k, v in aux.items()},
        'real_roi_shape': list(target['real_roi_np'].shape),
        'mask_valid_pixels': int(target['mask_roi_np'].sum()),
        'elapsed_s': float(time.time() - t0),
    }
    log(
        f"preflight: hard_loss={out['hard_vgg_loss0']:.8g} soft_loss={out['soft_vgg_loss0']:.8g} "
        f"grad_q={out['grad_q']} grad_norm={out['grad_q_norm']:.8g}"
    )
    log(f"preflight: roi_shape={out['real_roi_shape']} mask_valid_pixels={out['mask_valid_pixels']} pass={out['pass']}")
    return out


def scales_in_range(q, scale_min, scale_max):
    p = onp.exp(onp.asarray(q, dtype=onp.float64))
    return bool(onp.all(onp.isfinite(p)) and onp.all(p >= scale_min) and onp.all(p <= scale_max))


def run_optimization(vg, ns):
    log(f'optimization: starting VGG-ST Adam n_iters={ns.n_iters} lr={ns.lr}')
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
            f"iter {it:03d}: L_VGG_ST={loss_f:.8g} soft={float(aux['soft_vgg_loss']):.8g} "
            f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
            f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g} "
            f"F1={float(aux['hard_f1']):.6g} IoU={float(aux['hard_iou']):.6g} "
            f"hard_dens={float(aux['hard_density']):.6g} soft_dens={float(aux['soft_density']):.6g} "
            f"grad_norm={float(onp.linalg.norm(grad_np)):.6g}"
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
        f"final: L_VGG_ST={float(loss):.8g} soft={float(aux['soft_vgg_loss']):.8g} "
        f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
        f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g} "
        f"F1={float(aux['hard_f1']):.6g} IoU={float(aux['hard_iou']):.6g}"
    )
    return q, rows, stopped_reason


def save_outputs(ns, report, rows, eta_from_q, soft_boundary_from_eta, hard_boundary_from_eta,
                 align_boundary, target, q_final):
    log('saving numpy outputs')
    params = onp.array([[r['m_g_scale'], r['kappa_g_scale']] for r in rows], dtype=float)
    losses = onp.array([r['hard_vgg_loss'] for r in rows], dtype=float)
    onp.save(ns.params_out, params)
    onp.save(ns.loss_out, losses)

    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))
    log('saving trend figure: evaluating initial/final boundaries')
    eta0 = eta_from_q(q0)
    etaf = eta_from_q(q_final)
    b0 = soft_boundary_from_eta(eta0)
    bf = soft_boundary_from_eta(etaf)
    h0 = hard_boundary_from_eta(eta0)
    hf = hard_boundary_from_eta(etaf)
    init_hard_roi = onp.asarray(align_boundary(h0, 'nearest'))
    final_roi = onp.asarray(align_boundary(bf, 'linear'))
    final_hard_roi = onp.asarray(align_boundary(hf, 'nearest'))

    report = dict(report)
    report['vgg_components'] = {
        'initial_hard_forward': VGG.loss_components_np(onp.asarray(h0)),
        'initial_soft_forward': VGG.loss_components_np(onp.asarray(b0)),
        'final_hard_forward': VGG.loss_components_np(onp.asarray(hf)),
        'final_soft_forward': VGG.loss_components_np(onp.asarray(bf)),
    }
    report['outputs'] = {
        'params': ns.params_out,
        'loss': ns.loss_out,
        'report': ns.report_out,
        'trend': ns.trend_out,
    }
    with open(ns.report_out, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)

    save_trend_png(
        ns.trend_out,
        rows,
        target['real_roi_np'],
        init_hard_roi,
        final_roi,
        final_hard_roi,
    )


def save_trend_png(path, rows, real_roi, init_hard_roi, final_roi, final_hard_roi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    it = onp.array([r['iter'] for r in rows], dtype=float)
    hard_vgg = onp.array([r['hard_vgg_loss'] for r in rows], dtype=float)
    soft_vgg = onp.array([r['soft_vgg_loss'] for r in rows], dtype=float)
    agi_a = onp.array([r['agi_a'] for r in rows], dtype=float)
    agi_b = onp.array([r['agi_b'] for r in rows], dtype=float)
    mg = onp.array([r['m_g_scale'] for r in rows], dtype=float)
    kg = onp.array([r['kappa_g_scale'] for r in rows], dtype=float)
    f1 = onp.array([r['hard_f1'] for r in rows], dtype=float)
    iou = onp.array([r['hard_iou'] for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes[0, 0].plot(it, hard_vgg, marker='o', label='hard ST')
    axes[0, 0].plot(it, soft_vgg, marker='o', label='soft monitor')
    axes[0, 0].set_title('VGG style/content loss')
    axes[0, 0].set_xlabel('iteration')
    axes[0, 0].legend()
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

    axes[0, 3].plot(it, f1, marker='o', label='F1')
    axes[0, 3].plot(it, iou, marker='o', label='IoU')
    axes[0, 3].set_title('hard-boundary metrics')
    axes[0, 3].legend()
    axes[0, 3].grid(alpha=0.25)

    for ax, title, img in zip(
        axes[1, :],
        ['B_real_aligned', 'initial B_sim_hard_argmax', 'final B_sim_soft', 'final B_sim_hard_argmax'],
        [real_roi, init_hard_roi, final_roi, final_hard_roi],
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
    from src.reference_code.vgg_st import phase_field_model as G_local
    G = G_local

    outputs = [ns.params_out, ns.loss_out, ns.report_out, ns.trend_out]
    if not ns.preflight_only:
        require_overwrite(outputs, ns.overwrite)
        ensure_parent_dirs(outputs)

    if ns.n_steps % ns.chunk != 0:
        raise SystemExit(f'--n-steps {ns.n_steps} must be divisible by --chunk {ns.chunk}')

    VGG.configure(
        vgg_model=ns.vgg_model,
        device=ns.vgg_device,
        bbox=tuple(ns.bbox),
        image_size=ns.image_size,
        style_layers=tuple(ns.style_layers),
        content_layers=tuple(ns.content_layers),
        style_weight=ns.style_weight,
        content_weight=ns.content_weight,
        use_feature_mask=not ns.no_feature_mask,
    )
    log('loading VGG bridge cache')
    VGG._ensure_cache()

    objective_with_aux, eta_from_q, soft_boundary_from_eta, hard_boundary_from_eta, align_boundary, target = setup_model(
        ns.n_steps, ns.chunk, tuple(ns.bbox)
    )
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
            'bbox': list(ns.bbox),
            'loss_mode': 'vgg_style_content_st_hard_forward_soft_backward',
            'straight_through': {
                'forward_boundary': 'hard_argmax_100x100',
                'backward_boundary_jacobian': 'softmax_soft_boundary_beta_50',
                'bridge_resize': 'existing_vgg_bridge_bilinear',
            },
            'start_scales': [1.0, 1.0],
            'real_roi_shape': list(target['real_roi_np'].shape),
            'mask_valid_pixels': int(target['mask_roi_np'].sum()),
            'flip_surface_up': bool(target['flip_surface_up']),
            'exp0_shape': target['exp0_shape'],
            'skip_sanity': ns.skip_sanity,
            'force_opt_after_sanity_fail': ns.force_opt_after_sanity_fail,
            **VGG.config_metadata(),
        },
    }

    if ns.preflight_only:
        preflight = run_preflight(vg, q0, target)
        report['preflight'] = preflight
        if not preflight['pass']:
            raise SystemExit(1)
        return

    if ns.skip_sanity:
        log('sanity: skipped because --skip-sanity was passed')
        sanity = {'pass': True, 'skipped': True, 'reason': '--skip-sanity'}
    else:
        sanity = sanity_gate(vg, q0, ns.eps, target)
    report['sanity'] = sanity

    if not sanity['pass']:
        if not ns.force_opt_after_sanity_fail:
            log('sanity: failed; skipping Adam optimization and writing partial outputs')
            report['pass'] = False
            report['stopped_reason'] = 'sanity gate failed'
            ensure_parent_dirs(outputs)
            rows = [
                aux_to_row(
                    0,
                    sanity['loss0'],
                    sanity['aux0'],
                    onp.array(sanity['grad_q']),
                    sanity['elapsed_s'],
                )
            ]
            save_outputs(ns, report, rows, eta_from_q, soft_boundary_from_eta, hard_boundary_from_eta,
                         align_boundary, target, q0)
            raise SystemExit(1)
        log('sanity: failed; continuing because --force-opt-after-sanity-fail was passed')
        report['sanity_override'] = True

    q_final, rows, stopped_reason = run_optimization(vg, ns)
    report['history'] = rows
    report['stopped_reason'] = stopped_reason or ('sanity gate failed but override was used' if not sanity['pass'] else None)
    report['pass'] = bool(stopped_reason is None and sanity['pass'])
    save_outputs(ns, report, rows, eta_from_q, soft_boundary_from_eta, hard_boundary_from_eta,
                 align_boundary, target, q_final)

    print(f'saved {ns.params_out}')
    print(f'saved {ns.loss_out}')
    print(f'saved {ns.report_out}')
    print(f'saved {ns.trend_out}')
    if stopped_reason:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
