'''
Example 1b — Phase-field parameter identification (slides 13-15), faithful reproduction of the
original example/case2/calibration.py.

Calibrate the grain-energy / gradient-energy pre-coefficient SCALES (m_g_scale, kappa_g_scale) so the
simulated melt-pool grain structure matches AM-Bench AGI. The 5-vector ode_params is
    [m_g_scale, kappa_g_scale, eff, phi1, phi2]
where (eff, phi1, phi2) = the Task-1 thermal calibration (fixed here at [0.5126, 0.2331, 0.7134]),
and the first two multiply the base m_g=2.4e-4, kappa_g=2.77e-9.

Allen-Cahn (slide 13): f_grain = m_g(Σ(η⁴/4-η²/2) + γΣ_{i≠j}η_i²η_j² + 1/4 + (1-ζ)²Ση²),
f_grad = Σ κ_g/2 (∇η)². AGI = (melt-pool line length)/(#grain-boundary intercepts), along y (b) and
z (a), within the melt pool; loss = (AGI_y - 8.94)² + (AGI_z - 9.17)²  (AM-Bench targets, slide 14).
Adam lr 2e-2, gradients via the checkpoint adjoint. Full scale: 100³, 30 η, 64000 grains, 1.5 ms.
'''
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json
import time
import numpy as onp
import jax, jax.image, jax.numpy as np
import optax
import scipy.ndimage as ndi

from src.arguments import args
from src.neper_mesh import neper_domain
from src.allen_cahn import initialization
from src.checkpoint import remat_scan
from src.utils import write_vtk
from src.allen_cahn import make_rhs as ac_make_rhs, make_get_T as ac_make_get_T
from src.reference_code.vgg_st import soft_boundary as SB

# ---- IN718 / domain / fixed constants ----
L = 0.2
Nx = Ny = Nz = 100
N_GRAINS = 64000
NUM_ORIS = 30
DT = 2e-7
TOTAL_TIME = 1.5e-3
T_OFF = 1.5e-3
T_MELT = 1533.
RHO, CP, ALPHA = 8.19e-6, 435., 3.2
QG, L0, GAS = 1.4e5, 3.5e12, 8.314
M_G_BASE, KAPPA_G_BASE = 2.4e-4, 2.77e-9
POWER0, VEL0 = 285., 960.
INTEGRAL_STEPS = 50
THERMAL = (0.5125790, 0.2331401, 0.7133917)        # (eff, phi1, phi2) — Task-1 thermal calibration
CASE = 'full1'                                       # cached 100^3 / 64000-grain mesh
DATA = 'data/ambench/melt_pool'
CASES = {0: (285., 960.), 1: (285., 1200.), 2: (285., 800.), 3: (325., 960.), 4: (245., 960.)}
REAL_SHAPE = (151, 201)
SIM_TO_REAL_SIZE = 201
DEFAULT_BBOX = (0, 151, 22, 179)
OUT_PARAMS = 'data/numpy/grain_params.npy'
OUT_LOSS = 'data/numpy/grain_loss.npy'
OUT_REPORT = 'data/figures/grain_agi_report.json'
OUT_TREND = 'data/figures/grain_agi_trend.png'
TARGET_AGI_B = 8.94
TARGET_AGI_A = 9.17
MULTI_AGI_SPACING = 20
AGI_BAND_WIDTH = 5
MULTI_PARAMS = 'data/numpy/grain_multi_agi_params.npy'
MULTI_LOSS = 'data/numpy/grain_multi_agi_loss.npy'
MULTI_REPORT = 'data/figures/grain_multi_agi_report.json'
MULTI_TREND = 'data/figures/grain_multi_agi_trend.png'
ORIGINAL_PARAMS = 'data/numpy/grain_original_agi_params.npy'
ORIGINAL_LOSS = 'data/numpy/grain_original_agi_loss.npy'
ORIGINAL_REPORT = 'data/figures/grain_original_agi_report.json'
ORIGINAL_TREND = 'data/figures/grain_original_agi_trend.png'
COMPARE_REPORT = 'data/figures/grain_agi_multi_vs_original_report.json'
COMPARE_TREND = 'data/figures/grain_agi_multi_vs_original_trend.png'


def set_params():
    args.case = CASE
    args.num_grains = N_GRAINS
    args.num_oris = NUM_ORIS
    args.domain_length = args.domain_width = args.domain_height = L
    args.dt = DT
    args.T_melt = T_MELT
    args.T_ambient = 300.
    args.dim = 3


def make_get_T(centroids, P, V):
    '''Transient Goldak T via allen_cahn.make_get_T; uses ode_params[2:5]=(eff,phi1,phi2).'''
    gt = ac_make_get_T(centroids, P, V, alpha=ALPHA, rho=RHO, cp=CP, total_time=TOTAL_TIME,
                       t_off=T_OFF, dt=DT, integral_steps=INTEGRAL_STEPS, z_surface=L, T0=300.)
    return lambda t, ode_params: gt(t, ode_params[2], ode_params[3], ode_params[4])


def make_rhs(get_T):
    '''case2 phase-field RHS via allen_cahn.make_rhs (optimized identity energy);
    ode_params[0]=m_g scale, [1]=kappa_g scale multiply the base m_g/kappa_g.'''
    ac_rhs = ac_make_rhs((Nz, Ny, Nx, NUM_ORIS), (L / Nx, L / Ny, L / Nz),
                         L0=L0, Qg=QG, gas_const=GAS, T_melt=T_MELT)

    def state_rhs(eta, t, ode_params):
        T = get_T(t, ode_params)
        return ac_rhs(eta, T, M_G_BASE * ode_params[0], KAPPA_G_BASE * ode_params[1])
    return state_rhs


def _band_from_center(center, width=AGI_BAND_WIDTH):
    half = width // 2
    return int(center - half), int(center + half + 1)


def _agi_band_config(mask, loss_mode='original'):
    if loss_mode == 'original':
        return {
            'loss_mode': 'original',
            'band_width': AGI_BAND_WIDTH,
            'horizontal_z_centers': [60],
            'horizontal_z_slices': [[58, 63]],
            'vertical_y_centers': [42],
            'vertical_y_slices': [[40, 45]],
            'loss_normalization': 1,
        }
    if loss_mode != 'multi_agi':
        raise ValueError(f'unknown AGI loss_mode: {loss_mode}')

    mask_np = onp.asarray(mask) > 0.5
    rows = onp.where(mask_np.any(axis=1))[0]
    cols = onp.where(mask_np.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        raise ValueError('AGI mask has empty bbox at threshold mask > 0.5')
    z_center = int(onp.floor((rows[0] + rows[-1]) / 2. + 0.5))
    y_center = int(onp.floor((cols[0] + cols[-1]) / 2. + 0.5))
    z_centers = [z_center - MULTI_AGI_SPACING, z_center, z_center + MULTI_AGI_SPACING]
    y_centers = [y_center - MULTI_AGI_SPACING, y_center, y_center + MULTI_AGI_SPACING]
    z_slices = [_band_from_center(c) for c in z_centers]
    y_slices = [_band_from_center(c) for c in y_centers]
    for start, stop in z_slices:
        if start < 0 or stop > mask_np.shape[0]:
            raise ValueError(f'multi_agi horizontal band [{start}:{stop}] is outside mask shape {mask_np.shape}')
    for start, stop in y_slices:
        if start < 0 or stop > mask_np.shape[1]:
            raise ValueError(f'multi_agi vertical band [{start}:{stop}] is outside mask shape {mask_np.shape}')
    return {
        'loss_mode': 'multi_agi',
        'band_width': AGI_BAND_WIDTH,
        'mask_threshold': 0.5,
        'mask_bbox_rows': [int(rows[0]), int(rows[-1])],
        'mask_bbox_cols': [int(cols[0]), int(cols[-1])],
        'mask_bbox_center_rounded': [int(z_center), int(y_center)],
        'spacing': MULTI_AGI_SPACING,
        'horizontal_z_centers': [int(x) for x in z_centers],
        'horizontal_z_slices': [[int(a), int(b)] for a, b in z_slices],
        'vertical_y_centers': [int(x) for x in y_centers],
        'vertical_y_slices': [[int(a), int(b)] for a, b in y_slices],
        'loss_normalization': 6,
    }


def make_agi_loss_with_aux(mask, loss_mode='original'):
    '''AGI loss with reportable per-band values. original mode preserves calibration.py get_loss_fn.'''
    config = _agi_band_config(mask, loss_mode)

    def loss_fn(eta):
        eta_xyz = eta.reshape((Nz, Ny, Nx, NUM_ORIS))
        norm = np.maximum(np.linalg.norm(eta_xyz, axis=-1, keepdims=True), 1e-3)
        eta_roi = jax.nn.softmax(100 * (eta_xyz / norm)) * mask[:, :, None, None]
        gb_y = ((np.abs(eta_roi[:, 1:] - eta_roi[:, :-1]).sum(axis=-1)) / 2.).sum(axis=1)
        mp_y = mask.sum(axis=1) * 2 # mesh_size is 2um
        agi_b_lines = np.stack([
            (mp_y[start:stop, None] / gb_y[start:stop]).mean()
            for start, stop in config['horizontal_z_slices']
        ])
        gb_z = ((np.abs(eta_roi[1:] - eta_roi[:-1]).sum(axis=-1)) / 2.).sum(axis=0)
        mp_z = mask.sum(axis=0) * 2 # mesh_size is 2um
        agi_a_lines = np.stack([
            (mp_z[start:stop, None] / gb_z[start:stop]).mean()
            for start, stop in config['vertical_y_slices']
        ])
        agi_b = agi_b_lines.mean()
        agi_a = agi_a_lines.mean()
        loss = (
            ((agi_b_lines - TARGET_AGI_B) ** 2).sum()
            + ((agi_a_lines - TARGET_AGI_A) ** 2).sum()
        ) / config['loss_normalization']
        return loss, {
            'agi_b': agi_b,
            'agi_a': agi_a,
            'agi_b_lines': agi_b_lines,
            'agi_a_lines': agi_a_lines,
        }
    loss_fn.config = config
    return loss_fn


def make_agi_loss(mask, loss_mode='original'):
    loss_with_aux = make_agi_loss_with_aux(mask, loss_mode)

    def loss_fn(eta):
        loss, aux = loss_with_aux(eta)
        return loss, (aux['agi_b'], aux['agi_a'])
    loss_fn.config = loss_with_aux.config
    return loss_fn


def agi_values(eta, mask, loss_mode='original'):
    l, (s1, s2) = make_agi_loss(mask, loss_mode)(eta)
    return float(s2), float(s1)            # (AGI_a/z, AGI_b/y)


def finite_list(xs):
    return [float(x) if onp.isfinite(x) else None for x in onp.asarray(xs).reshape(-1)]


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    exp0 = onp.asarray(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]
    big = ndi.zoom(exp0.astype(float), SIM_TO_REAL_SIZE / exp0.shape[0], order=0) > 0.5
    return big[:shape[0], :shape[1]]


def load_real_roi_and_mask(bbox=DEFAULT_BBOX):
    real_full = onp.load('data/ambench/grain/gb.npy').astype(onp.float32)
    exp0 = onp.load(f'{DATA}/exp0.npy')
    mask_full = exp0_real_mask(exp0)
    r0, r1, c0, c1 = tuple(bbox)
    mask_roi = mask_full[r0:r1, c0:c1].astype(bool)
    real_roi = real_full[r0:r1, c0:c1] * mask_roi.astype(onp.float32)
    flip_surface_up = bool(onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum())
    return real_roi, mask_roi, flip_surface_up


def align_boundary(boundary, bbox, mask_roi, flip_surface_up, method):
    b = boundary
    if flip_surface_up:
        b = np.flip(b, axis=0)
    b = jax.image.resize(b, (SIM_TO_REAL_SIZE, SIM_TO_REAL_SIZE), method=method, antialias=False)
    b = b[:REAL_SHAPE[0], :REAL_SHAPE[1]]
    r0, r1, c0, c1 = tuple(bbox)
    return b[r0:r1, c0:c1] * np.asarray(mask_roi, dtype=np.float32)


def hard_boundary_metrics(hard_roi, real_roi, mask_roi):
    hard = hard_roi > 0.5
    real = real_roi > 0.5
    valid = mask_roi > 0.5
    tp = np.sum((hard & real & valid).astype(np.float32))
    fp = np.sum((hard & (~real) & valid).astype(np.float32))
    fn = np.sum(((~hard) & real & valid).astype(np.float32))
    tn = np.sum(((~hard) & (~real) & valid).astype(np.float32))
    precision = tp / np.maximum(tp + fp, 1.)
    recall = tp / np.maximum(tp + fn, 1.)
    f1 = 2. * precision * recall / np.maximum(precision + recall, 1e-12)
    iou = tp / np.maximum(tp + fp + fn, 1.)
    mse = np.sum(((hard.astype(np.float32) - real.astype(np.float32)) ** 2) * valid.astype(np.float32)) / np.maximum(
        valid.astype(np.float32).sum(), 1.
    )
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


def aux_to_row(iteration, loss, p2, aux, grad, elapsed):
    row = {
        'iter': int(iteration),
        'agi_loss': float(loss),
        'agi_a': float(aux['agi_a']),
        'agi_b': float(aux['agi_b']),
        'm_g_scale': float(p2[0]),
        'kappa_g_scale': float(p2[1]),
        'hard_mse': float(aux['hard_mse']),
        'hard_iou': float(aux['hard_iou']),
        'hard_precision': float(aux['hard_precision']),
        'hard_recall': float(aux['hard_recall']),
        'hard_f1': float(aux['hard_f1']),
        'hard_tp': float(aux['hard_tp']),
        'hard_fp': float(aux['hard_fp']),
        'hard_fn': float(aux['hard_fn']),
        'hard_tn': float(aux['hard_tn']),
        'grad_q_norm': float(onp.linalg.norm(onp.asarray(grad))) if grad is not None else None,
        'grad_q': finite_list(grad) if grad is not None else None,
        'elapsed_s': float(elapsed),
    }
    if 'agi_a_lines' in aux:
        row['agi_a_lines'] = finite_list(aux['agi_a_lines'])
    if 'agi_b_lines' in aux:
        row['agi_b_lines'] = finite_list(aux['agi_b_lines'])
    return row


def save_trend_png(path, rows, real_roi, init_hard_roi, final_soft_roi, final_hard_roi, title='AGI loss'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    it = onp.array([r['iter'] for r in rows], dtype=float)
    loss = onp.array([r['agi_loss'] for r in rows], dtype=float)
    agi_a = onp.array([r['agi_a'] for r in rows], dtype=float)
    agi_b = onp.array([r['agi_b'] for r in rows], dtype=float)
    mg = onp.array([r['m_g_scale'] for r in rows], dtype=float)
    kg = onp.array([r['kappa_g_scale'] for r in rows], dtype=float)
    f1 = onp.array([r['hard_f1'] for r in rows], dtype=float)
    iou = onp.array([r['hard_iou'] for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes[0, 0].plot(it, loss, marker='o')
    axes[0, 0].set_title(title)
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

    axes[0, 3].plot(it, f1, marker='o', label='F1')
    axes[0, 3].plot(it, iou, marker='o', label='IoU')
    axes[0, 3].set_title('hard-boundary metrics')
    axes[0, 3].legend()
    axes[0, 3].grid(alpha=0.25)

    for ax, title, img in zip(
        axes[1, :],
        ['B_real_aligned', 'initial B_sim_hard_argmax', 'final B_sim_soft', 'final B_sim_hard_argmax'],
        [real_roi, init_hard_roi, final_soft_roi, final_hard_roi],
    ):
        ax.imshow(img, origin='upper', cmap='gray', vmin=0., vmax=1.)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def save_compare_trend_png(path, multi_report, original_report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    reports = [('multi AGI', multi_report), ('original AGI', original_report)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax_loss, ax_a, ax_b, ax_params = axes.reshape(-1)
    for label, report in reports:
        rows = report['history']
        it = onp.array([r['iter'] for r in rows], dtype=float)
        loss = onp.array([r['agi_loss'] for r in rows], dtype=float)
        agi_a = onp.array([r['agi_a'] for r in rows], dtype=float)
        agi_b = onp.array([r['agi_b'] for r in rows], dtype=float)
        mg = onp.array([r['m_g_scale'] for r in rows], dtype=float)
        kg = onp.array([r['kappa_g_scale'] for r in rows], dtype=float)
        ax_loss.plot(it, loss, marker='o', ms=3, label=label)
        ax_a.plot(it, agi_a, marker='o', ms=3, label=label)
        ax_b.plot(it, agi_b, marker='o', ms=3, label=label)
        ax_params.plot(it, mg, marker='o', ms=3, label=f'{label} m_g')
        ax_params.plot(it, kg, marker='s', ms=3, label=f'{label} kappa_g')

    ax_loss.set_title('normalized AGI loss')
    ax_a.set_title('AGI_a mean')
    ax_b.set_title('AGI_b mean')
    ax_params.set_title('parameter scales')
    ax_a.axhline(TARGET_AGI_A, color='k', ls='--', alpha=0.4)
    ax_b.axhline(TARGET_AGI_B, color='k', ls='--', alpha=0.4)
    for ax in axes.reshape(-1):
        ax.set_xlabel('iteration')
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def build(n_steps=None):
    set_params()
    poly = neper_domain(CASE, N_GRAINS, L, L, L, Nx, Ny, Nz, regenerate=False)
    centroids = onp.array(poly.mesh.cell_centers().points)
    y0 = initialization(poly)
    mask = np.array(onp.load(f'{DATA}/exp0.npy'))
    return poly, centroids, y0, mask


def make_simulate(state_rhs, y0, n_steps, chunk):
    '''Integration via checkpoint.remat_scan (two-level sqrt-memory remat, in-GPU).'''
    def simulate(ode_params):
        return remat_scan(lambda eta, k: eta + DT * state_rhs(eta, k * DT, ode_params),
                          y0, n_steps, chunk)
    return simulate


def run(
    n_iters=200,
    n_steps=None,
    lr=2e-2,
    chunk=75,
    bbox=DEFAULT_BBOX,
    loss_mode='original',
    params_out=OUT_PARAMS,
    loss_out=OUT_LOSS,
    report_out=OUT_REPORT,
    trend_out=OUT_TREND,
):
    n_steps = n_steps if n_steps is not None else int(round(TOTAL_TIME / DT))
    poly, centroids, y0, mask = build()
    real_roi_np, mask_roi_np, flip_surface_up = load_real_roi_and_mask(tuple(bbox))
    real_roi = np.asarray(real_roi_np, dtype=np.float32)
    mask_roi = np.asarray(mask_roi_np, dtype=np.float32)
    P, V = CASES[0]
    get_T = make_get_T(centroids, P, V)
    state_rhs = make_rhs(get_T)
    simulate = make_simulate(state_rhs, y0, n_steps, chunk)
    agi_loss = make_agi_loss_with_aux(mask, loss_mode)
    agi_config = agi_loss.config
    print(f"cells={y0.shape[0]} oris={NUM_ORIS} steps={n_steps} chunk={chunk} grains~{N_GRAINS} "
          f"loss_mode={loss_mode}")
    print(f"AGI horizontal z slices={agi_config['horizontal_z_slices']} "
          f"vertical y slices={agi_config['vertical_y_slices']}")

    def full_params(p2):
        return [p2[0], p2[1], THERMAL[0], THERMAL[1], THERMAL[2]]

    def objective(p2):
        eta = simulate(full_params(p2))
        loss, agi_aux = agi_loss(eta)
        hard_100 = SB.hard_boundary_from_eta(
            eta,
            x_slice=Nx // 2,
            shape=(Nz, Ny, Nx, NUM_ORIS),
        )
        hard_roi = align_boundary(hard_100, tuple(bbox), mask_roi, flip_surface_up, 'nearest')
        return loss, {
            **agi_aux,
            **hard_boundary_metrics(hard_roi, real_roi, mask_roi),
        }
    vg = jax.jit(jax.value_and_grad(objective, has_aux=True))

    def evaluate(p2):
        eta = simulate(full_params(np.array(p2)))
        return (*agi_values(eta, mask, loss_mode), eta)

    p = np.array([1., 1.]); opt = optax.adam(lr); st = opt.init(p)
    a0, b0, _ = evaluate(p)
    print(f"initial [1,1]: AGI_a={a0:.2f} AGI_b={b0:.2f}  (target AM-Bench a=9.17 b=8.94)")
    Ph = onp.zeros((n_iters + 1, 2)); Lh = onp.zeros(n_iters + 1); Ph[0] = onp.array(p)
    rows = []
    t0 = time.time()
    for it in range(n_iters):
        (l, aux), g = vg(p)
        Ph[it] = onp.array(p); Lh[it] = float(l)
        rows.append(aux_to_row(it, l, p, aux, g, time.time() - t0))
        upd, st = opt.update(g, st); p = optax.apply_updates(p, upd)
        if it % 10 == 0 or it == n_iters - 1:
            print(f"iter {it:3d} m_g={float(p[0]):.3f} kappa_g={float(p[1]):.3f} "
                  f"AGI_a={float(aux['agi_a']):.2f} AGI_b={float(aux['agi_b']):.2f} "
                  f"loss={float(l):.3f} F1={float(aux['hard_f1']):.3f} [{time.time()-t0:.0f}s]")
            os.makedirs(os.path.dirname(params_out), exist_ok=True)
            os.makedirs(os.path.dirname(loss_out), exist_ok=True)
            onp.save(params_out, Ph); onp.save(loss_out, Lh)
    (lf, auxf), _ = vg(p)
    Ph[-1] = onp.array(p); Lh[-1] = float(lf)
    rows.append(aux_to_row(n_iters, lf, p, auxf, None, time.time() - t0))
    a, b, etaf = evaluate(p)
    print(f"\n==== Example 1b grain calibration (case 0, {loss_mode}) ====")
    print(f"calibrated m_g_scale={float(p[0]):.3f} kappa_g_scale={float(p[1]):.3f} ")
    print(f"AGI_a={a:.2f} (slide 10.35), AGI_b={b:.2f}; AM-Bench a=9.17 b=8.94")
    print(f"rel err: a {abs(a-9.17)/9.17*100:.1f}%, b {abs(b-8.94)/8.94*100:.1f}%")
    os.makedirs(os.path.dirname(params_out), exist_ok=True)
    os.makedirs(os.path.dirname(loss_out), exist_ok=True)
    onp.save(params_out, Ph)
    onp.save(loss_out, Lh)

    eta0 = simulate(full_params(np.array([1., 1.])))
    init_hard = onp.asarray(align_boundary(
        SB.hard_boundary_from_eta(eta0, x_slice=Nx // 2, shape=(Nz, Ny, Nx, NUM_ORIS)),
        tuple(bbox), mask_roi, flip_surface_up, 'nearest',
    ))
    final_soft = onp.asarray(align_boundary(
        SB.soft_boundary_from_eta(etaf, beta=50.0, mode='softmax', x_slice=Nx // 2, shape=(Nz, Ny, Nx, NUM_ORIS)),
        tuple(bbox), mask_roi, flip_surface_up, 'linear',
    ))
    final_hard = onp.asarray(align_boundary(
        SB.hard_boundary_from_eta(etaf, x_slice=Nx // 2, shape=(Nz, Ny, Nx, NUM_ORIS)),
        tuple(bbox), mask_roi, flip_surface_up, 'nearest',
    ))
    os.makedirs(os.path.dirname(trend_out), exist_ok=True)
    save_trend_png(trend_out, rows, real_roi_np, init_hard, final_soft, final_hard, title=f'{loss_mode} loss')
    report = {
        'config': {
            'n_iters': int(n_iters),
            'n_steps': int(n_steps),
            'chunk': int(chunk),
            'lr': float(lr),
            'bbox': [int(x) for x in bbox],
            'loss_mode': loss_mode,
            'agi_bands': agi_config,
            'start_scales': [1.0, 1.0],
            'target_agi_a': TARGET_AGI_A,
            'target_agi_b': TARGET_AGI_B,
        },
        'history': rows,
        'final_params': [float(p[0]), float(p[1])],
        'outputs': {
            'params': params_out,
            'loss': loss_out,
            'report': report_out,
            'trend': trend_out,
        },
        'pass': True,
    }
    os.makedirs(os.path.dirname(report_out), exist_ok=True)
    with open(report_out, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f'saved {params_out}')
    print(f'saved {loss_out}')
    print(f'saved {report_out}')
    print(f'saved {trend_out}')
    return report


def _require_overwrite(paths, overwrite):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            'Output file(s) already exist; pass --overwrite to replace them:\n'
            + '\n'.join(existing)
        )


def run_compare_agi(n_iters=200, n_steps=None, lr=2e-2, chunk=75, bbox=DEFAULT_BBOX, overwrite=False):
    paths = [
        MULTI_PARAMS, MULTI_LOSS, MULTI_REPORT, MULTI_TREND,
        ORIGINAL_PARAMS, ORIGINAL_LOSS, ORIGINAL_REPORT, ORIGINAL_TREND,
        COMPARE_REPORT, COMPARE_TREND,
    ]
    _require_overwrite(paths, overwrite)
    print('==== Running mask-centered multi AGI first ====')
    multi_report = run(
        n_iters=n_iters,
        n_steps=n_steps,
        lr=lr,
        chunk=chunk,
        bbox=bbox,
        loss_mode='multi_agi',
        params_out=MULTI_PARAMS,
        loss_out=MULTI_LOSS,
        report_out=MULTI_REPORT,
        trend_out=MULTI_TREND,
    )
    print('==== Running original AGI second ====')
    original_report = run(
        n_iters=n_iters,
        n_steps=n_steps,
        lr=lr,
        chunk=chunk,
        bbox=bbox,
        loss_mode='original',
        params_out=ORIGINAL_PARAMS,
        loss_out=ORIGINAL_LOSS,
        report_out=ORIGINAL_REPORT,
        trend_out=ORIGINAL_TREND,
    )
    os.makedirs(os.path.dirname(COMPARE_TREND), exist_ok=True)
    save_compare_trend_png(COMPARE_TREND, multi_report, original_report)
    compare_report = {
        'config': {
            'n_iters': int(n_iters),
            'n_steps': int(n_steps) if n_steps is not None else int(round(TOTAL_TIME / DT)),
            'chunk': int(chunk),
            'lr': float(lr),
            'bbox': [int(x) for x in bbox],
            'run_order': ['multi_agi', 'original'],
        },
        'multi_agi': multi_report,
        'original': original_report,
        'outputs': {
            'report': COMPARE_REPORT,
            'trend': COMPARE_TREND,
        },
        'pass': True,
    }
    os.makedirs(os.path.dirname(COMPARE_REPORT), exist_ok=True)
    with open(COMPARE_REPORT, 'w') as f:
        json.dump(compare_report, f, indent=2, sort_keys=True)
    print(f'saved {COMPARE_REPORT}')
    print(f'saved {COMPARE_TREND}')
    return compare_report


# ================ slide-15 figure: initial / AM-Bench / calibrated, cases 0-4 ================
EBSD = os.path.join(os.path.dirname(DATA), 'EBSD')     # data/ambench/EBSD/{0-4}.tif (IPF + GB maps)


def _ipf_key_img():
    '''Cubic IPF-z color key ([001]/[101]/[111] triangle) as an RGBA array (matches slide-15 legend).'''
    import io
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from orix import plot as oplot
    from orix.quaternion import symmetry
    from orix.vector import Vector3d
    key = oplot.IPFColorKeyTSL(symmetry.Oh, Vector3d((0, 0, 1)))
    figk = key.plot(return_figure=True)
    figk.axes[0].set_title('')                         # drop the "m-3m" title (overlaps [111])
    buf = io.BytesIO(); figk.savefig(buf, format='png', dpi=120, bbox_inches='tight'); plt.close(figk)
    buf.seek(0)
    return mpimg.imread(buf)


def load_calibrated(default=(3.783, 0.238)):
    '''Calibrated (m_g_scale, kappa_g_scale) = last optimization step in grain_params.npy.'''
    pf = 'data/numpy/grain_params.npy'
    if os.path.exists(pf):
        Ph = onp.load(pf); nz = onp.where(Ph.any(axis=1))[0]
        if len(nz):
            return float(Ph[nz[-1], 0]), float(Ph[nz[-1], 1])
    print(f"{pf} not found — using calibrated (m_g,kappa_g)={default}; run phase_field_model first.")
    return default


def _trim_white(img, thr=250):
    '''Crop fully-white (unindexed) border rows/cols from an EBSD IPF map, to tighten to the grains.'''
    solid = (img[..., :3] < thr).any(axis=-1)                        # True where a pixel is not white
    rows = onp.where(solid.any(axis=1))[0]; cols = onp.where(solid.any(axis=0))[0]
    return img[rows.min():rows.max() + 1, cols.min():cols.max() + 1] if rows.size and cols.size else img


def _sim_xsections(poly, centroids, y0, rgb, m_cal, k_cal, n_steps, chunk, vtk_dir='data/vtk'):
    '''Mid-track y-z grain-id cross-sections for cases 0-4: initial [1,1] and calibrated (m_g,kappa_g).
    Shared initial polycrystal (y0); case-specific thermal (P,V). Cached to slide15_ids.npz. Also writes
    the full 3D calibrated grain structure per case to vtk_dir/case{i}_calibrated.vtk (for ParaView).'''
    def xsec(eta):
        return onp.argmax(onp.array(eta).reshape(Nz, Ny, Nx, NUM_ORIS)[:, :, Nx // 2, :], axis=-1)
    init_ids, cal_ids = [], []
    for i in range(5):
        P, V = CASES[i]
        simulate = jax.jit(make_simulate(make_rhs(make_get_T(centroids, P, V)), y0, n_steps, chunk))
        eta_c = simulate(np.array([m_cal, k_cal, *THERMAL]))
        init_ids.append(xsec(simulate(np.array([1., 1., *THERMAL]))))
        cal_ids.append(xsec(eta_c))
        if vtk_dir:
            write_vtk(poly, eta_c, f'{vtk_dir}/case{i}_calibrated.vtk', rgb=rgb)
        print(f"case {i}: P={P:.0f} V={V:.0f} simulated"
              f"{f' -> {vtk_dir}/case{i}_calibrated.vtk' if vtk_dir else ''}")
    return onp.stack(init_ids), onp.stack(cal_ids)


def run_figure(out='data/figures/ex1_slide15.png', n_steps=None, chunk=75, reuse=False):
    '''Reproduce slide 15: 3 rows (initial guess / AM-Bench EBSD / calibrated prediction) x cases 0-4,
    each a mid-track y-z cross-section, IPF-z colored. Uses the saved calibrated (m_g,kappa_g); does NOT
    re-run the optimization. The AM-Bench row is the experimental EBSD IPF+GB map data/ambench/EBSD/{i}.tif.
    reuse=True re-plots from the cached cross-sections (slide15_ids.npz) without re-simulating.'''
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    n_steps = n_steps if n_steps is not None else int(round(TOTAL_TIME / DT))
    poly, centroids, y0, _ = build()
    rgb_z = onp.array(poly.unique_oris_rgb[2])                       # (num_oris,3) IPF-z colors
    m_cal, k_cal = load_calibrated()
    print(f"cells={y0.shape[0]} steps={n_steps} chunk={chunk}; calibrated m_g={m_cal:.3f} kappa_g={k_cal:.3f}")

    cache = 'data/numpy/slide15_ids.npz'
    if reuse and os.path.exists(cache):
        z = onp.load(cache); init_ids, cal_ids = z['init'], z['cal']
        print(f"reusing cached cross-sections from {cache}")
    else:
        init_ids, cal_ids = _sim_xsections(poly, centroids, y0, rgb_z, m_cal, k_cal, n_steps, chunk)
        onp.savez(cache, init=init_ids, cal=cal_ids)
    init_imgs = [rgb_z[ids] for ids in init_ids]; cal_imgs = [rgb_z[ids] for ids in cal_ids]

    # AM-Bench EBSD IPF+GB maps (all surface-up: cases 1-4 were flipped to match case 0 on disk)
    ebsd = [_trim_white(onp.array(Image.open(f'{EBSD}/{i}.tif').convert('RGB'))) for i in range(5)]

    # ---- assemble the 3x5 grid ----
    os.makedirs('data/figures', exist_ok=True)
    fig, axes = plt.subplots(3, 5, figsize=(17, 9))
    fig.subplots_adjust(left=0.08, right=0.86, top=0.93, bottom=0.04, wspace=0.05, hspace=0.08)
    col_titles = ['#0 (calibration)', '#1', '#2', '#3', '#4']
    row_labels = ['Initial\nguess', 'AM-BENCH\ndata', 'Calibrated\nprediction']
    rows_img = [init_imgs, ebsd, cal_imgs]
    origins = ['lower', 'upper', 'lower']                           # tif surface is at top (upper); sim z up
    for r in range(3):
        for j in range(5):
            ax = axes[r, j]
            ax.imshow(rows_img[r][j], origin=origins[r], aspect='auto')
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[j], fontsize=14)
        axes[r, 0].set_ylabel(row_labels[r], fontsize=14, rotation=0, ha='right', va='center', labelpad=8)

    # IPF-z color key on the right margin
    kimg = _ipf_key_img()
    axk = fig.add_axes([0.87, 0.40, 0.12, 0.22]); axk.imshow(kimg); axk.axis('off')

    # 100 um scale bar on the bottom-right sim panel (sim grid = 2 um/px -> 100 um = 50 px)
    axsb = axes[2, 4]; y0b = Ny * 0.06
    axsb.plot([Nx - 5 - 50, Nx - 5], [y0b, y0b], 'k-', lw=3)
    axsb.text(Nx - 5 - 25, y0b + Ny * 0.02, '100 um', ha='center', va='bottom', fontsize=11)

    fig.suptitle('Example 1: Phase-field parameter identification (mid-track cross-section, IPF-z)', fontsize=16)
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'saved {out}')


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'figure':
        run_figure()
    elif len(sys.argv) > 1 and sys.argv[1] == 'compare-agi':
        import argparse
        parser = argparse.ArgumentParser(description='Run mask-centered multi AGI then original AGI.')
        parser.add_argument('command', nargs='?')
        parser.add_argument('--n-iters', type=int, default=200)
        parser.add_argument('--n-steps', type=int, default=None)
        parser.add_argument('--lr', type=float, default=2e-2)
        parser.add_argument('--chunk', type=int, default=75)
        parser.add_argument('--overwrite', action='store_true')
        ns = parser.parse_args()
        run_compare_agi(
            n_iters=ns.n_iters,
            n_steps=ns.n_steps,
            lr=ns.lr,
            chunk=ns.chunk,
            overwrite=ns.overwrite,
        )
    else:
        run()
