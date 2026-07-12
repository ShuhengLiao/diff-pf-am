'''
Example 1 -- Step 7 ST: hard-forward / soft-backward CLD CDF-L2 calibration.

This script reproduces the paper-style ARCLD / directional chord-length
statistics with hard argmax grain-boundary semantics in the forward CLD score
and soft-boundary gradients in the backward pass. The objective is only grouped
CLD CDF-L2 against the AM-Bench case-0 experimental grain-boundary map. It optimizes only
(m_g_scale, kappa_g_scale); it does not use AGI, SAM, or pixel BCE losses.

Usage:
  uv run python -m src.ex1_step7_soft_cld_st_opt [preflight|optimize|diagnose|target]
'''
import argparse
import json
import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.image
import jax.numpy as np
import jax.scipy.ndimage as jndi
import numpy as onp
import optax
import scipy.ndimage as ndi

from src.reference_code.vgg_st import phase_field_model as G
from src.reference_code.vgg_st import soft_boundary as SB


XSLICE = 50
SOFTMAX_BETA = 50.0
REAL_SHAPE = (151, 201)
SIM_TO_REAL_SIZE = 201
DEFAULT_BBOX = (0, 151, 22, 179)
ANGLE_GROUPS = (
    (0, 1, 2, 3, 4),
    (30, 31, 32, 33, 34),
    (60, 61, 62, 63, 64),
    (90, 91, 92, 93, 94),
)

OUT_TARGET = 'data/numpy/soft_cld_st_cdf_l2_target.npz'
OUT_PARAMS = 'data/numpy/soft_cld_st_cdf_l2_params.npy'
OUT_LOSS = 'data/numpy/soft_cld_st_cdf_l2_loss.npy'
OUT_REPORT = 'data/figures/soft_cld_st_cdf_l2_report.json'
OUT_ALIGN = 'data/figures/soft_cld_st_cdf_l2_alignment.png'
OUT_TREND = 'data/figures/soft_cld_st_cdf_l2_trend.png'


def log(msg):
    print(f'[ex1_step7_soft_cld_st_opt] {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description='ST-CLD CDF-L2 calibration for AM-Bench case0.')
    p.add_argument('command', nargs='?', default='preflight',
                   choices=['preflight', 'optimize', 'diagnose', 'target'])
    p.add_argument('--n-steps', type=int, default=7500)
    p.add_argument('--chunk', type=int, default=75)
    p.add_argument('--n-iters', type=int, default=100)
    p.add_argument('--lr', type=float, default=2e-2)
    p.add_argument('--scale-min', type=float, default=0.05)
    p.add_argument('--scale-max', type=float, default=20.0)
    p.add_argument('--bbox', type=int, nargs=4, default=DEFAULT_BBOX)
    p.add_argument('--lmax-um', type=int, default=80)
    p.add_argument('--sigma-um', type=float, default=1.0)
    p.add_argument('--eps', type=float, default=1e-6)
    p.add_argument('--target-out', default=OUT_TARGET)
    p.add_argument('--params-out', default=OUT_PARAMS)
    p.add_argument('--loss-out', default=OUT_LOSS)
    p.add_argument('--report-out', default=OUT_REPORT)
    p.add_argument('--alignment-out', default=OUT_ALIGN)
    p.add_argument('--trend-out', default=OUT_TREND)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def ensure_parent_dirs(paths):
    for path in paths:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)


def require_overwrite(paths, overwrite):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            'Output file(s) already exist; pass --overwrite to replace them:\n'
            + '\n'.join(existing)
        )


def finite_list(xs):
    return [float(x) if onp.isfinite(x) else None for x in onp.asarray(xs).reshape(-1)]


def finite_float(x):
    x = float(x)
    return x if onp.isfinite(x) else None


def base_config(ns):
    return {
        'case': 'AM-Bench case0',
        'objective': 'hard_forward_soft_backward_sample_st_cdf_l2',
        'loss_type': 'cdf_l2',
        'bbox': [int(x) for x in ns.bbox],
        'pixel_size_um': 1.0,
        'lmax_um': int(ns.lmax_um),
        'sigma_um': float(ns.sigma_um),
        'eps': float(ns.eps),
        'angle_groups': [[int(a) for a in g] for g in ANGLE_GROUPS],
        'soft_boundary': {
            'mode': 'softmax',
            'beta': SOFTMAX_BETA,
            'x_slice': XSLICE,
        },
        'alignment': {
            'real_shape': list(REAL_SHAPE),
            'sim_to_real_size': SIM_TO_REAL_SIZE,
        },
    }


def config_matches(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    exp0 = onp.asarray(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]
    big = ndi.zoom(exp0.astype(float), SIM_TO_REAL_SIZE / exp0.shape[0], order=0) > 0.5
    return big[:shape[0], :shape[1]]


def load_target_arrays(bbox):
    real_full = onp.load('data/ambench/grain/gb.npy').astype(onp.float32)
    exp0 = onp.load('data/ambench/melt_pool/exp0.npy')
    mask_full = exp0_real_mask(exp0)
    r0, r1, c0, c1 = tuple(bbox)
    real_roi = real_full[r0:r1, c0:c1].astype(onp.float32)
    mask_roi = mask_full[r0:r1, c0:c1].astype(bool)
    real_roi = real_roi * mask_roi.astype(onp.float32)
    flip_surface_up = bool(onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum())
    return real_roi, mask_roi, exp0, flip_surface_up


def align_sim_boundary_jax(boundary, bbox, mask_roi, flip_surface_up, method='linear'):
    b = boundary
    if flip_surface_up:
        b = np.flip(b, axis=0)
    b = jax.image.resize(
        b,
        (SIM_TO_REAL_SIZE, SIM_TO_REAL_SIZE),
        method=method,
        antialias=False,
    )
    b = b[:REAL_SHAPE[0], :REAL_SHAPE[1]]
    r0, r1, c0, c1 = tuple(bbox)
    b = b[r0:r1, c0:c1]
    return b * np.asarray(mask_roi, dtype=np.float32)


def align_sim_boundary_np(boundary, bbox, mask_roi, flip_surface_up):
    b = onp.asarray(boundary, dtype=onp.float32)
    if flip_surface_up:
        b = b[::-1]
    b = ndi.zoom(b, SIM_TO_REAL_SIZE / b.shape[0], order=1)
    b = b[:REAL_SHAPE[0], :REAL_SHAPE[1]]
    r0, r1, c0, c1 = tuple(bbox)
    b = b[r0:r1, c0:c1]
    return b * mask_roi.astype(onp.float32)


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


def line_extent_for_offset(height, width, direction, normal, offset):
    dr, dc = direction
    nr, nc = normal
    ts = []
    if abs(dr) > 1e-12:
        for r in (0.0, float(height - 1)):
            t = (r - nr * offset) / dr
            c = nc * offset + dc * t
            if -1e-7 <= c <= width - 1 + 1e-7:
                ts.append(t)
    if abs(dc) > 1e-12:
        for c in (0.0, float(width - 1)):
            t = (c - nc * offset) / dc
            r = nr * offset + dr * t
            if -1e-7 <= r <= height - 1 + 1e-7:
                ts.append(t)
    if len(ts) < 2:
        return None
    return min(ts), max(ts)


def segments_for_angle(mask_roi, angle_deg):
    height, width = mask_roi.shape
    theta = onp.deg2rad(float(angle_deg))
    direction = onp.array([onp.sin(theta), onp.cos(theta)], dtype=float)
    normal = onp.array([-direction[1], direction[0]], dtype=float)
    corners = onp.array(
        [[0, 0], [0, width - 1], [height - 1, 0], [height - 1, width - 1]],
        dtype=float,
    )
    offsets = corners @ normal
    segments = []
    for offset in onp.arange(onp.floor(offsets.min()) - 1, onp.ceil(offsets.max()) + 2):
        ext = line_extent_for_offset(height, width, direction, normal, float(offset))
        if ext is None:
            continue
        t0, t1 = ext
        ts = onp.arange(onp.ceil(t0), onp.floor(t1) + 1, dtype=float)
        if ts.size < 2:
            continue
        coords = normal[None, :] * float(offset) + ts[:, None] * direction[None, :]
        rows = onp.rint(coords[:, 0]).astype(int)
        cols = onp.rint(coords[:, 1]).astype(int)
        keep = (
            (rows >= 0) & (rows < height)
            & (cols >= 0) & (cols < width)
        )
        coords = coords[keep]
        rows = rows[keep]
        cols = cols[keep]
        if coords.shape[0] < 2:
            continue
        in_mask = mask_roi[rows, cols]
        start = None
        for i, v in enumerate(in_mask.tolist() + [False]):
            if v and start is None:
                start = i
            elif (not v) and start is not None:
                if i - start >= 2:
                    segments.append(coords[start:i].astype(onp.float32))
                start = None
    return segments


def make_line_data(mask_roi, real_roi, angles):
    out = {}
    height, width = mask_roi.shape
    for angle in angles:
        segs = segments_for_angle(mask_roi, angle)
        if not segs:
            raise RuntimeError(f'no mask-contained line segments for angle {angle}')
        max_len = max(s.shape[0] for s in segs)
        coords_r = onp.zeros((len(segs), max_len), dtype=onp.float32)
        coords_c = onp.zeros((len(segs), max_len), dtype=onp.float32)
        samples = onp.zeros((len(segs), max_len), dtype=onp.float32)
        lengths = onp.zeros((len(segs),), dtype=onp.int32)
        for i, seg in enumerate(segs):
            n = seg.shape[0]
            lengths[i] = n
            coords_r[i, :n] = seg[:, 0]
            coords_c[i, :n] = seg[:, 1]
            rr = onp.clip(onp.rint(seg[:, 0]).astype(int), 0, height - 1)
            cc = onp.clip(onp.rint(seg[:, 1]).astype(int), 0, width - 1)
            samples[i, :n] = real_roi[rr, cc]
        out[int(angle)] = {
            'coords_r': np.asarray(coords_r),
            'coords_c': np.asarray(coords_c),
            'lengths': np.asarray(lengths),
            'target_samples': np.asarray(samples),
            'num_segments': int(len(segs)),
            'max_len': int(max_len),
            'length_min': int(lengths.min()),
            'length_max': int(lengths.max()),
            'length_mean': float(lengths.mean()),
        }
    return out


def chord_hist_from_samples(samples, lengths, kernel, centers, eps):
    clipped = np.clip(samples, eps, 1.0 - eps)
    samples = jax.lax.stop_gradient(clipped - samples) + samples
    nseg, max_len = samples.shape
    pos = np.arange(max_len)[None, :]
    valid_pos = pos < lengths[:, None]
    b = np.where(valid_pos, samples, eps)
    endpoints = (pos == 0) | (pos == (lengths[:, None] - 1))
    e = np.where(endpoints & valid_pos, 1.0, b)
    log_surv = np.where(valid_pos, np.log1p(-b), 0.0)
    prefix = np.concatenate(
        [np.zeros((nseg, 1), dtype=samples.dtype), np.cumsum(log_surv, axis=1)],
        axis=1,
    )
    hist = np.zeros_like(centers)
    lmax = int(kernel.shape[0])
    for d in range(1, lmax + 1):
        if d >= max_len:
            break
        s_pos = np.arange(max_len - d)[None, :]
        pair_valid = (s_pos + d) < lengths[:, None]
        left = e[:, :max_len - d]
        right = e[:, d:max_len]
        interior = prefix[:, d:max_len] - prefix[:, 1:max_len - d + 1]
        logw = np.log(left) + np.log(right) + interior
        total = np.sum(np.exp(logw) * pair_valid.astype(samples.dtype))
        hist = hist + total * kernel[d - 1]
    hist = hist + eps
    return hist / np.sum(hist)


def chord_hist_from_samples_np(samples, lengths, kernel, centers, eps):
    samples = onp.clip(onp.asarray(samples, dtype=onp.float32), eps, 1.0 - eps)
    lengths = onp.asarray(lengths, dtype=onp.int32)
    kernel = onp.asarray(kernel, dtype=onp.float32)
    centers = onp.asarray(centers, dtype=onp.float32)
    nseg, max_len = samples.shape
    pos = onp.arange(max_len)[None, :]
    valid_pos = pos < lengths[:, None]
    b = onp.where(valid_pos, samples, eps)
    endpoints = (pos == 0) | (pos == (lengths[:, None] - 1))
    e = onp.where(endpoints & valid_pos, 1.0, b)
    log_surv = onp.where(valid_pos, onp.log1p(-b), 0.0)
    prefix = onp.concatenate(
        [onp.zeros((nseg, 1), dtype=samples.dtype), onp.cumsum(log_surv, axis=1)],
        axis=1,
    )
    hist = onp.zeros_like(centers)
    lmax = int(kernel.shape[0])
    for d in range(1, lmax + 1):
        if d >= max_len:
            break
        s_pos = onp.arange(max_len - d)[None, :]
        pair_valid = (s_pos + d) < lengths[:, None]
        left = e[:, :max_len - d]
        right = e[:, d:max_len]
        interior = prefix[:, d:max_len] - prefix[:, 1:max_len - d + 1]
        logw = onp.log(left) + onp.log(right) + interior
        total = onp.sum(onp.exp(logw) * pair_valid.astype(samples.dtype))
        hist = hist + total * kernel[d - 1]
    hist = hist + eps
    return hist / onp.sum(hist)


def grouped_distributions_from_angle_hists(angle_hists):
    grouped = []
    for group in ANGLE_GROUPS:
        h = np.mean(np.stack([angle_hists[int(a)] for a in group]), axis=0)
        grouped.append(h / np.sum(h))
    return np.stack(grouped)


def grouped_distributions_from_angle_hists_np(angle_hists):
    grouped = []
    for group in ANGLE_GROUPS:
        h = onp.mean(onp.stack([angle_hists[int(a)] for a in group]), axis=0)
        grouped.append(h / onp.sum(h))
    return onp.stack(grouped)


def cdf_l2_loss_grouped(target_grouped, q_grouped):
    target_cdf = np.cumsum(target_grouped, axis=-1)
    q_cdf = np.cumsum(q_grouped, axis=-1)
    cdf_delta = q_cdf - target_cdf
    cdf_l2_groups = np.mean(cdf_delta ** 2, axis=-1)
    cdf_abs_groups = np.mean(np.abs(cdf_delta), axis=-1)
    loss = np.mean(cdf_l2_groups)
    return loss, cdf_l2_groups, cdf_abs_groups, target_cdf, q_cdf


def angle_hists_from_boundary(boundary_roi, line_data, kernel, centers, eps):
    hists = {}
    for angle, data in line_data.items():
        r = data['coords_r'].reshape(-1)
        c = data['coords_c'].reshape(-1)
        samples = jndi.map_coordinates(boundary_roi, [r, c], order=1, mode='nearest')
        samples = samples.reshape(data['coords_r'].shape)
        hists[int(angle)] = chord_hist_from_samples(samples, data['lengths'], kernel, centers, eps)
    return hists


def angle_hists_from_st_boundaries(hard_roi, soft_roi, line_data, kernel, centers, eps):
    hists = {}
    for angle, data in line_data.items():
        r = data['coords_r'].reshape(-1)
        c = data['coords_c'].reshape(-1)
        hard_samples = jndi.map_coordinates(hard_roi, [r, c], order=0, mode='nearest')
        soft_samples = jndi.map_coordinates(soft_roi, [r, c], order=1, mode='nearest')
        samples = jax.lax.stop_gradient(hard_samples - soft_samples) + soft_samples
        samples = samples.reshape(data['coords_r'].shape)
        hists[int(angle)] = chord_hist_from_samples(samples, data['lengths'], kernel, centers, eps)
    return hists


def target_angle_hists(line_data, kernel, centers, eps):
    return {
        int(angle): chord_hist_from_samples_np(
            onp.asarray(data['target_samples']),
            onp.asarray(data['lengths']),
            onp.asarray(kernel),
            onp.asarray(centers),
            eps,
        )
        for angle, data in line_data.items()
    }


def kernel_and_centers(lmax_um, sigma_um):
    centers = np.arange(1, int(lmax_um) + 1, dtype=np.float32)
    lengths = np.arange(1, int(lmax_um) + 1, dtype=np.float32)[:, None]
    kernel = np.exp(-0.5 * ((lengths - centers[None, :]) / float(sigma_um)) ** 2) * centers[None, :]
    return kernel, centers


def numpy_config_from_target(z):
    raw = z['config_json']
    return json.loads(str(raw.item() if hasattr(raw, 'item') else raw))


def build_or_load_target(ns, real_roi, mask_roi, line_data, kernel, centers, config):
    if os.path.exists(ns.target_out):
        z = onp.load(ns.target_out, allow_pickle=False)
        cached_config = numpy_config_from_target(z)
        if config_matches(cached_config, config) and not ns.overwrite:
            log(f'loaded target CLD cache {ns.target_out}')
            return {
                'target_grouped': np.asarray(z['target_grouped'], dtype=np.float32),
                'target_angle_hists': {
                    int(a): np.asarray(z[f'angle_{int(a):03d}'], dtype=np.float32)
                    for group in ANGLE_GROUPS for a in group
                },
                'config': cached_config,
            }
        if not ns.overwrite:
            raise SystemExit(
                f'{ns.target_out} exists but its config does not match; pass --overwrite to rebuild it.'
            )

    log('building target CLD distributions')
    angle_hists = target_angle_hists(line_data, kernel, centers, ns.eps)
    grouped = grouped_distributions_from_angle_hists_np(angle_hists)
    ensure_parent_dirs([ns.target_out])
    save = {
        'target_grouped': onp.asarray(grouped, dtype=onp.float32),
        'bin_centers_um': onp.asarray(centers, dtype=onp.float32),
        'real_roi': real_roi.astype(onp.float32),
        'mask_roi': mask_roi.astype(onp.uint8),
        'config_json': onp.array(json.dumps(config, sort_keys=True)),
    }
    for angle, hist in angle_hists.items():
        save[f'angle_{int(angle):03d}'] = onp.asarray(hist, dtype=onp.float32)
    onp.savez(ns.target_out, **save)
    log(f'saved {ns.target_out}')
    return {
        'target_grouped': grouped,
        'target_angle_hists': angle_hists,
        'config': config,
    }


def setup_model(ns, real_roi, mask_roi, flip_surface_up, line_data, target_grouped, kernel, centers):
    log(f'building Example 1 ST-CLD CDF-L2 objective: n_steps={ns.n_steps} chunk={ns.chunk}')
    poly, centroids, y0, mask = G.build()
    get_T = G.make_get_T(centroids, *G.CASES[0])
    simulate = G.make_simulate(G.make_rhs(get_T), y0, ns.n_steps, ns.chunk)
    agi_loss_fn = G.make_agi_loss(mask)
    real_j = np.asarray(real_roi, dtype=np.float32)
    mask_j = np.asarray(mask_roi, dtype=np.float32)
    target_j = np.asarray(target_grouped, dtype=np.float32)

    def full_params_from_q(q):
        p2 = np.exp(q)
        return np.array([p2[0], p2[1], *G.THERMAL])

    def aligned_boundaries_from_eta(eta):
        b_soft_100 = SB.soft_boundary_from_eta(
            eta,
            beta=SOFTMAX_BETA,
            mode='softmax',
            x_slice=XSLICE,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )
        b_hard_100 = SB.hard_boundary_from_eta(
            eta,
            x_slice=XSLICE,
            shape=(G.Nz, G.Ny, G.Nx, G.NUM_ORIS),
        )
        hard_roi = align_sim_boundary_jax(
            b_hard_100, tuple(ns.bbox), mask_j, flip_surface_up, method='nearest'
        )
        soft_roi = align_sim_boundary_jax(
            b_soft_100, tuple(ns.bbox), mask_j, flip_surface_up, method='linear'
        )
        return hard_roi, soft_roi

    def objective_with_aux(q):
        p2 = np.exp(q)
        eta = simulate(full_params_from_q(q))
        hard_roi, soft_roi = aligned_boundaries_from_eta(eta)
        angle_hists = angle_hists_from_st_boundaries(
            hard_roi, soft_roi, line_data, kernel, centers, ns.eps
        )
        q_grouped = grouped_distributions_from_angle_hists(angle_hists)
        loss, cdf_l2_groups, cdf_abs_groups, target_cdf, q_cdf = cdf_l2_loss_grouped(
            target_j, q_grouped
        )
        ce_groups_monitor = -np.sum(target_j * np.log(q_grouped + ns.eps), axis=1)
        ce_monitor = np.mean(ce_groups_monitor)
        q_first_bin = q_grouped[:, 0]
        target_first_bin = target_j[:, 0]
        first_bin_ratio = q_first_bin / np.maximum(target_first_bin, ns.eps)
        agi_val, (agi_b, agi_a) = agi_loss_fn(eta)
        return loss, {
            'q_grouped': q_grouped,
            'q_sums': np.sum(q_grouped, axis=1),
            'target_sums': np.sum(target_j, axis=1),
            'loss_cdf_l2': loss,
            'cdf_l2_groups': cdf_l2_groups,
            'cdf_abs_groups': cdf_abs_groups,
            'target_cdf': target_cdf,
            'q_cdf': q_cdf,
            'ce_monitor': ce_monitor,
            'ce_groups_monitor': ce_groups_monitor,
            'q_first_bin': q_first_bin,
            'target_first_bin': target_first_bin,
            'first_bin_ratio': first_bin_ratio,
            'q_first_bin_mean': np.mean(q_first_bin),
            'target_first_bin_mean': np.mean(target_first_bin),
            'agi_loss': agi_val,
            'agi_a': agi_a,
            'agi_b': agi_b,
            'm_g_scale': p2[0],
            'kappa_g_scale': p2[1],
            'b_roi': hard_roi,
            'soft_roi': soft_roi,
            **hard_boundary_metrics(hard_roi, real_j, mask_j),
        }

    return objective_with_aux


def aux_to_row(iteration, loss, aux, grad_q, elapsed, label=None):
    cdf_l2 = onp.asarray(aux['cdf_l2_groups'])
    cdf_abs = onp.asarray(aux['cdf_abs_groups'])
    ce = onp.asarray(aux['ce_groups_monitor'])
    row = {
        'iter': int(iteration),
        'loss': float(loss),
        'loss_type': 'cdf_l2',
        'loss_cdf_l2': float(loss),
        'cdf_l2_groups': finite_list(cdf_l2),
        'cdf_abs_groups': finite_list(cdf_abs),
        'ce_monitor': finite_float(aux['ce_monitor']),
        'ce_groups_monitor': finite_list(ce),
        'agi_loss': finite_float(aux['agi_loss']),
        'agi_a': finite_float(aux['agi_a']),
        'agi_b': finite_float(aux['agi_b']),
        'm_g_scale': finite_float(aux['m_g_scale']),
        'kappa_g_scale': finite_float(aux['kappa_g_scale']),
        'hard_mse': finite_float(aux['hard_mse']),
        'hard_iou': finite_float(aux['hard_iou']),
        'hard_precision': finite_float(aux['hard_precision']),
        'hard_recall': finite_float(aux['hard_recall']),
        'hard_f1': finite_float(aux['hard_f1']),
        'hard_tp': finite_float(aux['hard_tp']),
        'hard_fp': finite_float(aux['hard_fp']),
        'hard_fn': finite_float(aux['hard_fn']),
        'hard_tn': finite_float(aux['hard_tn']),
        'q_sums': finite_list(aux['q_sums']),
        'target_sums': finite_list(aux['target_sums']),
        'q_first_bin': finite_list(aux['q_first_bin']),
        'target_first_bin': finite_list(aux['target_first_bin']),
        'first_bin_ratio': finite_list(aux['first_bin_ratio']),
        'q_first_bin_mean': finite_float(aux['q_first_bin_mean']),
        'target_first_bin_mean': finite_float(aux['target_first_bin_mean']),
        'grad_q_norm': float(onp.linalg.norm(onp.asarray(grad_q))) if grad_q is not None else None,
        'grad_q': finite_list(grad_q) if grad_q is not None else None,
        'elapsed_s': float(elapsed),
    }
    if label is not None:
        row['label'] = str(label)
    return row


def preflight_pass(loss, aux, grad, target_grouped, mask_roi):
    grad_np = onp.asarray(grad)
    q = onp.asarray(aux['q_grouped'])
    return bool(
        target_grouped.shape == q.shape
        and target_grouped.shape[0] == len(ANGLE_GROUPS)
        and mask_roi.shape == onp.asarray(aux['b_roi']).shape
        and int(mask_roi.sum()) > 0
        and onp.allclose(onp.asarray(aux['target_sums']), 1.0, atol=1e-5)
        and onp.allclose(onp.asarray(aux['q_sums']), 1.0, atol=1e-5)
        and onp.isfinite(float(loss))
        and onp.all(onp.isfinite(grad_np))
        and float(onp.linalg.norm(grad_np)) > 0.0
    )


def run_preflight(vg, q0, target_grouped, mask_roi):
    log('preflight: compiling/running initial ST-CLD CDF-L2 value_and_grad at q=log([1,1])')
    t0 = time.time()
    (loss, aux), grad = vg(q0)
    grad_np = onp.asarray(grad)
    passed = preflight_pass(loss, aux, grad_np, onp.asarray(target_grouped), mask_roi)
    out = {
        'pass': passed,
        'loss0': float(loss),
        'loss_type': 'cdf_l2',
        'loss_cdf_l2': float(loss),
        'cdf_l2_groups': finite_list(aux['cdf_l2_groups']),
        'cdf_abs_groups': finite_list(aux['cdf_abs_groups']),
        'ce_monitor': finite_float(aux['ce_monitor']),
        'ce_groups_monitor': finite_list(aux['ce_groups_monitor']),
        'grad_q': finite_list(grad_np),
        'grad_q_norm': float(onp.linalg.norm(grad_np)),
        'q_sums': finite_list(aux['q_sums']),
        'target_sums': finite_list(aux['target_sums']),
        'q_first_bin': finite_list(aux['q_first_bin']),
        'target_first_bin': finite_list(aux['target_first_bin']),
        'first_bin_ratio': finite_list(aux['first_bin_ratio']),
        'q_first_bin_mean': finite_float(aux['q_first_bin_mean']),
        'target_first_bin_mean': finite_float(aux['target_first_bin_mean']),
        'elapsed_s': float(time.time() - t0),
    }
    log(
        f"preflight: CDF-L2={out['loss_cdf_l2']:.8g} CE_monitor={out['ce_monitor']:.8g} grad_q={out['grad_q']} "
        f"grad_norm={out['grad_q_norm']:.8g} pass={out['pass']}"
    )
    return out, aux, grad_np


def scales_in_range(q, scale_min, scale_max):
    p = onp.exp(onp.asarray(q, dtype=onp.float64))
    return bool(onp.all(onp.isfinite(p)) and onp.all(p >= scale_min) and onp.all(p <= scale_max))


def run_optimization(vg, ns):
    log(f'optimization: starting ST-CLD CDF-L2 Adam n_iters={ns.n_iters} lr={ns.lr}')
    q = np.log(np.array([1.0, 1.0], dtype=np.float32))
    opt = optax.adam(ns.lr)
    opt_state = opt.init(q)
    rows = []
    stopped_reason = None
    t0 = time.time()
    initial_aux = None

    for it in range(ns.n_iters):
        (loss, aux), grad = vg(q)
        if initial_aux is None:
            initial_aux = aux
        loss_f = float(loss)
        grad_np = onp.asarray(grad)
        rows.append(aux_to_row(it, loss_f, aux, grad_np, time.time() - t0))
        log(
            f"iter {it:03d}: L_CDF_L2={loss_f:.8g} "
            f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
            f"L_AGI={float(aux['agi_loss']):.6g} "
            f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g} "
            f"CE_monitor={float(aux['ce_monitor']):.6g} "
            f"CDF_L2_groups={onp.round(onp.asarray(aux['cdf_l2_groups']), 8).tolist()} "
            f"q_first={onp.round(onp.asarray(aux['q_first_bin']), 5).tolist()} "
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
        f"final: L_CDF_L2={float(loss):.8g} "
        f"m={float(aux['m_g_scale']):.6g} k={float(aux['kappa_g_scale']):.6g} "
        f"L_AGI={float(aux['agi_loss']):.6g} "
        f"AGI_a={float(aux['agi_a']):.6g} AGI_b={float(aux['agi_b']):.6g}"
    )
    return q, rows, stopped_reason, initial_aux, aux


def cached_initial_boundary(ns, mask_roi, flip_surface_up):
    path = 'data/numpy/soft_boundary_maps.npz'
    if not os.path.exists(path):
        return None, None
    z = onp.load(path)
    key = 'initial_softmax_050'
    if key not in z.files:
        return None, None
    return align_sim_boundary_np(z[key], tuple(ns.bbox), mask_roi, flip_surface_up), path


def save_alignment_png(path, real_roi, mask_roi, sim_roi, title_suffix=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sim = onp.asarray(sim_roi, dtype=onp.float32)
    real = onp.asarray(real_roi, dtype=onp.float32)
    mask = onp.asarray(mask_roi, dtype=bool)
    overlay = onp.zeros(real.shape + (3,), dtype=onp.float32)
    overlay[..., 0] = real * mask
    overlay[..., 1] = sim * mask

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
    panels = [
        ('B_exp bbox', real),
        ('mask bbox', mask.astype(float)),
        ('B_sim aligned bbox', sim),
        ('B_sim * mask', sim * mask.astype(float)),
        ('target red / sim green', overlay),
    ]
    for ax, (title, img) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, origin='upper', cmap='gray', vmin=0., vmax=1.)
        else:
            ax.imshow(img, origin='upper', vmin=0., vmax=1.)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    if title_suffix:
        fig.suptitle(title_suffix)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def save_trend_png(path, rows, real_roi, init_hard_roi, final_soft_roi, final_hard_roi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    it = onp.array([r['iter'] for r in rows], dtype=float)
    loss = onp.array([r['loss_cdf_l2'] for r in rows], dtype=float)
    mg = onp.array([r['m_g_scale'] for r in rows], dtype=float)
    kg = onp.array([r['kappa_g_scale'] for r in rows], dtype=float)
    agi_a = onp.array([r.get('agi_a', onp.nan) for r in rows], dtype=float)
    agi_b = onp.array([r.get('agi_b', onp.nan) for r in rows], dtype=float)
    f1 = onp.array([r.get('hard_f1', onp.nan) for r in rows], dtype=float)
    iou = onp.array([r.get('hard_iou', onp.nan) for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes[0, 0].plot(it, loss, marker='o')
    axes[0, 0].set_title('ST-CLD CDF-L2')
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


def line_summary(line_data):
    return {
        str(angle): {
            k: v for k, v in data.items()
            if k in ('num_segments', 'max_len', 'length_min', 'length_max', 'length_mean')
        }
        for angle, data in line_data.items()
    }


def base_report(ns, config, real_roi, mask_roi, line_data, target_grouped):
    return {
        'config': {
            **config,
            'n_steps': int(ns.n_steps),
            'chunk': int(ns.chunk),
            'n_iters': int(ns.n_iters),
            'lr': float(ns.lr),
            'scale_min': float(ns.scale_min),
            'scale_max': float(ns.scale_max),
        },
        'shapes': {
            'real_roi': list(real_roi.shape),
            'mask_roi': list(mask_roi.shape),
            'target_grouped': list(onp.asarray(target_grouped).shape),
        },
        'mask_area': int(mask_roi.sum()),
        'line_summary': line_summary(line_data),
        'target_sums': finite_list(onp.asarray(target_grouped).sum(axis=1)),
        'outputs': {
            'target': ns.target_out,
            'params': ns.params_out,
            'loss': ns.loss_out,
            'report': ns.report_out,
            'alignment': ns.alignment_out,
            'trend': ns.trend_out,
        },
    }


def write_report(path, report):
    ensure_parent_dirs([path])
    with open(path, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    log(f'saved {path}')


def save_numpy_outputs(ns, rows):
    ensure_parent_dirs([ns.params_out, ns.loss_out])
    params = onp.array([[r['m_g_scale'], r['kappa_g_scale']] for r in rows], dtype=float)
    losses = onp.array([r['loss_cdf_l2'] for r in rows], dtype=float)
    onp.save(ns.params_out, params)
    onp.save(ns.loss_out, losses)
    log(f'saved {ns.params_out}')
    log(f'saved {ns.loss_out}')


def prepare(ns):
    if ns.n_steps % ns.chunk != 0:
        raise SystemExit(f'--n-steps {ns.n_steps} must be divisible by --chunk {ns.chunk}')
    config = base_config(ns)
    real_roi, mask_roi, exp0, flip_surface_up = load_target_arrays(tuple(ns.bbox))
    angles = [a for group in ANGLE_GROUPS for a in group]
    line_data = make_line_data(mask_roi, real_roi, angles)
    kernel, centers = kernel_and_centers(ns.lmax_um, ns.sigma_um)
    target = build_or_load_target(ns, real_roi, mask_roi, line_data, kernel, centers, config)
    return config, real_roi, mask_roi, flip_surface_up, line_data, kernel, centers, target


def run_target(ns):
    require_overwrite([ns.report_out, ns.alignment_out], ns.overwrite)
    ensure_parent_dirs([ns.report_out, ns.alignment_out, ns.target_out])
    config, real_roi, mask_roi, flip_surface_up, line_data, _, _, target = prepare(ns)
    sim_roi, source = cached_initial_boundary(ns, mask_roi, flip_surface_up)
    if sim_roi is None:
        log('cached initial soft boundary not found; simulating initial boundary for alignment')
        objective = setup_model(
            ns, real_roi, mask_roi, flip_surface_up, line_data, target['target_grouped'],
            *kernel_and_centers(ns.lmax_um, ns.sigma_um)
        )
        _, aux = objective(np.log(np.array([1.0, 1.0], dtype=np.float32)))
        sim_roi = onp.asarray(aux['b_roi'])
        source = 'simulated'
    save_alignment_png(ns.alignment_out, real_roi, mask_roi, sim_roi, source or '')
    log(f'saved {ns.alignment_out}')
    report = base_report(ns, config, real_roi, mask_roi, line_data, target['target_grouped'])
    report['command'] = 'target'
    report['alignment_source'] = source
    write_report(ns.report_out, report)


def run_preflight_command(ns):
    require_overwrite([ns.report_out, ns.alignment_out], ns.overwrite)
    ensure_parent_dirs([ns.report_out, ns.alignment_out])
    config, real_roi, mask_roi, flip_surface_up, line_data, kernel, centers, target = prepare(ns)
    objective = setup_model(ns, real_roi, mask_roi, flip_surface_up, line_data, target['target_grouped'], kernel, centers)
    vg = jax.jit(jax.value_and_grad(objective, has_aux=True))
    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))
    preflight, aux, _ = run_preflight(vg, q0, target['target_grouped'], mask_roi)
    save_alignment_png(ns.alignment_out, real_roi, mask_roi, onp.asarray(aux['b_roi']), 'preflight q=log([1,1])')
    log(f'saved {ns.alignment_out}')
    report = base_report(ns, config, real_roi, mask_roi, line_data, target['target_grouped'])
    report['command'] = 'preflight'
    report['preflight'] = preflight
    report['q_grouped_initial'] = onp.asarray(aux['q_grouped']).tolist()
    write_report(ns.report_out, report)
    if not preflight['pass']:
        raise SystemExit(1)


def run_optimize_command(ns):
    outputs = [ns.params_out, ns.loss_out, ns.report_out, ns.alignment_out, ns.trend_out]
    require_overwrite(outputs, ns.overwrite)
    ensure_parent_dirs(outputs)
    config, real_roi, mask_roi, flip_surface_up, line_data, kernel, centers, target = prepare(ns)
    objective = setup_model(ns, real_roi, mask_roi, flip_surface_up, line_data, target['target_grouped'], kernel, centers)
    vg = jax.jit(jax.value_and_grad(objective, has_aux=True))
    q0 = np.log(np.array([1.0, 1.0], dtype=np.float32))
    preflight, pre_aux, _ = run_preflight(vg, q0, target['target_grouped'], mask_roi)
    if not preflight['pass']:
        report = base_report(ns, config, real_roi, mask_roi, line_data, target['target_grouped'])
        report['command'] = 'optimize'
        report['preflight'] = preflight
        report['pass'] = False
        report['stopped_reason'] = 'preflight failed'
        save_alignment_png(ns.alignment_out, real_roi, mask_roi, onp.asarray(pre_aux['b_roi']), 'failed preflight')
        write_report(ns.report_out, report)
        raise SystemExit(1)

    q_final, rows, stopped_reason, initial_aux, final_aux = run_optimization(vg, ns)
    save_numpy_outputs(ns, rows)
    save_alignment_png(ns.alignment_out, real_roi, mask_roi, onp.asarray(final_aux['b_roi']), 'final optimized boundary')
    log(f'saved {ns.alignment_out}')
    save_trend_png(
        ns.trend_out,
        rows,
        real_roi,
        onp.asarray(initial_aux['b_roi']) if initial_aux is not None else onp.asarray(pre_aux['b_roi']),
        onp.asarray(final_aux['soft_roi']),
        onp.asarray(final_aux['b_roi']),
    )
    log(f'saved {ns.trend_out}')
    report = base_report(ns, config, real_roi, mask_roi, line_data, target['target_grouped'])
    report['command'] = 'optimize'
    report['preflight'] = preflight
    report['history'] = rows
    report['final_q'] = finite_list(q_final)
    report['final_q_grouped'] = onp.asarray(final_aux['q_grouped']).tolist()
    report['stopped_reason'] = stopped_reason
    report['pass'] = stopped_reason is None
    write_report(ns.report_out, report)
    if stopped_reason:
        raise SystemExit(1)


def run_diagnose_command(ns):
    outputs = [ns.report_out, ns.alignment_out, ns.trend_out]
    require_overwrite(outputs, ns.overwrite)
    ensure_parent_dirs(outputs)
    config, real_roi, mask_roi, flip_surface_up, line_data, kernel, centers, target = prepare(ns)
    objective = setup_model(ns, real_roi, mask_roi, flip_surface_up, line_data, target['target_grouped'], kernel, centers)
    eval_fn = jax.jit(objective)
    q_initial = np.log(np.array([1.0, 1.0], dtype=np.float32))
    m_cal, k_cal = G.load_calibrated()
    q_cal = np.log(np.array([m_cal, k_cal], dtype=np.float32))

    target_np = onp.asarray(target['target_grouped'], dtype=onp.float32)
    target_ce_groups = -onp.sum(target_np * onp.log(target_np + ns.eps), axis=1)
    target_cdf = onp.cumsum(target_np, axis=-1)
    target_cdf_delta = target_cdf - target_cdf
    target_cdf_l2_groups = onp.mean(target_cdf_delta ** 2, axis=-1)
    target_cdf_abs_groups = onp.mean(onp.abs(target_cdf_delta), axis=-1)
    target_aux = {
        'q_grouped': target_np,
        'q_sums': target_np.sum(axis=1),
        'target_sums': target_np.sum(axis=1),
        'loss_cdf_l2': onp.float32(0.0),
        'cdf_l2_groups': target_cdf_l2_groups,
        'cdf_abs_groups': target_cdf_abs_groups,
        'target_cdf': target_cdf,
        'q_cdf': target_cdf,
        'ce_monitor': target_ce_groups.mean(),
        'ce_groups_monitor': target_ce_groups,
        'q_first_bin': target_np[:, 0],
        'target_first_bin': target_np[:, 0],
        'first_bin_ratio': onp.ones_like(target_np[:, 0]),
        'q_first_bin_mean': target_np[:, 0].mean(),
        'target_first_bin_mean': target_np[:, 0].mean(),
        'agi_loss': onp.nan,
        'agi_a': onp.nan,
        'agi_b': onp.nan,
        'm_g_scale': onp.nan,
        'kappa_g_scale': onp.nan,
        'hard_mse': onp.nan,
        'hard_iou': onp.nan,
        'hard_precision': onp.nan,
        'hard_recall': onp.nan,
        'hard_f1': onp.nan,
        'hard_tp': onp.nan,
        'hard_fp': onp.nan,
        'hard_fn': onp.nan,
        'hard_tn': onp.nan,
    }

    loss_i, aux_i = eval_fn(q_initial)
    loss_c, aux_c = eval_fn(q_cal)
    rows = [
        aux_to_row(0, 0.0, target_aux, None, 0.0, label='target'),
        aux_to_row(1, float(loss_i), aux_i, None, 0.0, label='init'),
        aux_to_row(2, float(loss_c), aux_c, None, 0.0, label='pure_agi'),
    ]
    save_alignment_png(ns.alignment_out, real_roi, mask_roi, onp.asarray(aux_i['b_roi']), 'diagnose initial')
    log(f'saved {ns.alignment_out}')
    save_trend_png(
        ns.trend_out,
        rows,
        real_roi,
        onp.asarray(aux_i['b_roi']),
        onp.asarray(aux_c['soft_roi']),
        onp.asarray(aux_c['b_roi']),
    )
    log(f'saved {ns.trend_out}')
    report = base_report(ns, config, real_roi, mask_roi, line_data, target['target_grouped'])
    report['command'] = 'diagnose'
    report['rows'] = rows
    report['pure_agi_params'] = [float(m_cal), float(k_cal)]
    write_report(ns.report_out, report)


def main():
    ns = parse_args()
    if ns.command == 'target':
        run_target(ns)
    elif ns.command == 'preflight':
        run_preflight_command(ns)
    elif ns.command == 'optimize':
        run_optimize_command(ns)
    elif ns.command == 'diagnose':
        run_diagnose_command(ns)
    else:
        raise SystemExit(f'unknown command {ns.command!r}')


if __name__ == '__main__':
    main()
