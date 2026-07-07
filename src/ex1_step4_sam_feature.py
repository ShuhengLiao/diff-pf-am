'''
Example 1 -- Step 4: offline SAM image-encoder feature diagnostic.

This script compares real AM-Bench case-0 grain-boundary geometry with cached
phase-field cross-sections. It is deliberately offline: no gradients, no JAX-SAM,
no automatic checkpoint download, and no automatic phase-field simulation.

Usage:
  python -m src.ex1_step4_sam_feature inputs-only
  python -m src.ex1_step4_sam_feature all --sam-checkpoint /path/to/sam_vit_b_01ec64.pth
'''
import argparse
import csv
import importlib
import json
import os
from dataclasses import dataclass

import numpy as onp
from PIL import Image
import scipy.ndimage as ndi


OUT_INPUTS = 'data/figures/sam_feature_inputs.png'
OUT_ALIGNMENT = 'data/figures/sam_feature_alignment_debug.png'
OUT_DISTANCE = 'data/figures/sam_feature_distance.png'
OUT_CSV = 'data/figures/sam_feature_report.csv'
OUT_NPZ = 'data/numpy/sam_feature_metrics.npz'
OUT_FEATURES = 'data/numpy/sam_feature_features.npz'
OUT_PCA = 'data/figures/sam_feature_pca_rgb.png'

MODEL_TYPE = 'vit_b'
DEFAULT_IMAGE_SIZE = 512
LINEAL_RMAX_UM = 22
REAL_SHAPE = (151, 201)
SIM_ROWS = 75
PX_UM_REAL = 1.0
GRAIN_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'ambench', 'grain')


@dataclass
class BoundaryCase:
    label: str
    boundary_full: onp.ndarray
    mask_full: onp.ndarray
    skipped: bool = False
    source: str = ''


@dataclass
class PreparedCase:
    label: str
    boundary_roi: onp.ndarray
    boundary_selected: onp.ndarray
    mask_roi: onp.ndarray
    image: onp.ndarray
    densities: dict
    component_count: int
    skipped: bool = False
    source: str = ''


def parse_args():
    p = argparse.ArgumentParser(description='Offline SAM feature diagnostic for AM-Bench grain boundaries.')
    p.add_argument('command', choices=['inputs-only', 'all'])
    p.add_argument('--output-prefix', default='sam_feature')
    p.add_argument('--sam-checkpoint', default=os.environ.get('SAM_CHECKPOINT'))
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--margin-um', type=float, default=10.0)
    p.add_argument('--image-size', type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument('--bands', type=int, default=8)
    p.add_argument('--normalize-boundary', choices=['none', 'skeleton', 'dilate1'], default='none')
    p.add_argument('--mask-boundary-input', action='store_true',
                   help='Set boundary pixels outside the melt mask to background before SAM encoding.')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--save-features', action='store_true')
    return p.parse_args()


def output_paths(prefix):
    return {
        'inputs': f'data/figures/{prefix}_inputs.png',
        'alignment': f'data/figures/{prefix}_alignment_debug.png',
        'distance': f'data/figures/{prefix}_distance.png',
        'pca': f'data/figures/{prefix}_pca_rgb.png',
        'csv': f'data/figures/{prefix}_report.csv',
        'npz': f'data/numpy/{prefix}_metrics.npz',
        'features': f'data/numpy/{prefix}_features.npz',
    }


def require_overwrite(paths, overwrite):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        msg = '\n'.join(existing)
        raise SystemExit(f'Output file(s) already exist; pass --overwrite to replace them:\n{msg}')


def ensure_parent_dirs(paths):
    for path in paths:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)


def resize_nearest(arr, shape):
    h, w = shape
    im = Image.fromarray(arr)
    out = im.resize((w, h), resample=Image.Resampling.NEAREST)
    return onp.array(out)


def resize_float(arr, shape):
    h, w = shape
    im = Image.fromarray(arr.astype(onp.float32))
    out = im.resize((w, h), resample=Image.Resampling.BILINEAR)
    return onp.array(out, dtype=onp.float32)


def orient_surface_up(arr, exp0):
    out = onp.array(arr)
    # exp0_real_mask uses the widest melt-pool row as the surface and puts it at row 0.
    if exp0[0].sum() < exp0[-1].sum():
        out = out[::-1]
    return out


def load_real():
    gb = onp.load(f'{GRAIN_DIR}/gb.npy').astype(bool)
    mask = onp.load(f'{GRAIN_DIR}/mask.npy').astype(bool)
    return gb, mask


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    exp0 = onp.array(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]
    big = ndi.zoom(exp0.astype(float), 201 / exp0.shape[0], order=0) > 0.5
    return big[:shape[0], :shape[1]]


def boundary_from_ids(ids):
    gx = onp.zeros_like(ids, bool)
    gy = onp.zeros_like(ids, bool)
    gx[:, :-1] = onp.diff(ids, axis=1) != 0
    gy[:-1, :] = onp.diff(ids, axis=0) != 0
    return gx | gy


def lineal_dir(boundary, mask, axis, r_max):
    b = boundary if axis == 1 else boundary.T
    m = mask if axis == 1 else mask.T
    free = onp.zeros(r_max)
    tot = onp.zeros(r_max)
    for rb, rm in zip(b, m):
        idx = onp.where(rm)[0]
        if idx.size < 2:
            continue
        s = slice(idx.min(), idx.max() + 1)
        bb = rb[s].astype(int)
        csum = onp.concatenate([[0], onp.cumsum(bb)])
        n = bb.size
        for r in range(1, r_max + 1):
            if r > n:
                break
            nstart = n - r + 1
            bnd_in = csum[r:] - csum[1:nstart + 1]
            free[r - 1] += onp.sum(bnd_in == 0)
            tot[r - 1] += nstart
    return free / onp.maximum(tot, 1)


def sim_ids_to_real_fov(ids, exp0):
    ids = orient_surface_up(ids, exp0)
    ids_1um = resize_nearest(ids.astype(onp.int32), (201, 201)).astype(onp.int64)
    return ids_1um[:REAL_SHAPE[0], :REAL_SHAPE[1]]


def load_baseline_ids():
    compare_cache = 'data/numpy/ex1_step3_compare_baseline_ids.npz'
    slide_cache = 'data/numpy/slide15_ids.npz'
    if os.path.exists(compare_cache):
        z = onp.load(compare_cache)
        return z['init'], z['cal'], compare_cache
    if os.path.exists(slide_cache):
        z = onp.load(slide_cache)
        return z['init'][0], z['cal'][0], slide_cache + ' case0'
    raise SystemExit(
        'No baseline id cache found. Run `python -m src.ex1_step3_todo compare-baseline` '
        'or `python -m src.ex1_step2_grain figure` first.'
    )


def load_distribution_ids():
    cache = 'data/numpy/ex1_step3_compare_dist_ids.npz'
    if not os.path.exists(cache):
        return None, cache
    z = onp.load(cache)
    return z['cal'], cache


def load_boundary_cases():
    gb, _ = load_real()
    exp0 = onp.load('data/ambench/melt_pool/exp0.npy')
    real_mask = exp0_real_mask(exp0)

    init_ids, cal_ids, base_source = load_baseline_ids()
    init_ids = sim_ids_to_real_fov(init_ids, exp0)
    cal_ids = sim_ids_to_real_fov(cal_ids, exp0)
    sim_mask = exp0_real_mask(exp0)

    cases = [
        BoundaryCase('real', gb.astype(bool), real_mask.astype(bool), source='data/ambench/grain/gb.npy'),
        BoundaryCase('initial', boundary_from_ids(init_ids), sim_mask.astype(bool), source=base_source),
        BoundaryCase('mean_agi_calibrated', boundary_from_ids(cal_ids), sim_mask.astype(bool), source=base_source),
    ]

    dist_ids, dist_source = load_distribution_ids()
    if dist_ids is None:
        cases.append(BoundaryCase('distribution_calibrated', gb.astype(bool), real_mask.astype(bool),
                                  skipped=True, source=dist_source + ' missing'))
    else:
        dist_ids = sim_ids_to_real_fov(dist_ids, exp0)
        cases.append(BoundaryCase('distribution_calibrated', boundary_from_ids(dist_ids),
                                  sim_mask.astype(bool), source=dist_source))
    return cases, real_mask.astype(bool), exp0


def bbox_from_mask(mask, margin_px):
    rows = onp.where(mask.any(axis=1))[0]
    cols = onp.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        raise SystemExit('Real melt-pool mask is empty; cannot define ROI.')
    r0 = max(0, int(rows.min() - margin_px))
    r1 = min(mask.shape[0], int(rows.max() + margin_px + 1))
    c0 = max(0, int(cols.min() - margin_px))
    c1 = min(mask.shape[1], int(cols.max() + margin_px + 1))
    return r0, r1, c0, c1


def crop(arr, bbox):
    r0, r1, c0, c1 = bbox
    return arr[r0:r1, c0:c1]


def normalize_boundary(boundary, mode):
    b = onp.asarray(boundary).astype(bool)
    if mode == 'none':
        return b
    st = ndi.generate_binary_structure(2, 1)
    if mode == 'dilate1':
        return ndi.binary_dilation(b, structure=st)
    if mode == 'skeleton':
        skel = onp.zeros_like(b, dtype=bool)
        work = b.copy()
        while work.any():
            eroded = ndi.binary_erosion(work, structure=st, border_value=0)
            opened = ndi.binary_dilation(eroded, structure=st)
            skel |= work & ~opened
            work = eroded
        return skel
    raise ValueError(f'unknown boundary normalization {mode!r}')


def boundary_density(boundary, mask):
    denom = int(mask.sum())
    return float((boundary & mask).sum() / denom) if denom else float('nan')


def component_count(boundary, mask):
    _, n = ndi.label(boundary & mask, structure=ndi.generate_binary_structure(2, 2))
    return int(n)


def boundary_to_image(boundary, image_size):
    b = resize_nearest(boundary.astype(onp.uint8), (image_size, image_size)).astype(bool)
    img = onp.stack([b, b, b], axis=-1)
    return (img * 255).astype(onp.uint8)


def perturb_real(real_boundary, mask):
    st = ndi.generate_binary_structure(2, 1)
    density = boundary_density(real_boundary, mask)
    rng = onp.random.default_rng(0)
    noise = (rng.random(real_boundary.shape) < density) & mask
    return {
        'real_dilate': ndi.binary_dilation(real_boundary, structure=st),
        'real_erode': ndi.binary_erosion(real_boundary, structure=st, border_value=0),
        'real_noise': noise,
    }


def prepare_cases(cases, real_mask, bbox, image_size, normalize_mode, mask_boundary_input=False):
    common_mask_roi = crop(real_mask, bbox).astype(bool)
    expanded = []
    for c in cases:
        if c.label == 'real':
            expanded.append(c)
            for label, b in perturb_real(c.boundary_full, c.mask_full).items():
                expanded.append(BoundaryCase(label, b.astype(bool), c.mask_full, source='real perturbation'))
        elif not c.skipped:
            expanded.append(c)
        else:
            expanded.append(c)

    prepared = []
    for c in expanded:
        if c.skipped:
            prepared.append(PreparedCase(c.label, onp.zeros_like(common_mask_roi), onp.zeros_like(common_mask_roi),
                                         common_mask_roi, onp.zeros((image_size, image_size, 3), dtype=onp.uint8),
                                         {'none': float('nan'), 'skeleton': float('nan'), 'dilate1': float('nan')},
                                         0, skipped=True, source=c.source))
            continue
        b_roi = crop(c.boundary_full, bbox).astype(bool)
        densities = {m: boundary_density(normalize_boundary(b_roi, m), common_mask_roi)
                     for m in ['none', 'skeleton', 'dilate1']}
        b_sel = normalize_boundary(b_roi, normalize_mode)
        if mask_boundary_input:
            b_sel = b_sel & common_mask_roi
        prepared.append(PreparedCase(
            c.label,
            b_roi,
            b_sel,
            common_mask_roi,
            boundary_to_image(b_sel, image_size),
            densities,
            component_count(b_sel, common_mask_roi),
            skipped=False,
            source=c.source,
        ))
    return prepared


def lineal_distance(real_b, cand_b, mask):
    rmax = int(min(LINEAL_RMAX_UM, max(1, mask.shape[0] - 1), max(1, mask.shape[1] - 1)))
    if rmax < 1:
        return float('nan')
    vals = []
    for axis in [1, 0]:
        lr = lineal_dir(real_b, mask, axis, rmax)
        lc = lineal_dir(cand_b, mask, axis, rmax)
        vals.append(onp.mean((lr - lc) ** 2))
    return float(onp.mean(vals))


def handcrafted_rows(prepared):
    real = next(p for p in prepared if p.label == 'real')
    rows = []
    for p in prepared:
        if p.skipped:
            rows.append({
                'label': p.label, 'comparison': f"real_vs_{p.label}", 'skipped': True,
                'boundary_density': float('nan'), 'density_none': float('nan'),
                'density_skeleton': float('nan'), 'density_dilate1': float('nan'),
                'component_count': float('nan'), 'simple_edge_mse': float('nan'),
                'lineal_path_distance': float('nan'),
            })
            continue
        mask = real.mask_roi
        edge_mse = float(onp.mean((real.boundary_selected[mask].astype(float) -
                                   p.boundary_selected[mask].astype(float)) ** 2))
        rows.append({
            'label': p.label,
            'comparison': f"real_vs_{p.label}",
            'skipped': False,
            'boundary_density': p.densities.get('none', float('nan')),
            'density_none': p.densities.get('none', float('nan')),
            'density_skeleton': p.densities.get('skeleton', float('nan')),
            'density_dilate1': p.densities.get('dilate1', float('nan')),
            'component_count': p.component_count,
            'simple_edge_mse': edge_mse,
            'lineal_path_distance': lineal_distance(real.boundary_selected, p.boundary_selected, mask),
        })
    return rows


def missing_sam_message(missing, checkpoint):
    lines = [
        'SAM dependencies/checkpoint are required for `all`, but are not ready.',
        f'Missing Python module(s): {", ".join(missing) if missing else "none"}',
        f'Checkpoint: {checkpoint or "not provided"}',
        '',
        'Install PyTorch/TorchVision for your platform, then install original SAM:',
        '  pip install git+https://github.com/facebookresearch/segment-anything.git',
        '',
        'Download the ViT-B checkpoint yourself and pass it explicitly:',
        '  python -m src.ex1_step4_sam_feature all --sam-checkpoint /path/to/sam_vit_b_01ec64.pth',
    ]
    return '\n'.join(lines)


def load_sam(checkpoint, device_choice):
    missing = []
    for mod in ['torch', 'segment_anything']:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if not checkpoint or not os.path.exists(checkpoint):
        raise SystemExit(missing_sam_message(missing, checkpoint))
    if missing:
        raise SystemExit(missing_sam_message(missing, checkpoint))

    import torch
    from segment_anything import SamPredictor, sam_model_registry

    if device_choice == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = device_choice
    sam = sam_model_registry[MODEL_TYPE](checkpoint=checkpoint)
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam), device


def extract_features(predictor, prepared):
    feats = {}
    for p in prepared:
        if p.skipped:
            continue
        predictor.set_image(p.image, image_format='RGB')
        f = predictor.features[0].detach().cpu().numpy()       # C,H,W
        f = onp.moveaxis(f, 0, -1).astype(onp.float32)          # H,W,C
        f /= onp.linalg.norm(f, axis=-1, keepdims=True) + 1e-8
        feats[p.label] = f
    return feats


def mask_to_feature_grid(mask_roi, feature_shape):
    m = resize_nearest(mask_roi.astype(onp.uint8), feature_shape).astype(bool)
    if not m.any():
        m[...] = True
    return m


def mean_feature(feature, mask):
    vals = feature[mask]
    if vals.size == 0:
        return onp.full((feature.shape[-1],), onp.nan, dtype=onp.float32)
    return vals.mean(axis=0)


def gram_feature(feature, mask):
    vals = feature[mask]
    if vals.size == 0:
        c = feature.shape[-1]
        return onp.full((c, c), onp.nan, dtype=onp.float32)
    return (vals.T @ vals) / max(vals.shape[0], 1)


def sam_distances(prepared, feats, bands):
    real = next(p for p in prepared if p.label == 'real')
    freal = feats['real']
    fmask = mask_to_feature_grid(real.mask_roi, freal.shape[:2])
    real_mean = mean_feature(freal, fmask)
    real_gram = gram_feature(freal, fmask)

    out = {}
    for p in prepared:
        if p.skipped:
            out[p.label] = {'global_mse': float('nan'), 'band_mse': float('nan'), 'gram_mse': float('nan')}
            continue
        f = feats[p.label]
        global_mse = float(onp.mean((real_mean - mean_feature(f, fmask)) ** 2))

        band_vals = []
        edges = onp.linspace(0, f.shape[0], bands + 1).round().astype(int)
        for i in range(bands):
            lo, hi = edges[i], edges[i + 1]
            bm = onp.zeros_like(fmask)
            bm[lo:hi] = fmask[lo:hi]
            if bm.any():
                band_vals.append(float(onp.mean((mean_feature(freal, bm) - mean_feature(f, bm)) ** 2)))
        band_mse = float(onp.mean(band_vals)) if band_vals else float('nan')
        gram_mse = float(onp.mean((real_gram - gram_feature(f, fmask)) ** 2))
        out[p.label] = {'global_mse': global_mse, 'band_mse': band_mse, 'gram_mse': gram_mse}
    return out


def attach_sam_metrics(rows, distances):
    for r in rows:
        d = distances.get(r['label'], {})
        r['global_mse'] = d.get('global_mse', float('nan'))
        r['band_mse'] = d.get('band_mse', float('nan'))
        r['gram_mse'] = d.get('gram_mse', float('nan'))


def sanity_summary(rows):
    by = {r['label']: r for r in rows}
    metrics = ['global_mse', 'band_mse', 'gram_mse']
    summary = {}
    for m in metrics:
        cal = by.get('mean_agi_calibrated', {}).get(m, float('nan'))
        init = by.get('initial', {}).get(m, float('nan'))
        noise = by.get('real_noise', {}).get(m, float('nan'))
        dil = by.get('real_dilate', {}).get(m, float('nan'))
        ero = by.get('real_erode', {}).get(m, float('nan'))
        real = by.get('real', {}).get(m, float('nan'))
        summary[m] = {
            'real_real_zero': bool(onp.isfinite(real) and abs(real) < 1e-10),
            'calibrated_better_than_initial': bool(onp.isfinite(cal) and onp.isfinite(init) and cal < init),
            'noise_farther_than_small_perturbations': bool(onp.isfinite(noise) and onp.isfinite(dil)
                                                           and onp.isfinite(ero) and noise > max(dil, ero)),
        }
    for r in rows:
        label = r['label']
        if label == 'real':
            r['sanity_pass'] = str(all(v['real_real_zero'] for v in summary.values())).lower()
        elif label == 'mean_agi_calibrated':
            r['sanity_pass'] = str(all(v['calibrated_better_than_initial'] for v in summary.values())).lower()
        elif label == 'real_noise':
            r['sanity_pass'] = str(all(v['noise_farther_than_small_perturbations'] for v in summary.values())).lower()
        elif r.get('skipped'):
            r['sanity_pass'] = ''
        else:
            r['sanity_pass'] = ''
    return summary


def save_inputs_figure(prepared, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shown = [p for p in prepared if p.label in
             ['real', 'initial', 'mean_agi_calibrated', 'distribution_calibrated',
              'real_dilate', 'real_erode', 'real_noise']]
    n = len(shown)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.2))
    if n == 1:
        axes = [axes]
    for ax, p in zip(axes, shown):
        if p.skipped:
            ax.text(0.5, 0.5, 'skipped', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(p.label)
        else:
            ax.imshow(p.boundary_selected, cmap='gray', origin='upper', vmin=0, vmax=1)
            ax.contour(p.mask_roi.astype(float), levels=[0.5], colors='tab:red', linewidths=0.8)
            ax.set_title(f"{p.label}\ndensity={p.densities['none']:.4f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)


def save_alignment_debug(cases, real_mask, bbox, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    r0, r1, c0, c1 = bbox
    base_labels = ['real', 'initial', 'mean_agi_calibrated', 'distribution_calibrated']
    shown = [next((c for c in cases if c.label == label), None) for label in base_labels]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, c, label in zip(axes, shown, base_labels):
        if c is None or c.skipped:
            ax.text(0.5, 0.5, 'skipped', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(label)
        else:
            ax.imshow(c.boundary_full, cmap='gray', origin='upper', vmin=0, vmax=1)
            ax.contour(real_mask.astype(float), levels=[0.5], colors='tab:red', linewidths=0.8)
            ax.contour(c.mask_full.astype(float), levels=[0.5], colors='tab:blue', linewidths=0.8)
            ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec='yellow', lw=1.5))
            ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Alignment debug: yellow ROI bbox, red real mask contour, blue sample mask contour')
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)


def save_distance_figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows2 = [r for r in rows if not r.get('skipped')]
    labels = [r['label'] for r in rows2]
    metrics = ['global_mse', 'band_mse', 'gram_mse']
    x = onp.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, 1.0 * len(labels)), 4.5))
    for i, m in enumerate(metrics):
        vals = [r[m] for r in rows2]
        ax.bar(x + (i - 1) * width, vals, width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel('MSE vs real')
    ax.set_title('SAM image-encoder feature distances')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)


def save_pca_figure(prepared, feats, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    shown = [
        p for p in prepared
        if p.label in ['real', 'initial', 'mean_agi_calibrated', 'distribution_calibrated']
        and not p.skipped
        and p.label in feats
    ]
    if not shown:
        return

    flat = onp.concatenate([feats[p.label].reshape(-1, feats[p.label].shape[-1]) for p in shown], axis=0)
    mean = flat.mean(axis=0, keepdims=True)
    x = flat - mean
    _, _, vt = onp.linalg.svd(x, full_matrices=False)
    pcs = vt[:3].T.astype(onp.float32)
    proj = x @ pcs
    lo = onp.percentile(proj, 1, axis=0)
    hi = onp.percentile(proj, 99, axis=0)
    scale = onp.maximum(hi - lo, 1e-6)

    fig, axes = plt.subplots(2, len(shown), figsize=(3.7 * len(shown), 7.0))
    if len(shown) == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle('Dense SAM latent maps, actual SAM input', fontsize=16)
    for j, p in enumerate(shown):
        axes[0, j].imshow(p.boundary_selected, cmap='gray', origin='upper', vmin=0, vmax=1)
        axes[0, j].contour(p.mask_roi.astype(float), levels=[0.5], colors='tab:red', linewidths=0.8)
        axes[0, j].set_title(p.label)
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])

        f = feats[p.label]
        h, w, c = f.shape
        rgb = (((f.reshape(-1, c) - mean) @ pcs) - lo) / scale
        rgb = onp.clip(rgb.reshape(h, w, 3), 0.0, 1.0)
        axes[1, j].imshow(rgb, origin='upper')
        axes[1, j].set_title('joint PCA-RGB')
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)


def save_csv(rows, out):
    fields = [
        'label', 'comparison', 'global_mse', 'band_mse', 'gram_mse',
        'boundary_density', 'density_none', 'density_skeleton', 'density_dilate1',
        'component_count', 'simple_edge_mse', 'lineal_path_distance',
        'skipped', 'sanity_pass',
    ]
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def save_npz(rows, prepared, bbox, config, sanity, out):
    labels = onp.array([r['label'] for r in rows])
    def arr(name):
        return onp.array([r.get(name, onp.nan) for r in rows], dtype=float)
    onp.savez(
        out,
        labels=labels,
        skipped=onp.array([bool(r.get('skipped')) for r in rows]),
        global_mse=arr('global_mse'),
        band_mse=arr('band_mse'),
        gram_mse=arr('gram_mse'),
        boundary_density=arr('boundary_density'),
        density_none=arr('density_none'),
        density_skeleton=arr('density_skeleton'),
        density_dilate1=arr('density_dilate1'),
        component_count=arr('component_count'),
        simple_edge_mse=arr('simple_edge_mse'),
        lineal_path_distance=arr('lineal_path_distance'),
        bbox=onp.array(bbox, dtype=int),
        image_size=onp.array([config['image_size']], dtype=int),
        roi_shape=onp.array(next(p.mask_roi.shape for p in prepared if p.label == 'real'), dtype=int),
        config_json=onp.array(json.dumps(config, sort_keys=True)),
        sanity_json=onp.array(json.dumps(sanity, sort_keys=True)),
    )


def save_feature_npz(feats, out):
    onp.savez(out, **{k: v for k, v in feats.items()})


def print_report(rows):
    print('\nOffline SAM feature diagnostic report')
    print('label                         skipped  density   components  edge_mse   lineal_dist  global     band       gram')
    for r in rows:
        print(f"{r['label']:<29s} {str(r.get('skipped')):<8s} "
              f"{r.get('boundary_density', onp.nan):>8.4g} {r.get('component_count', onp.nan):>10} "
              f"{r.get('simple_edge_mse', onp.nan):>9.4g} {r.get('lineal_path_distance', onp.nan):>11.4g} "
              f"{r.get('global_mse', onp.nan):>9.4g} {r.get('band_mse', onp.nan):>9.4g} "
              f"{r.get('gram_mse', onp.nan):>9.4g}")


def main():
    ns = parse_args()
    paths = output_paths(ns.output_prefix)
    outputs = [paths['inputs'], paths['alignment'], paths['csv'], paths['npz']]
    if ns.command == 'all':
        outputs.append(paths['distance'])
        outputs.append(paths['pca'])
        if ns.save_features:
            outputs.append(paths['features'])
    require_overwrite(outputs, ns.overwrite)

    cases, real_mask, _ = load_boundary_cases()
    bbox = bbox_from_mask(real_mask, int(round(ns.margin_um / PX_UM_REAL)))
    prepared = prepare_cases(cases, real_mask, bbox, ns.image_size, ns.normalize_boundary,
                             mask_boundary_input=ns.mask_boundary_input)
    rows = handcrafted_rows(prepared)

    feats = None
    if ns.command == 'all':
        predictor, device = load_sam(ns.sam_checkpoint, ns.device)
        feats = extract_features(predictor, prepared)
        attach_sam_metrics(rows, sam_distances(prepared, feats, ns.bands))
        print(f'Using SAM {MODEL_TYPE} on device={device}')
    else:
        attach_sam_metrics(rows, {})

    sanity = sanity_summary(rows)
    config = {
        'command': ns.command,
        'model_type': MODEL_TYPE,
        'sam_checkpoint': ns.sam_checkpoint if ns.command == 'all' else '',
        'device': ns.device,
        'margin_um': ns.margin_um,
        'image_size': ns.image_size,
        'bands': ns.bands,
        'normalize_boundary': ns.normalize_boundary,
        'mask_boundary_input': ns.mask_boundary_input,
        'sources': {c.label: c.source for c in cases},
    }

    ensure_parent_dirs(outputs)
    save_inputs_figure(prepared, paths['inputs'])
    save_alignment_debug(cases, real_mask, bbox, paths['alignment'])
    if ns.command == 'all':
        save_distance_figure(rows, paths['distance'])
        save_pca_figure(prepared, feats, paths['pca'])
    save_csv(rows, paths['csv'])
    save_npz(rows, prepared, bbox, config, sanity, paths['npz'])
    if ns.command == 'all' and ns.save_features:
        save_feature_npz(feats, paths['features'])

    print_report(rows)
    print(f'\nsaved {paths["inputs"]}')
    print(f'saved {paths["alignment"]}')
    if ns.command == 'all':
        print(f'saved {paths["distance"]}')
        print(f'saved {paths["pca"]}')
    print(f'saved {paths["csv"]}')
    print(f'saved {paths["npz"]}')
    if ns.command == 'all' and ns.save_features:
        print(f'saved {paths["features"]}')


if __name__ == '__main__':
    main()
