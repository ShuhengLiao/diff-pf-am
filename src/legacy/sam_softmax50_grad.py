'''
SAM softmax50 gradient diagnostic for AM-Bench case 0.

This script intentionally stops before any JAX custom_vjp integration. It asks
only whether a frozen SAM image encoder gives useful dL/dB gradients for the
cached softmax_050 simulated grain-boundary maps.

Usage:
  uv run python -m src.legacy.sam_softmax50_grad --overwrite
'''
import argparse
import importlib
import os
from dataclasses import dataclass

import numpy as onp
import scipy.ndimage as ndi


REAL_SHAPE = (151, 201)
DEFAULT_BBOX = (0, 151, 22, 179)
DEFAULT_MAPS = 'data/numpy/soft_boundary_maps.npz'
DEFAULT_CHECKPOINT = 'data/models/sam_vit_b_01ec64.pth'
DEFAULT_FIGURE = 'data/figures/sam_softmax50_grad.png'
DEFAULT_TXT = 'data/figures/sam_softmax50_loss.txt'
MODEL_TYPE = 'vit_b'
PX_UM_REAL = 1.0
SIM_TO_REAL_SIZE = 201
MIN_BAND_PIXELS = 8
TOP_GRAD_FRAC = 0.05


@dataclass
class PreparedInputs:
    real_roi: onp.ndarray
    real_image: object
    sim_roi: object
    sim_image: object
    mask_roi: onp.ndarray
    mask_inner: onp.ndarray
    mask_sim_full: onp.ndarray


@dataclass
class CaseResult:
    label: str
    loss: float
    sim_roi_np: onp.ndarray
    grad_np: onp.ndarray
    descent_np: onp.ndarray
    grad_aligned_np: onp.ndarray
    band_counts: list
    feature_grid: tuple
    densities: dict
    grad_stats: dict
    overlap_stats: dict


def parse_args():
    p = argparse.ArgumentParser(description='SAM softmax50 dL/dB diagnostic.')
    p.add_argument('--maps', default=DEFAULT_MAPS)
    p.add_argument('--sam-checkpoint', default=os.environ.get('SAM_CHECKPOINT', DEFAULT_CHECKPOINT))
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    p.add_argument('--image-size', type=int, default=512)
    p.add_argument('--bands', type=int, default=8)
    p.add_argument('--figure', default=DEFAULT_FIGURE)
    p.add_argument('--txt', default=DEFAULT_TXT)
    p.add_argument('--bbox', type=int, nargs=4, default=DEFAULT_BBOX,
                   metavar=('R0', 'R1', 'C0', 'C1'))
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


def missing_sam_message(missing, checkpoint):
    lines = [
        'SAM dependencies/checkpoint are required, but are not ready.',
        f'Missing Python module(s): {", ".join(missing) if missing else "none"}',
        f'Checkpoint: {checkpoint or "not provided"}',
        '',
        'Install PyTorch for your platform, then install original SAM:',
        '  pip install git+https://github.com/facebookresearch/segment-anything.git',
        '',
        'Then rerun, optionally passing:',
        f'  uv run python -m src.legacy.sam_softmax50_grad --sam-checkpoint {DEFAULT_CHECKPOINT} --overwrite',
    ]
    return '\n'.join(lines)


def load_sam(checkpoint, device_choice):
    missing = []
    for mod in ['torch', 'segment_anything']:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if not checkpoint or not os.path.exists(checkpoint) or missing:
        raise SystemExit(missing_sam_message(missing, checkpoint))

    import torch
    from segment_anything import sam_model_registry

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
    for p in sam.parameters():
        p.requires_grad_(False)
    return sam, device, torch


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    exp0 = onp.array(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]
    big = ndi.zoom(exp0.astype(float), SIM_TO_REAL_SIZE / exp0.shape[0], order=0) > 0.5
    return big[:shape[0], :shape[1]]


def crop(arr, bbox):
    r0, r1, c0, c1 = bbox
    return arr[r0:r1, c0:c1]


def load_real_and_mask(bbox):
    real = onp.load('data/ambench/grain/gb.npy').astype(onp.float32)
    exp0 = onp.load('data/ambench/melt_pool/exp0.npy')
    mask_full = exp0_real_mask(exp0)
    mask_roi = crop(mask_full, bbox).astype(bool)
    mask_inner = ndi.binary_erosion(mask_roi, structure=ndi.generate_binary_structure(2, 1), border_value=0)
    return real, exp0, mask_roi, mask_inner


def torch_resize_2d(torch, arr, shape, mode='bilinear'):
    x = arr[None, None]
    kwargs = {'mode': mode}
    if mode in ('bilinear', 'bicubic'):
        kwargs['align_corners'] = False
    return torch.nn.functional.interpolate(x, size=shape, **kwargs)[0, 0]


def prepare_real(torch, real_full, mask_roi, bbox, image_size, device):
    real = torch.as_tensor(real_full, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    real_roi = real[bbox[0]:bbox[1], bbox[2]:bbox[3]]
    real_roi = real_roi * mask
    real_image = torch_resize_2d(torch, real_roi, (image_size, image_size), mode='bilinear')
    return real_roi.detach().cpu().numpy(), real_image


def prepare_sim(torch, sim_100_leaf, exp0, mask_roi, bbox, image_size, device):
    sim = sim_100_leaf
    if onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum():
        sim = torch.flip(sim, dims=(0,))
    sim_real_scale = torch_resize_2d(torch, sim, (SIM_TO_REAL_SIZE, SIM_TO_REAL_SIZE), mode='bilinear')
    sim_fov = sim_real_scale[:REAL_SHAPE[0], :REAL_SHAPE[1]]
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    sim_roi = sim_fov[bbox[0]:bbox[1], bbox[2]:bbox[3]]
    sim_roi_masked = sim_roi * mask
    sim_image = torch_resize_2d(torch, sim_roi_masked, (image_size, image_size), mode='bilinear')
    mask_sim_full = onp.asarray(exp0) > 0.5
    if onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum():
        mask_sim_full = mask_sim_full[::-1]
    return sim_roi_masked, sim_image, mask_sim_full


def image_to_rgb_tensor(torch, image_2d):
    return image_2d.clamp(0., 1.)[None, None].repeat(1, 3, 1, 1) * 255.


def encode_features(torch, sam, image_2d):
    rgb = image_to_rgb_tensor(torch, image_2d)
    encoder_size = sam.image_encoder.img_size
    if rgb.shape[-2:] != (encoder_size, encoder_size):
        rgb = torch.nn.functional.interpolate(
            rgb, size=(encoder_size, encoder_size), mode='bilinear', align_corners=False
        )
    x = sam.preprocess(rgb)
    f = sam.image_encoder(x)[0].permute(1, 2, 0)
    return f / (torch.linalg.norm(f, dim=-1, keepdim=True) + 1e-8)


def feature_mask(torch, mask_roi, feature_shape, device):
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    m = torch_resize_2d(torch, mask, feature_shape, mode='nearest') > 0.5
    return m


def feature_band_counts(torch, fmask, bands):
    h = fmask.shape[0]
    edges = onp.linspace(0, h, bands + 1).round().astype(int)
    counts = []
    unstable = []
    for i in range(bands):
        lo, hi = int(edges[i]), int(edges[i + 1])
        count = int(fmask[lo:hi].sum().detach().cpu().item())
        counts.append(count)
        if count < MIN_BAND_PIXELS:
            unstable.append(i)
    return counts, unstable


def band_feature_loss(torch, sim_feat, real_feat, fmask, bands):
    h = sim_feat.shape[0]
    edges = onp.linspace(0, h, bands + 1).round().astype(int)
    loss = sim_feat.new_tensor(0.)
    counts, unstable = feature_band_counts(torch, fmask, bands)
    used = 0
    for i in range(bands):
        lo, hi = int(edges[i]), int(edges[i + 1])
        valid = fmask[lo:hi]
        count = counts[i]
        if count == 0:
            continue
        mean_sim = sim_feat[lo:hi][valid].mean(dim=0)
        mean_real = real_feat[lo:hi][valid].mean(dim=0)
        loss = loss + torch.sum((mean_sim - mean_real) ** 2)
        used += 1
    if used == 0:
        raise RuntimeError('All depth bands have zero valid mask pixels.')
    return loss, counts, unstable


def patch_feature_loss(torch, sim_feat, real_feat, fmask, bands, mode='l2'):
    counts, unstable = feature_band_counts(torch, fmask, bands)
    if not bool(fmask.any().detach().cpu().item()):
        raise RuntimeError('Feature mask has zero valid pixels.')
    sim = sim_feat[fmask]
    real = real_feat[fmask]
    if mode == 'l2':
        loss = torch.sum((sim - real) ** 2, dim=-1).mean()
    elif mode == 'cosine':
        loss = (1. - torch.sum(sim * real, dim=-1)).mean()
    else:
        raise ValueError(f'unknown patch feature loss mode {mode!r}')
    return loss, counts, unstable


def density_inside(boundary, mask):
    vals = onp.asarray(boundary)[mask]
    return float(vals.mean()) if vals.size else float('nan')


def grad_summary(grad, mask_sim_full):
    g = onp.asarray(grad, dtype=onp.float64)
    ag = onp.abs(g)
    total = ag.sum()
    inside = ag[mask_sim_full].sum() / total if total > 0 else onp.nan
    flat = g.reshape(-1)
    aflat = ag.reshape(-1)
    return {
        'norm': float(onp.linalg.norm(flat)),
        'min': float(flat.min()),
        'max': float(flat.max()),
        'abs_q50': float(onp.quantile(aflat, 0.50)),
        'abs_q90': float(onp.quantile(aflat, 0.90)),
        'abs_q99': float(onp.quantile(aflat, 0.99)),
        'mask_inside_abs_fraction': float(inside),
    }


def aligned_grad_for_stats(torch, grad_np, exp0, bbox, device):
    g = torch.as_tensor(grad_np, dtype=torch.float32, device=device)
    if onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum():
        g = torch.flip(g, dims=(0,))
    g_real_scale = torch_resize_2d(torch, g, (SIM_TO_REAL_SIZE, SIM_TO_REAL_SIZE), mode='bilinear')
    g_fov = g_real_scale[:REAL_SHAPE[0], :REAL_SHAPE[1]]
    return g_fov[bbox[0]:bbox[1], bbox[2]:bbox[3]].detach().cpu().numpy()


def overlap_summary(grad_aligned, real_roi, sim_roi, mask_roi, mask_inner):
    ag = onp.abs(grad_aligned)
    valid = mask_roi & onp.isfinite(ag)
    if not valid.any() or ag[valid].max() <= 0:
        return {
            'top_grad_fraction': TOP_GRAD_FRAC,
            'top_grad_pixels': 0,
            'top_grad_mismatch_fraction': float('nan'),
            'top_grad_contour_fraction': float('nan'),
            'top_grad_inner_fraction': float('nan'),
        }
    vals = ag[valid]
    k = max(1, int(onp.ceil(TOP_GRAD_FRAC * vals.size)))
    thresh = onp.partition(vals, vals.size - k)[vals.size - k]
    top = valid & (ag >= thresh)
    mismatch = (onp.abs(real_roi - sim_roi) > 0.25) & mask_roi
    contour = mask_roi & ~mask_inner
    denom = max(int(top.sum()), 1)
    return {
        'top_grad_fraction': TOP_GRAD_FRAC,
        'top_grad_pixels': int(top.sum()),
        'top_grad_mismatch_fraction': float((top & mismatch).sum() / denom),
        'top_grad_contour_fraction': float((top & contour).sum() / denom),
        'top_grad_inner_fraction': float((top & mask_inner).sum() / denom),
    }


def run_case(torch, sam, label, sim_map, real_feat, real_roi_np, mask_roi, mask_inner, exp0, bbox,
             image_size, bands, device, feature_shape):
    sim_leaf = torch.as_tensor(sim_map, dtype=torch.float32, device=device).clone().detach().requires_grad_(True)
    sim_roi, sim_image, mask_sim_full = prepare_sim(torch, sim_leaf, exp0, mask_roi, bbox, image_size, device)
    sim_feat = encode_features(torch, sam, sim_image)
    fmask = feature_mask(torch, mask_roi, feature_shape, device)
    loss, counts, unstable = band_feature_loss(torch, sim_feat, real_feat, fmask, bands)
    loss.backward()
    grad_np = sim_leaf.grad.detach().cpu().numpy().astype(onp.float32)
    sim_roi_np = sim_roi.detach().cpu().numpy().astype(onp.float32)
    grad_aligned = aligned_grad_for_stats(torch, grad_np, exp0, bbox, device)

    densities = {
        'real_inside_mask': density_inside(real_roi_np, mask_roi),
        'sim_inside_mask': density_inside(sim_roi_np, mask_roi),
    }
    stats = grad_summary(grad_np, mask_sim_full)
    overlap = overlap_summary(grad_aligned, real_roi_np, sim_roi_np, mask_roi, mask_inner)
    if unstable:
        overlap['unstable_bands'] = ','.join(str(i) for i in unstable)
    else:
        overlap['unstable_bands'] = 'none'
    return CaseResult(
        label=label,
        loss=float(loss.detach().cpu().item()),
        sim_roi_np=sim_roi_np,
        grad_np=grad_np,
        descent_np=(-grad_np).astype(onp.float32),
        grad_aligned_np=grad_aligned.astype(onp.float32),
        band_counts=counts,
        feature_grid=tuple(int(x) for x in feature_shape),
        densities=densities,
        grad_stats=stats,
        overlap_stats=overlap,
    )


def save_figure(results, real_roi, mask_roi, mask_inner, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    nrows = len(results)
    ncols = 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 3.0 * nrows), squeeze=False)
    overlay = onp.zeros(mask_roi.shape + (3,), dtype=onp.float32)
    overlay[..., 0] = mask_roi.astype(onp.float32) * 0.55
    overlay[..., 1] = mask_inner.astype(onp.float32) * 0.85

    for r, res in enumerate(results):
        diff = onp.abs(real_roi - res.sim_roi_np) * mask_roi
        panels = [
            ('B_real_aligned', real_roi, 'gray', 0., 1.),
            ('B_sim_aligned', res.sim_roi_np, 'gray', 0., 1.),
            ('M_inner / M_melt overlay', overlay, None, None, None),
            ('|B_real - B_sim|', diff, 'magma', 0., max(1e-8, float(diff.max()))),
            ('-dL/dB_sim (100x100)', res.descent_np, 'coolwarm', None, None),
            ('|dL/dB_sim| (100x100)', onp.abs(res.grad_np), 'viridis', 0., None),
        ]
        for c, (title, img, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[r, c]
            if cmap is None:
                ax.imshow(img, origin='upper')
            else:
                if title.startswith('-dL'):
                    lim = float(onp.quantile(onp.abs(img), 0.99)) if onp.any(img) else 1.
                    vmin, vmax = -max(lim, 1e-20), max(lim, 1e-20)
                if title.startswith('|dL'):
                    vmax = float(onp.quantile(img, 0.99)) if onp.any(img) else 1.
                    vmax = max(vmax, 1e-20)
                ax.imshow(img, origin='upper', cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f'{res.label}\n{title}' if c == 0 else title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches='tight')
    plt.close(fig)


def write_report(results, args, device, encoder_size, real_roi_shape, txt):
    lines = [
        'SAM softmax50 gradient diagnostic',
        '',
        'Config',
        f'  maps: {args.maps}',
        f'  sam_checkpoint: {args.sam_checkpoint}',
        f'  model_type: {MODEL_TYPE}',
        f'  device: {device}',
        f'  bbox: {tuple(args.bbox)}',
        f'  roi_shape: {tuple(real_roi_shape)}',
        f'  sam_input_image_size: {args.image_size}x{args.image_size}',
        f'  sam_encoder_input_size: {encoder_size}x{encoder_size}',
        f'  bands: {args.bands}',
        f'  min_band_pixels_for_stable_mean: {MIN_BAND_PIXELS}',
        f'  top_grad_fraction: {TOP_GRAD_FRAC}',
        '',
    ]
    for res in results:
        lines.extend([
            f'Case: {res.label}',
            f'  loss: {res.loss:.10g}',
            f'  B_real density inside mask: {res.densities["real_inside_mask"]:.10g}',
            f'  B_sim density inside mask: {res.densities["sim_inside_mask"]:.10g}',
            f'  feature_grid_size: {res.feature_grid[0]}x{res.feature_grid[1]}',
            '  band_valid_pixel_count: ' + ', '.join(str(x) for x in res.band_counts),
            f'  unstable_bands: {res.overlap_stats["unstable_bands"]}',
            f'  grad_norm: {res.grad_stats["norm"]:.10g}',
            f'  grad_min: {res.grad_stats["min"]:.10g}',
            f'  grad_max: {res.grad_stats["max"]:.10g}',
            f'  grad_abs_q50: {res.grad_stats["abs_q50"]:.10g}',
            f'  grad_abs_q90: {res.grad_stats["abs_q90"]:.10g}',
            f'  grad_abs_q99: {res.grad_stats["abs_q99"]:.10g}',
            f'  mask_inside_gradient_abs_fraction: {res.grad_stats["mask_inside_abs_fraction"]:.10g}',
            f'  top_grad_pixels: {res.overlap_stats["top_grad_pixels"]}',
            f'  top_grad_mismatch_fraction: {res.overlap_stats["top_grad_mismatch_fraction"]:.10g}',
            f'  top_grad_melt_contour_fraction: {res.overlap_stats["top_grad_contour_fraction"]:.10g}',
            f'  top_grad_inner_fraction: {res.overlap_stats["top_grad_inner_fraction"]:.10g}',
            '',
        ])
    with open(txt, 'w') as f:
        f.write('\n'.join(lines))


def main():
    args = parse_args()
    outputs = [args.figure, args.txt]
    require_overwrite(outputs, args.overwrite)

    sam, device, torch = load_sam(args.sam_checkpoint, args.device)
    ensure_parent_dirs(outputs)

    maps = onp.load(args.maps)
    missing = [k for k in ['initial_softmax_050', 'mean_agi_calibrated_softmax_050'] if k not in maps.files]
    if missing:
        raise SystemExit(f'Missing soft-boundary map(s) in {args.maps}: {missing}')

    real_full, exp0, mask_roi, mask_inner = load_real_and_mask(tuple(args.bbox))
    real_roi_np, real_image = prepare_real(torch, real_full, mask_roi, tuple(args.bbox), args.image_size, device)
    with torch.no_grad():
        real_feat = encode_features(torch, sam, real_image).detach()
    feature_shape = tuple(int(x) for x in real_feat.shape[:2])

    results = []
    for label, key in [
        ('initial', 'initial_softmax_050'),
        ('mean_agi_calibrated', 'mean_agi_calibrated_softmax_050'),
    ]:
        result = run_case(
            torch, sam, label, maps[key], real_feat, real_roi_np, mask_roi, mask_inner,
            exp0, tuple(args.bbox), args.image_size, args.bands, device, feature_shape
        )
        results.append(result)

    save_figure(results, real_roi_np, mask_roi, mask_inner, args.figure)
    write_report(results, args, device, sam.image_encoder.img_size, real_roi_np.shape, args.txt)
    print(f'saved {args.figure}')
    print(f'saved {args.txt}')


if __name__ == '__main__':
    main()
