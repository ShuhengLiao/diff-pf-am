'''
Staged JAX-PyTorch bridge verification for SAM feature loss.

This module exposes a scalar JAX API:

    sam_feature_loss(B_sim_100x100)

and a staged verifier:

    python -m src.sam_bridge verify --overwrite

The verifier deliberately separates forward callbacks, local PyTorch gradients,
fake custom-VJP plumbing, and the real SAM custom-VJP bridge.
'''
import argparse
import json
import os
from dataclasses import dataclass

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import numpy as onp

from src.legacy import sam_softmax50_grad as G


DEFAULT_JSON = 'data/figures/sam_bridge_verify.json'
DEFAULT_PNG = 'data/figures/sam_bridge_verify.png'
DEFAULT_TOP_FRAC = 0.05
DEFAULT_FD_SAMPLES = 16
DEFAULT_FD_EPS = 1e-3
COSINE_GATE = 0.95
SIGN_GATE = 0.95
TOPK_GATE = 0.50
LOSS_HEADS = ('patch_l2', 'patch_cosine', 'band_mean_l2', 'fixed_pca_l2', 'style_content')
STYLE_CONTENT_LAYERS = ('block_0', 'block_5', 'block_11', 'neck')


@dataclass
class BridgeConfig:
    sam_checkpoint: str = G.DEFAULT_CHECKPOINT
    device: str = 'auto'
    bbox: tuple = G.DEFAULT_BBOX
    image_size: int = 512
    bands: int = 8
    loss_head: str = 'patch_l2'
    pca_basis: str = ''
    pca_k: int = 16
    style_weight: float = 1.0
    content_weight: float = 0.05


class SamFeatureExtractor:
    def __init__(self, torch, sam):
        self.torch = torch
        self.sam = sam

    def extract_features(self, image):
        return G.encode_features(self.torch, self.sam, image)

    def _encoder_input(self, image):
        rgb = G.image_to_rgb_tensor(self.torch, image)
        encoder_size = self.sam.image_encoder.img_size
        if rgb.shape[-2:] != (encoder_size, encoder_size):
            rgb = self.torch.nn.functional.interpolate(
                rgb, size=(encoder_size, encoder_size), mode='bilinear', align_corners=False
            )
        return self.sam.preprocess(rgb)

    def _to_hwc(self, name, output):
        if isinstance(output, (tuple, list)):
            output = output[0]
        if name == 'neck':
            return output[0].permute(1, 2, 0)
        return output[0]

    def extract_multi_depth_features(self, image):
        features = {}
        handles = []

        def add_hook(name, module):
            def hook(_module, _inputs, output):
                features[name] = self._to_hwc(name, output)
            handles.append(module.register_forward_hook(hook))

        add_hook('block_0', self.sam.image_encoder.blocks[0])
        add_hook('block_5', self.sam.image_encoder.blocks[5])
        add_hook('block_11', self.sam.image_encoder.blocks[11])
        add_hook('neck', self.sam.image_encoder.neck)
        try:
            _ = self.sam.image_encoder(self._encoder_input(image))
        finally:
            for handle in handles:
                handle.remove()

        missing = [name for name in STYLE_CONTENT_LAYERS if name not in features]
        if missing:
            raise RuntimeError(f'SAM feature hook(s) did not fire: {missing}')
        return {name: features[name] for name in STYLE_CONTENT_LAYERS}


class DepthBandMeanLoss:
    def __init__(self, torch, bands):
        self.torch = torch
        self.bands = bands

    def loss(self, sim_feat, real_feat, feature_mask):
        return G.band_feature_loss(self.torch, sim_feat, real_feat, feature_mask, self.bands)


class PatchFeatureLoss:
    def __init__(self, torch, bands, mode):
        self.torch = torch
        self.bands = bands
        self.mode = mode

    def loss(self, sim_feat, real_feat, feature_mask):
        return G.patch_feature_loss(
            self.torch, sim_feat, real_feat, feature_mask, self.bands, mode=self.mode
        )


class FixedPCALoss:
    def __init__(self, torch, basis_path, pca_k, device, feature_shape):
        if not basis_path:
            raise ValueError('fixed_pca_l2 requires --pca-basis')
        z = onp.load(basis_path, allow_pickle=False)
        mean = onp.asarray(z['mean'], dtype=onp.float32)
        components = onp.asarray(z['components'], dtype=onp.float32)
        if components.ndim != 2 or mean.ndim != 1:
            raise ValueError(f'invalid PCA basis shapes: mean={mean.shape}, components={components.shape}')
        if components.shape[0] != mean.shape[0]:
            raise ValueError(f'PCA basis channel mismatch: mean={mean.shape}, components={components.shape}')
        if not 1 <= int(pca_k) <= components.shape[1]:
            raise ValueError(f'--pca-k must be in [1, {components.shape[1]}], got {pca_k}')
        if 'feature_shape' in z:
            basis_feature_shape = tuple(int(x) for x in onp.asarray(z['feature_shape']).tolist())
            if tuple(feature_shape) != basis_feature_shape:
                raise ValueError(
                    f'PCA basis feature_shape {basis_feature_shape} does not match current {tuple(feature_shape)}'
                )
        self.torch = torch
        self.basis_path = basis_path
        self.pca_k = int(pca_k)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.components = torch.as_tensor(components[:, :self.pca_k], dtype=torch.float32, device=device)
        self.metadata = {
            'pca_basis': basis_path,
            'pca_k': self.pca_k,
            'mean_shape': list(mean.shape),
            'components_shape': list(components.shape),
        }
        if 'explained_variance_ratio' in z:
            evr = onp.asarray(z['explained_variance_ratio'], dtype=onp.float32)
            self.metadata['explained_variance_ratio'] = [float(x) for x in evr[:self.pca_k]]
            self.metadata['explained_variance_ratio_sum'] = float(onp.sum(evr[:self.pca_k]))

    def loss(self, sim_feat, real_feat, feature_mask):
        sim = sim_feat[feature_mask]
        real = real_feat[feature_mask]
        if sim.numel() == 0:
            raise RuntimeError('Feature mask has zero valid pixels.')
        sim_z = (sim - self.mean) @ self.components
        real_z = (real - self.mean) @ self.components
        counts = [int(feature_mask.sum().detach().cpu().item())]
        return self.torch.mean((sim_z - real_z) ** 2), counts, []


class StyleContentLoss:
    def __init__(self, torch, style_weight=1.0, content_weight=0.05):
        self.torch = torch
        self.style_weight = float(style_weight)
        self.content_weight = float(content_weight)
        self.layers = STYLE_CONTENT_LAYERS
        self.metadata = {
            'loss_mode': 'sam_multi_depth_style_content',
            'feature_layers': list(self.layers),
            'style_weight': self.style_weight,
            'content_weight': self.content_weight,
            'layer_weighting': 'uniform_average',
            'normalization': 'none',
            'style_mode': 'masked_gram_mse',
            'content_mode': 'masked_feature_mse',
        }

    def gram(self, vals):
        n = max(int(vals.shape[0]), 1)
        return (vals.T @ vals) / n

    def loss(self, sim_feat, real_feat, feature_mask):
        total = None
        counts = []
        for name in self.layers:
            mask = feature_mask[name]
            if not bool(mask.any().detach().cpu().item()):
                raise RuntimeError(f'Feature mask has zero valid pixels at {name}.')
            sim = sim_feat[name][mask]
            real = real_feat[name][mask]
            style = self.torch.mean((self.gram(sim) - self.gram(real)) ** 2)
            content = self.torch.mean((sim - real) ** 2)
            layer_loss = self.style_weight * style + self.content_weight * content
            total = layer_loss if total is None else total + layer_loss
            counts.append(int(mask.sum().detach().cpu().item()))
        loss = total / len(self.layers)
        return loss, counts, []


def _make_loss_head(
    torch,
    loss_head,
    bands,
    pca_basis='',
    pca_k=16,
    device=None,
    feature_shape=None,
    style_weight=1.0,
    content_weight=0.05,
):
    if loss_head == 'band_mean_l2':
        return DepthBandMeanLoss(torch, bands)
    if loss_head == 'patch_l2':
        return PatchFeatureLoss(torch, bands, mode='l2')
    if loss_head == 'patch_cosine':
        return PatchFeatureLoss(torch, bands, mode='cosine')
    if loss_head == 'fixed_pca_l2':
        return FixedPCALoss(torch, pca_basis, pca_k, device, feature_shape)
    if loss_head == 'style_content':
        return StyleContentLoss(torch, style_weight=style_weight, content_weight=content_weight)
    raise ValueError(f'unknown SAM loss head {loss_head!r}')


_CONFIG = BridgeConfig()
_CACHE = None


def configure(
    sam_checkpoint=None,
    device='auto',
    bbox=G.DEFAULT_BBOX,
    image_size=512,
    bands=8,
    loss_head='patch_l2',
    pca_basis='',
    pca_k=16,
    style_weight=1.0,
    content_weight=0.05,
    clear_cache=True,
):
    '''Configure the module-level bridge cache.'''
    global _CONFIG, _CACHE
    _CONFIG = BridgeConfig(
        sam_checkpoint=sam_checkpoint or os.environ.get('SAM_CHECKPOINT', G.DEFAULT_CHECKPOINT),
        device=device,
        bbox=tuple(bbox),
        image_size=int(image_size),
        bands=int(bands),
        loss_head=str(loss_head),
        pca_basis=str(pca_basis or ''),
        pca_k=int(pca_k),
        style_weight=float(style_weight),
        content_weight=float(content_weight),
    )
    if clear_cache:
        _CACHE = None


def _ensure_cache():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    sam, device, torch = G.load_sam(_CONFIG.sam_checkpoint, _CONFIG.device)
    real_full, exp0, mask_roi, mask_inner = G.load_real_and_mask(_CONFIG.bbox)
    mask_sim_full = onp.asarray(exp0) > 0.5
    if onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum():
        mask_sim_full = mask_sim_full[::-1]
    real_roi_np, real_image = G.prepare_real(
        torch, real_full, mask_roi, _CONFIG.bbox, _CONFIG.image_size, device
    )
    backend = SamFeatureExtractor(torch, sam)
    if _CONFIG.loss_head == 'style_content':
        with torch.no_grad():
            real_feat = {
                name: feat.detach()
                for name, feat in backend.extract_multi_depth_features(real_image).items()
            }
        feature_shape = {
            name: tuple(int(x) for x in feat.shape[:2])
            for name, feat in real_feat.items()
        }
        feature_mask = {
            name: G.feature_mask(torch, mask_roi, shape, device)
            for name, shape in feature_shape.items()
        }
        feature_mask_count = {
            name: int(mask.sum().detach().cpu().item())
            for name, mask in feature_mask.items()
        }
        loss_head = _make_loss_head(
            torch,
            _CONFIG.loss_head,
            _CONFIG.bands,
            device=device,
            style_weight=_CONFIG.style_weight,
            content_weight=_CONFIG.content_weight,
        )
    else:
        with torch.no_grad():
            real_feat = backend.extract_features(real_image).detach()
        feature_shape = tuple(int(x) for x in real_feat.shape[:2])
        feature_mask = G.feature_mask(torch, mask_roi, feature_shape, device)
        feature_mask_count = int(feature_mask.sum().detach().cpu().item())
        loss_head = _make_loss_head(
            torch,
            _CONFIG.loss_head,
            _CONFIG.bands,
            pca_basis=_CONFIG.pca_basis,
            pca_k=_CONFIG.pca_k,
            device=device,
            feature_shape=feature_shape,
            style_weight=_CONFIG.style_weight,
            content_weight=_CONFIG.content_weight,
        )

    _CACHE = {
        'torch': torch,
        'sam': sam,
        'device': device,
        'backend': backend,
        'loss_head': loss_head,
        'real_feat': real_feat,
        'real_roi_np': real_roi_np,
        'exp0': exp0,
        'mask_sim_full': mask_sim_full,
        'mask_roi': mask_roi,
        'mask_inner': mask_inner,
        'feature_mask': feature_mask,
        'feature_shape': feature_shape,
        'feature_mask_count': feature_mask_count,
        'encoder_size': int(sam.image_encoder.img_size),
        'loss_metadata': getattr(loss_head, 'metadata', {}),
        'pca_metadata': getattr(loss_head, 'metadata', {}),
    }
    return _CACHE


def _torch_loss_and_grad(b_sim_np, need_grad=True):
    cache = _ensure_cache()
    torch = cache['torch']
    device = cache['device']
    b_sim_np = onp.array(b_sim_np, dtype=onp.float32, copy=True)
    b = torch.as_tensor(b_sim_np, dtype=torch.float32, device=device)
    if need_grad:
        b = b.clone().detach().requires_grad_(True)
    else:
        b = b.clone().detach()

    _, sim_image, mask_sim_full = G.prepare_sim(
        torch, b, cache['exp0'], cache['mask_roi'], _CONFIG.bbox, _CONFIG.image_size, device
    )
    if _CONFIG.loss_head == 'style_content':
        sim_feat = cache['backend'].extract_multi_depth_features(sim_image)
    else:
        sim_feat = cache['backend'].extract_features(sim_image)
    loss, counts, unstable = cache['loss_head'].loss(
        sim_feat, cache['real_feat'], cache['feature_mask']
    )

    grad_np = None
    if need_grad:
        loss.backward()
        grad_np = b.grad.detach().cpu().numpy().astype(onp.float32)
    return {
        'loss': float(loss.detach().cpu().item()),
        'grad': grad_np,
        'band_counts': [int(x) for x in counts],
        'unstable_bands': [int(x) for x in unstable],
        'feature_grid': cache['feature_shape'],
        'mask_sim_full': mask_sim_full,
    }


def _callback_loss_and_grad(b_sim_np):
    out = _torch_loss_and_grad(onp.asarray(b_sim_np, dtype=onp.float32), need_grad=True)
    return onp.asarray(out['loss'], dtype=onp.float32), out['grad'].astype(onp.float32)


def _callback_loss_only(b_sim_np):
    out = _torch_loss_and_grad(onp.asarray(b_sim_np, dtype=onp.float32), need_grad=False)
    return onp.asarray(out['loss'], dtype=onp.float32)


def _jax_loss_and_grad_callback(b_sim):
    b_sim = jnp.asarray(b_sim, dtype=jnp.float32)
    result_spec = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct(b_sim.shape, jnp.float32),
    )
    return jax.pure_callback(_callback_loss_and_grad, result_spec, b_sim)


def jax_forward_loss_only(b_sim):
    b_sim = jnp.asarray(b_sim, dtype=jnp.float32)
    return jax.pure_callback(
        _callback_loss_only,
        jax.ShapeDtypeStruct((), jnp.float32),
        b_sim,
    )


@jax.custom_vjp
def sam_feature_loss(b_sim):
    loss, _ = _jax_loss_and_grad_callback(b_sim)
    return loss


def _sam_feature_loss_fwd(b_sim):
    loss, grad = _jax_loss_and_grad_callback(b_sim)
    return loss, grad


def _sam_feature_loss_bwd(grad_residual, cotangent):
    return (jnp.asarray(cotangent, dtype=grad_residual.dtype) * grad_residual,)


sam_feature_loss.defvjp(_sam_feature_loss_fwd, _sam_feature_loss_bwd)


def _quad_callback(x_np):
    x = onp.asarray(x_np, dtype=onp.float32)
    return onp.asarray(0.5 * onp.sum(x * x), dtype=onp.float32), x


def _quad_loss_and_grad(x):
    x = jnp.asarray(x, dtype=jnp.float32)
    result_spec = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct(x.shape, jnp.float32),
    )
    return jax.pure_callback(_quad_callback, result_spec, x)


@jax.custom_vjp
def _fake_quadratic_loss(x):
    loss, _ = _quad_loss_and_grad(x)
    return loss


def _fake_quadratic_fwd(x):
    loss, grad = _quad_loss_and_grad(x)
    return loss, grad


def _fake_quadratic_bwd(grad_residual, cotangent):
    return (jnp.asarray(cotangent, dtype=grad_residual.dtype) * grad_residual,)


_fake_quadratic_loss.defvjp(_fake_quadratic_fwd, _fake_quadratic_bwd)


def _require_overwrite(paths, overwrite):
    existing = [p for p in paths if os.path.exists(p)]
    if existing and not overwrite:
        raise SystemExit(
            'Output file(s) already exist; pass --overwrite to replace them:\n'
            + '\n'.join(existing)
        )


def _ensure_parent_dirs(paths):
    for p in paths:
        d = os.path.dirname(p)
        if d:
            os.makedirs(d, exist_ok=True)


def _shift_bool_image(img, dy, dx):
    out = onp.zeros_like(img, dtype=bool)
    h, w = img.shape
    src_r0 = max(0, -dy)
    src_r1 = min(h, h - dy)
    dst_r0 = max(0, dy)
    dst_r1 = min(h, h + dy)
    src_c0 = max(0, -dx)
    src_c1 = min(w, w - dx)
    dst_c0 = max(0, dx)
    dst_c1 = min(w, w + dx)
    if src_r1 > src_r0 and src_c1 > src_c0:
        out[dst_r0:dst_r1, dst_c0:dst_c1] = img[src_r0:src_r1, src_c0:src_c1]
    return out


def _real_perturbation_images(real_image_np, mask_image_np, seed):
    base = onp.asarray(real_image_np) > 0.5
    mask = onp.asarray(mask_image_np) > 0.5
    st = G.ndi.generate_binary_structure(2, 1)
    cases = [('real', base & mask)]
    for radius in [1, 2]:
        cases.append((f'dilate_r{radius}', G.ndi.binary_dilation(base, structure=st, iterations=radius) & mask))
        cases.append((f'erode_r{radius}', G.ndi.binary_erosion(base, structure=st, iterations=radius, border_value=0) & mask))
    for pix in [8, 16]:
        for name, dy, dx in [
            ('up', -pix, 0),
            ('down', pix, 0),
            ('left', 0, -pix),
            ('right', 0, pix),
        ]:
            cases.append((f'shift_{name}_{pix}px', _shift_bool_image(base, dy, dx) & mask))
    for dy in [-8, 8]:
        for dx in [-8, 8]:
            label = f'shift_diag_{"d" if dy > 0 else "u"}{"r" if dx > 0 else "l"}_8px'
            cases.append((label, _shift_bool_image(base, dy, dx) & mask))

    rng = onp.random.default_rng(seed)
    drop = (rng.random(base.shape) < 0.05) & base
    add = (rng.random(base.shape) < 0.01) & mask
    cases.append(('noise_drop5_add1_seed0', ((base & ~drop) | add) & mask))
    return [(label, img.astype(onp.float32)) for label, img in cases]


def _save_pca_diagnostic_png(path, explained, feature_shape, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = onp.arange(1, len(explained) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(x, explained)
    axes[0].set_xlabel('PC')
    axes[0].set_ylabel('explained variance ratio')
    axes[0].set_title('Fixed PCA basis spectrum')
    axes[0].grid(axis='y', alpha=0.25)
    axes[1].plot(x, onp.cumsum(explained), marker='o')
    axes[1].set_xlabel('PC')
    axes[1].set_ylabel('cumulative explained variance')
    axes[1].set_ylim(0, min(1.0, max(0.05, float(onp.cumsum(explained)[-1]) * 1.15)))
    axes[1].set_title(f'feature grid {feature_shape[0]}x{feature_shape[1]}, samples={len(labels)}')
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def precompute_pca(ns):
    _require_overwrite([ns.output, ns.json, ns.png], ns.overwrite)
    _ensure_parent_dirs([ns.output, ns.json, ns.png])

    sam, device, torch = G.load_sam(ns.sam_checkpoint, ns.device)
    real_full, exp0, mask_roi, _ = G.load_real_and_mask(tuple(ns.bbox))
    _, real_image = G.prepare_real(torch, real_full, mask_roi, tuple(ns.bbox), ns.image_size, device)
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    mask_image = G.torch_resize_2d(torch, mask, (ns.image_size, ns.image_size), mode='nearest')
    real_image_np = real_image.detach().cpu().numpy()
    mask_image_np = mask_image.detach().cpu().numpy()
    perturbations = _real_perturbation_images(real_image_np, mask_image_np, ns.seed)

    feats = []
    labels = []
    feature_shape = None
    feature_mask_np = None
    with torch.no_grad():
        for label, image_np in perturbations:
            image = torch.as_tensor(image_np, dtype=torch.float32, device=device)
            feat = G.encode_features(torch, sam, image).detach().cpu().numpy().astype(onp.float32)
            if feature_shape is None:
                feature_shape = tuple(int(x) for x in feat.shape[:2])
                feature_mask = G.feature_mask(torch, mask_roi, feature_shape, device)
                feature_mask_np = feature_mask.detach().cpu().numpy().astype(bool)
            feats.append(feat[feature_mask_np])
            labels.append(label)

    flat = onp.concatenate(feats, axis=0).astype(onp.float64)
    mean = flat.mean(axis=0)
    centered = flat - mean
    _, s, vt = onp.linalg.svd(centered, full_matrices=False)
    max_k = int(ns.max_k)
    if not 1 <= max_k <= vt.shape[0]:
        raise SystemExit(f'--max-k must be in [1, {vt.shape[0]}], got {max_k}')
    eig = s ** 2
    explained = eig / max(float(eig.sum()), 1e-30)
    components = vt[:max_k].T.astype(onp.float32)
    explained_k = explained[:max_k].astype(onp.float32)
    config = {
        'sam_checkpoint': ns.sam_checkpoint,
        'device': str(device),
        'bbox': [int(x) for x in ns.bbox],
        'image_size': int(ns.image_size),
        'max_k': max_k,
        'seed': int(ns.seed),
        'perturbation_level': '512px_boundary_image',
        'perturbation_scale': 'latent_1_2_cells',
        'fit_region': 'melt_pool_mask_only',
        'labels': labels,
        'num_mask_patches': int(feature_mask_np.sum()),
        'num_feature_vectors': int(flat.shape[0]),
    }
    onp.savez_compressed(
        ns.output,
        mean=mean.astype(onp.float32),
        components=components,
        explained_variance_ratio=explained_k,
        feature_shape=onp.asarray(feature_shape, dtype=onp.int32),
        mask=feature_mask_np.astype(onp.uint8),
        perturbation_labels=onp.asarray(labels),
        config_json=onp.asarray(json.dumps(config, sort_keys=True)),
    )
    report = {
        'config': config,
        'basis': {
            'output': ns.output,
            'mean_shape': [int(mean.shape[0])],
            'components_shape': [int(components.shape[0]), int(components.shape[1])],
            'feature_shape': [int(x) for x in feature_shape],
            'explained_variance_ratio': [float(x) for x in explained_k],
            'explained_variance_ratio_sum': float(onp.sum(explained_k)),
        },
    }
    with open(ns.json, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)
    _save_pca_diagnostic_png(ns.png, explained_k, feature_shape, labels)
    print(f'saved {ns.output}')
    print(f'saved {ns.json}')
    print(f'saved {ns.png}')


def _grad_metrics(ref, cand, top_frac=DEFAULT_TOP_FRAC):
    ref = onp.asarray(ref, dtype=onp.float64)
    cand = onp.asarray(cand, dtype=onp.float64)
    diff = cand - ref
    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    ref_norm = float(onp.linalg.norm(ref_flat))
    cand_norm = float(onp.linalg.norm(cand_flat))
    cosine = float(onp.dot(ref_flat, cand_flat) / max(ref_norm * cand_norm, 1e-30))
    max_abs_err = float(onp.max(onp.abs(diff)))
    rel_l2_err = float(onp.linalg.norm(diff.reshape(-1)) / max(ref_norm, 1e-30))

    nontriv = onp.abs(ref_flat) > max(1e-8, 0.01 * float(onp.max(onp.abs(ref_flat))))
    if nontriv.any():
        sign_agreement = float(onp.mean(onp.sign(ref_flat[nontriv]) == onp.sign(cand_flat[nontriv])))
        nontriv_count = int(nontriv.sum())
    else:
        sign_agreement = float('nan')
        nontriv_count = 0

    k = max(1, int(onp.ceil(top_frac * ref_flat.size)))
    ref_top_idx = onp.argpartition(onp.abs(ref_flat), ref_flat.size - k)[ref_flat.size - k:]
    cand_top_idx = onp.argpartition(onp.abs(cand_flat), cand_flat.size - k)[cand_flat.size - k:]
    top_overlap = float(len(set(ref_top_idx.tolist()) & set(cand_top_idx.tolist())) / k)

    return {
        'ref_norm': ref_norm,
        'candidate_norm': cand_norm,
        'cosine_similarity': cosine,
        'max_abs_err': max_abs_err,
        'rel_l2_err': rel_l2_err,
        'sign_agreement': sign_agreement,
        'nontrivial_count': nontriv_count,
        'topk_fraction': top_frac,
        'topk_overlap': top_overlap,
    }


def _finite_diff_check(b_sim_np, grad_np, samples, eps, seed):
    cache = _ensure_cache()
    loss0 = _torch_loss_and_grad(b_sim_np, need_grad=False)['loss']
    valid = onp.argwhere(cache['mask_sim_full'])
    if not len(valid):
        valid = onp.argwhere(onp.ones_like(b_sim_np, dtype=bool))

    abs_grad = onp.abs(grad_np)
    mask = onp.zeros_like(abs_grad, dtype=bool)
    mask[tuple(valid.T)] = True
    threshold = onp.quantile(abs_grad[mask], 0.75) if onp.any(mask) else 0.
    candidates = onp.argwhere(mask & (abs_grad >= threshold))
    if len(candidates) == 0:
        candidates = valid

    rng = onp.random.default_rng(seed)
    take = min(int(samples), len(candidates))
    pick = candidates[rng.choice(len(candidates), size=take, replace=False)]

    fd_vals = []
    ag_vals = []
    for z, y in pick:
        plus = onp.array(b_sim_np, dtype=onp.float32, copy=True)
        minus = onp.array(b_sim_np, dtype=onp.float32, copy=True)
        plus[z, y] += eps
        minus[z, y] -= eps
        lp = _torch_loss_and_grad(plus, need_grad=False)['loss']
        lm = _torch_loss_and_grad(minus, need_grad=False)['loss']
        fd = (lp - lm) / (2. * eps)
        fd_vals.append(float(fd))
        ag_vals.append(float(grad_np[z, y]))

    fd_vals = onp.asarray(fd_vals, dtype=onp.float64)
    ag_vals = onp.asarray(ag_vals, dtype=onp.float64)
    diff = fd_vals - ag_vals
    denom = max(float(onp.linalg.norm(fd_vals) * onp.linalg.norm(ag_vals)), 1e-30)
    cosine = float(onp.dot(fd_vals, ag_vals) / denom)
    sign_agreement = float(onp.mean(onp.sign(fd_vals) == onp.sign(ag_vals))) if len(fd_vals) else float('nan')

    grad64 = onp.asarray(grad_np, dtype=onp.float64)
    grad_norm = float(onp.linalg.norm(grad64.reshape(-1)))
    directional = {
        'grad_norm': grad_norm,
        'eps': float(eps),
        'loss_minus_grad': float('nan'),
        'loss_plus_grad': float('nan'),
        'finite_diff_directional_derivative': float('nan'),
        'expected_directional_derivative': grad_norm,
        'relative_error': float('nan'),
        'descent_pass': False,
        'pass': False,
    }
    if grad_norm > 0 and onp.all(onp.isfinite(grad64)):
        direction = (grad64 / grad_norm).astype(onp.float32)
        l_minus = _torch_loss_and_grad((b_sim_np - eps * direction).astype(onp.float32), need_grad=False)['loss']
        l_plus = _torch_loss_and_grad((b_sim_np + eps * direction).astype(onp.float32), need_grad=False)['loss']
        fd_dir = (l_plus - l_minus) / (2. * eps)
        rel = abs(fd_dir - grad_norm) / max(grad_norm, 1e-30)
        descent_pass = bool(onp.isfinite(l_minus) and l_minus < loss0)
        directional.update({
            'loss_minus_grad': float(l_minus),
            'loss_plus_grad': float(l_plus),
            'finite_diff_directional_derivative': float(fd_dir),
            'relative_error': float(rel),
            'descent_pass': descent_pass,
            'pass': bool(descent_pass and onp.isfinite(fd_dir) and fd_dir > 0.),
        })

    coordinate_pass = bool(
        onp.isfinite(cosine)
        and cosine > 0.90
        and sign_agreement > 0.80
    )
    return {
        'samples': int(take),
        'eps': float(eps),
        'loss0': float(loss0),
        'finite_diff_norm': float(onp.linalg.norm(fd_vals)),
        'autograd_sample_norm': float(onp.linalg.norm(ag_vals)),
        'cosine_similarity': cosine,
        'sign_agreement': sign_agreement,
        'max_abs_err': float(onp.max(onp.abs(diff))) if len(diff) else float('nan'),
        'mean_abs_err': float(onp.mean(onp.abs(diff))) if len(diff) else float('nan'),
        'coordinate_pass': coordinate_pass,
        'directional_check': directional,
        'sample_indices': [[int(z), int(y)] for z, y in pick],
    }


def _stage_a(case_maps):
    rows = {}
    for label, b in case_maps.items():
        torch_out = _torch_loss_and_grad(b, need_grad=False)
        jax_loss = float(jax.jit(jax_forward_loss_only)(jnp.asarray(b, dtype=jnp.float32)))
        abs_err = abs(jax_loss - torch_out['loss'])
        rel_err = abs_err / max(abs(torch_out['loss']), 1e-30)
        rows[label] = {
            'torch_loss': float(torch_out['loss']),
            'jax_callback_loss': jax_loss,
            'abs_err': float(abs_err),
            'rel_err': float(rel_err),
            'feature_grid': list(torch_out['feature_grid']),
            'band_valid_pixel_count': torch_out['band_counts'],
            'unstable_bands': torch_out['unstable_bands'],
            'pass': bool(onp.isfinite(jax_loss) and (abs_err <= 1e-5 or rel_err <= 1e-5)),
        }
    return rows


def _stage_b(case_maps, torch_refs, samples, eps):
    rows = {}
    for i, (label, b) in enumerate(case_maps.items()):
        rows[label] = _finite_diff_check(b, torch_refs[label]['grad'], samples, eps, seed=100 + i)
        rows[label]['pass'] = bool(rows[label]['directional_check']['pass'])
    return rows


def _stage_c():
    x = jnp.linspace(-1., 1., 17, dtype=jnp.float32).reshape(17, 1)
    value, grad = jax.jit(jax.value_and_grad(_fake_quadratic_loss))(x)
    scaled_value, scaled_grad = jax.jit(jax.value_and_grad(lambda y: 3. * _fake_quadratic_loss(y)))(x)
    x_np = onp.asarray(x)
    grad_np = onp.asarray(grad)
    scaled_grad_np = onp.asarray(scaled_grad)
    err = float(onp.max(onp.abs(grad_np - x_np)))
    scaled_err = float(onp.max(onp.abs(scaled_grad_np - 3. * x_np)))
    return {
        'loss': float(value),
        'scaled_loss': float(scaled_value),
        'max_abs_grad_err': err,
        'max_abs_scaled_grad_err': scaled_err,
        'pass': bool(err <= 1e-6 and scaled_err <= 1e-6),
    }


def _stage_d(case_maps, torch_refs):
    rows = {}
    for label, b in case_maps.items():
        value, grad = jax.jit(jax.value_and_grad(sam_feature_loss))(jnp.asarray(b, dtype=jnp.float32))
        jax_grad = onp.asarray(grad, dtype=onp.float32)
        metrics = _grad_metrics(torch_refs[label]['grad'], jax_grad)
        metrics.update({
            'jax_loss': float(value),
            'torch_loss': float(torch_refs[label]['loss']),
            'loss_abs_err': float(abs(float(value) - torch_refs[label]['loss'])),
            'finite': bool(onp.isfinite(value) and onp.all(onp.isfinite(jax_grad))),
            'pass': bool(
                onp.isfinite(value)
                and onp.all(onp.isfinite(jax_grad))
                and metrics['cosine_similarity'] > COSINE_GATE
                and metrics['sign_agreement'] > SIGN_GATE
                and metrics['topk_overlap'] > TOPK_GATE
            ),
        })
        rows[label] = metrics
    return rows


def _save_png(path, case_maps, torch_refs, jax_grads):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = list(case_maps.keys())
    fig, axes = plt.subplots(len(labels), 3, figsize=(9.5, 3.0 * len(labels)), squeeze=False)
    for r, label in enumerate(labels):
        ref = torch_refs[label]['grad']
        cand = jax_grads[label]
        diff = onp.abs(cand - ref)
        panels = [
            ('PyTorch dL/dB', ref, 'coolwarm'),
            ('JAX bridge dL/dB', cand, 'coolwarm'),
            ('abs difference', diff, 'viridis'),
        ]
        for c, (title, img, cmap) in enumerate(panels):
            ax = axes[r, c]
            if cmap == 'coolwarm':
                lim = float(onp.quantile(onp.abs(img), 0.99)) if onp.any(img) else 1.
                ax.imshow(img, origin='upper', cmap=cmap, vmin=-max(lim, 1e-20), vmax=max(lim, 1e-20))
            else:
                vmax = float(onp.quantile(img, 0.99)) if onp.any(img) else 1.
                ax.imshow(img, origin='upper', cmap=cmap, vmin=0., vmax=max(vmax, 1e-20))
            ax.set_title(f'{label}\n{title}' if c == 0 else title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def verify(ns):
    configure(
        sam_checkpoint=ns.sam_checkpoint,
        device=ns.device,
        bbox=tuple(ns.bbox),
        image_size=ns.image_size,
        bands=ns.bands,
        loss_head=ns.loss_head,
        pca_basis=ns.pca_basis,
        pca_k=ns.pca_k,
    )
    _require_overwrite([ns.json, ns.png], ns.overwrite)
    _ensure_parent_dirs([ns.json, ns.png])

    maps = onp.load(ns.maps)
    keys = {
        'initial': 'initial_softmax_050',
        'mean_agi_calibrated': 'mean_agi_calibrated_softmax_050',
    }
    missing = [v for v in keys.values() if v not in maps.files]
    if missing:
        raise SystemExit(f'Missing map(s) in {ns.maps}: {missing}')
    case_maps = {label: maps[key].astype(onp.float32) for label, key in keys.items()}

    torch_refs = {label: _torch_loss_and_grad(b, need_grad=True) for label, b in case_maps.items()}
    stage_a = _stage_a(case_maps)
    stage_b = _stage_b(case_maps, torch_refs, ns.fd_samples, ns.fd_eps)
    stage_c = _stage_c()

    stage_d = {}
    jax_grads = {}
    if all(row['pass'] for row in stage_a.values()) and all(row['pass'] for row in stage_b.values()) and stage_c['pass']:
        stage_d = _stage_d(case_maps, torch_refs)
        for label, b in case_maps.items():
            _, grad = jax.jit(jax.value_and_grad(sam_feature_loss))(jnp.asarray(b, dtype=jnp.float32))
            jax_grads[label] = onp.asarray(grad, dtype=onp.float32)
    else:
        for label in case_maps:
            jax_grads[label] = onp.zeros_like(case_maps[label], dtype=onp.float32)

    cache = _ensure_cache()
    report = {
        'config': {
            'maps': ns.maps,
            'sam_checkpoint': ns.sam_checkpoint,
            'device': cache['device'],
            'bbox': list(ns.bbox),
            'image_size': int(ns.image_size),
            'encoder_size': int(cache['encoder_size']),
            'feature_grid': list(cache['feature_shape']),
            'bands': int(ns.bands),
            'loss_head': ns.loss_head,
            'pca_basis': ns.pca_basis,
            'pca_k': int(ns.pca_k),
            'pca_metadata': cache.get('pca_metadata', {}),
            'fd_samples': int(ns.fd_samples),
            'fd_eps': float(ns.fd_eps),
            'direction_gates': {
                'cosine_similarity': COSINE_GATE,
                'sign_agreement': SIGN_GATE,
                'topk_overlap': TOPK_GATE,
            },
        },
        'stage_a_forward_consistency': stage_a,
        'stage_b_pytorch_finite_difference': stage_b,
        'stage_c_fake_custom_vjp': stage_c,
        'stage_d_real_sam_custom_vjp': stage_d,
    }
    report['pass'] = bool(
        all(row['pass'] for row in stage_a.values())
        and all(row['pass'] for row in stage_b.values())
        and stage_c['pass']
        and stage_d
        and all(row['pass'] for row in stage_d.values())
    )

    _save_png(ns.png, case_maps, torch_refs, jax_grads)
    with open(ns.json, 'w') as f:
        json.dump(report, f, indent=2, sort_keys=True)

    print(f'saved {ns.json}')
    print(f'saved {ns.png}')
    if not report['pass']:
        raise SystemExit(1)


def parse_args():
    p = argparse.ArgumentParser(description='Staged SAM JAX-PyTorch bridge verifier.')
    sub = p.add_subparsers(dest='command', required=True)
    pc = sub.add_parser('precompute-pca')
    pc.add_argument('--sam-checkpoint', default=os.environ.get('SAM_CHECKPOINT', G.DEFAULT_CHECKPOINT))
    pc.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    pc.add_argument('--bbox', type=int, nargs=4, default=G.DEFAULT_BBOX)
    pc.add_argument('--image-size', type=int, default=512)
    pc.add_argument('--max-k', type=int, default=16)
    pc.add_argument('--seed', type=int, default=0)
    pc.add_argument('--output', default='data/figures/fixed_pca_l2_basis/pca_basis_max16.npz')
    pc.add_argument('--json', default='data/figures/fixed_pca_l2_basis/pca_basis_max16_report.json')
    pc.add_argument('--png', default='data/figures/fixed_pca_l2_basis/pca_basis_max16_spectrum.png')
    pc.add_argument('--overwrite', action='store_true')

    v = sub.add_parser('verify')
    v.add_argument('--maps', default=G.DEFAULT_MAPS)
    v.add_argument('--sam-checkpoint', default=os.environ.get('SAM_CHECKPOINT', G.DEFAULT_CHECKPOINT))
    v.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    v.add_argument('--bbox', type=int, nargs=4, default=G.DEFAULT_BBOX)
    v.add_argument('--image-size', type=int, default=512)
    v.add_argument('--bands', type=int, default=8)
    v.add_argument('--loss-head', choices=LOSS_HEADS, default='patch_l2')
    v.add_argument('--pca-basis', default='')
    v.add_argument('--pca-k', type=int, default=16)
    v.add_argument('--fd-samples', type=int, default=DEFAULT_FD_SAMPLES)
    v.add_argument('--fd-eps', type=float, default=DEFAULT_FD_EPS)
    v.add_argument('--json', default=DEFAULT_JSON)
    v.add_argument('--png', default=DEFAULT_PNG)
    v.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def main():
    ns = parse_args()
    if ns.command == 'precompute-pca':
        precompute_pca(ns)
    elif ns.command == 'verify':
        verify(ns)


if __name__ == '__main__':
    main()
