'''
JAX-to-torchvision VGG feature-loss bridge for phase-field calibration.

The public JAX API is:

    vgg_feature_loss(B_sim)

where the input is a differentiable simulated soft-boundary map. The current
renderers provide either a 100x100 two-sided map or a 201x201 edge-centered
map; both are aligned to the same experimental field of view below.
The bridge aligns it to the AM-Bench real grain-boundary ROI, evaluates a
frozen VGG19 style/content loss in PyTorch, and returns a custom VJP gradient
with respect to the original native boundary map.
'''
import importlib.util
import os
from dataclasses import dataclass

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import jax
import jax.numpy as jnp
import numpy as onp

from src.pf.calibration import data_alignment as PRE


DEFAULT_STYLE_LAYERS = ('conv2_1', 'conv3_1')
DEFAULT_CONTENT_LAYERS = ('conv5_2',)
VGG19_LAYER_INDEX = {
    'conv1_1': 0,
    'conv1_2': 2,
    'conv2_1': 5,
    'conv2_2': 7,
    'conv3_1': 10,
    'conv3_2': 12,
    'conv3_3': 14,
    'conv3_4': 16,
    'conv4_1': 19,
    'conv4_2': 21,
    'conv4_3': 23,
    'conv4_4': 25,
    'conv5_1': 28,
    'conv5_2': 30,
    'conv5_3': 32,
    'conv5_4': 34,
}


@dataclass
class VggConfig:
    vgg_model: str = 'vgg19'
    device: str = 'cpu'
    bbox: tuple = PRE.DEFAULT_BBOX
    image_size: int = 224
    style_layers: tuple = DEFAULT_STYLE_LAYERS
    content_layers: tuple = DEFAULT_CONTENT_LAYERS
    style_weight: float = 1.0
    content_weight: float = 0.05
    use_feature_mask: bool = True


_CONFIG = VggConfig()
_CACHE = None


def configure(
    vgg_model='vgg19',
    device='cpu',
    bbox=PRE.DEFAULT_BBOX,
    image_size=224,
    style_layers=DEFAULT_STYLE_LAYERS,
    content_layers=DEFAULT_CONTENT_LAYERS,
    style_weight=1.0,
    content_weight=0.05,
    use_feature_mask=True,
    clear_cache=True,
):
    global _CONFIG, _CACHE
    _CONFIG = VggConfig(
        vgg_model=str(vgg_model),
        device=str(device),
        bbox=tuple(int(x) for x in bbox),
        image_size=int(image_size),
        style_layers=tuple(str(x) for x in style_layers),
        content_layers=tuple(str(x) for x in content_layers),
        style_weight=float(style_weight),
        content_weight=float(content_weight),
        use_feature_mask=bool(use_feature_mask),
    )
    _validate_config(_CONFIG)
    if clear_cache:
        _CACHE = None


def _validate_config(config):
    if config.vgg_model != 'vgg19':
        raise ValueError(f'only --vgg-model vgg19 is supported, got {config.vgg_model!r}')
    if config.image_size < 32:
        raise ValueError(f'--image-size must be at least 32 for VGG, got {config.image_size}')
    unknown = sorted((set(config.style_layers) | set(config.content_layers)) - set(VGG19_LAYER_INDEX))
    if unknown:
        raise ValueError(f'unknown VGG19 layer name(s): {unknown}')
    if not config.style_layers and not config.content_layers:
        raise ValueError('at least one style or content layer is required')
    if config.style_weight < 0 or config.content_weight < 0:
        raise ValueError('style/content weights must be nonnegative')


def _missing_torch_message(missing):
    return (
        'torchvision VGG dependencies are required for VGG feature loss.\n'
        f'Missing Python module(s): {", ".join(missing) if missing else "none"}\n'
        'Install torch and torchvision in the active environment, then rerun.'
    )


def _load_torchvision_model():
    missing = [m for m in ('torch', 'torchvision') if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(_missing_torch_message(missing))

    import torch
    from torchvision.models import VGG19_Weights, vgg19

    if _CONFIG.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = _CONFIG.device

    weights = VGG19_Weights.DEFAULT
    model = vgg19(weights=weights).features.to(device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return torch, model, device, str(weights)


def _torch_image_from_roi(torch, roi_2d, image_size, device):
    x = roi_2d.clamp(0., 1.)
    x = PRE.torch_resize_2d(torch, x, (image_size, image_size), mode='bilinear')
    x = x[None, None].repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device)[None, :, None, None]
    return (x - mean) / std


def _prepare_real(torch, real_full, mask_roi, bbox, image_size, device):
    real = torch.as_tensor(real_full, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    r0, r1, c0, c1 = bbox
    roi = real[r0:r1, c0:c1] * mask
    image = _torch_image_from_roi(torch, roi, image_size, device)
    return roi.detach().cpu().numpy().astype(onp.float32), image


def _prepare_sim(torch, sim_100_leaf, exp0, mask_roi, bbox, image_size, device):
    sim = sim_100_leaf
    if onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum():
        sim = torch.flip(sim, dims=(0,))
    sim_real_scale = PRE.torch_resize_2d(
        torch, sim, (PRE.SIM_TO_REAL_SIZE, PRE.SIM_TO_REAL_SIZE), mode='bilinear'
    )
    sim_fov = sim_real_scale[:PRE.REAL_SHAPE[0], :PRE.REAL_SHAPE[1]]
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    r0, r1, c0, c1 = bbox
    roi = sim_fov[r0:r1, c0:c1] * mask
    image = _torch_image_from_roi(torch, roi, image_size, device)
    return roi, image


def _extract_features(model, image, layer_names):
    wanted = {VGG19_LAYER_INDEX[name]: name for name in layer_names}
    max_idx = max(wanted)
    x = image
    out = {}
    for idx, layer in enumerate(model):
        x = layer(x)
        if idx in wanted:
            out[wanted[idx]] = x[0].permute(1, 2, 0)
        if idx >= max_idx:
            break
    return out


def _feature_mask(torch, mask_roi, feature_shape, device):
    if not _CONFIG.use_feature_mask:
        return torch.ones(feature_shape, dtype=torch.bool, device=device)
    mask = torch.as_tensor(mask_roi.astype(onp.float32), dtype=torch.float32, device=device)
    return PRE.torch_resize_2d(torch, mask, feature_shape, mode='nearest') > 0.5


def _gram_matrix(vals):
    n = max(int(vals.shape[0]), 1)
    return (vals.T @ vals) / n


def _masked_values(feat, mask, layer_name):
    vals = feat[mask]
    if vals.numel() == 0:
        raise RuntimeError(f'feature mask has zero valid pixels at {layer_name}')
    return vals


def _style_content_loss(torch, sim_feats, real_feats, feature_masks):
    style = sim_feats[next(iter(sim_feats))].new_tensor(0.)
    content = sim_feats[next(iter(sim_feats))].new_tensor(0.)
    style_parts = {}
    content_parts = {}

    for name in _CONFIG.style_layers:
        mask = feature_masks[name]
        sim_vals = _masked_values(sim_feats[name], mask, name)
        real_vals = _masked_values(real_feats[name], mask, name)
        part = torch.mean((_gram_matrix(sim_vals) - _gram_matrix(real_vals)) ** 2)
        style = style + part
        style_parts[name] = float(part.detach().cpu().item())
    if _CONFIG.style_layers:
        style = style / len(_CONFIG.style_layers)

    for name in _CONFIG.content_layers:
        mask = feature_masks[name]
        sim_vals = _masked_values(sim_feats[name], mask, name)
        real_vals = _masked_values(real_feats[name], mask, name)
        part = torch.mean((sim_vals - real_vals) ** 2)
        content = content + part
        content_parts[name] = float(part.detach().cpu().item())
    if _CONFIG.content_layers:
        content = content / len(_CONFIG.content_layers)

    total = _CONFIG.style_weight * style + _CONFIG.content_weight * content
    return total, style, content, style_parts, content_parts


def _ensure_cache():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    torch, model, device, weights_name = _load_torchvision_model()
    real_full, exp0, mask_roi, mask_inner = PRE.load_real_and_mask(_CONFIG.bbox)
    real_roi_np, real_image = _prepare_real(
        torch, real_full, mask_roi, _CONFIG.bbox, _CONFIG.image_size, device
    )
    layer_names = tuple(dict.fromkeys(_CONFIG.style_layers + _CONFIG.content_layers))
    with torch.no_grad():
        real_feats = {k: v.detach() for k, v in _extract_features(model, real_image, layer_names).items()}
    feature_masks = {
        name: _feature_mask(torch, mask_roi, tuple(real_feats[name].shape[:2]), device)
        for name in layer_names
    }
    feature_shapes = {name: [int(x) for x in real_feats[name].shape[:2]] for name in layer_names}
    feature_mask_counts = {
        name: int(feature_masks[name].sum().detach().cpu().item())
        for name in layer_names
    }

    _CACHE = {
        'torch': torch,
        'model': model,
        'device': device,
        'weights_name': weights_name,
        'real_feats': real_feats,
        'real_roi_np': real_roi_np,
        'exp0': exp0,
        'mask_roi': mask_roi,
        'mask_inner': mask_inner,
        'feature_masks': feature_masks,
        'feature_shapes': feature_shapes,
        'feature_mask_counts': feature_mask_counts,
    }
    return _CACHE


def target_metadata():
    cache = _ensure_cache()
    exp0 = cache['exp0']
    return {
        'real_roi_np': cache['real_roi_np'],
        'mask_roi_np': cache['mask_roi'].astype(bool),
        'mask_inner_np': cache['mask_inner'].astype(bool),
        'bbox': tuple(_CONFIG.bbox),
        'exp0_shape': list(onp.asarray(exp0).shape),
        'flip_surface_up': bool(onp.asarray(exp0)[0].sum() < onp.asarray(exp0)[-1].sum()),
        'feature_shapes': cache['feature_shapes'],
        'feature_mask_counts': cache['feature_mask_counts'],
    }


def config_metadata():
    cache = _ensure_cache()
    return {
        'vgg_model': _CONFIG.vgg_model,
        'vgg_weights': cache['weights_name'],
        'vgg_device': cache['device'],
        'image_size': _CONFIG.image_size,
        'style_layers': list(_CONFIG.style_layers),
        'content_layers': list(_CONFIG.content_layers),
        'style_weight': _CONFIG.style_weight,
        'content_weight': _CONFIG.content_weight,
        'use_feature_mask': _CONFIG.use_feature_mask,
        'feature_shapes': cache['feature_shapes'],
        'feature_mask_counts': cache['feature_mask_counts'],
    }


def _torch_loss_and_grad(b_sim_np, need_grad=True):
    cache = _ensure_cache()
    torch = cache['torch']
    device = cache['device']
    b_np = onp.array(b_sim_np, dtype=onp.float32, copy=True)
    b = torch.as_tensor(b_np, dtype=torch.float32, device=device)
    if need_grad:
        b = b.clone().detach().requires_grad_(True)
    else:
        b = b.clone().detach()

    with torch.enable_grad() if need_grad else torch.no_grad():
        sim_roi, sim_image = _prepare_sim(
            torch, b, cache['exp0'], cache['mask_roi'], _CONFIG.bbox, _CONFIG.image_size, device
        )
        layer_names = tuple(dict.fromkeys(_CONFIG.style_layers + _CONFIG.content_layers))
        sim_feats = _extract_features(cache['model'], sim_image, layer_names)
        loss, style, content, style_parts, content_parts = _style_content_loss(
            torch, sim_feats, cache['real_feats'], cache['feature_masks']
        )

    grad_np = None
    if need_grad:
        loss.backward()
        grad_np = b.grad.detach().cpu().numpy().astype(onp.float32)

    return {
        'loss': float(loss.detach().cpu().item()),
        'style_loss': float(style.detach().cpu().item()),
        'content_loss': float(content.detach().cpu().item()),
        'style_parts': style_parts,
        'content_parts': content_parts,
        'grad': grad_np,
        'sim_roi_np': sim_roi.detach().cpu().numpy().astype(onp.float32),
    }


def loss_components_np(b_sim_np):
    out = _torch_loss_and_grad(onp.asarray(b_sim_np, dtype=onp.float32), need_grad=False)
    return {
        'loss': out['loss'],
        'style_loss': out['style_loss'],
        'content_loss': out['content_loss'],
        'style_parts': out['style_parts'],
        'content_parts': out['content_parts'],
    }


def aligned_sim_roi_np(b_sim_np):
    out = _torch_loss_and_grad(onp.asarray(b_sim_np, dtype=onp.float32), need_grad=False)
    return out['sim_roi_np']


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
def vgg_feature_loss(b_sim):
    loss, _ = _jax_loss_and_grad_callback(b_sim)
    return loss


def _vgg_feature_loss_fwd(b_sim):
    loss, grad = _jax_loss_and_grad_callback(b_sim)
    return loss, grad


def _vgg_feature_loss_bwd(grad_residual, cotangent):
    return (jnp.asarray(cotangent, dtype=grad_residual.dtype) * grad_residual,)


vgg_feature_loss.defvjp(_vgg_feature_loss_fwd, _vgg_feature_loss_bwd)
