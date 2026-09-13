"""Fixed CPU visual objectives for the frozen DISTS/region-VGG experiment."""
from __future__ import annotations

import importlib.metadata
import math
from pathlib import Path
import sys

import numpy as np


def region_slices(height, width):
    """Eight corresponding regions, expanded by 25% of each base block."""
    return tuple((slice(max(0, math.floor((r - .25) / 2 * height)),
                        min(height, math.ceil((r + 1.25) / 2 * height))),
                  slice(max(0, math.floor((c - .25) / 4 * width)),
                        min(width, math.ceil((c + 1.25) / 4 * width))))
                 for r in range(2) for c in range(4))


def regional_statistics(torch, features):
    grams, means = {}, {}
    for name, values in features.items():
        regions = [values[:, :, z, x].flatten(2)
                   for z, x in region_slices(*values.shape[-2:])]
        if name in ("conv2_1", "conv3_1"):
            grams[name] = torch.stack([f @ f.transpose(1, 2) / f.shape[-1] for f in regions])
        elif name == "conv5_2":
            means[name] = torch.stack([f.mean(-1) for f in regions])
    return grams, means


class VisualLoss:
    """One fixed objective and target per process; auxiliary terms are monitors."""
    def __init__(self, kind, target, initial=None, scales=None):
        import torch
        self.torch = torch
        torch.set_num_threads(4)
        self.kind = kind
        self.target_boundary = np.asarray(target, np.float32)
        if self.target_boundary.shape != (1, 101, 499):
            raise ValueError("expected one native 101x499 boundary")
        self.scales = scales
        self.metadata = {"kind": kind, "device": "cpu", "vertical_flip": True,
                         "preprocessing": "native", "input_shape": [101, 499]}
        if kind == "dists":
            from DISTS_pytorch import DISTS

            class FixedTargetDISTS(DISTS):
                def forward_once(model, image):
                    if image is getattr(model, "fixed_target", None):
                        return model.fixed_features
                    return super().forward_once(image)

            # Official backbone; explicitly load the official distribution's alpha/beta.
            self.model = FixedTargetDISTS(load_weights=False)
            dist = importlib.metadata.distribution("dists-pytorch")
            candidates = [Path(sys.prefix) / "weights.pt"]
            candidates += [Path(dist.locate_file(f)) for f in dist.files
                           if Path(str(f)).name == "weights.pt"]
            weights_path = next((p for p in candidates if p.is_file()), None)
            if weights_path is None:
                raise FileNotFoundError("official DISTS weights.pt is missing")
            weights = torch.load(weights_path, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name in ("alpha", "beta"):
                    parameter = getattr(self.model, name)
                    parameter.copy_(weights[name])
                    if not torch.equal(parameter, weights[name]):
                        raise RuntimeError(f"DISTS {name} weights did not load")
            self.model.eval().requires_grad_(False)
            with torch.no_grad():
                target_tensor = self.prepare(torch.tensor(self.target_boundary))
                self.model.fixed_features = self.model.forward_once(target_tensor)
                self.model.fixed_target = target_tensor
            self.names = ("dists_loss",)
            self.metadata.update(package_version=dist.version, weights_path=str(weights_path),
                                 weights_loaded=True, all_parameters_frozen=True,
                                 target_features_cached=True, backbone="official VGG16")
        elif kind == "region_vgg":
            from torchvision.models import VGG19_Weights, vgg19
            self.model = vgg19(weights=VGG19_Weights.DEFAULT).features.eval().requires_grad_(False)
            with torch.no_grad():
                self.target_statistics = self.statistics(torch.tensor(self.target_boundary))
                if self.scales is None:
                    if initial is None:
                        raise ValueError("initial boundary required to fix regional scales")
                    s, c = self.raw_regions(torch.tensor(np.asarray(initial, np.float32)))
                    self.scales = {"S_region_0": float(s), "C_region_0": float(c)}
            if not all(np.isfinite(v) and v > 0 for v in self.scales.values()):
                raise ValueError(f"unusable fixed regional scales: {self.scales}")
            self.names = ("S_region", "C_region", "S_region_normalized", "C_region_normalized",
                          "weighted_style", "weighted_content")
            self.metadata.update(backbone=str(VGG19_Weights.DEFAULT), pooling="max", regions=[2, 4],
                                 expansion_fraction=.25, feature_bounds="floor(start), ceil(end)",
                                 scales=self.scales)
        else:
            raise ValueError(kind)
        self.loss = self.make_jax_loss()

    def prepare(self, boundary):
        if self.kind == "dists":
            return self.torch.flip(boundary.clamp(0, 1)[:, None], (2,)).repeat(1, 3, 1, 1)
        from src.pf.vgg_design.vgg_bridge import _prepare_images
        return _prepare_images(self.torch, boundary, (101, 499), "cpu", True, "native")

    def statistics(self, boundary):
        from src.pf.vgg_design.vgg_bridge import _extract_features
        return regional_statistics(self.torch, _extract_features(self.model, self.prepare(boundary)))

    def raw_regions(self, boundary):
        grams, means = self.statistics(boundary)
        target_grams, target_means = self.target_statistics
        s = self.torch.stack([(grams[n] - target_grams[n]).square().mean()
                              for n in ("conv2_1", "conv3_1")]).mean()
        c = (means["conv5_2"] - target_means["conv5_2"]).square().mean()
        return s, c

    def evaluate_torch(self, boundary):
        if self.kind == "dists":
            value = self.model(self.prepare(boundary), self.model.fixed_target,
                               require_grad=True, batch_average=True)
            return value, {"dists_loss": value}
        s, c = self.raw_regions(boundary)
        sn, cn = s / self.scales["S_region_0"], c / self.scales["C_region_0"]
        return .5 * sn + 1.5 * cn, dict(zip(self.names, (s, c, sn, cn, .5 * sn, 1.5 * cn)))

    def evaluate(self, boundary, need_grad=False):
        torch = self.torch
        x = torch.tensor(np.asarray(boundary), dtype=torch.float32, requires_grad=need_grad)
        with torch.set_grad_enabled(need_grad):
            value, components = self.evaluate_torch(x)
        result = {"total": np.asarray(value.detach(), np.float32),
                  **{name: np.asarray(v.detach(), np.float32) for name, v in components.items()}}
        if need_grad:
            result["gradient"] = torch.autograd.grad(value, x)[0].detach().numpy()
        if not all(np.isfinite(a).all() for a in result.values()):
            raise RuntimeError("nonfinite visual loss or image gradient")
        return result

    def make_jax_loss(self):
        import jax
        import jax.numpy as jnp

        def callback(x, need_grad):
            result = self.evaluate(x, need_grad)
            values = (result["total"], {n: result[n] for n in self.names})
            return (*values, result["gradient"]) if need_grad else values

        def invoke(x, need_grad):
            scalar = jax.ShapeDtypeStruct((), jnp.float32)
            specs = (scalar, {n: scalar for n in self.names})
            if need_grad:
                specs += (jax.ShapeDtypeStruct(x.shape, jnp.float32),)
            return jax.pure_callback(lambda a: callback(a, need_grad), specs, x)

        @jax.custom_vjp
        def loss(x):
            return invoke(x, False)

        def forward(x):
            value, components, gradient = invoke(x, True)
            return (value, components), gradient

        def backward(gradient, cotangents):
            return (jnp.asarray(cotangents[0], gradient.dtype) * gradient,)

        loss.defvjp(forward, backward)
        return loss
