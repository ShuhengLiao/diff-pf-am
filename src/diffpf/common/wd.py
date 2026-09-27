"""Cached paper Wasserstein Distortion with a JAX host-callback VJP."""
import numpy as np

OFFICIAL_COMMIT = "32e3da1b22b2a42c3f8a1cd6d1909732b47b284f"
DENSITY_SIZES = (5, 15, 31)

class WassersteinLoss:
    """Reuse only the existing host callback and main-scalar custom VJP."""

    def __init__(self, target, weights_path, scales=None, *, density_enabled=False, vertical_flip=True):
        from diffpf.common.prepare_weights import verify_weights
        weights_path = verify_weights(weights_path)
        import torch
        from diffpf.common._wasserstein_distortion import (
            MultiscaleTruncatedVGG16, WassersteinDistortionFeature,
        )

        torch.set_num_threads(4)
        self.torch = torch
        self.density_enabled = density_enabled
        self.vertical_flip = bool(vertical_flip)
        self.kind = "local_wd_density" if density_enabled else "local_wd_only"
        self.target_boundary = np.asarray(target, np.float32)
        if self.target_boundary.ndim != 3 or self.target_boundary.shape[0] != 1:
            raise ValueError("expected one native boundary with shape (1, H, W)")
        height, width = self.target_boundary.shape[1:]
        self.model = MultiscaleTruncatedVGG16(weights_path=weights_path).eval().requires_grad_(False)
        self.feature_wd = WassersteinDistortionFeature(num_levels=5).eval()
        self.names = ("wd_raw", "wd_normalized", "density_raw", "density_normalized",
                      "density_5px", "density_15px", "density_31px")
        self.scales = None
        self.metadata = dict(kind=self.kind, device="cpu", threads=4,
                             official_commit=OFFICIAL_COMMIT, log2_sigma=4,
                             num_scales=3, num_levels=5, pooling="average",
                             input_shape=[height, width], vertical_flip=self.vertical_flip,
                             preprocessing="official ImageNet mean/std; grayscale expansion",
                             density_sizes_px=list(DENSITY_SIZES), density_padding="zero",
                             target_statistics_cached=True)
        with torch.no_grad():
            target_tensor = torch.tensor(self.target_boundary)
            self.target_features = self.model(self.prepare(target_tensor), num_scales=3)
            self.target_stats = [self.feature_wd.multi_level_stats(f) for f in self.target_features]
            self.target_density = self.density_maps(target_tensor) if density_enabled else ()
            sigma = torch.full((1, 1, height, width), 4.0)
            self.weights = []
            for feature in self.target_features:
                ls = torch.nn.functional.interpolate(sigma, size=feature.shape[-2:],
                                                     mode="bilinear", antialias=True)
                ratio = (np.log2(height / feature.shape[-2]) + np.log2(width / feature.shape[-1])) / 2
                ls = torch.relu(ls - ratio)
                weights = []
                for level in range(6):
                    weights.append(torch.relu(1 - torch.abs(ls - level)))
                    if level > 0:
                        ls = self.feature_wd.lowpass(ls, stride=2)
                self.weights.append(weights)
        if not density_enabled:
            self.metadata.update(density_enabled=False, density_sizes_px=[], density_padding=None)
        if scales is not None:
            self.freeze_scales(scales)
        self.loss = self.make_jax_loss()

    def prepare(self, boundary):
        # Gradient is always taken with respect to boundary before this transform.
        image = boundary[:, None]
        if self.vertical_flip:
            image = self.torch.flip(image, (2,))
        return image.expand(-1, 3, -1, -1)

    def density_maps(self, boundary):
        return tuple(self.torch.nn.functional.avg_pool2d(
            boundary[:, None], size, stride=1, padding=size // 2, count_include_pad=True
        ) for size in DENSITY_SIZES)

    def raw_terms(self, boundary):
        torch = self.torch
        features = self.model(self.prepare(boundary), num_scales=3)
        wd = 0
        for f, target, (target_means, target_vars), weights in zip(
                features, self.target_features, self.target_stats, self.weights, strict=True):
            means, variances = self.feature_wd.multi_level_stats(f)
            feature_loss = (weights[0] * (f - target).square()).mean()
            for level in range(5):
                std = torch.sqrt(torch.clamp(variances[level], min=1e-8))
                target_std = torch.sqrt(torch.clamp(target_vars[level], min=1e-8))
                distance = (means[level] - target_means[level]).square() + (std - target_std).square()
                feature_loss = feature_loss + (weights[level + 1] * distance).mean()
            wd = wd + feature_loss
        if not self.density_enabled:
            zero = wd.new_zeros(())
            return wd, zero, wd.new_zeros(len(DENSITY_SIZES))
        density = torch.stack([(a - b).square().mean() for a, b in zip(
            self.density_maps(boundary), self.target_density, strict=True)])
        return wd, density.mean(), density

    def freeze_scales(self, scales):
        if self.scales is not None:
            raise RuntimeError("u0 normalization constants are already frozen")
        values = {key: float(scales[key]) for key in ("wd0", "density0")}
        if not all(np.isfinite(v) and v > 0 for v in values.values()):
            raise ValueError("u0 normalization constants must be finite and positive")
        self.scales = values
        self.metadata["scales"] = dict(values)

    def evaluate_torch(self, boundary):
        wd, density, components = self.raw_terms(boundary)
        if self.scales is None:
            raise RuntimeError("freeze normalization from the actual u0 forward before scoring")
        wn, dn = wd / self.scales["wd0"], density / self.scales["density0"]
        if self.density_enabled:
            # Design archived density diagnostics but optimized WD alone.
            density = density.detach()
            return wn, dict(zip(self.names, (wd.detach(), wn.detach(), density, density,
                                             *components.detach()), strict=True))
        return wn + dn, dict(zip(self.names, (wd, wn, density, dn, *components), strict=True))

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
