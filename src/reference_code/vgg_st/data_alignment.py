"""AM-Bench boundary-map alignment shared by the VGG-ST reference workflow."""
import numpy as onp
import scipy.ndimage as ndi


REAL_SHAPE = (151, 201)
SIM_TO_REAL_SIZE = 201
DEFAULT_BBOX = (0, 151, 22, 179)


def exp0_real_mask(exp0, shape=REAL_SHAPE):
    exp0 = onp.asarray(exp0) > 0.5
    if exp0[0].sum() < exp0[-1].sum():
        exp0 = exp0[::-1]
    scale = SIM_TO_REAL_SIZE / exp0.shape[0]
    mask = ndi.zoom(exp0.astype(float), scale, order=0) > 0.5
    return mask[:shape[0], :shape[1]]


def crop(array, bbox):
    r0, r1, c0, c1 = bbox
    return array[r0:r1, c0:c1]


def load_real_and_mask(bbox):
    real = onp.load("data/ambench/grain/gb.npy").astype(onp.float32)
    exp0 = onp.load("data/ambench/melt_pool/exp0.npy")
    mask_roi = crop(exp0_real_mask(exp0), bbox).astype(bool)
    mask_inner = ndi.binary_erosion(
        mask_roi,
        structure=ndi.generate_binary_structure(2, 1),
        border_value=0,
    )
    return real, exp0, mask_roi, mask_inner


def torch_resize_2d(torch, array, shape, mode="bilinear"):
    values = array[None, None]
    kwargs = {"mode": mode}
    if mode in ("bilinear", "bicubic"):
        kwargs["align_corners"] = False
    return torch.nn.functional.interpolate(values, size=shape, **kwargs)[0, 0]
