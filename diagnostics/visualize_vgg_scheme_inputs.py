"""Visualize representative single-ST and double-ST inputs to VGG."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from src.pf.calibration import boundary, data_alignment


SOURCE = Path(
    "data/local_results/pf/vgg_soft_experimental_tl1609_noclip_lr0p01_iter300/"
    "numpy/final_eta_gap_diagnostic.npz"
)
OUTPUT = Path(
    "data/local_results/pf/vgg_st_hyperparameter_probe/figures/"
    "vgg_scheme_input_comparison_representative.png"
)


def align_for_vgg(values, exp0, mask_roi):
    image = jnp.asarray(values)
    if exp0[0].sum() < exp0[-1].sum():
        image = jnp.flip(image, axis=0)
    image = jax.image.resize(
        image,
        (data_alignment.SIM_TO_REAL_SIZE, data_alignment.SIM_TO_REAL_SIZE),
        method="linear",
        antialias=False,
    )
    image = image[: data_alignment.REAL_SHAPE[0], : data_alignment.REAL_SHAPE[1]]
    r0, r1, c0, c1 = data_alignment.DEFAULT_BBOX
    roi = image[r0:r1, c0:c1] * jnp.asarray(mask_roi, dtype=image.dtype)
    return np.asarray(
        jax.image.resize(roi, (224, 224), method="linear", antialias=False)
    )


def main():
    with np.load(SOURCE) as data:
        q = data["q"]
        soft_beta50 = data["soft_boundary_beta50"]
        orientation_ids = data["orientation_ids"]

    hard_solid = q > 1e-3
    hard_edge_y = (
        (orientation_ids[:, 1:] != orientation_ids[:, :-1])
        & hard_solid[:, 1:]
        & hard_solid[:, :-1]
    ).astype(np.float32)
    hard_edge_z = (
        (orientation_ids[1:, :] != orientation_ids[:-1, :])
        & hard_solid[1:, :]
        & hard_solid[:-1, :]
    ).astype(np.float32)
    double_st_forward = np.asarray(
        boundary.boundary_from_edges(jnp.asarray(hard_edge_y), jnp.asarray(hard_edge_z))
    )

    soft_solid = np.asarray(jax.nn.sigmoid((jnp.asarray(q) - 1e-3) / 2.5e-4))
    single_st_forward = soft_beta50 * soft_solid
    _, exp0, mask_roi, _ = data_alignment.load_real_and_mask(
        data_alignment.DEFAULT_BBOX
    )
    single_vgg = align_for_vgg(single_st_forward, exp0, mask_roi)
    double_vgg = align_for_vgg(double_st_forward, exp0, mask_roi)

    figure, axes = plt.subplots(2, 2, figsize=(10, 9))
    images = (single_st_forward, double_st_forward, single_vgg, double_vgg)
    titles = (
        "Single ST: soft boundary, beta=50\n100x100 simulator input",
        "Double ST: hard boundary forward\n100x100 simulator input",
        "Single ST after VGG alignment\n224x224 pre-normalization image",
        "Double ST after VGG alignment\n224x224 pre-normalization image",
    )
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(
        "Representative full-model state processed by the two current VGG schemes\n"
        "not a live checkpoint from the running iteration",
        fontsize=13,
    )
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
