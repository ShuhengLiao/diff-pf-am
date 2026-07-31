from math import prod

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import GaussianNucleationBank


def manual_bank(
    grid_shape,
    sites,
    thresholds,
    orientations,
    priorities,
    mean=12.0,
    std=6.0,
):
    cells = int(prod(grid_shape))
    site_mask = np.zeros((cells,), dtype=bool)
    noise = np.zeros((cells,), dtype=np.float32)
    orientation = np.zeros((cells,), dtype=np.int32)
    priority = np.zeros((cells,), dtype=np.float32)
    for index, threshold, ori, rank in zip(
        sites, thresholds, orientations, priorities
    ):
        site_mask[int(index)] = True
        noise[int(index)] = (float(threshold) - mean) / std
        orientation[int(index)] = int(ori)
        priority[int(index)] = float(rank)
    return GaussianNucleationBank(
        jnp.asarray(site_mask),
        jnp.asarray(noise),
        jnp.asarray(orientation),
        jnp.asarray(priority),
    )
