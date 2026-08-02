"""Nested common-random-number banks for site-density calibration."""
from math import prod

import jax.numpy as jnp
import numpy as np

from src.pf.gaussian_nucleation.bank import (
    build_gaussian_bank,
    site_probability,
)


REFERENCE_SITE_DENSITY_M3 = 2.65e14


def build_nested_gaussian_bank(
    config,
    seed,
    reference_site_density_m3=REFERENCE_SITE_DENSITY_M3,
    dtype=jnp.float32,
):
    """Return a density-subset bank preserving the reference bank's draws."""
    target_density = float(config.nucleation.site_density_m3)
    reference_density = float(reference_site_density_m3)
    if target_density > reference_density:
        raise ValueError(
            "target site density cannot exceed reference site density"
        )
    reference_config = config._replace(
        nucleation=config.nucleation._replace(
            site_density_m3=reference_density
        )
    )
    reference_bank = build_gaussian_bank(
        reference_config, seed, dtype=dtype
    )

    cells = int(prod(int(value) for value in config.grid_shape))
    site_stream = np.random.SeedSequence(int(seed)).spawn(4)[0]
    site_uniform = np.random.default_rng(site_stream).random(cells)
    site_mask = site_uniform < site_probability(config)
    reference_mask = np.asarray(reference_bank.site_mask)
    if np.any(site_mask & ~reference_mask):
        raise RuntimeError("nested site mask is not a reference subset")
    return reference_bank._replace(site_mask=jnp.asarray(site_mask))
