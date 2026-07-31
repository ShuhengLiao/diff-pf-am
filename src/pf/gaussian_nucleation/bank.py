"""Fixed potential sites, Gaussian thresholds, orientations, and priorities."""
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as np
import numpy as onp

from src.pf.gaussian_nucleation.config import validate_gaussian_config


class GaussianNucleationBank(NamedTuple):
    site_mask: jax.Array
    threshold_noise: jax.Array
    orientation_draw: jax.Array
    priority_draw: jax.Array


def cell_volume_m3(config):
    """Return one cell's volume after converting configured mm lengths to m."""
    return float(prod(float(value) for value in config.spacing)) * 1e-9


def site_probability(config):
    volume = cell_volume_m3(config)
    return float(-onp.expm1(-float(config.nucleation.site_density_m3) * volume))


def _truncated_standard_normal(rng, count, mean, std):
    values = rng.standard_normal(int(count))
    invalid = mean + std * values < 0.0
    while onp.any(invalid):
        values[invalid] = rng.standard_normal(int(onp.count_nonzero(invalid)))
        invalid = mean + std * values < 0.0
    return values


def build_gaussian_bank(config, seed, dtype=np.float32):
    """Generate one dense bank outside the time scan.

    The four random streams are independent but reproducible from ``seed``.
    Potential sites are not spacing-filtered: both implantation variants receive
    exactly the same raw events.
    """
    validate_gaussian_config(config)
    cells = int(prod(int(value) for value in config.grid_shape))
    streams = onp.random.SeedSequence(int(seed)).spawn(4)
    site_rng, threshold_rng, orientation_rng, priority_rng = (
        onp.random.default_rng(stream) for stream in streams
    )
    sites = site_rng.random(cells) < site_probability(config)
    site_indices = onp.flatnonzero(sites)

    threshold_noise = onp.zeros((cells,), dtype=onp.float32)
    if site_indices.size:
        threshold_noise[site_indices] = _truncated_standard_normal(
            threshold_rng,
            site_indices.size,
            float(config.nucleation.mean_undercooling),
            float(config.nucleation.std_undercooling),
        ).astype(onp.float32)

    orientation = onp.zeros((cells,), dtype=onp.int32)
    if site_indices.size:
        orientation[site_indices] = orientation_rng.integers(
            0,
            int(config.num_orientations),
            size=site_indices.size,
            dtype=onp.int32,
        )

    priority = onp.zeros((cells,), dtype=onp.float32)
    if site_indices.size:
        priority[site_indices] = priority_rng.random(
            site_indices.size, dtype=onp.float32
        )
    return GaussianNucleationBank(
        site_mask=np.asarray(sites),
        threshold_noise=np.asarray(threshold_noise, dtype=dtype),
        orientation_draw=np.asarray(orientation),
        priority_draw=np.asarray(priority, dtype=dtype),
    )


def critical_undercooling(bank, config):
    nc = config.nucleation
    return nc.mean_undercooling + nc.std_undercooling * bank.threshold_noise


def summarize_gaussian_bank(bank, config):
    sites = int(onp.asarray(bank.site_mask).sum())
    volume = cell_volume_m3(config)
    domain_volume = volume * int(prod(int(value) for value in config.grid_shape))
    return {
        "seeded_cells": sites,
        "cell_volume_m3": volume,
        "domain_volume_m3": domain_volume,
        "site_probability": site_probability(config),
        "expected_site_count": float(
            config.nucleation.site_density_m3 * domain_volume
        ),
        "effective_site_density_m3": (
            float(sites / domain_volume) if domain_volume > 0.0 else 0.0
        ),
    }
