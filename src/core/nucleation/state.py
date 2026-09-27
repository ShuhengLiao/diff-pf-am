"""Lifecycle state for simplified hard nucleation."""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class HardNucleationState(NamedTuple):
    melt_peak_margin_K: jax.Array
    resolved: jax.Array
    fired: jax.Array


def initialize_hard_state(initial_site_temperature_K, liquidus_temperature_K):
    initial_site_temperature_K = jnp.asarray(initial_site_temperature_K)
    false = jnp.zeros(initial_site_temperature_K.shape, dtype=bool)
    return HardNucleationState(
        melt_peak_margin_K=(
            initial_site_temperature_K
            - jnp.asarray(
                liquidus_temperature_K,
                dtype=initial_site_temperature_K.dtype,
            )
        ),
        resolved=false,
        fired=false,
    )
