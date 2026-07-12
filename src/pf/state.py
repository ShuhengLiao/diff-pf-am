"""JAX-compatible state containers for phase-field evolution."""
from typing import NamedTuple

import jax


class HardNucleationState(NamedTuple):
    episode_ready: jax.Array
    liquid_prev: jax.Array
    event_threshold: jax.Array
    orientation_draw: jax.Array
    priority: jax.Array
    hazard: jax.Array
    melted_any: jax.Array
    seed_any: jax.Array
    nucleus_any: jax.Array
    truncated_seed_any: jax.Array


class SoftNucleationState(NamedTuple):
    hazard: jax.Array
    activation_prev: jax.Array
    liquid_occupancy: jax.Array
    melted_occupancy: jax.Array
    nucleus_occupancy: jax.Array


class PFState(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    rng_key: jax.Array
    hard: HardNucleationState
    soft: SoftNucleationState
