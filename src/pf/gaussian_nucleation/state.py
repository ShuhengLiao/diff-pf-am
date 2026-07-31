"""JAX-compatible state and diagnostics for Gaussian nucleation."""
from typing import Any, NamedTuple

import jax


class GaussianHardLifecycleState(NamedTuple):
    armed: jax.Array
    activated: jax.Array
    captured: jax.Array


class GaussianSoftLifecycleState(NamedTuple):
    armed_occupancy: jax.Array
    activation_prev: jax.Array


class SingleCellImplantationState(NamedTuple):
    pass


class Cube27ImplantationState(NamedTuple):
    nucleus_any: jax.Array
    nucleus_occupancy: jax.Array


class GaussianPFState(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    hard: GaussianHardLifecycleState
    soft: GaussianSoftLifecycleState
    implantation: Any


class GaussianNucleationDiagnostics(NamedTuple):
    q: jax.Array
    armed_hard: jax.Array
    candidate_hard: jax.Array
    event_hard: jax.Array
    event_soft: jax.Array
    captured_now: jax.Array
    seed_hard: jax.Array
    seed_soft: jax.Array
    nucleus_hard: jax.Array
    nucleus_soft: jax.Array
    truncated_seed_hard: jax.Array
