"""JAX states and diagnostics for compact-sphere nucleation."""
from typing import NamedTuple

import jax


class CompactSphereHardState(NamedTuple):
    armed: jax.Array
    fired: jax.Array
    captured: jax.Array


class CompactSphereSoftState(NamedTuple):
    armed: jax.Array
    activation: jax.Array
    captured: jax.Array


class CompactSpherePFState(NamedTuple):
    eta: jax.Array
    temperature_prev: jax.Array
    hard: CompactSphereHardState
    soft: CompactSphereSoftState


class CompactSphereThresholdDiagnostics(NamedTuple):
    q: jax.Array
    critical_undercooling: jax.Array
    candidate_hard: jax.Array
    event_hard: jax.Array
    event_soft: jax.Array
    captured_now: jax.Array


class CompactSphereImplantationDiagnostics(NamedTuple):
    write_hard: jax.Array
    write_soft: jax.Array
    event_weight: jax.Array
    event_weight_soft: jax.Array
    q_after: jax.Array
    q_after_soft: jax.Array


class CompactSphereStepDiagnostics(NamedTuple):
    threshold: CompactSphereThresholdDiagnostics
    implantation: CompactSphereImplantationDiagnostics
